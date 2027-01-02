"""Self-play round loop for ForgePointerNet (#87 step 4).

Each round:

1. Planar Nexus plays ``--games`` self-play games with the champion
   (``scripts/selfplay-forge.ts``) into ``<run>/buffer/round_NNNN.jsonl.gz``.
2. ``train_selfplay`` trains a candidate, starting from the champion, on the
   newest ``--buffer-games`` games (default 20,000) and exports ONNX.
3. ``scripts/gate-forge.ts`` plays the candidate against the champion.
4. The candidate becomes champion when the gate promotes it. The ladder
   Elo then rises by the gate's Elo difference; otherwise it stays flat.

Expert anchor (``--anchor-games N``, off at 0): head-to-head gains alone can
overfit to the champion's own lineage (round 9 of ``selfplay_rg`` beat
bc.pt 0.725 head to head yet lost ground to Forge and the Planar Nexus
Expert AI, #84). With the anchor on, a candidate the gate would promote also
plays ``N`` games against the Expert AI (``scripts/yardstick-pn.ts``, the
same fixed seeds every time, so each comparison sees the same deals). It is
promoted only if its Expert score is at least the best champion's Expert
score minus ``--anchor-margin``; otherwise the round counts as flat.

Expert games (``--expert-games N``, off at 0, #96): each round also plays
``N`` champion-vs-Expert games (``selfplay-forge.ts --opponent expert``,
only the net's decisions recorded) into
``<run>/buffer/round_NNNN_expert.jsonl.gz``, so training keeps seeing an
outside opponent instead of only its own lineage.

Imitation phase (``--imitation-epochs N``, off at 0, #96): after each
round's main training phase the trainer runs ``N`` extra epochs on the
expert-source rows only (uniform weights), so the gate sees a candidate
that has just taken a dedicated pass at imitating the Expert.
``--imitation-lr-scale`` (default 1) scales the imitation phase's learning
rate: a gentler pass that gives less of the self-play fit back.

Buffer mixing (``--expert-mix-frac``, off at 0, #96): the trainer replays
the pool's expert-source rows, cyclically, up to this share of the round's
training samples. Expert rows' value labels are real game outcomes, while
self-play rows' value targets are the noise the value head cannot fit at
any weight (vc4, #96); mixing concentrates the value gradient on
learnable targets. The holdout is carved before mixing and stays unique.

Opponent pool (``--opponent-pool-prob``, off at 0, #27): the loop plays
that share of each round's games against a frozen past checkpoint instead
of the current champion. The pool holds ``rounds/0000`` (the bootstrap
champion) first, then up to ``--opponent-pool-max`` recent earlier rounds,
picked cyclically; only the current champion's decisions are recorded, so
the rows train the champion against its own lineage's diversity rather
than only against itself.

Decks (``--deck-a`` / ``--deck-b``): passed to the self-play, Expert-game
and gate scripts. ``red`` / ``green`` are the #2614 Mono-Red Aggro and
Mono-Green Landfall decks the yardsticks measure; left unset, the scripts
use the simulator's vanilla ``aggro`` / ``midrange`` decks.

Move pick (``--pick``, #96): ``sample`` (default) draws each move from the
search policy; ``gumbel`` plays the search's own pick under Gumbel root
noise (Gumbel MuZero), in self-play, Expert games and the gate. Sampling
the search policy played about as well as the raw policy (0.535 vs bc.pt's
prior, against 0.760 for the search's pick).

Target softness (``--c-scale``, #96): the search's cScale in self-play and
Expert games (default: the search's own, 1). At 16 sims each candidate gets
one or two noisy value samples, and cScale 1 turns those into near one-hot
targets; 0.1 keeps the target closer to the prior. The gate is unaffected.

Kill switch: the loop stops for good once the Elo has been flat for
``--flat-rounds`` rounds in a row (default 3). State lives in
``<run>/loop.json``, so dispatching again resumes where it stopped.

Fork-and-flush (``--fork-on-plateau``, arXiv:2610.07447): instead of
stopping on the kill switch, fan out one probe round per value in
``--fork-c-scales`` (default ``0.25,0.5,1.0``) from the flatlined
champion. Probes inherit the champion and the whole buffer but each
plays self-play (and Expert games) at its own c-scale, trains with a
fresh optimizer, and is gated against the champion. The best passing
probe becomes champion and clears the flat streak; the rest are
discarded. With ``--fork-flush-value-head`` every probe also trains
from a re-initialized value head: in the paper the flushed context, not
the fan-out alone, is what lands a probe in a different basin.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import torch

from manamind.models.forge_pointer import ForgePointerNet, load_pointer_net
from manamind.training.train_selfplay import (
    BUFFER_GAMES,
    enable_faulthandler,
    save_checkpoint,
)

Runner = Callable[[List[str], Path], None]
Trainer = Callable[[List[str]], Dict[str, Any]]

GATE_SEED_BASE = 1_000_000
ANCHOR_SEED = 2_000_001
# Champion-vs-Expert training games: seeds clear of self-play and gates.
EXPERT_SEED_BASE = 3_000_000
# Fork-and-flush probe games (arXiv:2610.07447): seed blocks clear of the
# serial rounds' self-play, gate, anchor and Expert seeds.
FORK_SELF_SEED_BASE = 5_000_000
FORK_GATE_SEED_BASE = 6_000_000
# #27 opponent-pool games: seed blocks clear of self-play, gates, anchors,
# Expert and fork games.
POOL_SEED_BASE = 7_000_000
DECK_NAME = re.compile(r"^[a-z][a-z-]*$")


def run_cmd(cmd: List[str], cwd: Path) -> None:
    """Run one Planar Nexus script; raise if it fails."""
    subprocess.run(cmd, cwd=cwd, check=True)


def _stream_train(cmd: Sequence[str]) -> Tuple[Dict[str, Any], int]:
    """Run one training attempt, echoing its stdout; return (result, code).

    ``main`` of the child prints its result dict as the final stdout
    line, after any progress lines.
    """
    # Cap glibc's per-thread arenas (read at child start): the train is
    # the run's largest allocator event and the host is memory-pressured.
    env = dict(os.environ, MALLOC_ARENA_MAX="2")
    proc = subprocess.Popen(
        list(cmd), stdout=subprocess.PIPE, text=True, env=env
    )
    assert proc.stdout is not None
    last = ""
    for line in proc.stdout:
        last = line
        print(line, end="", flush=True)
    proc.wait()
    code = proc.returncode if proc.returncode is not None else 1
    if code != 0:
        return {}, code
    try:
        return json.loads(last), 0
    except ValueError:
        return {}, 0


def train_subprocess(cmd: Sequence[str], retries: int = 1) -> Dict[str, Any]:
    """Run one training command in a fresh interpreter; retry signal kills.

    Three wide2 ladder runs died inside the train step (#96): SIGSEGV in
    rounds 7-8, no OOM, no traceback, while the identical buffer trained
    cleanly on a later attempt. The train ran in-process inside the loop
    interpreter, which by round 7 carries a day of torch and buffer
    state, so every round now trains in a fresh interpreter; one retry
    absorbs a single corrupting event, since the buffer is on disk and
    retraining it is idempotent. A clean nonzero exit is a code bug and
    is not retried.
    """
    for attempt in range(1 + retries):
        result, code = _stream_train(cmd)
        if code == 0:
            return result
        if code > 0 or attempt >= retries:
            raise subprocess.CalledProcessError(code, list(cmd))
        print(
            f"train_subprocess: killed by signal {-code}; retrying once",
            flush=True,
        )
    raise AssertionError("unreachable")  # every pass returns or raises


def train_cmd(argv: List[str]) -> Dict[str, Any]:
    """Train one candidate in a fresh ``train_selfplay`` interpreter."""
    return train_subprocess(
        [sys.executable, "-m", "manamind.training.train_selfplay", *argv]
    )


def elo_diff(score: float, games: int) -> float:
    """Elo gap implied by a score; clamped half a game from 0 and 1."""
    if games <= 0:
        return 0.0
    eps = 0.5 / games
    s = min(max(score, eps), 1.0 - eps)
    return 400.0 * math.log10(s / (1.0 - s))


def new_state() -> Dict[str, Any]:
    return {
        "round": 0,
        "champion": "rounds/0000",
        "elo": 0.0,
        "flat": 0,
        "rises": 0,
        "games_total": 0,
        "stopped": None,
        "history": [],
    }


def load_state(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = run_dir / "loop.json"
    if not path.exists():
        return None
    state: Dict[str, Any] = json.loads(path.read_text())
    return state


def save_state(run_dir: Path, state: Dict[str, Any]) -> None:
    tmp = run_dir / "loop.json.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(run_dir / "loop.json")


def bootstrap(run_dir: Path, init: Optional[Path]) -> Path:
    """Make ``rounds/0000`` (last.pt + ONNX) from ``init`` or a fresh net."""
    from manamind.models.forge_pointer_onnx import export

    out = run_dir / "rounds" / "0000"
    out.mkdir(parents=True, exist_ok=True)
    if init is not None:
        net, _ = load_pointer_net(str(init))
        shutil.copyfile(init, out / "last.pt")
    else:
        net = ForgePointerNet()
        opt = torch.optim.Adam(net.parameters())
        save_checkpoint(net, opt, out, {"phase": "selfplay", "init": None})
    export(net, out)
    return out


def _result(h: Dict[str, Any]) -> str:
    fork = " (fork)" if h.get("fork") is not None else ""
    if h["promote"]:
        return f"promoted{fork}"
    if h.get("vetoed"):
        return f"kept champion (Expert regression){fork}"
    return f"kept champion{fork}"


def table(state: Dict[str, Any]) -> str:
    """Markdown results table, one row per round."""
    anchored = any("expert" in h for h in state["history"])
    head = "| Round | Games | Gate score | 95% CI | Result | Elo |"
    rule = "|---:|---:|---:|:---:|:---|---:|"
    if anchored:
        head += " Expert |"
        rule += "---:|"
    rows = [head, rule]
    for h in state["history"]:
        lo, hi = h["ci95"]
        row = (
            f"| {h['round']} | {h['games_total']:,} | {h['score']:.3f} "
            f"| [{lo:.3f}, {hi:.3f}] | {_result(h)} | {h['elo']:+.0f} |"
        )
        if anchored:
            ex = h.get("expert")
            row += f" {ex:.3f} |" if ex is not None else " - |"
        rows.append(row)
    tail = (
        f"\nElo rose in {state['rises']} round(s); "
        f"flat streak {state['flat']}."
    )
    best = state.get("anchor_best")
    if best is not None:
        tail += f" Best champion Expert score {best:.3f}."
    if state.get("gate_baseline"):
        tail += (
            f" Gate baseline: {state['gate_baseline']}"
            f" (schema {state.get('gate_baseline_schema', 3)})."
        )
    if state.get("gate_pairs"):
        tail += f" Pooled gate pairs: {state['gate_pairs']}."
    if state["stopped"]:
        tail += f" Stopped: {state['stopped']}."
    return "\n".join(rows) + tail + "\n"


def expert_score(
    args: argparse.Namespace, model_dir: Path, runner: Runner
) -> float:
    """Expert AI score for ``model_dir``'s ONNX; cached in anchor.json."""
    out = model_dir / "anchor.json"
    if not out.exists():
        cmd = [
            "npx",
            "tsx",
            "scripts/yardstick-pn.ts",
            "--agent",
            "model",
            "--model",
            str((model_dir / "forge_pointer.onnx").resolve()),
            "--games",
            str(args.anchor_games),
            "--seed",
            str(ANCHOR_SEED),
            "--sims",
            str(args.sims),
            "--out",
            str(out.resolve()),
        ]
        cmd += schema_flags(args)
        try:
            runner(cmd, args.pn_dir)
        except subprocess.CalledProcessError:
            # yardstick-pn.ts exits 1 when some games errored but still
            # writes its results; a missing file is a real failure.
            if not out.exists():
                raise
    result: Dict[str, Any] = json.loads(out.read_text())
    if int(result["games"]) != args.anchor_games:
        raise SystemExit(
            f"{out} has {result['games']} games, not --anchor-games "
            f"{args.anchor_games}; delete it to re-measure"
        )
    return float(result["score"])


def pool_snapshots(run_dir: Path, r: int, pool_max: int) -> List[Path]:
    """Frozen past checkpoints for the #27 opponent pool.

    ``rounds/0000`` (the bootstrap champion) is first when it carries a
    trained ONNX; the remaining slots go to the most recent earlier rounds
    that do. Returns round directories, newest last; empty when round ``r``
    has no past snapshots yet.
    """
    rounds_dir = run_dir / "rounds"
    have = [
        d
        for d in sorted(rounds_dir.glob("0*"))
        if d.is_dir()
        and d.name.isdigit()
        and int(d.name) < r
        and (d / "forge_pointer.onnx").is_file()
    ]
    pool: List[Path] = []
    if rounds_dir / "0000" in have:
        pool.append(rounds_dir / "0000")
    keep = max(pool_max - 1, 0)
    for d in have[len(have) - keep :] if keep else []:
        if d not in pool:
            pool.append(d)
    return pool


def schema_flags(args: argparse.Namespace) -> List[str]:
    """Observation packing layout for the TS tools (#96).

    Schema 3 is the legacy layout and every tool's built-in default, so
    a default run produces unchanged command lines; 4 adds the feat1
    features (keywords, damage, counters, mana pool).
    """
    return ["--schema", str(args.schema)] if args.schema != 3 else []


def gate_schema_flags(
    args: argparse.Namespace, baseline_schema: Optional[int] = None
) -> List[str]:
    """Per-side packing layout for gate-forge.ts (#96).

    Without an external gate baseline both sides share the run's schema,
    the historical behavior. With one (#159) the baseline carries its own
    schema, so a schema-5 line can gate against a schema-3 champion.
    """
    external = baseline_schema is not None
    base = args.schema if not external else baseline_schema
    flags: List[str] = []
    if external or args.schema != 3:
        flags += ["--candidate-schema", str(args.schema)]
    if external or base != 3:
        flags += ["--baseline-schema", str(base)]
    return flags


def gate_target(
    args: argparse.Namespace, run_dir: Path, champ: Path
) -> Tuple[Path, Optional[int]]:
    """The checkpoint every gate plays against, plus its schema (#159).

    With ``--gate-baseline`` set the gate measures each candidate against
    an external checkpoint instead of the line's previous champion, so a
    promotion means "beat the frozen champion", not "beat ourselves".
    Relative paths resolve against the runs root (``run_dir``'s parent).
    """
    if not args.gate_baseline:
        return champ, None
    path = Path(args.gate_baseline)
    if not path.is_absolute():
        path = run_dir.parent / path
    return path, args.gate_baseline_schema


def parse_gate_pairs(spec: str) -> List[Tuple[str, str]]:
    """Parse ``--gate-pairs`` (#159 phase 2): comma-separated deck pairs,
    a slash between the two decks of one pair (the loop-args validator
    allows commas and slashes). An empty spec means the single
    ``--deck-a``/``--deck-b`` gate, unchanged."""
    if not spec.strip():
        return []
    pairs: List[Tuple[str, str]] = []
    for chunk in spec.split(","):
        parts = [part.strip().lower() for part in chunk.split("/")]
        if len(parts) != 2 or not all(parts):
            raise SystemExit(
                f"--gate-pairs needs 'deckA/deckB' pairs, got {chunk!r}"
            )
        pairs.append((parts[0], parts[1]))
    return pairs


def wilson_ci(score: float, n: int) -> List[float]:
    """Wilson 95% interval, mirroring pn's forge-gate.ts gateSummary."""
    if n <= 0:
        return [0.0, 0.0]
    z = 1.96
    d = 1.0 + (z * z) / n
    c = (score + (z * z) / (2 * n)) / d
    h = (z * math.sqrt((score * (1 - score)) / n + (z * z) / (4 * n * n))) / d
    return [round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3)]


def run_gate(
    args: argparse.Namespace,
    cand: Path,
    r: int,
    gate_base: Path,
    gate_base_schema: Optional[int],
    tsx: List[str],
    pn: Path,
    runner: Callable[..., None],
    decks: List[str],
    pick: List[str],
) -> Dict[str, Any]:
    """One round's gate (#159 phase 2). Without ``--gate-pairs`` this is
    today's single-pair ``gate-forge.ts`` call, unchanged. With it, the
    round's ``--gate-games`` split evenly across the pairs and the pooled
    win rate (draws half) gates the candidate against the same target, so
    a promotion means the champion was beaten across matchups, not on one
    seat-skewed read. The pooled result lands in ``cand/gate.json`` with
    the same shape the rest of the loop reads; per-pair reads stay in
    ``cand/gate_rNNNN_<a>__<b>.json``."""
    pairs = parse_gate_pairs(args.gate_pairs)
    if not pairs:
        gate_path = cand / "gate.json"
        runner(
            tsx
            + [
                "scripts/gate-forge.ts",
                "--candidate",
                str(cand / "forge_pointer.onnx"),
                "--baseline",
                str(gate_base / "forge_pointer.onnx"),
                "--games",
                str(args.gate_games),
                "--seed",
                str(GATE_SEED_BASE + (r - 1) * args.gate_games + 1),
                "--sims",
                str(args.sims),
                "--threshold",
                str(args.threshold),
                "--out",
                str(gate_path),
            ]
            + decks
            + pick
            + gate_schema_flags(args, gate_base_schema),
            pn,
        )
        gate: Dict[str, Any] = json.loads(gate_path.read_text())
        return gate
    if args.gate_games < len(pairs):
        raise SystemExit(
            f"--gate-games {args.gate_games} is below the {len(pairs)} "
            "gate pairs"
        )
    per, rem = divmod(args.gate_games, len(pairs))
    shares = [per + (1 if i < rem else 0) for i in range(len(pairs))]
    wins = losses = draws = 0
    detail: List[Dict[str, Any]] = []
    offset = 0
    for (a, b), games_i in zip(pairs, shares):
        gate_path = cand / f"gate_r{r:04d}_{a}__{b}.json"
        runner(
            tsx
            + [
                "scripts/gate-forge.ts",
                "--candidate",
                str(cand / "forge_pointer.onnx"),
                "--baseline",
                str(gate_base / "forge_pointer.onnx"),
                "--games",
                str(games_i),
                "--seed",
                str(GATE_SEED_BASE + (r - 1) * args.gate_games + offset + 1),
                "--sims",
                str(args.sims),
                "--threshold",
                str(args.threshold),
                "--out",
                str(gate_path),
                "--deck-a",
                a,
                "--deck-b",
                b,
            ]
            + pick
            + gate_schema_flags(args, gate_base_schema),
            pn,
        )
        read = json.loads(gate_path.read_text())
        wins += read.get("wins", 0)
        losses += read.get("losses", 0)
        draws += read.get("draws", 0)
        detail.append(
            {
                "pair": f"{a}/{b}",
                "games": read.get("games", games_i),
                "score": read.get("score"),
            }
        )
        offset += games_i
    total = wins + losses + draws
    score = round((wins + draws / 2) / total, 4) if total else 0.0
    pooled = {
        "games": total,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": score,
        "ci95": wilson_ci(score, total),
        "threshold": args.threshold,
        "promote": total > 0 and score >= args.threshold,
        "pairs": detail,
    }
    (cand / "gate.json").write_text(json.dumps(pooled, indent=2))
    return pooled


def kl_flags(args: argparse.Namespace) -> List[str]:
    """KL-weighted epoch resampling flags (#96), shared by every round path."""
    return (
        ["--kl-weighted", "--kl-eps", str(args.kl_eps)]
        if args.kl_weighted
        else []
    )


def expert_weight_flags(args: argparse.Namespace) -> List[str]:
    """Forward --expert-policy-weight to train_selfplay (#96)."""
    if args.expert_policy_weight == 1.0:
        return []
    return ["--expert-policy-weight", str(args.expert_policy_weight)]


def seat_weight_flags(args: argparse.Namespace) -> List[str]:
    """Forward per-seat training weights to train_selfplay (#96).

    Weighting keys off each decision's recorded deck identity (``deck``);
    the red/green flags only bite on the red/green deck matchup, which
    ``run`` validates.
    """
    flags: List[str] = []
    if args.seat_weight_red != 1.0:
        flags += ["--seat-weight-red", str(args.seat_weight_red)]
    if args.seat_weight_green != 1.0:
        flags += ["--seat-weight-green", str(args.seat_weight_green)]
    return flags


def mix_flags(args: argparse.Namespace) -> List[str]:
    """Forward --expert-mix-frac to train_selfplay (#96)."""
    if args.expert_mix_frac <= 0:
        return []
    return ["--expert-mix-frac", str(args.expert_mix_frac)]


def imitation_flags(args: argparse.Namespace) -> List[str]:
    """Forward --imitation-epochs to train_selfplay (#96)."""
    if args.imitation_epochs == 0:
        return []
    return ["--imitation-epochs", str(args.imitation_epochs)]


def imitation_lr_flags(args: argparse.Namespace) -> List[str]:
    """Forward --imitation-lr-scale to train_selfplay (#96)."""
    if args.imitation_lr_scale == 1.0:
        return []
    return ["--imitation-lr-scale", str(args.imitation_lr_scale)]


def value_coef_flags(args: argparse.Namespace) -> List[str]:
    """Forward --value-coef to train_selfplay (#96)."""
    if args.value_coef == 1.0:
        return []
    return ["--value-coef", str(args.value_coef)]


def value_target_flags(args: argparse.Namespace) -> List[str]:
    """Forward --value-target-blend to train_selfplay (#96)."""
    if args.value_target_blend <= 0:
        return []
    return ["--value-target-blend", str(args.value_target_blend)]


def value_source_flags(args: argparse.Namespace) -> List[str]:
    """Forward --value-source to train_selfplay (#96)."""
    if args.value_source == "outcome":
        return []
    return ["--value-source", args.value_source]


def value_nstep_flags(args: argparse.Namespace) -> List[str]:
    """Forward --value-target-nstep to train_selfplay (#96)."""
    if args.value_target_nstep <= 0:
        return []
    return ["--value-target-nstep", str(args.value_target_nstep)]


def value_td_flags(args: argparse.Namespace) -> List[str]:
    """Forward --value-td-lambda/--value-td-refresh to train_selfplay (#96)."""
    if args.value_td_lambda <= 0:
        return []
    flags = ["--value-td-lambda", str(args.value_td_lambda)]
    if args.value_td_refresh > 0:
        flags += ["--value-td-refresh", str(args.value_td_refresh)]
    return flags


def matchup_flags(args: argparse.Namespace) -> List[str]:
    """Forward --matchup-value-heads to train_selfplay (#96)."""
    if not args.matchup_value_heads:
        return []
    if not (args.deck_a and args.deck_b):
        raise SystemExit("--matchup-value-heads needs --deck-a and --deck-b")
    return ["--matchup-decks", f"{args.deck_a},{args.deck_b}"]


def run_round(
    args: argparse.Namespace,
    state: Dict[str, Any],
    runner: Runner,
    trainer: Trainer,
) -> Dict[str, Any]:
    """Play, train, gate and promote-or-keep for one round."""
    run_dir: Path = args.run_dir
    r = state["round"] + 1
    champ = run_dir / state["champion"]
    cand = run_dir / "rounds" / f"{r:04d}"
    buffer = run_dir / "buffer"
    buffer.mkdir(parents=True, exist_ok=True)
    # A round cut short and re-run must not reuse a stale Expert score.
    (cand / "anchor.json").unlink(missing_ok=True)
    pn: Path = args.pn_dir
    tsx = ["npx", "tsx"]
    decks: List[str] = []
    if args.deck_a:
        decks += ["--deck-a", args.deck_a]
    if args.deck_b:
        decks += ["--deck-b", args.deck_b]
    # Gumbel root sampling (#96): play the search's own pick, varied by
    # root noise, in self-play, Expert games and the gate.
    pick = ["--pick", "gumbel"] if args.pick == "gumbel" else []
    # Softer completed-Q targets (#96): self-play and Expert games only; the
    # gate keeps the search's default so it measures the usual player.
    c_scale = (
        ["--c-scale", repr(args.c_scale)] if args.c_scale is not None else []
    )
    # #27 opponent pool: a share of the round's games plays a frozen past
    # snapshot instead of the current champion; the rest stays self-play.
    pool: List[Path] = (
        pool_snapshots(run_dir, r, args.opponent_pool_max)
        if args.opponent_pool_prob > 0
        else []
    )
    pool_games = round(args.games * args.opponent_pool_prob) if pool else 0
    self_games = args.games - pool_games
    runner(
        tsx
        + [
            "scripts/selfplay-forge.ts",
            "--model",
            str(champ / "forge_pointer.onnx"),
            "--games",
            str(self_games),
            "--seed",
            str(args.seed + (r - 1) * args.games + 1),
            "--sims",
            str(args.sims),
            "--out",
            str(buffer / f"round_{r:04d}.jsonl.gz"),
        ]
        + decks
        + pick
        + c_scale
        + schema_flags(args),
        pn,
    )
    if args.no_opp_history:
        strip_opp_history(buffer / f"round_{r:04d}.jsonl.gz")
    if args.expert_games > 0:
        runner(
            tsx
            + [
                "scripts/selfplay-forge.ts",
                "--model",
                str(champ / "forge_pointer.onnx"),
                "--opponent",
                "expert",
                "--games",
                str(args.expert_games),
                "--seed",
                str(EXPERT_SEED_BASE + (r - 1) * args.expert_games + 1),
                "--sims",
                str(args.sims),
                "--out",
                str(buffer / f"round_{r:04d}_expert.jsonl.gz"),
            ]
            + (["--expert-record", "both"] if args.expert_decisions else [])
            + decks
            + pick
            + c_scale
            + schema_flags(args),
            pn,
        )
        if args.no_opp_history:
            strip_opp_history(buffer / f"round_{r:04d}_expert.jsonl.gz")
    if pool_games > 0:
        snapshot = pool[(r - 1) % len(pool)]
        print(
            f"round {r} pool: {len(pool)} snapshots; "
            f"{pool_games} games vs {snapshot.name}",
            flush=True,
        )
        runner(
            tsx
            + [
                "scripts/selfplay-forge.ts",
                "--model",
                str(champ / "forge_pointer.onnx"),
                "--opponent-model",
                str(snapshot / "forge_pointer.onnx"),
                "--games",
                str(pool_games),
                "--seed",
                str(POOL_SEED_BASE + (r - 1) * pool_games + 1),
                "--sims",
                str(args.sims),
                "--out",
                str(buffer / f"round_{r:04d}_pool.jsonl.gz"),
            ]
            + decks
            + pick
            + c_scale
            + schema_flags(args),
            pn,
        )
    trainer(
        [
            "--data",
            str(buffer),
            "--init",
            str(champ / "last.pt"),
            "--out",
            str(cand),
            "--buffer-games",
            str(args.buffer_games),
            "--epochs",
            str(args.epochs),
            "--seed",
            str(args.seed + r),
            "--onnx",
        ]
        + kl_flags(args)
        + expert_weight_flags(args)
        + seat_weight_flags(args)
        + imitation_flags(args)
        + imitation_lr_flags(args)
        + value_coef_flags(args)
        + value_target_flags(args)
        + value_source_flags(args)
        + value_nstep_flags(args)
        + value_td_flags(args)
        + matchup_flags(args)
        + mix_flags(args)
        # The trainer packs and builds its net at the recipe's card
        # schema; without this the trainer follows the repo's current
        # schema and a mid-experiment schema change breaks the gate
        # (manamind #96, wide2 round 10).
        + schema_flags(args),
    )
    gate_base, gate_base_schema = gate_target(args, run_dir, champ)
    gate = run_gate(
        args,
        cand,
        r,
        gate_base,
        gate_base_schema,
        tsx,
        pn,
        runner,
        decks,
        pick,
    )
    promote = bool(gate["promote"])
    expert: Optional[float] = None
    vetoed = False
    if args.anchor_games > 0 and promote:
        best = state.get("anchor_best")
        if best is None:
            best = expert_score(args, champ, runner)
            state["anchor_best"] = best
        expert = expert_score(args, cand, runner)
        if expert < best - args.anchor_margin:
            promote = False
            vetoed = True
        else:
            state["anchor_best"] = max(best, expert)
    state["round"] = r
    state["games_total"] += args.games
    if promote:
        state["champion"] = f"rounds/{r:04d}"
        state["elo"] += elo_diff(gate["score"], gate["games"])
        state["rises"] += 1
        state["flat"] = 0
    else:
        state["flat"] += 1
    state["history"].append(
        {
            "round": r,
            "games_total": state["games_total"],
            "wins": gate["wins"],
            "losses": gate["losses"],
            "draws": gate["draws"],
            "score": gate["score"],
            "ci95": gate["ci95"],
            "promote": promote,
            "elo": round(state["elo"], 1),
            "champion": state["champion"],
            "pool_games": pool_games,
        }
    )
    if gate.get("pairs"):
        state["history"][-1]["gate_pairs"] = gate["pairs"]
    if args.anchor_games > 0:
        state["history"][-1]["expert"] = expert
        state["history"][-1]["vetoed"] = vetoed
    if state["flat"] >= args.flat_rounds and not args.fork_on_plateau:
        state["stopped"] = f"Elo flat for {state['flat']} rounds"
    return state


def run_fork_round(
    args: argparse.Namespace,
    state: Dict[str, Any],
    runner: Runner,
    trainer: Trainer,
) -> Dict[str, Any]:
    """Fork-and-flush (arXiv:2610.07447): probe, then keep the best.

    Runs when the Elo has been flat for ``--flat-rounds`` rounds and
    ``--fork-on-plateau`` is set. Each probe in ``--fork-c-scales`` is a
    round from the flatlined champion at its own c-scale: it inherits the
    champion and the whole buffer (the paper's accumulated workspace) but
    trains with a fresh optimizer, and with ``--fork-flush-value-head``
    a fresh value head (the paper's flushed context, what lets a probe
    land in a different basin). The best gate-passing probe becomes
    champion and clears the flat streak; the rest are discarded.
    """
    run_dir: Path = args.run_dir
    buffer = run_dir / "buffer"
    buffer.mkdir(parents=True, exist_ok=True)
    pn: Path = args.pn_dir
    tsx = ["npx", "tsx"]
    decks: List[str] = []
    if args.deck_a:
        decks += ["--deck-a", args.deck_a]
    if args.deck_b:
        decks += ["--deck-b", args.deck_b]
    pick = ["--pick", "gumbel"] if args.pick == "gumbel" else []
    probes = list(enumerate(args.fork_c_scales, start=1))
    rows: List[Dict[str, Any]] = []
    gates: Dict[int, Dict[str, Any]] = {}
    for k, cs in probes:
        r = state["round"] + 1
        champ = run_dir / state["champion"]
        cand = run_dir / "rounds" / f"{r:04d}"
        # A probe cut short and re-run must not reuse a stale Expert score.
        (cand / "anchor.json").unlink(missing_ok=True)
        # The probe's own c-scale in self-play and Expert games; the gate
        # keeps the search's default, as in every round.
        fork_c = ["--c-scale", repr(cs)]
        runner(
            tsx
            + [
                "scripts/selfplay-forge.ts",
                "--model",
                str(champ / "forge_pointer.onnx"),
                "--games",
                str(args.games),
                "--seed",
                str(FORK_SELF_SEED_BASE + (r - 1) * len(probes) + k),
                "--sims",
                str(args.sims),
                "--out",
                str(buffer / f"round_{r:04d}_fork{k}.jsonl.gz"),
            ]
            + decks
            + pick
            + fork_c
            + schema_flags(args),
            pn,
        )
        if args.expert_games > 0:
            runner(
                tsx
                + [
                    "scripts/selfplay-forge.ts",
                    "--model",
                    str(champ / "forge_pointer.onnx"),
                    "--opponent",
                    "expert",
                    "--games",
                    str(args.expert_games),
                    "--seed",
                    str(
                        FORK_SELF_SEED_BASE
                        + 100_000
                        + (r - 1) * len(probes)
                        + k
                    ),
                    "--sims",
                    str(args.sims),
                    "--out",
                    str(buffer / f"round_{r:04d}_fork{k}_expert.jsonl.gz"),
                ]
                + (
                    ["--expert-record", "both"]
                    if args.expert_decisions
                    else []
                )
                + decks
                + pick
                + fork_c
                + schema_flags(args),
                pn,
            )
        trainer(
            [
                "--data",
                str(buffer),
                "--init",
                str(champ / "last.pt"),
                "--out",
                str(cand),
                "--buffer-games",
                str(args.buffer_games),
                "--epochs",
                str(args.epochs),
                "--seed",
                str(args.seed + r),
                "--onnx",
            ]
            + (["--flush-value-head"] if args.fork_flush_value_head else [])
            + kl_flags(args)
            + expert_weight_flags(args)
            + seat_weight_flags(args)
            + imitation_flags(args)
            + imitation_lr_flags(args)
            + value_coef_flags(args)
            + value_target_flags(args)
            + value_source_flags(args)
            + value_nstep_flags(args)
            + value_td_flags(args)
            + matchup_flags(args)
            + mix_flags(args)
        )
        gate_path = cand / "gate.json"
        gate_base, gate_base_schema = gate_target(args, run_dir, champ)
        runner(
            tsx
            + [
                "scripts/gate-forge.ts",
                "--candidate",
                str(cand / "forge_pointer.onnx"),
                "--baseline",
                str(gate_base / "forge_pointer.onnx"),
                "--games",
                str(args.gate_games),
                "--seed",
                str(FORK_GATE_SEED_BASE + (r - 1) * len(probes) + k),
                "--sims",
                str(args.sims),
                "--threshold",
                str(args.threshold),
                "--out",
                str(gate_path),
            ]
            + decks
            + pick
            + gate_schema_flags(args, gate_base_schema),
            pn,
        )
        gate = json.loads(gate_path.read_text())
        promote = bool(gate["promote"])
        expert: Optional[float] = None
        vetoed = False
        if args.anchor_games > 0 and promote:
            best = state.get("anchor_best")
            if best is None:
                best = expert_score(args, champ, runner)
                state["anchor_best"] = best
            expert = expert_score(args, cand, runner)
            if expert < best - args.anchor_margin:
                promote = False
                vetoed = True
            else:
                state["anchor_best"] = max(best, expert)
        state["round"] = r
        state["games_total"] += args.games
        row = {
            "round": r,
            "games_total": state["games_total"],
            "wins": gate["wins"],
            "losses": gate["losses"],
            "draws": gate["draws"],
            "score": gate["score"],
            "ci95": gate["ci95"],
            "promote": promote,
            "elo": round(state["elo"], 1),
            "champion": state["champion"],
            "fork": k,
        }
        if args.anchor_games > 0:
            row["expert"] = expert
            row["vetoed"] = vetoed
        state["history"].append(row)
        rows.append(row)
        gates[k] = gate
        save_state(run_dir, state)
    passing = [row for row in rows if row["promote"]]
    if passing:
        winner = max(passing, key=lambda row: row["score"])
        state["champion"] = f"rounds/{winner['round']:04d}"
        state["elo"] += elo_diff(
            winner["score"], gates[winner["fork"]]["games"]
        )
        state["rises"] += 1
        state["flat"] = 0
        winner["elo"] = round(state["elo"], 1)
        winner["champion"] = state["champion"]
    else:
        state["stopped"] = (
            f"fork round: no probe promoted "
            f"({len(probes)} probes at c-scales "
            f"{[repr(cs) for _, cs in probes]})"
        )
    return state


def run(
    args: argparse.Namespace,
    runner: Runner = run_cmd,
    trainer: Trainer = train_cmd,
) -> Dict[str, Any]:
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(run_dir)
    if state is None:
        bootstrap(run_dir, args.init)
        state = new_state()
        save_state(run_dir, state)
    if args.gate_baseline and not state.get("gate_baseline"):
        state["gate_baseline"] = str(args.gate_baseline)
        state["gate_baseline_schema"] = args.gate_baseline_schema
    if args.gate_pairs and not state.get("gate_pairs"):
        state["gate_pairs"] = args.gate_pairs

    if args.seat_weight_red != 1.0 or args.seat_weight_green != 1.0:
        decks = {
            str(d).strip().lower() for d in (args.deck_a, args.deck_b) if d
        }
        if decks != {"red", "green"}:
            raise SystemExit(
                "--seat-weight-red/--seat-weight-green key off recorded"
                " deck identity, so they need --deck-a red --deck-b green"
            )
        if min(args.seat_weight_red, args.seat_weight_green) < 0:
            raise SystemExit(
                "--seat-weight-red/--seat-weight-green must be non-negative"
            )
    if state["stopped"] and args.force:
        state["stopped"] = None
        state["flat"] = 0
    for _ in range(args.rounds):
        if state["stopped"]:
            break
        state = run_round(args, state, runner, trainer)
        save_state(run_dir, state)
        (run_dir / "loop.md").write_text(table(state))
        if state["flat"] >= args.flat_rounds and not state["stopped"]:
            state = run_fork_round(args, state, runner, trainer)
            save_state(run_dir, state)
            (run_dir / "loop.md").write_text(table(state))
    (run_dir / "loop.md").write_text(table(state))
    return state


def _c_scales(value: str) -> List[float]:
    """Parse ``--fork-c-scales``: comma-separated positive floats."""
    out: List[float] = []
    for part in value.split(","):
        try:
            v = float(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f"bad c-scale {part!r}") from None
        if not v > 0:
            raise argparse.ArgumentTypeError(
                f"--fork-c-scales must be positive, got {v}"
            )
        out.append(v)
    if not out:
        raise argparse.ArgumentTypeError(
            "--fork-c-scales needs at least one value"
        )
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument(
        "--pn-dir", type=Path, required=True, help="planar-nexus checkout"
    )
    ap.add_argument(
        "--init", type=Path, default=None, help=".pt for round 0 (new runs)"
    )
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--gate-games", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument(
        "--gate-pairs",
        default="",
        help="comma-separated deckA/deckB pairs pooling each round's gate "
        "(#159 phase 2); default: the single --deck-a/--deck-b pair",
    )
    ap.add_argument(
        "--gate-baseline",
        type=Path,
        default=None,
        help=(
            "External checkpoint dir every gate plays against instead of"
            " the line's previous champion; relative to the runs root"
            " (#159)"
        ),
    )
    ap.add_argument(
        "--gate-baseline-schema",
        type=int,
        default=3,
        help=(
            "Observation schema of --gate-baseline: 3 legacy, 4 feat1,"
            " 5 combat, 6 net body (#159)"
        ),
    )
    ap.add_argument(
        "--schema",
        type=int,
        default=3,
        help="observation packing layout for the TS tools: 3 legacy, "
        "4 = feat1 features (keywords, damage, counters, mana pool), "
        "5 = combat assignments, 6 = net body (effective power/"
        "toughness, persistent counters)",
    )
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--buffer-games", type=int, default=BUFFER_GAMES)
    ap.add_argument("--flat-rounds", type=int, default=3)
    ap.add_argument(
        "--expert-decisions",
        action="store_true",
        help="also record the Expert AI's decisions in Expert games "
        "(passes --expert-record both; manamind#96)",
    )
    ap.add_argument(
        "--seat-weight-red",
        type=float,
        default=1.0,
        help="forward per-seat weighting to train_selfplay: training-weight "
        "multiplier for red-deck rows (per-seat lever, manamind#96); "
        "1.0 disables",
    )
    ap.add_argument(
        "--seat-weight-green",
        type=float,
        default=1.0,
        help="forward per-seat weighting to train_selfplay: training-weight "
        "multiplier for green-deck rows (per-seat lever, manamind#96); "
        "1.0 disables",
    )
    ap.add_argument(
        "--expert-policy-weight",
        type=float,
        default=1.0,
        help="forward --expert-policy-weight to train_selfplay: relative "
        "weight on expert-buffer samples (manamind#96)",
    )
    ap.add_argument(
        "--expert-mix-frac",
        type=float,
        default=0.0,
        help="forward --expert-mix-frac to train_selfplay: replay expert "
        "rows up to this share of the train pool (buffer mixing, "
        "manamind#96)",
    )
    ap.add_argument(
        "--opponent-pool-prob",
        type=float,
        default=0.0,
        help="#27 opponent pool: share of each round's games played against "
        "a frozen past checkpoint instead of the current champion (0 off)",
    )
    ap.add_argument(
        "--opponent-pool-max",
        type=int,
        default=3,
        help="#27 opponent pool: max snapshots (rounds/0000 plus the most "
        "recent earlier rounds)",
    )
    ap.add_argument(
        "--imitation-epochs",
        type=int,
        default=0,
        help="forward --imitation-epochs to train_selfplay: extra "
        "expert-only imitation epochs after each round's main phase "
        "(manamind#96)",
    )
    ap.add_argument(
        "--imitation-lr-scale",
        type=float,
        default=1.0,
        help="forward --imitation-lr-scale to train_selfplay: learning-rate "
        "multiplier for the imitation phase (manamind#96)",
    )
    ap.add_argument(
        "--value-coef",
        type=float,
        default=1.0,
        help="forward --value-coef to train_selfplay: relative "
        "weight on the value loss (manamind#96)",
    )
    ap.add_argument(
        "--value-target-blend",
        type=float,
        default=0.0,
        help="forward --value-target-blend to train_selfplay: blend "
        "self-play value targets with a frozen copy of the round's "
        "starting net (manamind#96)",
    )
    ap.add_argument(
        "--value-source",
        choices=("outcome", "search"),
        default="outcome",
        help="forward --value-source to train_selfplay: 'search' trains "
        "self-play rows toward the search's recorded root evaluation "
        "(manamind#96)",
    )
    ap.add_argument(
        "--value-target-nstep",
        type=int,
        default=0,
        help="forward --value-target-nstep to train_selfplay: bootstrap "
        "self-play value targets from the frozen starting net's value N "
        "decisions deeper in the same game, seat-adjusted (manamind#96)",
    )
    ap.add_argument(
        "--value-td-lambda",
        type=float,
        default=0.0,
        help="forward --value-td-lambda to train_selfplay: TD(lam) value "
        "targets over each row's own trajectory, the recorded outcome "
        "re-entering at geometric weight (manamind#96)",
    )
    ap.add_argument(
        "--value-td-refresh",
        type=int,
        default=0,
        help="forward --value-td-refresh to train_selfplay: rebuild the "
        "TD(lam) targets every N epochs against the net as it trains "
        "(0 = frozen starting net, manamind#96)",
    )
    ap.add_argument(
        "--anchor-games",
        type=int,
        default=0,
        help="Expert AI games to check a promotion (even; 0 = off)",
    )
    ap.add_argument(
        "--anchor-margin",
        type=float,
        default=0.05,
        help="allowed drop below the best champion's Expert score",
    )
    ap.add_argument(
        "--expert-games",
        type=int,
        default=0,
        help="champion-vs-Expert training games per round (0 = off)",
    )
    ap.add_argument(
        "--deck-a", default=None, help="e.g. red (#2614); default aggro"
    )
    ap.add_argument(
        "--deck-b", default=None, help="e.g. green (#2614); default midrange"
    )
    ap.add_argument(
        "--matchup-value-heads",
        action="store_true",
        help="per-(own, opponent)-deck value heads (#96 deck identity v2);"
        " forwards --matchup-decks to train_selfplay",
    )
    ap.add_argument(
        "--pick",
        choices=["sample", "gumbel"],
        default="sample",
        help="move pick in self-play, Expert games and the gate: sample "
        "the search policy, or the search's pick under Gumbel root noise",
    )
    ap.add_argument(
        "--c-scale",
        type=float,
        default=None,
        help="search cScale for self-play and Expert games (default: the "
        "search's own, 1); lower softens the policy target",
    )
    ap.add_argument(
        "--kl-weighted",
        action="store_true",
        help="forward --kl-weighted to train_selfplay: resample each "
        "epoch by the target-vs-prior audit metric (#96)",
    )
    ap.add_argument(
        "--kl-eps",
        type=float,
        default=0.01,
        help="eps floor for the KL weighting (with --kl-weighted)",
    )
    ap.add_argument(
        "--fork-on-plateau",
        action="store_true",
        help="on the kill switch, fan out fork probes instead of stopping",
    )
    ap.add_argument(
        "--fork-c-scales",
        type=_c_scales,
        default=[0.25, 0.5, 1.0],
        help="comma-separated c-scales, one fork probe each",
    )
    ap.add_argument(
        "--fork-flush-value-head",
        action="store_true",
        help="fork probes train from a re-initialized value head",
    )
    ap.add_argument(
        "--no-opp-history",
        action="store_true",
        help="fair test manamind#44: strip opp_history from recorded rows",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--force", action="store_true", help="resume after the kill switch"
    )
    return ap


def strip_opp_history(path: Path) -> None:
    """Fair test manamind#44: drop each decision's opp_history in place.

    Decisions without opp_history train as zeros, so this is the
    no-history control arm: the history features are absent from the
    buffer and the deck probe sits at chance.
    """
    import gzip

    tmp = path.with_suffix(".gz.tmp")
    with gzip.open(path, "rt") as src, gzip.open(tmp, "wt") as dst:
        for line in src:
            game = json.loads(line)
            for decision in game.get("decisions", []):
                decision.pop("opp_history", None)
            dst.write(json.dumps(game) + "\n")
    tmp.replace(path)


def main(argv: Optional[Sequence[str]] = None) -> None:
    enable_faulthandler()
    args = build_parser().parse_args(argv)
    if args.anchor_games < 0 or args.anchor_games % 2:
        raise SystemExit("--anchor-games must be 0 or a positive even number")
    if args.expert_games < 0:
        raise SystemExit("--expert-games must be 0 or positive")
    if not 0 <= args.opponent_pool_prob <= 1:
        raise SystemExit("--opponent-pool-prob must be between 0 and 1")
    if args.opponent_pool_max < 1:
        raise SystemExit("--opponent-pool-max must be 1 or positive")
    if not 0 <= args.value_target_blend < 1.0:
        raise SystemExit("--value-target-blend must be 0 or below 1.0")
    if args.value_target_nstep < 0:
        raise SystemExit("--value-target-nstep must be 0 or positive")
    if args.value_td_lambda < 0 or args.value_td_lambda >= 1.0:
        raise SystemExit("--value-td-lambda must be 0 or below 1.0")
    if args.value_td_refresh < 0:
        raise SystemExit(
            "--value-td-refresh must be 0 or a positive epoch count"
        )
    if args.value_td_lambda > 0 and args.value_target_nstep > 0:
        raise SystemExit(
            "--value-target-nstep and --value-td-lambda are exclusive"
        )
    if args.kl_eps < 0:
        raise SystemExit("--kl-eps must be non-negative")
    if args.c_scale is not None and not args.c_scale > 0:
        raise SystemExit("--c-scale must be positive")
    if args.flat_rounds < 1:
        raise SystemExit("--flat-rounds must be positive")
    if args.schema not in (3, 4, 5, 6):
        raise SystemExit("--schema must be 3, 4, 5 or 6")
    if args.gate_baseline_schema not in (3, 4, 5, 6):
        raise SystemExit("--gate-baseline-schema must be 3, 4, 5 or 6")
    for deck in (args.deck_a, args.deck_b):
        if deck is not None and not DECK_NAME.match(deck):
            raise SystemExit(f"bad deck name {deck!r}")
    state = run(args)
    print(table(state))


if __name__ == "__main__":
    main()
