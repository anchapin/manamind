"""Decode probe: replay the streamed decode crash, read-only (#96).

Run 52817807740's train subprocess died twice mid-epoch-1 inside
``card_features`` (SIGSEGV, then an impossible-from-code TypeError),
while the buffer scan found every record well-formed. This probe
replays the decode sequence without a training outcome:

``decode-all``
    Every corpus decision through ``ForgePointerNet.distill`` in
    corpus order under ``torch.no_grad()``. A crash bisects to the
    exact decision in fresh subprocesses, dumps its JSON and re-runs
    it alone twice.
``faithful``
    One epoch of the streamed trainer with the crashed run's argv:
    same seed, draw, weights, batches, backward and optimizer steps
    on an in-memory net. Nothing is written outside ``results/``. A
    crash reports the distill-call window, checks that window
    decode-only, and re-runs the epoch with backward disabled.

Manual dispatch only; writes nothing outside ``results/``.
"""

from __future__ import annotations

import argparse
import array
import faulthandler
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _plog(path: Path, line: str) -> None:
    """Append one progress line and flush it."""
    with path.open("a") as fh:
        fh.write(line + "\n")
        fh.flush()


def _maxrss_mb() -> int:
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except Exception:
        return -1


def _jpype_state() -> str:
    try:
        import jpype

        return f"loaded jvm={jpype.isJVMStarted()}"
    except Exception:
        return "absent"


def _env_note() -> str:
    return " ".join(
        f"{k}={os.environ.get(k, '-')}"
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    )


def _header(path: Path, mode: str) -> None:
    import torch

    _plog(
        path,
        f"START mode={mode} py={sys.version.split()[0]}"
        f" torch={torch.__version__}"
        f" threads={torch.get_num_threads()}"
        f" jpype={_jpype_state()} {_env_note()}",
    )


def _split_argv() -> Tuple[List[str], List[str]]:
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        return argv[:cut], argv[cut + 1 :]
    return argv, []


def _make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--pkg-src", default="src")
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=-1)
    ap.add_argument("--index", type=int, default=-1)
    ap.add_argument("--slot", type=int, default=-1)
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--index-cache", default=None)
    ap.add_argument("--weights-cache", default=None)
    ap.add_argument("--draw-cache", default=None)
    ap.add_argument("--stage-timeout", type=int, default=7200)
    return ap


def _stage_log(args: argparse.Namespace, stage: str) -> Path:
    return Path(args.results) / f"probe_{stage}.log"


def _train_args(args: argparse.Namespace) -> argparse.Namespace:
    """The crashed run's argparse namespace, out redirected to scratch."""
    sys.path.insert(0, args.pkg_src)
    import manamind.training.train_selfplay as ts

    parsed = ts.build_parser().parse_args(
        [
            "--data",
            args.data,
            "--init",
            args.init if args.init is not None else "NONE",
            "--out",
            str(Path(args.results) / "probe_out_unused"),
            "--epochs",
            "1",
        ]
    )
    if args.init is None:
        parsed.init = None
    return parsed


class Context:
    """Everything the probe stages share, built once per process."""

    def __init__(self, args: argparse.Namespace, ns: argparse.Namespace):
        import numpy as np
        import torch
        import manamind.training.train_selfplay as ts

        self.ts = ts
        self.np = np
        self.torch = torch
        self.args = args
        self.ns = ns
        torch.manual_seed(ns.seed)
        self.corpus = self._corpus()
        self.samples = ts.SelfplaySamples(self.corpus)
        train_samples, holdout, train_idx = ts.carve_holdout_indexed(
            self.samples, ns.holdout_frac, ns.seed + 1
        )
        searched = ts.search_value_targets(
            train_samples, ns.value_source == "search"
        )
        if searched is not None:
            train_samples, _meta = searched
        self.train_samples = train_samples
        self.holdout_n = len(holdout)
        matchup = ts.matchup_decks_arg(ns)
        if ns.init is not None:
            self.net, _prev = ts.load_pointer_net(
                str(ns.init), matchup_decks=matchup
            )
        else:
            self.net = ts.ForgePointerNet(matchup_decks=matchup)
        self.opt: Any = None
        self.probe: Any = None
        self.probe_opt: Any = None
        self.weights: Optional[List[float]] = None

    def _corpus(self) -> Any:
        import numpy as np

        ts = self.ts
        cache = self.args.index_cache
        if cache and Path(cache).exists():
            z = np.load(cache)
            corpus = ts.SelfplayCorpus.__new__(ts.SelfplayCorpus)
            corpus.buffer_games = int(z["buffer_games"])
            corpus._plain = [Path(p) for p in str(z["plain_paths"]).split("|")]
            corpus._offsets = array.array("q", z["offsets"].tolist())
            corpus._counts = array.array("i", z["counts"].tolist())
            corpus._expert = array.array("b", z["expert"].tolist())
            corpus._file_of = array.array("i", z["file_of"].tolist())
            corpus._starts = array.array("q", z["starts"].tolist())
            corpus._decisions = int(z["decisions"])
            corpus._fhs = [None] * len(corpus._plain)
            corpus._cached_game = -1
            corpus._game_cache = None
            return corpus
        corpus = ts.SelfplayCorpus(
            [Path(self.args.data)], self.ns.buffer_games
        )
        if cache:
            self._save_corpus_cache(corpus, cache)
        return corpus

    def _save_corpus_cache(self, corpus: Any, cache: str) -> None:
        import numpy as np

        np.savez(
            cache,
            buffer_games=np.int64(self.ns.buffer_games),
            plain_paths=np.array(
                "|".join(str(p) for p in corpus._plain)
            ),  # noqa: E501
            offsets=np.frombuffer(corpus._offsets, dtype=np.int64).copy(),
            counts=np.frombuffer(corpus._counts, dtype=np.int32).copy(),
            expert=np.frombuffer(corpus._expert, dtype=np.int8).copy(),
            file_of=np.frombuffer(corpus._file_of, dtype=np.int32).copy(),
            starts=np.frombuffer(corpus._starts, dtype=np.int64).copy(),
            decisions=np.int64(corpus._decisions),
        )

    def finish(self, need_weights: bool, need_opt: bool) -> None:
        ts = self.ts
        ns = self.ns
        if need_opt:
            self.opt = self.torch.optim.Adam(self.net.parameters(), lr=ns.lr)
        if ns.opp_deck_weight > 0:
            self.probe = ts.OppDeckProbe().to(
                next(self.net.parameters()).device
            )
            self.probe_opt = self.torch.optim.Adam(
                self.probe.parameters(), lr=ns.lr
            )
        if need_weights:
            weights: Optional[List[float]] = None
            if ns.kl_weighted:
                weights = ts.kl_weights(
                    self.net, self.train_samples, eps=ns.kl_eps
                )
            train_samples, mix_fill, _meta = ts.mix_expert_rows(
                self.train_samples, ns.expert_mix_frac
            )
            if mix_fill:
                base = (
                    weights
                    if weights is not None
                    else [1.0] * (len(train_samples) - len(mix_fill))
                )
                weights = base + [base[i] for i in mix_fill]
            weights = ts.apply_expert_weight(
                weights, train_samples, ns.expert_policy_weight
            )
            weights = ts.apply_seat_weight(
                weights,
                train_samples,
                ns.seat_weight_red,
                ns.seat_weight_green,
            )
            self.weights = weights
            self.train_samples = train_samples


def _draw_sequence(ctx: Context) -> Any:
    """The streamed epoch's slot sequence, drawn exactly as it draws."""
    ts = ctx.ts
    ns = ctx.ns
    n = len(ctx.train_samples)
    rng = random.Random(ns.seed)
    order = array.array("i", range(n))
    order = ts._epoch_draw(rng, n, ctx.weights, order)
    return ctx.np.asarray(order, dtype=ctx.np.int64)


def _save_draw(ctx: Context, sequence: Any) -> None:
    if ctx.args.draw_cache:
        ctx.np.save(ctx.args.draw_cache, sequence)
    if ctx.args.weights_cache and ctx.weights is not None:
        ctx.np.save(
            ctx.args.weights_cache,
            ctx.np.asarray(ctx.weights, dtype=ctx.np.float32),
        )


def _load_draw(args: argparse.Namespace) -> Any:
    import numpy as np

    if not args.draw_cache or not Path(args.draw_cache).exists():
        raise RuntimeError("draw cache missing")
    return np.load(args.draw_cache)


def mode_decode_all(args: argparse.Namespace, ns: argparse.Namespace) -> int:
    """Every corpus decision through ``distill`` in corpus order."""
    import torch

    log = _stage_log(args, "decode_all")
    _header(log, "decode_all")
    ctx = Context(args, ns)
    ctx.finish(need_weights=False, need_opt=False)
    _plog(log, f"SETUP games={ctx.corpus.games} n={len(ctx.corpus)}")
    net = ctx.net
    done = 0
    t0 = time.time()
    with torch.no_grad():
        for gi, rec in enumerate(ctx.corpus.iter_games()):
            _plog(log, f"G {gi} n={done}")
            for d in rec["decisions"]:
                net.distill(d)
                done += 1
                if done % args.log_every == 0:
                    _plog(
                        log,
                        f"I {done} rss={_maxrss_mb()}MB"
                        f" t={time.time() - t0:.0f}",
                    )
    _plog(log, f"DECODE-ALL-OK n={done} t={time.time() - t0:.0f}")
    return 0


def mode_decode_range(args: argparse.Namespace, ns: argparse.Namespace) -> int:
    """Corpus decisions ``[lo, hi)`` through ``distill``."""
    import torch

    log = _stage_log(args, "decode_range")
    _header(log, "decode_range")
    ctx = Context(args, ns)
    ctx.finish(need_weights=False, need_opt=False)
    net = ctx.net
    hi = len(ctx.corpus) if args.hi < 0 else args.hi
    i = args.lo
    t0 = time.time()
    with torch.no_grad():
        while i < hi:
            game, pos = ctx.corpus.game_of(i)
            rec = ctx.corpus.game(game)
            _plog(log, f"I {i} game={game} pos={pos}")
            net.distill(rec["decisions"][pos])
            i += 1
    _plog(log, f"DECODE-RANGE-OK hi={hi} t={time.time() - t0:.0f}")
    return 0


def _flat_members(sequence: Any, block: int, lo: int, hi: int) -> List[int]:
    """Slots in distill-call order for flat ordinals ``[lo, hi)``."""
    n = len(sequence)
    n_blocks = max(1, -(-n // block))
    members: List[int] = []
    flat = 0
    for b in range(n_blocks):
        blo = b * block
        bhi = min(blo + block, n)
        got = sequence[(sequence >= blo) & (sequence < bhi)].tolist()
        if flat + len(got) <= lo or flat >= hi:
            flat += len(got)
            continue
        for slot in got:
            if lo <= flat < hi:
                members.append(int(slot))
            flat += 1
            if flat >= hi:
                break
        if flat >= hi:
            break
    return members


def mode_draw_range(args: argparse.Namespace, ns: argparse.Namespace) -> int:
    """Training slots for flat ordinals ``[lo, hi)`` decode-only."""
    import torch

    log = _stage_log(args, "draw_range")
    _header(log, "draw_range")
    ctx = Context(args, ns)
    ctx.finish(need_weights=False, need_opt=False)
    sequence = _load_draw(args)
    block = max(1, ns.stream_block)
    net = ctx.net
    hi = len(sequence) if args.hi < 0 else args.hi
    t0 = time.time()
    with torch.no_grad():
        for slot in _flat_members(sequence, block, args.lo, hi):
            game, pos = ctx.corpus.game_of(
                ctx.train_samples.corpus_index(slot)
            )
            rec = ctx.corpus.game(game)
            _plog(log, f"S slot={slot} game={game} pos={pos}")
            net.distill(rec["decisions"][pos])
    _plog(log, f"DRAW-RANGE-OK hi={hi} t={time.time() - t0:.0f}")
    return 0


def mode_faithful(args: argparse.Namespace, ns: argparse.Namespace) -> int:
    """One streamed epoch with the crashed run's exact argv."""
    log = _stage_log(args, "faithful")
    _header(log, "faithful")
    ctx = Context(args, ns)
    ctx.finish(need_weights=True, need_opt=True)
    _plog(
        log,
        f"SETUP games={ctx.corpus.games} corpus_n={len(ctx.corpus)}"
        f" train_n={len(ctx.train_samples)}"
        f" holdout={ctx.holdout_n}"
        f" rss={_maxrss_mb()}MB",
    )
    sequence = _draw_sequence(ctx)
    _save_draw(ctx, sequence)
    ts = ctx.ts
    counter = {"n": 0}
    t0 = time.time()
    orig = ts.ForgePointerNet.distill

    def probed(self: Any, d: Dict[str, Any]) -> Any:
        counter["n"] += 1
        if counter["n"] % args.log_every == 0:
            _plog(
                log,
                f"D {counter['n']} rss={_maxrss_mb()}MB"
                f" t={time.time() - t0:.0f}",
            )
        return orig(self, d)

    ts.ForgePointerNet.distill = probed
    if args.no_backward:
        ctx.torch.Tensor.backward = (
            lambda self, *a: None  # type: ignore[method-assign]
        )
    try:
        ts.train_epochs(
            ctx.net,
            ctx.opt,
            ctx.train_samples,
            epochs=1,
            batch=ns.batch,
            value_coef=ns.value_coef,
            seed=ns.seed,
            log=None,
            weights=ctx.weights,
            probe=ctx.probe,
            probe_opt=ctx.probe_opt,
            opp_deck_weight=ns.opp_deck_weight,
            stream_block=ns.stream_block,
        )
    finally:
        ts.ForgePointerNet.distill = orig
    _plog(
        log,
        f"FAITHFUL-OK distills={counter['n']}" f" t={time.time() - t0:.0f}",
    )
    return 0


def _dump_decision(
    args: argparse.Namespace, name: str, d: Dict[str, Any]
) -> str:
    out = Path(args.results) / f"culprit_{name}.json"
    with out.open("w") as fh:
        json.dump(d, fh, sort_keys=True)
    return str(out)


def mode_single_index(args: argparse.Namespace, ns: argparse.Namespace) -> int:
    """Decode corpus decision ``--index`` alone; dump its JSON first."""
    import torch

    log = _stage_log(args, "single")
    _header(log, "single")
    ctx = Context(args, ns)
    ctx.finish(need_weights=False, need_opt=False)
    game, pos = ctx.corpus.game_of(args.index)
    rec = ctx.corpus.game(game)
    d = rec["decisions"][pos]
    path = _dump_decision(args, f"corpus_{args.index}", d)
    _plog(log, f"DUMPED index={args.index} game={game} pos={pos} {path}")
    with torch.no_grad():
        out = ctx.net.distill(d)
    _plog(
        log,
        f"SINGLE-OK index={args.index} used={bool(out.used)}",
    )
    return 0


def mode_single_slot(args: argparse.Namespace, ns: argparse.Namespace) -> int:
    """Decode training slot ``--slot`` alone; dump its JSON first."""
    import torch

    log = _stage_log(args, "single")
    _header(log, "single")
    ctx = Context(args, ns)
    ctx.finish(need_weights=False, need_opt=False)
    game, pos = ctx.corpus.game_of(ctx.train_samples.corpus_index(args.slot))
    rec = ctx.corpus.game(game)
    d = rec["decisions"][pos]
    path = _dump_decision(args, f"slot_{args.slot}", d)
    _plog(log, f"DUMPED slot={args.slot} game={game} pos={pos} {path}")
    with torch.no_grad():
        out = ctx.net.distill(d)
    _plog(log, f"SINGLE-OK slot={args.slot} used={bool(out.used)}")
    return 0


MODES = {
    "decode-all": mode_decode_all,
    "decode-range": mode_decode_range,
    "draw-range": mode_draw_range,
    "faithful": mode_faithful,
    "single-index": mode_single_index,
    "single-slot": mode_single_slot,
}


def _read_mode_argv(args: argparse.Namespace) -> int:
    """Run one child mode; returns its exit code."""
    faulthandler.enable()
    ns = _train_args(args)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    return MODES[args.mode](args, ns)


def _spawn(
    args: argparse.Namespace,
    mode: str,
    train_argv: List[str],
    extra: Optional[List[str]] = None,
    env_extra: Optional[Dict[str, str]] = None,
) -> int:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        mode,
        "--pkg-src",
        args.pkg_src,
        "--data",
        args.data,
        "--results",
        args.results,
        "--log-every",
        str(args.log_every),
        "--index-cache",
        str(Path(args.results) / "corpus_index.npz"),
        "--weights-cache",
        str(Path(args.results) / "weights.npy"),
        "--draw-cache",
        str(Path(args.results) / "draw_order.npy"),
    ]
    if args.init is not None:
        cmd += ["--init", args.init]
    cmd += extra or []
    cmd += ["--", *train_argv]
    env = dict(os.environ)
    env.update(env_extra or {})
    log = _stage_log(args, "children")
    with log.open("ab") as fh:
        fh.write(f"SPAWN mode={mode} extra={extra}\n".encode())
        fh.flush()
        try:
            p = subprocess.run(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=args.stage_timeout,
                env=env,
            )
            return p.returncode
        except subprocess.TimeoutExpired:
            _plog(log, f"TIMEOUT mode={mode}")
            return 124


def _last_progress(
    args: argparse.Namespace, stage: str, kind: str
) -> Optional[int]:
    """Last ``I``/``S`` progress value from a stage's log, if any."""
    path = _stage_log(args, stage)
    if not path.exists():
        return None
    last: Optional[int] = None
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts or parts[0] != kind:
            continue
        if kind == "I" and len(parts) > 1 and parts[1].isdigit():
            last = int(parts[1])
        elif kind == "S":
            for part in parts[1:]:
                if part.startswith("slot=") and part[5:].isdigit():
                    last = int(part[5:])
    return last


def _bisect_window(
    args: argparse.Namespace,
    train_argv: List[str],
    lo: int,
    width: int,
    mode: str,
) -> Tuple[int, Optional[int]]:
    """Pin a crash inside ``[lo, lo + width)``; returns (rc, culprit)."""
    stage, kind = (
        ("decode_range", "I")
        if mode == "decode-range"
        else ("draw_range", "S")
    )
    log = _stage_log(args, "children")
    child_lo = lo
    child_hi = lo + width
    rc = -1
    culprit: Optional[int] = None
    for _attempt in range(3):
        rc = _spawn(
            args,
            mode,
            train_argv,
            extra=[
                "--lo",
                str(child_lo),
                "--hi",
                str(child_hi),
                "--log-every",
                "1",
            ],
        )
        if rc == 0:
            _plog(
                log,
                f"BISECT window [{child_lo},{child_hi}) clean",
            )
            child_hi = min(child_hi * 2, child_hi + 4 * width)
            continue
        culprit = _last_progress(args, stage, kind)
        if culprit is not None:
            _plog(log, f"BISECT culprit={culprit} rc={rc}")
            return rc, culprit
        child_hi = min(child_hi * 2, child_hi + 4 * width)
    return rc, culprit


def _driver(args: argparse.Namespace, train_argv: List[str]) -> int:
    started = time.time()
    summary: Dict[str, Any] = {"stages": []}

    def note(key: str, value: Any) -> None:
        summary[key] = value
        _plog(
            Path(args.results) / "probe_summary.txt",
            f"{key}: {value}",
        )

    note("start", time.strftime("%Y-%m-%d %H:%M:%S"))
    note("jpype", _jpype_state())
    note("env", _env_note())

    rc = _spawn(args, "decode-all", train_argv)
    note("decode_all_rc", rc)
    if rc != 0:
        last = _last_progress(args, "decode_all", "I")
        if last is None:
            note("decode_all", f"crashed before any decode (rc={rc})")
        else:
            brc, culprit = _bisect_window(
                args, train_argv, last, args.log_every, "decode-range"
            )
            note("decode_bisect_rc", brc)
            note("culprit_index", culprit)
            if culprit is not None:
                for attempt in (1, 2):
                    rc2 = _spawn(
                        args,
                        "single-index",
                        train_argv,
                        extra=["--index", str(culprit)],
                    )
                    note(f"single_recheck_{attempt}_rc", rc2)
    else:
        rc = _spawn(args, "faithful", train_argv)
        note("faithful_rc", rc)
        if rc != 0:
            k = _last_progress(args, "faithful", "D")
            note("faithful_last_distill", k)
            if k is not None:
                rc3 = _spawn(
                    args,
                    "draw-range",
                    train_argv,
                    extra=[
                        "--lo",
                        str(k),
                        "--hi",
                        str(k + args.log_every),
                        "--log-every",
                        "1",
                    ],
                )
                note("window_decode_only_rc", rc3)
            elapsed = time.time() - started
            if elapsed < 9600:
                rc4 = _spawn(
                    args,
                    "faithful",
                    train_argv,
                    extra=["--no-backward"],
                )
                note("faithful_no_backward_rc", rc4)
            else:
                note("faithful_no_backward_rc", "skipped (time budget)")
    note("wall_seconds", int(time.time() - started))
    out = Path(args.results) / "probe_summary.txt"
    with out.open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return (
        0
        if all(
            summary.get(k) in (0, None, "skipped (time budget)")
            for k in ("decode_all_rc", "faithful_rc")
        )
        else 1
    )


def main() -> int:
    probe_argv, train_argv = _split_argv()
    args = _make_parser().parse_args(probe_argv)
    if args.mode == "driver":
        return _driver(args, train_argv)
    return _read_mode_argv(args)


if __name__ == "__main__":
    raise SystemExit(main())
