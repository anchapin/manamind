"""Train ForgePointerNet on Planar Nexus self-play records (#87).

Planar Nexus plays search-vs-search games with ``scripts/selfplay-forge.ts``
and writes one game per JSONL line: the bridge-shaped ``decisions``, the
search's improved policy ``pi`` on each, and ``returns`` (+1/-1/0 from the
deciding seat). This trains the policy heads toward ``pi`` and the value
head toward the result, over a replay buffer of the newest games, then
writes ``last.pt`` (the ``train_forge`` checkpoint format) and, with
``--onnx``, the ONNX model Planar Nexus loads for the next round.

Example::

    PYTHONPATH=src python -m manamind.training.train_selfplay \\
        --data runs/selfplay/round1 --init runs/selfplay/round0/last.pt \\
        --epochs 2 --out runs/selfplay/round1 --onnx

Streaming (#96): the default path never holds every buffered decision
in RAM. The buffer loads as a byte-offset corpus (the earlyoom kills of
Dec 29-30 fired while the materialized load sat at ~26 GB RSS), epochs
draw exactly as before and train one block of ``--stream-block``
decisions at a time. ``--value-target-nstep`` / ``--value-td-lambda``
keep the materialized path (they need every buffered state addressable
at once).
"""

from __future__ import annotations

import argparse
import array
import bisect
import copy
import faulthandler
import gzip
import json
import random
import resource
import shutil
import time
from itertools import islice
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
import torch.nn as nn

from manamind.models.forge_pointer import (
    CARD_SCHEMA,
    ForgePointerNet,
    OppDeckProbe,
    distill_loss,
    load_pointer_net,
    opp_deck_eval,
    opp_deck_loss,
)
from manamind.training.audit_labels import audit_decision

BUFFER_GAMES = 20_000
"""Replay buffer cap from #87: the newest this many games."""

STREAM_BLOCK = 262_144
"""Streaming mode: decisions held parsed per training block (#96).

The earlyoom kills that ended the Dec 29-30 wide2 attempts all fired
while ``load_selfplay`` held every buffered game parsed in RAM (~26 GB
on the 31 GB box). Streaming mode trains the same slots with only one
block's games parsed at a time; this bounds the block's RSS.
"""


def _maxrss_mb() -> int:
    """Peak RSS so far, in MiB, for the streaming log lines (#96)."""
    try:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except (AttributeError, OSError, ValueError):
        return -1


_CARD_DICT_KEYS = (
    "battlefield",
    "opp_battlefield",
    "hand",
)
"""Lists whose entries encode as card dicts (card_features + name)."""

_NAME_LIST_KEYS = (
    "graveyard",
    "opp_graveyard",
)
"""Lists whose entries encode as card-name strings.

The forge-pointer encode path reads graveyard entries through
``_names`` (``name_bucket(str(entry))``), and the state writer
(planar-nexus ``player-view.ts``) emits ``graveyard: string[]``. Card
dicts never appear here, so a dict entry is malformed data whose dict
repr would silently land in a name bucket.
"""


def validate_decision_shapes(d: Any, where: str, pos: int) -> None:
    """Raise a pinpointed ValueError for a malformed decision's cards (#96).

    The encode path reads the three board lists as card dicts
    (``card_features`` + name) and the two graveyard lists as
    card-name strings (``_names``); a malformed record otherwise
    surfaces as an interpreter-level failure in the middle of a
    multi-hour train (the streamed round-10 crash of Dec 30). Checking
    while the corpus is indexed names the record minutes into a run
    instead.
    """
    if not isinstance(d, dict):
        raise ValueError(
            f"{where} decision #{pos}: {type(d).__name__}, not a dict"
        )
    specs = [(key, d.get(key), True) for key in _CARD_DICT_KEYS]
    specs += [(key, d.get(key), False) for key in _NAME_LIST_KEYS]
    for key, entries, want_dicts in specs:
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(
                f"{where} decision #{pos}: {key} is"
                f" {type(entries).__name__}, not a list:"
                f" {str(entries)[:120]!r}"
            )
        for i, entry in enumerate(entries):
            if want_dicts and not isinstance(entry, dict):
                raise ValueError(
                    f"{where} decision #{pos} {key}[{i}]:"
                    f" {type(entry).__name__}, not a card dict:"
                    f" {str(entry)[:160]!r}"
                )
            if not want_dicts and not isinstance(entry, str):
                raise ValueError(
                    f"{where} decision #{pos} {key}[{i}]:"
                    f" {type(entry).__name__}, not a card-name string:"
                    f" {str(entry)[:160]!r}"
                )


def matchup_decks_arg(args: argparse.Namespace) -> Optional[Tuple[str, ...]]:
    """Decks for per-matchup value heads (``--matchup-decks``), or None.

    Off by default: the shared value head is unchanged.
    """
    names = tuple(
        t.strip()
        for t in str(getattr(args, "matchup_decks", "")).split(",")
        if t.strip()
    )
    return names or None


def reset_value_head(net: ForgePointerNet) -> None:
    """Re-initialize the value head, keeping the policy trunk.

    Fork-and-flush's flush (arXiv:2610.07447): a probe that trains from
    an inherited checkpoint but starts its value head over can land in a
    different region than the lineage it came from.
    """
    for module in net.value_head.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
    for head in getattr(net, "matchup_value_heads", None) or ():
        for module in head.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()


def _open(path: Path) -> Iterable[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield from fh
    else:
        with path.open(encoding="utf-8") as fh:
            yield from fh


def selfplay_files(paths: Sequence[Path]) -> List[Path]:
    """``*.jsonl`` / ``*.jsonl.gz`` files under ``paths``, oldest first.

    A ``.gz`` whose plain ``.jsonl`` sibling exists is skipped: the
    sibling is those same games decompressed (the streaming corpus's
    one-time copy, #96), so counting both would double the buffer.
    """
    found: List[Path] = []
    for p in paths:
        if p.is_dir():
            found += [
                f
                for f in p.rglob("*")
                if f.name.endswith((".jsonl", ".jsonl.gz"))
            ]
        elif p.exists():
            found.append(p)
        else:
            raise FileNotFoundError(p)
    unique = sorted(set(found), key=lambda f: (f.stat().st_mtime, str(f)))
    plains = {
        f.with_suffix("")
        for f in unique
        if f.suffix == ".gz" and f.with_suffix("").exists()
    }
    return [
        f
        for f in unique
        if f.suffix != ".gz" or f.with_suffix("") not in plains
    ]


class SelfplayCorpus:
    """Lazy, re-iterable view of the self-play replay buffer (#96).

    The earlyoom SIGTERMs that ended three wide2 attempts all fired while
    ``load_selfplay`` held every buffered game parsed in RAM (~26 GB on
    the 31 GB box as the train step ramped). This mirrors ExpertCorpus
    (train_forge #152/#154): ``.gz`` buffers are decompressed once into
    plain jsonl siblings (atomic replace, stale tmp cleaned, later runs
    reuse the plain file), one parse pass records each game's byte
    offset, decision count and expert flag with only one game in RAM at
    a time, and the newest ``buffer_games`` games are kept the way
    ``load_selfplay`` keeps them (newest across all files). A decision
    is parsed from disk only when something reads it.
    """

    def __init__(
        self, paths: Sequence[Path], buffer_games: int = BUFFER_GAMES
    ) -> None:
        self.buffer_games = buffer_games
        files = selfplay_files(paths)
        # Phase 1: validate and count every game the materialized path
        # would have loaded (same ValueError), streaming one line at a
        # time. Nothing is decompressed or retained yet.
        per_file: List[Tuple[Path, int]] = []
        total_games = 0
        for path in files:
            n_games = 0
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rb") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if len(rec.get("decisions", [])) != len(
                        rec.get("returns", [])
                    ):
                        raise ValueError(
                            f"{path}: decisions and returns differ"
                        )
                    n_games += 1
            per_file.append((path, n_games))
            total_games += n_games
        # Phase 2: decompress only the files that hold kept games, and
        # carry the source's timestamps over so the plain sibling sorts
        # exactly where its .gz did.
        cutoff = (
            total_games - buffer_games if 0 < buffer_games < total_games else 0
        )
        self._plain: List[Optional[Path]] = []
        before = 0
        for path, n_games in per_file:
            plain: Optional[Path] = path
            if path.suffix == ".gz":
                plain = path.with_suffix("")
                if before + n_games <= cutoff:
                    plain = None
                elif (
                    not plain.exists()
                    or plain.stat().st_mtime < path.stat().st_mtime
                ):
                    tmp = plain.parent / (plain.name + ".tmp")
                    if tmp.exists():
                        tmp.unlink()
                    with gzip.open(path, "rb") as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    tmp.replace(plain)
                    shutil.copystat(path, plain)
            self._plain.append(plain)
            before += n_games
        # Phase 3: index the kept games off the plain files. Games the
        # buffer cap drops are never decompressed or parsed twice.
        offsets = array.array("q")
        counts = array.array("i")
        expert = array.array("b")
        file_of = array.array("i")
        skipped = cutoff
        for file_index, (plain, (_, n_games)) in enumerate(
            zip(self._plain, per_file)
        ):
            if skipped >= n_games:
                skipped -= n_games
                continue
            if plain is None:
                raise RuntimeError("plain file missing for kept games")
            with plain.open("rb") as fh:
                skip = skipped
                skipped = 0
                line_no = 0
                while True:
                    offset = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    line_no += 1
                    if skip:
                        skip -= 1
                        continue
                    rec = json.loads(line)
                    decisions = rec.get("decisions", [])
                    if len(decisions) != len(rec.get("returns", [])):
                        raise ValueError(
                            f"{plain}: decisions and returns differ"
                        )
                    for pos, d in enumerate(decisions):
                        validate_decision_shapes(
                            d, f"{plain.name} line {line_no}", pos
                        )
                    offsets.append(offset)
                    counts.append(len(decisions))
                    file_of.append(file_index)
                    expert.extend(
                        1 if str(d.get("source", "net")) == "expert" else 0
                        for d in decisions
                    )
        self._offsets = offsets
        self._counts = counts
        self._expert = expert
        self._file_of = file_of
        starts = array.array("q")
        running = 0
        for count in counts:
            starts.append(running)
            running += count
        self._starts = starts
        self._decisions = running
        self._fhs: List[Any] = [None] * len(self._plain)
        self._cached_game = -1
        self._game_cache: Optional[Dict[str, Any]] = None

    @property
    def games(self) -> int:
        """Games kept: the newest ``buffer_games`` across all files."""
        return len(self._offsets)

    def __len__(self) -> int:
        return self._decisions

    def game_id(self, index: int) -> int:
        """Which game holds decision ``index`` (decisions run per game)."""
        return bisect.bisect_right(self._starts, index) - 1

    def game_of(self, index: int) -> Tuple[int, int]:
        """``(game, position)`` for decision ``index``."""
        game = self.game_id(index)
        return game, index - self._starts[game]

    def file_name(self, game: int) -> str:
        """Buffer file holding game ``game``, for pinpointed errors (#96)."""
        plain = self._plain[self._file_of[game]]
        assert plain is not None
        return plain.name

    def _handle(self, file_index: int) -> Any:
        fh = self._fhs[file_index]
        if fh is None:
            path = self._plain[file_index]
            if path is None:
                raise RuntimeError("corpus file not decompressed")
            fh = self._fhs[file_index] = path.open("rb")
        return fh

    def game(self, index: int) -> Dict[str, Any]:
        """Parse game ``index`` (one line), caching the last parse."""
        if self._cached_game == index and self._game_cache is not None:
            return self._game_cache
        fh = self._handle(self._file_of[index])
        fh.seek(self._offsets[index])
        rec: Dict[str, Any] = json.loads(fh.readline())
        self._cached_game = index
        self._game_cache = rec
        return rec

    def sample(self, index: int) -> Tuple[Dict[str, Any], float]:
        """``(decision, return)`` for decision ``index``, parsed on demand."""
        game, position = self.game_of(index)
        rec = self.game(game)
        return rec["decisions"][position], rec["returns"][position]

    def __getitem__(self, index: int) -> Tuple[Dict[str, Any], float]:
        return self.sample(index)

    def __iter__(self) -> Iterable[Tuple[Dict[str, Any], float]]:
        for g in range(self.games):
            rec = self.game(g)
            for d, r in zip(rec["decisions"], rec["returns"]):
                yield d, r

    def iter_games(self) -> Iterable[Dict[str, Any]]:
        """Parsed games in buffer order, one in RAM at a time."""
        for g in range(self.games):
            yield self.game(g)

    def expert_flags(self) -> array.array:
        """Per-decision ``source == 'expert'`` flags, corpus-ordered."""
        return self._expert

    def close(self) -> None:
        for fh in self._fhs:
            if fh is not None:
                fh.close()
        self._fhs = [None] * len(self._plain)


class SelfplaySamples(Sequence[Tuple[Dict[str, Any], float]]):
    """Lazy ``(decision, return)`` view over a :class:`SelfplayCorpus`.

    Stands in for the ``load_selfplay`` + ``flatten`` lists: same length,
    same order, same pairs, but a decision is parsed only when something
    reads it. ``indices`` maps slot -> corpus decision (``None`` keeps
    identity, so carving, expert filtering and mixing stay pure index
    math); ``values`` carries per-slot value-target overrides (``None``
    keeps the recorded outcomes).
    """

    def __init__(
        self,
        corpus: SelfplayCorpus,
        indices: Optional[array.array] = None,
        values: Optional[array.array] = None,
    ) -> None:
        self.corpus = corpus
        self.indices_ = indices
        self._values = values
        if (
            indices is not None
            and values is not None
            and len(indices) != len(values)
        ):
            raise ValueError("indices and values lengths differ")

    def __len__(self) -> int:
        if self.indices_ is None:
            return len(self.corpus)
        return len(self.indices_)

    def corpus_index(self, slot: int) -> int:
        if self.indices_ is None:
            return slot
        return int(self.indices_[slot])

    def slot_value(self, slot: int, recorded: float) -> float:
        if self._values is None:
            return recorded
        return float(self._values[slot])

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return [self[i] for i in range(*item.indices(len(self)))]
        decision, recorded = self.corpus.sample(self.corpus_index(item))
        return decision, self.slot_value(item, recorded)

    def __iter__(self) -> Iterator[Tuple[Dict[str, Any], float]]:
        current = -1
        rec: Dict[str, Any] = {}
        for slot in range(len(self)):
            game, position = self.corpus.game_of(self.corpus_index(slot))
            if game != current:
                rec = self.corpus.game(game)
                current = game
            yield (
                rec["decisions"][position],
                self.slot_value(slot, rec["returns"][position]),
            )

    def with_values(self, values: array.array) -> "SelfplaySamples":
        """Same slots, per-slot value targets replaced."""
        return SelfplaySamples(self.corpus, self.indices_, values)

    def subset(self, indices: array.array) -> "SelfplaySamples":
        """A view of the given slots, in the given order."""
        values = None
        if self._values is not None:
            values = array.array("d", (self._values[i] for i in indices))
        return SelfplaySamples(self.corpus, indices, values)

    def repeat_slots(self, slots: Sequence[int]) -> "SelfplaySamples":
        """Append repeats of the given slots (expert-row mixing)."""
        base = self.indices_
        if base is None:
            base = array.array("i", range(len(self)))
        added = array.array("i", (int(base[s]) for s in slots))
        values = None
        if self._values is not None:
            values = self._values + array.array(
                "d", (self._values[s] for s in slots)
            )
        return SelfplaySamples(self.corpus, base + added, values)

    def expert_flags(self) -> array.array:
        """Per-slot ``source == 'expert'`` flags, slot-ordered."""
        base = self.corpus.expert_flags()
        if self.indices_ is None:
            return base
        return array.array("b", (base[i] for i in self.indices_))

    def filter_expert(self) -> "SelfplaySamples":
        """A view of only the expert-source slots, in slot order."""
        flags = self.expert_flags()
        return self.subset(
            array.array("i", (i for i, flag in enumerate(flags) if flag))
        )

    def decisions(self) -> "DecisionView":
        return DecisionView(self)

    def to_list(self) -> List[Tuple[Dict[str, Any], float]]:
        """Materialize every slot (the lever paths that need full RAM)."""
        return [self[i] for i in range(len(self))]


class DecisionView(Sequence[Dict[str, Any]]):
    """The decision dicts of a :class:`SelfplaySamples`, still lazy (#96)."""

    def __init__(self, samples: SelfplaySamples) -> None:
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return [self[i] for i in range(*item.indices(len(self)))]
        return self._samples[item][0]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return (d for d, _ in self._samples)


# A materialized sample list or the streaming view over it (#177).
SampleSeq = Union[List[Tuple[Dict[str, Any], float]], "SelfplaySamples"]


def load_selfplay(
    paths: Sequence[Path], buffer_games: int = BUFFER_GAMES
) -> List[Dict[str, Any]]:
    """The newest ``buffer_games`` games from ``paths`` (oldest first)."""
    games: List[Dict[str, Any]] = []
    for f in selfplay_files(paths):
        for line in _open(f):
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            if len(g.get("decisions", [])) != len(g.get("returns", [])):
                raise ValueError(f"{f}: decisions and returns differ")
            games.append(g)
            if len(games) > 2 * buffer_games:
                games = games[-buffer_games:]
    return games[-buffer_games:] if buffer_games > 0 else games


def flatten(
    games: Sequence[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float]]:
    """``(decision, return)`` pairs from every game."""
    return [
        (d, float(r))
        for g in games
        for d, r in zip(g["decisions"], g["returns"])
    ]


def kl_weights(
    net: ForgePointerNet,
    samples: Sequence[Tuple[Dict[str, Any], float]],
    eps: float = 0.01,
) -> List[float]:
    """Per-sample weights from the audit's target-vs-prior metric (#96).

    ``metric`` is the audit KL for priority/block decisions and the mean
    absolute probability gap for attack (whose target is an independent
    attack probability, not a distribution); weights are
    ``(metric + eps) / (mean metric + eps)``, so the average weight is 1,
    the disagreement tail is oversampled, and near-identity moves keep
    only the ``eps`` floor. Decisions ``audit_decision`` rejects
    (unusable shape) weight exactly 1.
    """
    metrics: List[Optional[float]] = []
    was_training = net.training
    net.eval()
    with torch.no_grad():
        for d, _ in samples:
            read = audit_decision(net, d)
            if read is None:
                metrics.append(None)
            elif read["kind"] == "attack":
                metrics.append(read["abs_diff"])
            else:
                metrics.append(read["kl"])
    if was_training:
        net.train()
    usable = [m for m in metrics if m is not None]
    if not usable:
        return [1.0] * len(samples)
    denom = sum(usable) / len(usable) + eps
    return [1.0 if m is None else (m + eps) / denom for m in metrics]


def train_epochs(
    net: ForgePointerNet,
    opt: torch.optim.Optimizer,
    samples: Sequence[Tuple[Dict[str, Any], float]],
    epochs: int = 1,
    batch: int = 64,
    value_coef: float = 1.0,
    seed: int = 0,
    log: Optional[List[Dict[str, Any]]] = None,
    weights: Optional[Sequence[float]] = None,
    probe: Optional[OppDeckProbe] = None,
    probe_opt: Optional[torch.optim.Optimizer] = None,
    opp_deck_weight: float = 1.0,
    stream_block: int = STREAM_BLOCK,
) -> Dict[str, float]:
    """Minibatch passes over ``samples``; returns the last epoch's means.

    With ``weights``, each epoch draws ``len(samples)`` indices with
    replacement weighted by ``weights`` (weighted resampling); otherwise
    it shuffles uniformly.

    With ``probe``, the opponent-deck probe (manamind #44) trains
    alongside on the same rows: its own optimizer and parameters, so the
    base loss, gradients and clipping are unchanged and its stats join
    the returned means (``opp_deck_*`` keys).

    Over a :class:`SelfplaySamples` view the pass streams: one block of
    ``stream_block`` slots' games is parsed at a time
    (``_train_epochs_streamed``),
    so the full-length epoch never holds every decision parsed. A plain
    list keeps the materialized path byte for byte.
    """
    if not samples:
        raise ValueError("no self-play decisions to train on")
    if weights is not None and len(weights) != len(samples):
        raise ValueError("weights length must match samples")
    if isinstance(samples, SelfplaySamples):
        return _train_epochs_streamed(
            net,
            opt,
            samples,
            epochs=epochs,
            batch=batch,
            value_coef=value_coef,
            seed=seed,
            log=log,
            weights=weights,
            probe=probe,
            probe_opt=probe_opt,
            opp_deck_weight=opp_deck_weight,
            stream_block=stream_block,
        )
    rng = random.Random(seed)
    order: Union[array.array, List[int]] = list(range(len(samples)))
    net.train()
    means: Dict[str, float] = {}
    for epoch in range(epochs):
        order = _epoch_draw(rng, len(samples), weights, order)
        totals: Dict[str, float] = {}
        n = 0
        for start in range(0, len(order), batch):
            chunk = [samples[i] for i in order[start : start + batch]]
            steps = [net.distill(d) for d, _ in chunk]
            loss, stats = distill_loss(
                steps, [r for _, r in chunk], value_coef
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if probe is not None and probe_opt is not None:
                aux, aux_stats = opp_deck_loss(
                    probe, [d for d, _ in chunk], opp_deck_weight
                )
                if aux is not None:
                    probe_opt.zero_grad()
                    aux.backward()
                    torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                    probe_opt.step()
                for k, v in aux_stats.items():
                    totals[k] = totals.get(k, 0.0) + v
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
        means = {k: v / n for k, v in totals.items()}
        if log is not None:
            log.append({"epoch": epoch, **means})
    return means


def _epoch_draw(
    rng: random.Random,
    n: int,
    weights: Optional[Sequence[float]],
    order: Union[array.array, List[int]],
) -> Union[array.array, List[int]]:
    """One epoch's slot sequence, drawing exactly as the list path draws.

    Weighted mode redraws ``n`` slots with replacement; uniform mode
    shuffles the carried ``order`` in place, so consecutive epochs
    permute the previous permutation (the materialized path's behavior).
    The streamed path consumes the same rng calls, so a given seed draws
    the same slots either way.
    """
    if weights is not None:
        return array.array("i", rng.choices(range(n), weights=weights, k=n))
    rng.shuffle(order)
    return order


def _pinpoint_stream_failure(
    net: ForgePointerNet,
    samples: SelfplaySamples,
    members: List[int],
    start: int,
    batch: int,
    geo: Dict[int, Tuple[int, int]],
    held: Dict[int, Dict[str, Any]],
    corpus: SelfplayCorpus,
) -> NoReturn:
    """Replay a failed batch record by record and name the offender (#96).

    Re-runs the batch's decode (returns, distill) one slot at a time so
    the raised ValueError names the corpus slot, game, position and
    buffer file instead of a bare exception from inside the encode path.
    """
    for offset, slot in enumerate(members[start : start + batch]):
        game, position = geo[slot]
        rec = held[game]
        try:
            decision = rec["decisions"][position]
            samples.slot_value(slot, rec["returns"][position])
            net.distill(decision)
        except Exception as exc:
            raise ValueError(
                f"training record fails at slot {slot}"
                f" (game #{game} position #{position},"
                f" {corpus.file_name(game)}):"
                f" {type(exc).__name__}: {exc}"
            ) from exc
    raise RuntimeError("batch failed but every record replays cleanly")


def _train_epochs_streamed(
    net: ForgePointerNet,
    opt: torch.optim.Optimizer,
    samples: SelfplaySamples,
    epochs: int,
    batch: int,
    value_coef: float,
    seed: int,
    log: Optional[List[Dict[str, Any]]],
    weights: Optional[Sequence[float]],
    probe: Optional[OppDeckProbe],
    probe_opt: Optional[torch.optim.Optimizer],
    opp_deck_weight: float,
    stream_block: int,
) -> Dict[str, float]:
    """``train_epochs`` over a lazy view, one block of games in RAM.

    The epoch's slot sequence is drawn exactly as the materialized path
    draws it (same rng calls, same seed, same slots), then served in
    blocks of ``stream_block`` slots: a block's games are parsed once,
    trained in the draw's within-block order, and dropped, so the
    full-length epoch runs with only one block's decisions in RAM.
    Blocks serve in pool order, so with more than one block the epoch
    differs from one global shuffle only in cross-block interleaving
    (the bounded-buffer compromise ``bc_epochs`` already made, #96);
    the drawn multiset and the count of optimizer steps are unchanged.
    """
    n = len(samples)
    corpus = samples.corpus
    rng = random.Random(seed)
    order: Union[array.array, List[int]] = array.array("i", range(n))
    net.train()
    means: Dict[str, float] = {}
    for epoch in range(epochs):
        order = _epoch_draw(rng, n, weights, order)
        sequence = np.asarray(order, dtype=np.int64)
        block = max(1, stream_block)
        n_blocks = max(1, -(-n // block))
        print(
            f"SELFTRAIN: epoch {epoch + 1}/{epochs} slots={n}"
            f" blocks={n_blocks} maxrss={_maxrss_mb()}MB",
            flush=True,
        )
        totals: Dict[str, float] = {}
        batches = 0
        for b in range(n_blocks):
            lo = b * block
            hi = min(lo + block, n)
            members = sequence[(sequence >= lo) & (sequence < hi)].tolist()
            if not members:
                continue
            held: Dict[int, Dict[str, Any]] = {}
            geo: Dict[int, Tuple[int, int]] = {}
            for slot in members:
                game, position = corpus.game_of(samples.corpus_index(slot))
                geo[slot] = (game, position)
                if game not in held:
                    held[game] = corpus.game(game)
            print(
                f"SELFTRAINBLOCK: epoch {epoch + 1}/{epochs} block"
                f" {b + 1}/{n_blocks} slots<{hi} games={len(held)}"
                f" maxrss={_maxrss_mb()}MB",
                flush=True,
            )
            for start in range(0, len(members), batch):
                try:
                    chunk = []
                    for slot in members[start : start + batch]:
                        game, position = geo[slot]
                        rec = held[game]
                        chunk.append(
                            (
                                rec["decisions"][position],
                                samples.slot_value(
                                    slot, rec["returns"][position]
                                ),
                            )
                        )
                    steps = [net.distill(d) for d, _ in chunk]
                    loss, stats = distill_loss(
                        steps, [r for _, r in chunk], value_coef
                    )
                except Exception:
                    _pinpoint_stream_failure(
                        net, samples, members, start, batch, geo, held, corpus
                    )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                if probe is not None and probe_opt is not None:
                    aux, aux_stats = opp_deck_loss(
                        probe, [d for d, _ in chunk], opp_deck_weight
                    )
                    if aux is not None:
                        probe_opt.zero_grad()
                        aux.backward()
                        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                        probe_opt.step()
                    for k, v in aux_stats.items():
                        totals[k] = totals.get(k, 0.0) + v
                for k, v in stats.items():
                    totals[k] = totals.get(k, 0.0) + v
                batches += 1
        means = {k: v / batches for k, v in totals.items()}
        if log is not None:
            log.append({"epoch": epoch, **means})
    return means


def apply_expert_weight(
    weights: Optional[List[float]],
    samples: Sequence[Tuple[Dict[str, Any], float]],
    expert_weight: float,
) -> Optional[List[float]]:
    """Scale expert-source samples' training weights (#96).

    With ``expert_weight == 1.0`` the weights pass through unchanged;
    otherwise each expert-source sample's weight is multiplied by
    ``expert_weight`` (a uniform 1.0 base when ``weights`` is None), so
    Expert AI decisions can be trusted more or less than the net's own.
    """
    if expert_weight == 1.0:
        return weights
    flags = getattr(samples, "expert_flags", None)
    if flags is not None:
        factors = [expert_weight if flag else 1.0 for flag in flags()]
    else:
        factors = [
            expert_weight if sample_source(d) == "expert" else 1.0
            for d, _ in samples
        ]
    if weights is None:
        return factors
    return [w * f for w, f in zip(weights, factors)]


def sample_source(decision: Dict[str, Any]) -> str:
    """Which brain produced a decision: the net (default) or the Expert."""
    return str(decision.get("source", "net"))


def apply_seat_weight(
    weights: Optional[List[float]],
    samples: Sequence[Tuple[Dict[str, Any], float]],
    seat_weight_red: float,
    seat_weight_green: float,
) -> Optional[List[float]]:
    """Scale training weights by the deciding deck (per-seat weighting, #96).

    Each decision carries its deck identity (``deck``, manamind #96), so
    red-deck rows and green-deck rows scale independently; rows without a
    deck keep factor 1.0. With both factors at 1.0 (the default) the
    weights pass through unchanged, so the lever is off by default.
    """
    if seat_weight_red == 1.0 and seat_weight_green == 1.0:
        return weights
    table = {"red": seat_weight_red, "green": seat_weight_green}
    factors = [table.get(str(d.get("deck") or ""), 1.0) for d, _ in samples]
    if weights is None:
        return factors
    return [w * f for w, f in zip(weights, factors)]


def mix_expert_rows(
    samples: SampleSeq,
    frac: float,
) -> Tuple[SampleSeq, List[int], Dict[str, Any]]:
    """Replay expert-source rows up to ``frac`` of the training pool (#96).

    The queued buffer-mixing lever: expert rows' value labels are real
    game outcomes, while the self-play rows' value targets are the noise
    the value head cannot fit at any weight (vc4, #96). Mixing repeats
    the pool's expert rows, cyclically, until they make up ``frac`` of
    the training samples, so the value gradient lands mostly on
    learnable targets. The holdout is carved before mixing and stays
    unique. At ``frac <= 0`` (or with no expert rows) the pool passes
    through unchanged; returns the pool, the source index of each
    appended copy (for weight extension), and meta.
    """
    if frac <= 0:
        return samples, [], {}
    if frac >= 1.0:
        raise ValueError("expert-mix-frac must be below 1.0")
    meta: Dict[str, Any] = {"expert_mix_frac": frac}
    expert: Union[array.array, List[int]]
    if isinstance(samples, SelfplaySamples):
        expert = array.array(
            "i", (i for i, flag in enumerate(samples.expert_flags()) if flag)
        )
    else:
        expert = [
            i
            for i, (d, _) in enumerate(samples)
            if sample_source(d) == "expert"
        ]
    if not expert:
        meta["expert_mix_skipped"] = "no expert rows"
        return samples, [], meta
    others = len(samples) - len(expert)
    target = int(round(frac / (1.0 - frac) * others))
    extra = target - len(expert)
    meta["expert_rows_base"] = len(expert)
    meta["expert_rows_added"] = max(extra, 0)
    meta["expert_rows_final"] = len(expert) + max(extra, 0)
    if extra <= 0:
        return samples, [], meta
    fill = [int(expert[i % len(expert)]) for i in range(extra)]
    if isinstance(samples, SelfplaySamples):
        return samples.repeat_slots(fill), fill, meta
    return samples + [samples[i] for i in fill], fill, meta


def blend_value_targets(
    net: ForgePointerNet,
    samples: SampleSeq,
    blend: float,
) -> Optional[Tuple[SampleSeq, Dict[str, Any]]]:
    """Blend each self-play row's value target with a frozen net's value (#96).

    The value-target lever: self-play rows' recorded outcomes are the
    noise the value head cannot fit at any weight (vc4, #96), while
    expert rows' real outcomes fit fine. With ``blend > 0`` each
    self-play row's target becomes ``(1 - blend) * z + blend * V(s)``
    where ``V`` is a frozen copy of the round's starting net (a target
    network, deep-copied before any training step), computed once per
    round before the epochs run. Blending trades label variance for
    bias toward the round's starting value read, the standard target
    network trade. Expert-source rows keep their real outcomes and the
    holdout keeps recorded outcomes everywhere, so holdout metrics stay
    comparable across runs. Returns ``(new_samples, meta)``; ``None``
    when ``blend <= 0`` so the default path stays byte-identical.
    """
    if blend <= 0:
        return None
    if blend >= 1.0:
        raise ValueError("value-target-blend must be below 1.0")
    frozen = copy.deepcopy(net).eval()
    rows = 0
    with torch.no_grad():
        if isinstance(samples, SelfplaySamples):
            values = array.array("d")
            for d, z in samples:
                if sample_source(d) == "expert":
                    values.append(z)
                    continue
                v = float(frozen.distill(d).value)
                values.append((1.0 - blend) * z + blend * v)
                rows += 1
            meta = {"value_target_blend": blend, "value_target_rows": rows}
            return samples.with_values(values), meta
        blended: List[Tuple[Dict[str, Any], float]] = []
        for d, z in samples:
            if sample_source(d) == "expert":
                blended.append((d, z))
                continue
            v = float(frozen.distill(d).value)
            blended.append((d, (1.0 - blend) * z + blend * v))
            rows += 1
    meta = {"value_target_blend": blend, "value_target_rows": rows}
    return blended, meta


def search_value_targets(
    samples: SampleSeq,
    enabled: bool,
) -> Optional[Tuple[SampleSeq, Dict[str, Any]]]:
    """Swap self-play rows' value target to the search's root value (#96).

    The search-derived value-target lever: ``ForgeSearchResult.rootValue``
    planar-nexus writes that read as ``rootValue`` (camelCase) in the JSONL
    rows it records; ``root_value`` stays accepted so older local
    constructions keep working.
    (planar-nexus) is the search's own evaluation at each net decision,
    from the deciding seat's point of view -- the same seat convention
    and [-1, 1] scale as the recorded outcome ``z``. With ``enabled``
    each self-play row carrying ``root_value`` trains toward the
    search's read instead of the recorded game outcome (the label the
    value head could not fit under any scheme tried: vc4, deck identity,
    expert mix, the target blend). Expert rows keep real outcomes (the
    Expert AI's moves are not search-scored) and the holdout keeps
    recorded outcomes, so holdout metrics stay comparable across runs.
    Rows without a numeric value under either key fall back to ``z`` and
    are counted. Returns ``(new_samples, meta)``; ``None`` when not
    enabled so the default path stays byte-identical. Runs before
    ``blend_value_targets``, so ``--value-target-blend`` blends toward
    ``V(s)`` on top of the search base: ``(1 - B) * q + B * V(s)``.
    """
    if not enabled:
        return None
    if isinstance(samples, SelfplaySamples):
        values = array.array("d")
        rows = 0
        fallback = 0
        for d, z in samples:
            raw = d.get("root_value")
            if not isinstance(raw, (int, float)):
                raw = d.get("rootValue")
            if sample_source(d) != "expert" and isinstance(raw, (int, float)):
                values.append(float(raw))
                rows += 1
            else:
                values.append(z)
                if sample_source(d) != "expert":
                    fallback += 1
        meta = {
            "value_source": "search",
            "value_search_rows": rows,
            "value_source_fallback": fallback,
        }
        return samples.with_values(values), meta
    swapped: List[Tuple[Dict[str, Any], float]] = []
    rows = 0
    fallback = 0
    for d, z in samples:
        raw = d.get("root_value")
        if not isinstance(raw, (int, float)):
            raw = d.get("rootValue")
        if sample_source(d) != "expert" and isinstance(raw, (int, float)):
            swapped.append((d, float(raw)))
            rows += 1
        else:
            swapped.append((d, z))
            if sample_source(d) != "expert":
                fallback += 1
    meta = {
        "value_source": "search",
        "value_search_rows": rows,
        "value_source_fallback": fallback,
    }
    return swapped, meta


def nstep_value_targets(
    net: ForgePointerNet,
    samples: SampleSeq,
    traj: Sequence[Tuple[int, int]],
    state_lookup: Dict[Tuple[int, int], Dict[str, Any]],
    nstep: int,
) -> Optional[Tuple[List[Tuple[Dict[str, Any], float]], Dict[str, Any]]]:
    """Bootstrap self-play rows' value targets from a later state (#96).

    The trajectory-level value-target lever: the holdout's value-by-turn
    diagnostic says the value head cannot fit the recorded outcome in
    the opening turns because it cannot tell which deck it holds, while
    the same head reads mid-game states several times better. With
    ``nstep > 0`` each self-play row's target becomes the frozen
    starting net's value at the state ``nstep`` recorded decisions
    deeper in the same game, seat-adjusted: ``V(s_{t+N})`` when both
    rows share a seat, ``-V(s_{t+N})`` when seats differ (``V`` reads
    from the deciding seat). No intermediate rewards exist, so with
    gamma 1 the n-step return is exactly that bootstrapped value. Rows
    within ``N`` of the game's end keep ``z`` (nothing deeper to
    bootstrap from), expert rows keep real outcomes, and self-play rows
    whose seat is unknown keep ``z`` and are counted. Bootstrap states
    come from the full buffer, so a state carved into the holdout can
    still serve as a target source; the holdout itself keeps recorded
    outcomes, so holdout metrics stay comparable across runs. Trades
    the outcome's variance for the frozen net's bias, anchored where
    the head can fit. Runs before ``blend_value_targets``, so
    ``--value-target-blend`` blends toward ``V(s)`` on top of the
    n-step base. Do not combine with ``--flush-value-head``: a reset
    value head has nothing to bootstrap from. Returns
    ``(new_samples, meta)``; ``None`` when ``nstep <= 0`` so the
    default path stays byte-identical.
    """
    if nstep <= 0:
        return None
    if len(traj) != len(samples):
        raise ValueError("traj length must match samples")
    frozen = copy.deepcopy(net).eval()
    bootstrapped: List[Tuple[Dict[str, Any], float]] = []
    rows = 0
    terminal = 0
    unknown = 0
    with torch.no_grad():
        for (d, z), (gi, si) in zip(samples, traj):
            if sample_source(d) == "expert":
                bootstrapped.append((d, z))
                continue
            nxt = state_lookup.get((gi, si + nstep))
            seat = d.get("seat")
            if nxt is None or seat is None or nxt.get("seat") is None:
                bootstrapped.append((d, z))
                if nxt is None:
                    terminal += 1
                else:
                    unknown += 1
                continue
            v = float(frozen.distill(nxt).value)
            bootstrapped.append((d, v if seat == nxt.get("seat") else -v))
            rows += 1
    meta = {
        "value_target_nstep": nstep,
        "value_target_rows": rows,
        "value_target_terminal_rows": terminal,
        "value_target_seat_unknown": unknown,
    }
    return bootstrapped, meta


def td_lambda_value_targets(
    net: ForgePointerNet,
    samples: SampleSeq,
    traj: Sequence[Tuple[int, int]],
    state_lookup: Dict[Tuple[int, int], Dict[str, Any]],
    lam: float,
) -> Optional[Tuple[List[Tuple[Dict[str, Any], float]], Dict[str, Any]]]:
    """Blend each self-play row's value target along its trajectory (#96).

    The TD(lam) value-target lever: the fixed single horizon of
    ``--value-target-nstep`` (nst1) and the same-state blend of
    ``--value-target-blend`` (vt1) are the two tested points of the
    trajectory-target family, both negative on gates. The forward view
    spans every horizon at once: with ``0 < lam < 1`` each self-play
    row's target becomes the lambda-weighted average of the frozen
    starting net's seat-adjusted values at every later state of its own
    game, plus the recorded outcome ``z`` re-entering at geometric
    weight ``lam ** m`` where ``m`` is the row's distance to the game's
    final decision:

        G = (1 - lam) * sum_n lam^(n-1) * V_adj(s_{t+n}) + lam^m * z

    ``V`` reads from the deciding seat, so cross-seat states flip sign.
    Late rows stay outcome-anchored (where outcomes are most
    predictable), early rows lean on the net's own smoothed trajectory
    read instead of one arbitrary snapshot: the lower-variance answer
    to the self-play labels the value head cannot fit (vc4). ``lam``
    near 1 recovers recorded outcomes and ``lam`` near 0 one-step
    bootstrapping, so the flag spans the family between the two tested
    points. Expert rows keep real outcomes and the holdout keeps
    recorded outcomes, so holdout metrics stay comparable across runs.
    Rows whose seat or any future seat is unknown keep ``z`` and are
    counted, as do rows with nothing deeper in their game. Each state's
    value is evaluated once (states recur as futures of many rows).
    Runs before ``blend_value_targets``, so ``--value-target-blend``
    blends toward ``V(s)`` on top. Do not combine with
    ``--flush-value-head`` (a reset value head has nothing to bootstrap
    from) or with ``--value-target-nstep`` (both rewrite the same
    targets). Returns ``(new_samples, meta)``; ``None`` when
    ``lam <= 0`` so the default path stays byte-identical.
    """
    if lam <= 0:
        return None
    if lam >= 1.0:
        raise ValueError(
            "--value-td-lambda must be below 1.0: lambda 1 is the recorded"
            " outcome itself, so leave the flag off"
        )
    if len(traj) != len(samples):
        raise ValueError("traj length must match samples")
    game_rows: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
    for (gi, si), row in state_lookup.items():
        game_rows.setdefault(gi, []).append((si, row))
    for grows in game_rows.values():
        grows.sort()
    frozen = copy.deepcopy(net).eval()
    values: Dict[int, float] = {}
    with torch.no_grad():
        for row in state_lookup.values():
            if id(row) in values:
                continue
            values[id(row)] = float(frozen.distill(row).value)
    transformed: List[Tuple[Dict[str, Any], float]] = []
    rows = 0
    terminal = 0
    unknown = 0
    z_weight_sum = 0.0
    for (d, z), (gi, si) in zip(samples, traj):
        if sample_source(d) == "expert":
            transformed.append((d, z))
            continue
        seat = d.get("seat")
        futures = (
            [row for s, row in game_rows.get(gi, ()) if s > si]
            if seat is not None
            else []
        )
        if seat is None or any(f.get("seat") is None for f in futures):
            transformed.append((d, z))
            unknown += 1
            continue
        if not futures:
            transformed.append((d, z))
            terminal += 1
            continue
        target = 0.0
        for n, f in enumerate(futures, start=1):
            v = values[id(f)]
            target += (
                (1.0 - lam) * lam ** (n - 1) * (v if f["seat"] == seat else -v)
            )
        target += lam ** len(futures) * z
        transformed.append((d, target))
        rows += 1
        z_weight_sum += lam ** len(futures)
    meta = {
        "value_td_lambda": lam,
        "value_td_rows": rows,
        "value_td_terminal_rows": terminal,
        "value_td_seat_unknown": unknown,
        "value_td_mean_z_weight": (
            round(z_weight_sum / rows, 5) if rows else 0.0
        ),
    }
    return transformed, meta


HOLDOUT_FRAC = 0.1
"""Default fraction of decisions carved out as a fixed holdout (#96)."""


def carve_holdout_indexed(
    samples: SampleSeq,
    frac: float,
    seed: int,
) -> Tuple[SampleSeq, SampleSeq, List[int]]:
    """``carve_holdout`` that also returns the train pool's flat indices.

    The n-step value-target lever maps each train row back to its
    trajectory position, which only the flat index carries.
    """
    n = int(len(samples) * frac)
    n = min(n, len(samples) // 2) if samples else 0
    rng = random.Random(seed)
    idx = set(rng.sample(range(len(samples)), n)) if n > 0 else set()
    if isinstance(samples, SelfplaySamples):
        hold_idx = array.array("i", sorted(idx))
        train_idx = array.array(
            "i", (i for i in range(len(samples)) if i not in idx)
        )
        return (
            samples.subset(train_idx),
            samples.subset(hold_idx),
            list(train_idx),
        )
    if n <= 0:
        return list(samples), [], list(range(len(samples)))
    return (
        [s for i, s in enumerate(samples) if i not in idx],
        [samples[i] for i in sorted(idx)],
        [i for i in range(len(samples)) if i not in idx],
    )


def carve_holdout(
    samples: SampleSeq,
    frac: float,
    seed: int,
) -> Tuple[SampleSeq, SampleSeq]:
    """Split samples into ``(train, holdout)`` deterministically (#96).

    The holdout is drawn at random with ``seed`` so a run is reproducible,
    and is capped at half the samples so tiny buffers still train.
    """
    train, holdout, _ = carve_holdout_indexed(samples, frac, seed)
    return train, holdout


VALUE_TURN_BUCKETS = ("1-3", "4-8", "9-16", "17+")


def value_turn_bucket(d: Dict[str, Any]) -> str:
    """Turn bucket for the holdout's value-error-by-turn read (#96).

    Deck identity is only weakly visible in a small opening hand; if the
    mixed-deck matchup is noise the value head cannot explain, value error
    should concentrate in the early buckets. Rows without a usable turn
    land in ``unknown``.
    """
    raw = d.get("turn")
    try:
        turn = int(raw) if raw is not None else 0
    except (TypeError, ValueError):
        return "unknown"
    if turn <= 0:
        return "unknown"
    if turn <= 3:
        return "1-3"
    if turn <= 8:
        return "4-8"
    if turn <= 16:
        return "9-16"
    return "17+"


def holdout_loss(
    net: ForgePointerNet,
    samples: Sequence[Tuple[Dict[str, Any], float]],
    batch: int = 64,
    value_coef: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """Mean loss statistics on the holdout with gradients off (#96).

    Same ``distill_loss`` terms as training; the split between a policy
    drop and a value drop is the no-signal versus noise-overfit read.
    Also reports value error bucketed by turn (``value_by_turn``, with
    row counts in ``value_by_turn_n``): the deck-identity read, since a
    mixed-deck matchup is hardest to infer early.
    """
    if not samples:
        return None
    net.eval()
    totals: Dict[str, float] = {}
    vturn: Dict[str, float] = {}
    nturn: Dict[str, int] = {}
    n = 0

    def chunks() -> Iterable[Sequence[Tuple[Dict[str, Any], float]]]:
        if isinstance(samples, SelfplaySamples):
            iterator = iter(samples)
            while True:
                chunk = list(islice(iterator, batch))
                if not chunk:
                    return
                yield chunk
        else:
            for start in range(0, len(samples), batch):
                yield samples[start : start + batch]

    with torch.no_grad():
        for chunk in chunks():
            steps = [net.distill(d) for d, _ in chunk]
            _, stats = distill_loss(steps, [r for _, r in chunk], value_coef)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
            val = torch.stack([s.value for s in steps])
            errs = (val - val.new_tensor([r for _, r in chunk])) ** 2
            for (d, _), err in zip(chunk, errs.tolist()):
                b = value_turn_bucket(d)
                vturn[b] = vturn.get(b, 0.0) + err
                nturn[b] = nturn.get(b, 0) + 1
    net.train()
    out: Dict[str, Any] = {k: round(v / n, 5) for k, v in totals.items()}
    order = (*VALUE_TURN_BUCKETS, "unknown")
    if nturn:
        out["value_by_turn"] = {
            b: round(vturn[b] / nturn[b], 5) for b in order if b in vturn
        }
        out["value_by_turn_n"] = {b: nturn[b] for b in order if b in nturn}
    return out


def save_checkpoint(
    net: ForgePointerNet,
    opt: torch.optim.Optimizer,
    out_dir: Path,
    meta: Dict[str, Any],
) -> Path:
    """Write ``last.pt`` in ``train_forge``'s format (atomic rename)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "last.pt.tmp"
    torch.save(
        {
            "network": net.state_dict(),
            "optimizer": opt.state_dict(),
            "config": {
                "card_dim": net.card_dim,
                "state_dim": net.state_dim,
                "card_schema": net.card_schema,
                **(
                    {"matchup_decks": list(net.matchup_decks)}
                    if net.matchup_decks
                    else {}
                ),
            },
            "meta": meta,
        },
        tmp,
    )
    path = out_dir / "last.pt"
    tmp.replace(path)
    return path


def run(args: argparse.Namespace) -> Dict[str, Any]:
    torch.manual_seed(args.seed)
    materialized = args.value_target_nstep > 0 or args.value_td_lambda > 0
    if materialized:
        # The n-step / TD(lam) levers need every buffered state addressable
        # at once (state_lookup over the whole buffer), so they keep the
        # materialized load path and its full-buffer RAM cost (#96).
        games = load_selfplay(args.data, args.buffer_games)
        samples: Any = flatten(games)
    else:
        corpus = SelfplayCorpus(args.data, args.buffer_games)
        games = None
        samples = SelfplaySamples(corpus)
        print(
            f"SELFCORPUS: games={corpus.games} decisions={len(samples)}"
            f" maxrss={_maxrss_mb()}MB",
            flush=True,
        )
    traj: List[Tuple[int, int]] = []
    state_lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if args.value_target_nstep > 0 or args.value_td_lambda > 0:
        if games is None:
            raise RuntimeError("value-target path requires materialized games")
        for gi, game in enumerate(games):
            for si, decision in enumerate(game["decisions"]):
                traj.append((gi, si))
                state_lookup[(gi, si)] = decision
    train_samples, holdout, train_idx = carve_holdout_indexed(
        samples, args.holdout_frac, args.seed + 1
    )
    searched = search_value_targets(
        train_samples, args.value_source == "search"
    )
    value_source_meta: Dict[str, Any] = {}
    if searched is not None:
        train_samples, value_source_meta = searched
    matchup = matchup_decks_arg(args)
    if args.init is not None:
        net, prev = load_pointer_net(
            str(args.init), matchup_decks=matchup, card_schema=args.schema
        )
        parent_games = int((prev or {}).get("selfplay_games_total", 0))
        if args.flush_value_head:
            reset_value_head(net)
    else:
        net, parent_games = (
            ForgePointerNet(matchup_decks=matchup, card_schema=args.schema),
            0,
        )
    cproj = net.card_mlp[0]
    assert isinstance(cproj, nn.Linear)
    sproj = net.state_mlp[0]
    assert isinstance(sproj, nn.Linear)
    print(
        f"NETSCHEMA: card_schema={net.card_schema}"
        f" card_in={cproj.in_features} state_in={sproj.in_features}",
        flush=True,
    )
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    probe: Optional[OppDeckProbe] = None
    probe_opt: Optional[torch.optim.Optimizer] = None
    if args.opp_deck_weight > 0:
        probe = OppDeckProbe().to(next(net.parameters()).device)
        probe_opt = torch.optim.Adam(probe.parameters(), lr=args.lr)
    if args.value_target_nstep > 0 and args.flush_value_head:
        raise ValueError(
            "--flush-value-head resets the value head the n-step targets"
            " bootstrap from; drop one of the two"
        )
    if args.value_td_lambda > 0 and args.flush_value_head:
        raise ValueError(
            "--flush-value-head resets the value head the TD(lam) targets"
            " bootstrap from; drop one of the two"
        )
    if args.value_td_lambda > 0 and args.value_target_nstep > 0:
        raise ValueError(
            "--value-target-nstep and --value-td-lambda both rewrite the"
            " self-play value targets; set one"
        )
    if args.value_td_refresh < 0:
        raise ValueError(
            "--value-td-refresh must be 0 or a positive epoch count"
        )
    if args.value_td_refresh > 0 and args.value_td_lambda <= 0:
        raise ValueError("--value-td-refresh needs --value-td-lambda")
    if args.value_td_refresh > 0 and args.value_target_blend > 0:
        raise ValueError(
            "--value-td-refresh rebuilds self-play value targets"
            " mid-training; --value-target-blend would have to re-run at"
            " every refresh; set one"
        )
    if args.value_td_refresh > 0 and args.expert_mix_frac > 0:
        raise ValueError(
            "--value-td-refresh rebuilds the self-play sample list"
            " mid-training; --expert-mix-frac inserts rows and would"
            " misalign it; set one"
        )
    if min(args.seat_weight_red, args.seat_weight_green) < 0:
        raise ValueError(
            "--seat-weight-red/--seat-weight-green must be non-negative"
        )
    if args.value_td_refresh > 0 and args.value_source == "search":
        raise ValueError(
            "--value-td-refresh rebuilds targets from recorded outcomes;"
            " --value-source search rewrites them first; set one"
        )
    value_nstep_meta: Dict[str, Any] = {}
    if args.value_target_nstep > 0:
        nstepped = nstep_value_targets(
            net,
            train_samples,
            [traj[i] for i in train_idx],
            state_lookup,
            args.value_target_nstep,
        )
        if nstepped is not None:
            train_samples, value_nstep_meta = nstepped
    value_td_meta: Dict[str, Any] = {}
    td_base: Optional[SampleSeq] = None
    if args.value_td_lambda > 0:
        td_base = train_samples
        td = td_lambda_value_targets(
            net,
            train_samples,
            [traj[i] for i in train_idx],
            state_lookup,
            args.value_td_lambda,
        )
        if td is not None:
            train_samples, value_td_meta = td
    weights: Optional[List[float]] = None
    if args.kl_weighted:
        weights = kl_weights(net, train_samples, eps=args.kl_eps)
    train_samples, mix_fill, mix_meta = mix_expert_rows(
        train_samples, args.expert_mix_frac
    )
    if mix_fill:
        base = (
            weights
            if weights is not None
            else [1.0] * (len(train_samples) - len(mix_fill))
        )
        weights = base + [base[i] for i in mix_fill]
    weights = apply_expert_weight(
        weights, train_samples, args.expert_policy_weight
    )
    weights = apply_seat_weight(
        weights, train_samples, args.seat_weight_red, args.seat_weight_green
    )
    blended = blend_value_targets(net, train_samples, args.value_target_blend)
    value_blend_meta: Dict[str, Any] = {}
    if blended is not None:
        train_samples, value_blend_meta = blended
    t0 = time.time()
    history: List[Dict[str, Any]] = []
    value_td_refreshes = 0
    value_td_drifts: List[float] = []
    stats: Dict[str, float] = {}
    epochs_left = args.epochs
    while epochs_left > 0:
        seg = (
            min(args.value_td_refresh, epochs_left)
            if args.value_td_refresh > 0
            else epochs_left
        )
        if args.value_td_refresh > 0 and epochs_left < args.epochs:
            rebuild_base = td_base if td_base is not None else train_samples
            refreshed = td_lambda_value_targets(
                net,
                rebuild_base,
                [traj[i] for i in train_idx],
                state_lookup,
                args.value_td_lambda,
            )
            if refreshed is not None:
                new_samples, _ = refreshed
                diffs = [
                    abs(nt - ot)
                    for (nd, nt), (_od, ot) in zip(new_samples, train_samples)
                    if sample_source(nd) != "expert"
                ]
                if diffs:
                    value_td_drifts.append(round(sum(diffs) / len(diffs), 5))
                train_samples = new_samples
                value_td_refreshes += 1
        stats = train_epochs(
            net,
            opt,
            train_samples,
            epochs=seg,
            batch=args.batch,
            value_coef=args.value_coef,
            seed=args.seed + (args.epochs - epochs_left),
            log=history,
            weights=weights,
            probe=probe,
            probe_opt=probe_opt,
            opp_deck_weight=args.opp_deck_weight,
            stream_block=args.stream_block,
        )
        epochs_left -= seg
    value_td_online_meta: Dict[str, Any] = {}
    if args.value_td_refresh > 0:
        value_td_online_meta = {
            "value_td_refresh": args.value_td_refresh,
            "value_td_refreshes": value_td_refreshes,
            "value_td_drifts": value_td_drifts,
        }
    meta: Dict[str, Any] = {
        "phase": "selfplay",
        "init": str(args.init) if args.init is not None else None,
        "buffer_games": (len(games) if games is not None else corpus.games),
        "decisions": len(samples),
        "selfplay_games_total": parent_games
        + (len(games) if games is not None else corpus.games),
        "stream_mode": not materialized,
        "stream_block": args.stream_block if not materialized else None,
        "epochs": args.epochs,
        "holdout_frac": args.holdout_frac,
        "holdout_examples": len(holdout),
        "kl_weighted": args.kl_weighted,
        "kl_eps": args.kl_eps if args.kl_weighted else None,
        "expert_policy_weight": args.expert_policy_weight,
        "seat_weight_red": args.seat_weight_red,
        "seat_weight_green": args.seat_weight_green,
        **mix_meta,
        **value_source_meta,
        **value_nstep_meta,
        **value_td_meta,
        **value_blend_meta,
        **value_td_online_meta,
        "expert_samples": (
            sum(train_samples.expert_flags())
            if isinstance(train_samples, SelfplaySamples)
            else sum(
                1 for d, _ in train_samples if sample_source(d) == "expert"
            )
        ),
        "secs": round(time.time() - t0, 1),
        "history": history,
        **{f"final_{k}": round(v, 5) for k, v in stats.items()},
    }
    expert_holdout = (
        holdout.filter_expert()
        if isinstance(holdout, SelfplaySamples)
        else [s for s in holdout if sample_source(s[0]) == "expert"]
    )
    imitation: Optional[Dict[str, Any]] = None
    if args.imitation_epochs > 0:
        expert_train = (
            train_samples.filter_expert()
            if isinstance(train_samples, SelfplaySamples)
            else [
                (d, r)
                for d, r in train_samples
                if sample_source(d) == "expert"
            ]
        )
        if not expert_train:
            imitation = {
                "epochs": args.imitation_epochs,
                "skipped": "no expert rows",
            }
        else:
            imitation = {
                "epochs": args.imitation_epochs,
                "samples": len(expert_train),
            }
            if expert_holdout:
                imitation["holdout_expert_pre"] = holdout_loss(
                    net,
                    expert_holdout,
                    batch=args.batch,
                    value_coef=args.value_coef,
                )
            imitation["lr_scale"] = args.imitation_lr_scale
            base_lr = opt.param_groups[0]["lr"]
            if args.imitation_lr_scale != 1.0:
                for group in opt.param_groups:
                    group["lr"] = base_lr * args.imitation_lr_scale
            im_history: List[Dict[str, Any]] = []
            im_stats = train_epochs(
                net,
                opt,
                expert_train,
                epochs=args.imitation_epochs,
                batch=args.batch,
                value_coef=args.value_coef,
                seed=args.seed + 9000,
                log=im_history,
                probe=probe,
                probe_opt=probe_opt,
                opp_deck_weight=args.opp_deck_weight,
                stream_block=args.stream_block,
            )
            if args.imitation_lr_scale != 1.0:
                for group in opt.param_groups:
                    group["lr"] = base_lr
            imitation["history"] = im_history
            imitation.update(
                {f"final_{k}": round(v, 5) for k, v in im_stats.items()}
            )
        meta["imitation"] = imitation
    holdout_stats = holdout_loss(
        net, holdout, batch=args.batch, value_coef=args.value_coef
    )
    if holdout_stats is not None:
        meta["holdout"] = holdout_stats
    if expert_holdout:
        meta["holdout_expert"] = holdout_loss(
            net,
            expert_holdout,
            batch=args.batch,
            value_coef=args.value_coef,
        )
    if net.matchup_decks:
        meta["matchup_decks"] = list(net.matchup_decks)
        meta["matchup_value_heads"] = len(net.matchup_value_heads)
    if probe is not None:
        meta["opp_deck_weight"] = args.opp_deck_weight
        meta["opp_deck_probe_holdout"] = opp_deck_eval(
            probe,
            (
                holdout.decisions()
                if isinstance(holdout, SelfplaySamples)
                else [d for d, _ in holdout]
            ),
        )
    if not materialized:
        corpus.close()
    save_checkpoint(net, opt, args.out, meta)
    if args.onnx:
        from manamind.models.forge_pointer_onnx import export

        meta["onnx"] = str(export(net, args.out))
    (args.out / "selfplay_train.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="self-play JSONL(.gz) files or directories",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None, help="start from .pt")
    ap.add_argument(
        "--schema",
        type=int,
        default=CARD_SCHEMA,
        choices=(3, 4, 5, 6),
        help="card-feature schema to pack and build the net at; the loop "
        "passes its recipe's value so a pinned-schema chain trains at its "
        "recipe schema instead of the repo's current one",
    )
    ap.add_argument("--buffer-games", type=int, default=BUFFER_GAMES)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-coef", type=float, default=1.0)
    ap.add_argument(
        "--value-target-blend",
        type=float,
        default=0.0,
        help=(
            "blend self-play value targets with a frozen copy of the "
            "round's starting net (0 = recorded outcomes, the default); "
            "expert rows and the holdout keep recorded outcomes"
        ),
    )
    ap.add_argument(
        "--value-source",
        choices=("outcome", "search"),
        default="outcome",
        help=(
            "self-play value-target source (manamind#96): 'outcome' keeps "
            "the recorded game result, 'search' trains self-play rows "
            "toward the search's recorded root evaluation (root_value, "
            "the deciding seat's point of view, same [-1, 1] scale); rows "
            "without root_value fall back to the outcome and are counted; "
            "expert rows and the holdout keep recorded outcomes"
        ),
    )
    ap.add_argument(
        "--value-target-nstep",
        type=int,
        default=0,
        help=(
            "bootstrap self-play value targets from the frozen starting "
            "net's value N recorded decisions deeper in the same game, "
            "seat-adjusted (0 = recorded outcomes, the default); rows "
            "within N of the end, expert rows, and the holdout keep "
            "recorded outcomes"
        ),
    )
    ap.add_argument(
        "--value-td-lambda",
        type=float,
        default=0.0,
        help=(
            "TD(lam) self-play value targets: each row trains toward the "
            "lambda-weighted forward-view return over the frozen starting "
            "net's seat-adjusted values along its own trajectory, with the "
            "recorded outcome re-entering at weight lambda ** (decisions "
            "left in the game) (0 = recorded outcomes, the default); "
            "expert rows and the holdout keep recorded outcomes"
        ),
    )
    ap.add_argument(
        "--value-td-refresh",
        type=int,
        default=0,
        help=(
            "rebuild the TD(lam) self-play value targets against the net"
            " as it trains: every N epochs, recompute values with a frozen"
            " copy of the current net and rebuild from the recorded"
            " outcomes (0 = the round's starting net, the default); needs"
            " --value-td-lambda; exclusive with --value-target-blend,"
            " --expert-mix-frac and --value-source search"
        ),
    )
    ap.add_argument(
        "--holdout-frac",
        type=float,
        default=HOLDOUT_FRAC,
        help="fraction of decisions held out of training and evaluated "
        "afterward (0 disables; #96 diagnosis)",
    )
    ap.add_argument(
        "--kl-weighted",
        action="store_true",
        help="resample each epoch by the target-vs-prior audit metric so "
        "the disagreement tail drives the policy (#96)",
    )
    ap.add_argument(
        "--kl-eps",
        type=float,
        default=0.01,
        help="eps floor in the KL weighting (with --kl-weighted)",
    )
    ap.add_argument(
        "--seat-weight-red",
        type=float,
        default=1.0,
        help="training-weight multiplier for red-deck ('deck'=='red') rows "
        "(per-seat weighting, manamind#96); 1.0 disables",
    )
    ap.add_argument(
        "--seat-weight-green",
        type=float,
        default=1.0,
        help="training-weight multiplier for green-deck ('deck'=='green') "
        "rows (per-seat weighting, manamind#96); 1.0 disables",
    )
    ap.add_argument(
        "--expert-policy-weight",
        type=float,
        default=1.0,
        help="policy-loss weight multiplier for source=='expert' decisions "
        "(expert-decision recording, manamind#96); 1.0 disables",
    )
    ap.add_argument(
        "--expert-mix-frac",
        type=float,
        default=0.0,
        help="replay expert-source rows up to this share of the train "
        "pool (buffer mixing, manamind#96); 0 disables",
    )
    ap.add_argument(
        "--imitation-epochs",
        type=int,
        default=0,
        help="after the main phase, run N extra epochs on expert-source "
        "rows only (dedicated imitation pass, manamind#96); 0 disables",
    )
    ap.add_argument(
        "--imitation-lr-scale",
        type=float,
        default=1.0,
        help="learning-rate multiplier for the imitation phase "
        "(manamind#96); 1.0 uses the main phase's lr unchanged",
    )
    ap.add_argument(
        "--flush-value-head",
        action="store_true",
        help="re-initialize the value head after loading --init",
    )
    ap.add_argument(
        "--opp-deck-weight",
        type=float,
        default=1.0,
        help=(
            "Opponent-deck probe weight (manamind #44); the probe is a"
            " standalone history-only diagnostic head with its own"
            " optimizer, so 0 disables it and any positive value leaves"
            " the base training unchanged."
        ),
    )
    ap.add_argument(
        "--stream-block",
        type=int,
        default=STREAM_BLOCK,
        help=(
            "streaming mode: max decisions held parsed per training block"
            " (the full buffer is still trained every epoch; blocks only"
            " bound RAM, #96)"
        ),
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--matchup-decks",
        default="",
        help="comma-separated deck names for per-matchup value heads"
        " (#96 deck identity v2); empty keeps the shared value head",
    )
    ap.add_argument(
        "--onnx", action="store_true", help="also export forge_pointer.onnx"
    )
    return ap


def enable_faulthandler() -> None:
    """Dump the Python stack to stderr on a fatal signal (SIGSEGV, etc.).

    Under pytest's captured stdio ``fileno`` fails, so anything that is
    not a real console keeps the process quiet instead.
    """
    try:
        faulthandler.enable()
    except (AttributeError, OSError, ValueError):
        pass


def main(argv: Optional[Sequence[str]] = None) -> None:
    enable_faulthandler()
    meta = run(build_parser().parse_args(argv))
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}))


if __name__ == "__main__":
    main()
