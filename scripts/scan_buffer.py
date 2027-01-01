"""Read-only scan of a self-play replay buffer for malformed records (#96).

Manual diagnostic for .github/workflows/buffer-scan.yml. Walks every game
once, checks the shapes the training encode path touches, and replays
``card_features`` over cards so a malformed record surfaces as a named
file/line/position instead of an interpreter-level failure in the middle
of a multi-hour train. Writes nothing outside stdout; the workflow
captures stdout into ``results/``.

Coverage: every buffer file gets shape checks on the five board lists;
the newest two files (the freshest round's games, never trained before)
and every pi-missing decision anywhere get a full ``card_features``
replay, since ``distill`` encodes a decision's state before its pi check
while ``kl_weights``' audit skips pi-less decisions.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

CARD_LIST_KEYS = (
    "battlefield",
    "opp_battlefield",
    "hand",
    "graveyard",
    "opp_graveyard",
)
MAX_FINDINGS = 200
MAX_RAW_LINES = 3


def _open(path: Path) -> Any:
    if path.name.endswith(".gz"):
        return gzip.open(path, "rb")
    return path.open("rb")


def _buffer_files(buffer_dir: Path) -> List[Tuple[str, Path]]:
    """One entry per game file, newest first, plain sibling over its .gz."""
    plains = {p.name: p for p in buffer_dir.glob("*.jsonl")}
    chosen: List[Tuple[str, float, Path]] = []
    for path in sorted(buffer_dir.glob("*.jsonl*")):
        if path.name.endswith(".tmp"):
            continue
        if path.name.endswith(".gz"):
            if path.with_suffix("").name in plains:
                continue
            chosen.append((path.name, path.stat().st_mtime, path))
        else:
            chosen.append((path.name, path.stat().st_mtime, path))
    chosen.sort(key=lambda t: (-t[1], t[0]))
    return [(name, path) for name, _, path in chosen]


def main() -> int:
    run = os.environ.get("SCAN_RUN", "selfplay_rg2614_wide2")
    buffer_dir = Path.home() / "manamind-runs" / run / "buffer"
    budget_s = float(os.environ.get("SCAN_BUDGET_S", "900"))
    t0 = time.time()
    print(f"SCAN buffer={buffer_dir} budget={budget_s:.0f}s", flush=True)

    replay_fn: Optional[Callable[[Dict[str, Any]], Any]] = None
    try:
        src = Path(__file__).resolve().parents[1] / "src"
        sys.path.insert(0, str(src))
        from manamind.models.forge_pointer import card_features

        replay_fn = card_features
        print("card_features replay: on (repo checkout)", flush=True)
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(
            f"card_features replay: OFF ({type(exc).__name__}: {exc})",
            flush=True,
        )

    if not buffer_dir.is_dir():
        print(f"FATAL: no buffer dir at {buffer_dir}", flush=True)
        return 1
    files = _buffer_files(buffer_dir)
    rows_fn = None
    try:
        from buffer_rows import rows_pass as rows_fn
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"rows pass: OFF ({type(exc).__name__}: {exc})", flush=True)
    if rows_fn is not None:
        try:
            used = rows_fn(buffer_dir, files, t0, budget_s)
            budget_s = max(60.0, budget_s - used)
        except Exception as exc:  # pragma: no cover - diagnostic path
            print(f"rows pass failed: {type(exc).__name__}: {exc}", flush=True)
        deadline = t0 + budget_s
    print(f"files={len(files)} (newest first):", flush=True)
    for name, path in files:
        st = path.stat()
        mtime = time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime))
        print(
            f"  {name} {st.st_size // 1024}KB mtime={mtime}",
            flush=True,
        )

    findings: List[str] = []
    raw_lines: List[str] = []
    totals = {
        "files": 0,
        "games": 0,
        "decisions": 0,
        "pi_missing": 0,
        "findings": 0,
    }
    partial = False

    def finding(msg: str) -> None:
        totals["findings"] += 1
        if len(findings) < MAX_FINDINGS:
            findings.append(f"FINDING[{totals['findings']}]: {msg}")

    def keep_raw(line: bytes) -> None:
        if len(raw_lines) < MAX_RAW_LINES:
            text = line.decode("utf-8", "replace").strip()
            raw_lines.append(f"RAW: {text[:4000]}")

    deadline = t0 + budget_s
    for name, path in files:
        stats = {"games": 0, "decisions": 0, "pi_missing": 0, "findings": 0}
        # Full card_features replay on the two newest files (the freshest
        # round's games have never been through a training pass); older
        # files replay only pi-missing decisions, which distill decodes
        # but kl_weights' audit skips.
        full = totals["files"] < 2
        try:
            with _open(path) as fh:
                line_no = 0
                for raw in fh:
                    if time.time() > deadline:
                        raise TimeoutError
                    if not raw.strip():
                        continue
                    line_no += 1
                    stats["games"] += 1
                    totals["games"] += 1
                    try:
                        rec = json.loads(raw)
                    except Exception as exc:
                        finding(
                            f"{name} line {line_no}: json parse failed:"
                            f" {exc} head={raw[:120]!r}"
                        )
                        keep_raw(raw)
                        continue
                    decisions = rec.get("decisions")
                    returns = rec.get("returns")
                    if (
                        not isinstance(decisions, list)
                        or not isinstance(returns, list)
                        or len(decisions) != len(returns)
                    ):
                        finding(
                            f"{name} line {line_no}: decisions/returns"
                            f" malformed ({type(decisions).__name__}/"
                            f"{type(returns).__name__})"
                        )
                        keep_raw(raw)
                        continue
                    for pos, d in enumerate(decisions):
                        stats["decisions"] += 1
                        totals["decisions"] += 1
                        if not isinstance(d, dict):
                            finding(
                                f"{name} line {line_no} pos #{pos}:"
                                f" decision is {type(d).__name__}:"
                                f" {str(d)[:120]!r}"
                            )
                            continue
                        pi = d.get("pi")
                        if pi is None:
                            stats["pi_missing"] += 1
                            totals["pi_missing"] += 1
                        replay_row = full or pi is None
                        for key in CARD_LIST_KEYS:
                            cards = d.get(key)
                            if cards is None:
                                continue
                            if not isinstance(cards, list):
                                finding(
                                    f"{name} line {line_no} pos #{pos}:"
                                    f" {key} is {type(cards).__name__},"
                                    f" not a list: {str(cards)[:120]!r}"
                                )
                                continue
                            for ci, card in enumerate(cards):
                                if key in ("graveyard", "opp_graveyard") and isinstance(
                                    card, str
                                ):
                                    continue
                                if not isinstance(card, dict):
                                    finding(
                                        f"{name} line {line_no} pos"
                                        f" #{pos} {key}[{ci}]:"
                                        f" {type(card).__name__},"
                                        f" not a card dict:"
                                        f" {str(card)[:160]!r}"
                                    )
                                    continue
                                if replay_fn is not None and replay_row:
                                    try:
                                        replay_fn(card)
                                    except Exception as exc:
                                        finding(
                                            f"{name} line {line_no} pos"
                                            f" #{pos} {key}[{ci}]:"
                                            f" card_features raised"
                                            f" {type(exc).__name__}: {exc}"
                                            f" card={str(card)[:200]!r}"
                                        )
                    if stats["games"] % 2000 == 0:
                        print(
                            f"  .. {name} {stats['games']} games"
                            f" {time.time() - t0:.0f}s",
                            flush=True,
                        )
        except TimeoutError:
            partial = True
            print(f"TIME BUDGET: stopped inside {name}", flush=True)
        except Exception as exc:
            finding(f"{name}: scanner failed {type(exc).__name__}: {exc}")
        stats["findings"] = 0  # findings are counted globally, not per file
        totals["files"] += 1
        print(
            f"FILE {name}: games={stats['games']}"
            f" decisions={stats['decisions']}"
            f" pi_missing={stats['pi_missing']}",
            flush=True,
        )
        if partial:
            break

    print(
        f"TOTALS: files={totals['files']} games={totals['games']}"
        f" decisions={totals['decisions']}"
        f" pi_missing={totals['pi_missing']}"
        f" findings={totals['findings']}{' PARTIAL' if partial else ''}",
        flush=True,
    )
    for msg in findings:
        print(msg, flush=True)
    for raw in raw_lines:
        print(raw, flush=True)
    if not findings:
        print("NO FINDINGS: every scanned record is well formed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
