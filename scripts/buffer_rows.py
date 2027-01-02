"""Read-only rows aggregation for scan_buffer.py's diagnostic pass (#96).

Called by scan_buffer.py before its malformed-record walk. For a diagnostic
file set (env ``ROWS_FILES``, fnmatch patterns over the buffer dir) it
aggregates per-file row structure: decision sources, seats, returns
distribution, per-seat return-sign consistency, card field presence, plus
condensed sample games, the first expert-source and net-source decision
per file, a per-game ``winner``-vs-returns cross-check (the sign check
cannot see a seat-inverted or game-shuffled winner), per-source
rootValue/opp_history presence, and a 4-feature logistic probe of the
return per source bucket (targets-vs-states learnability). Writes
``results/rows_dump.json`` and returns the seconds
consumed so the malformed-record walk can keep the rest of the budget.
"""

from __future__ import annotations

import fnmatch
import gzip
import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CARD_LIST_KEYS = (
    "battlefield",
    "opp_battlefield",
    "hand",
    "graveyard",
    "opp_graveyard",
)
CARD_FIELDS = (
    "power",
    "toughness",
    "p1p1",
    "m1m1",
    "atk",
    "blk",
    "blockcnt",
    "cnt",
    "kw",
    "dmg",
    "name",
)
DEFAULT_ROWS_FILES = "round_0000*,round_0001*,round_0002*,*_expert*"


def _open(path: Path) -> Any:
    if path.name.endswith(".gz"):
        return gzip.open(path, "rb")
    return path.open("rb")


def _sign(value: Any) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return 1 if value > 0 else (-1 if value < 0 else 0)
    return 0


def _consistent(seat_rets: Dict[str, List[Any]]) -> Optional[bool]:
    """True when each seat's returns share one sign and the seats differ.

    ``None`` when fewer than two seats carry a nonzero return.
    """
    seats = [s for s, rs in seat_rets.items() if any(_sign(r) for r in rs)]
    if len(seats) < 2:
        return None
    signs: Dict[str, int] = {}
    for seat in seats:
        sigs = {_sign(r) for r in seat_rets[seat]}
        sigs.discard(0)
        if len(sigs) > 1:
            return False
        if sigs:
            signs[seat] = sigs.pop()
    return len(set(signs.values())) == 2



def _probe_features(d: Any) -> Optional[List[float]]:
    """Four handcrafted state features for the return-probe (#96).

    Life differential (the strongest outcome carrier), normalized turn,
    battlefield power differential and hand size, all from the decision's
    player-visible view. ``None`` when the view lacks a usable life pair.
    """
    if not isinstance(d, dict):
        return None
    life = d.get("life")
    if not (isinstance(life, (list, tuple)) and len(life) >= 2):
        return None
    try:
        l0, l1 = float(life[0]), float(life[1])
    except (TypeError, ValueError):
        return None

    def _power(key: str) -> float:
        total = 0.0
        for c in d.get(key) or []:
            if isinstance(c, dict):
                pw = c.get("power")
                if isinstance(pw, (int, float)) and not isinstance(pw, bool):
                    total += float(pw)
        return total

    turn = d.get("turn")
    try:
        turn_f = float(turn) if turn is not None else 0.0
    except (TypeError, ValueError):
        turn_f = 0.0
    hand = d.get("hand")
    return [
        (l0 - l1) / 20.0,
        min(max(turn_f, 0.0), 40.0) / 40.0,
        (_power("battlefield") - _power("opp_battlefield")) / 20.0,
        (len(hand) if isinstance(hand, list) else 0.0) / 7.0,
    ]


def _fit_probe(rows: List[Tuple[List[float], int]]) -> Optional[Dict[str, Any]]:
    """Sign-accuracy of a tiny logistic probe fit on half, tested on half.

    A near-0.5 accuracy on rows whose game outcomes are real means the
    recorded returns do not follow from the recorded states; a high one
    means the (state, return) pairs are mutually consistent. Returns
    ``None`` when the bucket is too small or single-class to probe.
    """
    usable = [(x, y) for x, y in rows if y != 0]
    if len(usable) < 400:
        return None
    labels = {y for _, y in usable}
    if len(labels) < 2:
        return None
    import math
    import random as _random

    mean = [0.0] * len(usable[0][0])
    for x, _ in usable:
        for j, v in enumerate(x):
            mean[j] += v
    mean = [m / len(usable) for m in mean]
    std = [0.0] * len(mean)
    for x, _ in usable:
        for j, v in enumerate(x):
            std[j] += (v - mean[j]) ** 2
    std = [max(1e-6, math.sqrt(s / len(usable))) for s in std]

    def scaled(x: List[float]) -> List[float]:
        return [(v - m) / s for v, m, s in zip(x, mean, std)]

    data = [(scaled(x), y) for x, y in usable]
    _random.Random(7).shuffle(data)
    half = len(data) // 2
    train, test = data[:half], data[half:]
    if len(train) > 20000:
        train = train[:20000]
    w = [0.0] * len(data[0][0])
    b = 0.0
    lr = 0.5
    for _ in range(250):
        gw = [0.0] * len(w)
        gb = 0.0
        for x, y in train:
            z = b + sum(wi * xi for wi, xi in zip(w, x))
            p = 1.0 / (1.0 + math.exp(-z)) if z > -30 else (0.0 if z <= -30 else 1.0)
            g = (p - (1.0 if y > 0 else 0.0)) * 0.002
            for j, xi in enumerate(x):
                gw[j] += g * xi
            gb += g
        for j in range(len(w)):
            w[j] -= lr * (gw[j] / len(train) + 1e-4 * w[j])
        b -= lr * gb / len(train)
    correct = sum(
        1 for x, y in test if ((b + sum(wi * xi for wi, xi in zip(w, x))) > 0) == (y > 0)
    )
    majority = max(sum(1 for _, y in test if y > 0), len(test) - sum(1 for _, y in test if y > 0))
    return {
        "n": len(usable),
        "acc": round(correct / max(1, len(test)), 4),
        "majority": round(majority / max(1, len(test)), 4),
    }


def _winner_check(rec: Dict[str, Any], seat_rets: Dict[str, List[Any]]) -> Optional[bool]:
    """Cross-check the game's ``winner`` against each seat's return signs.

    True when every seat with a nonzero return carries the sign the
    winner implies (+1 for the winner's seat, -1 for the other, all-zero
    on a draw), False on any mismatch, ``None`` when no usable winner.
    The per-seat sign check cannot see a seat-inverted or game-shuffled
    winner; this can.
    """
    w = rec.get("winner")
    if not isinstance(w, (int, float)) or isinstance(w, bool):
        return None
    wi = int(w)
    if wi not in (0, 1, -1):
        return None
    ok = True
    seen = False
    for seat, rs in seat_rets.items():
        try:
            si = int(float(seat))
        except (TypeError, ValueError):
            continue
        sigs = {_sign(r) for r in rs}
        sigs.discard(0)
        if not sigs:
            continue
        seen = True
        expected = 0 if wi == -1 else (1 if si == wi else -1)
        if sigs != {expected}:
            ok = False
    return ok if seen else None

def _condense_decision(d: Any, ret: Any) -> Dict[str, Any]:
    if not isinstance(d, dict):
        return {"type": type(d).__name__, "ret": ret}
    sizes: Dict[str, Any] = {}
    for key in CARD_LIST_KEYS:
        v = d.get(key)
        sizes[key] = len(v) if isinstance(v, list) else None
    return {
        "source": d.get("source"),
        "seat": d.get("seat"),
        "turn": d.get("turn"),
        "ret": ret,
        "root_value": d.get("root_value", d.get("rootValue")),
        "card_sizes": sizes,
        "keys": sorted(d.keys())[:40],
    }


def _card_stats(decisions: List[Any], stats: Dict[str, Any]) -> None:
    for d in decisions:
        if not isinstance(d, dict):
            continue
        for key in CARD_LIST_KEYS:
            for card in d.get(key) or []:
                if not isinstance(card, dict):
                    continue
                for field in CARD_FIELDS:
                    ent = stats.setdefault(
                        field,
                        {"present": 0, "absent": 0, "min": None, "max": None, "nonnum": 0},
                    )
                    if field in card and card[field] is not None:
                        ent["present"] += 1
                        v = card[field]
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            ent["min"] = v if ent["min"] is None else min(ent["min"], v)
                            ent["max"] = v if ent["max"] is None else max(ent["max"], v)
                        else:
                            ent["nonnum"] += 1
                    else:
                        ent["absent"] += 1


def rows_pass(
    buffer_dir: Path,
    files: List[Tuple[str, Path]],
    t0: float,
    budget_s: float,
) -> float:
    """Aggregate the diagnostic file set; return seconds consumed."""
    patterns = [
        p.strip() for p in os.environ.get("ROWS_FILES", DEFAULT_ROWS_FILES).split(",") if p.strip()
    ]
    rows_games = max(2, int(os.environ.get("ROWS_GAMES", "8")))
    deadline = t0 + 0.55 * budget_s
    out_path = Path("results") / "rows_dump.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chosen = [
        (name, path)
        for name, path in sorted(files)
        if any(fnmatch.fnmatch(name, q) for q in patterns)
    ]
    # Expert-anchor files first: they are the diagnostic target and the
    # plain-jsonl self-play files are ~1.5 GB each, so the sub-budget must
    # not be spent on them before the expert rows are aggregated.
    chosen.sort(key=lambda t: (0 if "_expert" in t[0] else 1, t[0]))
    print(
        f"ROWS files={patterns or 'ALL'} selected={[n for n, _ in chosen]}"
        f" sub_budget={0.4 * budget_s:.0f}s",
        flush=True,
    )
    if not chosen:
        print("ROWS: no files matched; nothing dumped", flush=True)
        return time.time() - t0

    dump: Dict[str, Any] = {
        "run": os.environ.get("SCAN_RUN", ""),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "patterns": patterns,
        "files": {},
    }
    for name, path in chosen:
        agg: Dict[str, Any] = {
            "size_kb": path.stat().st_size // 1024,
            "games": 0,
            "decisions": 0,
            "parse_errors": 0,
            "parse_heads": [],
            "source_counts": {},
            "seat_counts": {},
            "ret_min": None,
            "ret_max": None,
            "root_value_present": 0,
            "games_with_both_seats": 0,
            "games_sign_consistent": 0,
            "card_fields": {},
            "games_with_winner": 0,
            "games_winner_ok": 0,
            "games_winner_bad": 0,
            "expert_games_winner_ok": 0,
            "expert_games_winner_bad": 0,
            "probe_rows": {},
            "rootv_counts": {},
            "opp_hist_counts": {},
        }
        head_games: List[Dict[str, Any]] = []
        tail_games: deque = deque(maxlen=rows_games // 2)
        agg_full: List[Dict[str, Any]] = []
        captured: set = set()
        ret_values: set = set()
        opp_hist_samples: Dict[str, str] = {}
        try:
            with _open(path) as fh:
                for raw in fh:
                    if time.time() > deadline:
                        agg["partial"] = True
                        print(f"ROWS TIME BUDGET: stopped inside {name}", flush=True)
                        break
                    if not raw.strip():
                        continue
                    try:
                        rec = json.loads(raw)
                    except Exception as exc:
                        agg["parse_errors"] += 1
                        if len(agg["parse_heads"]) < 3:
                            agg["parse_heads"].append(
                                f"line {agg['games'] + 1}: {exc} head={raw[:200]!r}"
                            )
                        continue
                    if not isinstance(rec, dict):
                        agg["parse_errors"] += 1
                        continue
                    agg["games"] += 1
                    if agg["games"] == 1:
                        agg["game_keys"] = sorted(rec.keys())[:30]
                    decisions = rec.get("decisions") or []
                    returns = rec.get("returns") or []
                    seat_rets: Dict[str, List[Any]] = {}
                    game_has_expert = False
                    for i, d in enumerate(decisions):
                        if not isinstance(d, dict):
                            continue
                        agg["decisions"] += 1
                        src = str(d.get("source", "net"))
                        if src == "expert":
                            game_has_expert = True
                        agg["source_counts"][src] = agg["source_counts"].get(src, 0) + 1
                        seat = str(d.get("seat"))
                        per_src = agg["seat_counts"].setdefault(src, {})
                        per_src[seat] = per_src.get(seat, 0) + 1
                        r = returns[i] if i < len(returns) else None
                        if isinstance(r, (int, float)) and not isinstance(r, bool):
                            if agg["ret_min"] is None or r < agg["ret_min"]:
                                agg["ret_min"] = r
                            if agg["ret_max"] is None or r > agg["ret_max"]:
                                agg["ret_max"] = r
                            if len(ret_values) < 40:
                                ret_values.add(round(float(r), 4))
                        if d.get("root_value") is not None or d.get("rootValue") is not None:
                            agg["root_value_present"] += 1
                            agg["rootv_counts"][src] = agg["rootv_counts"].get(src, 0) + 1
                        if d.get("opp_history") is not None:
                            agg["opp_hist_counts"][src] = agg["opp_hist_counts"].get(src, 0) + 1
                            if src not in opp_hist_samples:
                                try:
                                    opp_hist_samples[src] = json.dumps(
                                        d.get("opp_history")
                                    )[:400]
                                except (TypeError, ValueError):
                                    opp_hist_samples[src] = "unserializable"
                        feats = _probe_features(d)
                        if feats is not None and isinstance(r, (int, float)) and not isinstance(r, bool):
                            bucket = agg["probe_rows"].setdefault(src, [])
                            if len(bucket) < 120000:
                                bucket.append((feats, _sign(r)))
                        seat_rets.setdefault(seat, []).append(r)
                        if src not in captured and len(agg_full) < 2:
                            captured.add(src)
                            pruned = dict(d)
                            for key in CARD_LIST_KEYS:
                                v = pruned.get(key)
                                if isinstance(v, list) and len(v) > 8:
                                    pruned[key] = v[:8]
                            agg_full.append(
                                {"source": src, "line": agg["games"], "pos": i, "decision": pruned}
                            )
                    verdict = _consistent(seat_rets)
                    if verdict is not None:
                        agg["games_with_both_seats"] += 1
                        if verdict:
                            agg["games_sign_consistent"] += 1
                    wcheck = _winner_check(rec, seat_rets)
                    if wcheck is not None:
                        agg["games_with_winner"] += 1
                        if wcheck:
                            agg["games_winner_ok"] += 1
                            if game_has_expert:
                                agg["expert_games_winner_ok"] += 1
                        else:
                            agg["games_winner_bad"] += 1
                            if game_has_expert:
                                agg["expert_games_winner_bad"] += 1
                    n = len(decisions)
                    idxs = sorted(set(list(range(min(3, n))) + ([n - 1] if n > 3 else [])))
                    condensed = {
                        "line": agg["games"],
                        "n_decisions": n,
                        "n_returns": len(returns) if isinstance(returns, list) else None,
                        "returns": returns[:60] if isinstance(returns, list) else returns,
                        "decisions": [
                            _condense_decision(
                                decisions[i], returns[i] if i < len(returns) else None
                            )
                            for i in idxs
                        ],
                    }
                    if len(head_games) < rows_games // 2:
                        head_games.append(condensed)
                        _card_stats(decisions, agg["card_fields"])
                    tail_games.append(condensed)
                    if condensed not in head_games:
                        _card_stats(decisions, agg["card_fields"])
        except Exception as exc:
            agg["scanner_error"] = f"{type(exc).__name__}: {exc}"
        agg["sample_games"] = head_games + [g for g in tail_games if g not in head_games]
        agg["full_decisions"] = agg_full
        agg["ret_values"] = sorted(ret_values)
        agg["opp_hist_samples"] = opp_hist_samples
        probes: Dict[str, Any] = {}
        for src_name, rows in agg["probe_rows"].items():
            fit = _fit_probe(rows)
            if fit is not None:
                probes[src_name] = fit
        agg["probe_rows"] = {k: len(v) for k, v in agg["probe_rows"].items()}
        agg["return_probe"] = probes
        dump["files"][name] = agg
        print(
            f"ROWS FILE {name}: games={agg['games']} decisions={agg['decisions']}"
            f" sources={agg['source_counts']} seats={agg['seat_counts']}"
            f" sign_ok={agg['games_sign_consistent']}/{agg['games_with_both_seats']}"
            f" winner_ok={agg['games_winner_ok']}/{agg['games_with_winner']}"
            f" (expert {agg['expert_games_winner_ok']}+{agg['expert_games_winner_bad']}b)"
            f" probe={agg['return_probe']}"
            f" parse_errors={agg['parse_errors']}"
            f" ret=[{agg['ret_min']},{agg['ret_max']}]",
            flush=True,
        )
        if isinstance(agg.get("scanner_error"), str):
            print(f"  scanner error: {agg['scanner_error']}", flush=True)
    out_path.write_text(json.dumps(dump, indent=1))
    print(f"ROWS WROTE {out_path} ({out_path.stat().st_size // 1024}KB)", flush=True)
    return time.time() - t0
