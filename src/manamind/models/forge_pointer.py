"""Real-card network with pointer heads for ForgeEnv decisions (#76).

Cards are encoded from the bridge's JSON (type flags, mana value, color
pips, power/toughness, tapped, sick, plus schema-v4 keyword flags, marked
damage, +-1/+1 counters, and the pool's unspent mana) plus a hashed name
embedding, so new cards need no vocabulary change. Zones are pooled
DeepSets-style. The policy heads score whatever options Forge offers, so
the action space is variable-length:

* priority: one logit per offered option plus a learned "pass" token
* attack: an independent attack/no-attack logit per eligible creature
* block: per blocker, a pointer over the attackers plus "no block"

Only player-visible information is used (#22).
"""

from __future__ import annotations

import copy
import math
import re
import zlib
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    cast,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

Decision = Dict[str, Any]

NAME_BUCKETS = 4096
NAME_DIM = 16
DECK_BUCKETS = 256
DECK_DIM = 8
TYPE_WORDS = (
    "land",
    "creature",
    "instant",
    "sorcery",
    "enchantment",
    "artifact",
    "planeswalker",
    "basic",
    "legendary",
    "aura",
)
PIPS = ("W", "U", "B", "R", "G", "C", "X")
# Combat-relevant keyword flags read off the bridge's "kw" string
# (feat1 schema v4). A keyword matches by whole word, so "Ward 2" and
# "Protection: black" hit their base entries; anything else is ignored.
KEYWORDS = (
    "flying",
    "deathtouch",
    "defender",
    "haste",
    "hexproof",
    "indestructible",
    "lifelink",
    "menace",
    "reach",
    "trample",
    "vigilance",
    "first strike",
    "double strike",
    "ward",
    "protection",
)
PHASES = (
    "UNTAP",
    "UPKEEP",
    "DRAW",
    "MAIN1",
    "COMBAT_BEGIN",
    "COMBAT_DECLARE_ATTACKERS",
    "COMBAT_DECLARE_BLOCKERS",
    "COMBAT_FIRST_STRIKE_DAMAGE",
    "COMBAT_DAMAGE",
    "COMBAT_END",
    "MAIN2",
    "END_OF_TURN",
    "CLEANUP",
)
DECISION_TYPES = ("priority", "attack", "block")
BASE_CARD_FEATURES = len(TYPE_WORDS) + 5 + len(PIPS) + 1
CARD_SCHEMA = 6
CARD_FEATURES = BASE_CARD_FEATURES + len(KEYWORDS) + 9


def card_feature_width(schema: int) -> int:
    """Card-feature vector width for one card-feature schema (3-6).

    v3: base stats. v4 (feat1): + keyword flags, marked damage and the
    +-1/+1 counter counts. v5 (combat1): + per-card combat assignment.
    v6 (net-body): + effective power/toughness and the persistent-
    counter slot. Each schema appends to the previous one, so a
    narrower vector is a prefix of the wider one and slicing the v6
    vector reproduces the older encodes exactly.
    """
    if schema not in (3, 4, 5, 6):
        raise ValueError(f"card schema {schema!r} not in (3, 4, 5, 6)")
    width = BASE_CARD_FEATURES
    if schema >= 4:
        width += len(KEYWORDS) + 3
    if schema >= 5:
        width += 3
    if schema >= 6:
        width += 3
    return width


def state_feature_width(schema: int, card_dim: int) -> int:
    """State-vector width for a schema and the net's ``card_dim``.

    The three card zones and two name lists are schema-independent;
    deck identity joins at v2, opponent history at v3 and the
    opponent-attention output (``card_dim`` wide, last column) at v6.
    """
    width = 3 * 2 * card_dim + 2 * NAME_DIM + GLOBAL_FEATURES
    if schema >= 2:
        width += 2 * DECK_DIM
    if schema >= 3:
        width += HISTORY_FEATURES
    if schema >= 6:
        width += card_dim
    return width


GLOBAL_FEATURES = 10 + 6 + len(PHASES) + 1 + len(DECISION_TYPES)
_COST_SYMBOL = re.compile(r"\{([^}]*)\}")

# Opponent-history features (manamind #44): the summary planar-nexus's
# OpponentHistoryTracker emits, flattened to a fixed-size vector. Legacy
# decisions without an "opp_history" key map to all zeros, so buffers and
# checkpoints recorded before schema v3 train unchanged.
HISTORY_TURN_BUCKETS = 4
HISTORY_COUNT_FIELDS = (
    "landsPlayed",
    "creaturesPlayed",
    "otherPermanentsPlayed",
    "creaturesToGraveyard",
    "otherToGraveyard",
    "handSizeSum",
    "handSizeSamples",
)
HISTORY_FIELDS = [
    *(
        f"buckets[{i}].{name}"
        for i in range(HISTORY_TURN_BUCKETS)
        for name in HISTORY_COUNT_FIELDS
    ),
    "totals.observations",
    *(f"oppManaPool.{c}" for c in ("W", "U", "B", "R", "G", "C", "other")),
    "oppAttackersThisCombat",
    "oppBlockersThisCombat",
    "oppGraveyardSize",
]
HISTORY_FEATURES = len(HISTORY_FIELDS)


def name_bucket(name: str) -> int:
    """Stable hash of a card name into ``NAME_BUCKETS`` buckets."""
    return zlib.crc32(name.lower().encode("utf-8")) % NAME_BUCKETS


def deck_bucket(name: str) -> int:
    """Stable deck id (manamind #96): 0 is the unknown deck.

    A decision without deck names maps to 0, so legacy buffers train
    unchanged; a real name can never alias the unknown row.
    """
    lower = str(name).lower()
    return 0 if not lower else 1 + zlib.crc32(lower.encode("utf-8")) % 255


def card_features(
    card: Dict[str, Any], schema: int = CARD_SCHEMA
) -> List[float]:
    """Numeric features for one card dict from the bridge.

    ``schema`` pins the card-feature schema (3-6); an older schema
    slices the v6 vector to its width, which is exactly the pre-#178
    encode for records recorded before #178.
    """
    width = card_feature_width(schema)
    type_line = str(card.get("type", "")).lower()
    feats = [1.0 if w in type_line else 0.0 for w in TYPE_WORDS]
    feats += [
        min(float(card.get("cmc", 0)), 15.0) / 10.0,
        float(card.get("power", 0)) / 10.0,
        float(card.get("toughness", 0)) / 10.0,
        1.0 if card.get("tapped") else 0.0,
        1.0 if card.get("sick") else 0.0,
    ]
    pips = dict.fromkeys(PIPS, 0.0)
    generic = 0.0
    for sym in _COST_SYMBOL.findall(str(card.get("cost", ""))):
        if sym.isdigit():
            generic += float(sym)
            continue
        for ch in sym.split("/"):
            if ch in pips:
                pips[ch] += 1.0
    feats += [pips[p] / 5.0 for p in PIPS]
    feats.append(generic / 10.0)
    # Schema v4 (manamind feat1): the bridge emits the card's first few
    # keywords ("kw"), marked damage ("dmg") and +-1/+1 counter counts.
    # Decisions recorded before v4 lack the keys, so they encode as zeros
    # and train unchanged.
    kws = card.get("kw") or ""
    if isinstance(kws, str):
        kwset = {
            part.strip().lower() for part in kws.split(",") if part.strip()
        }
    else:
        kwset = {str(k).strip().lower() for k in kws}
    feats += [
        (
            1.0
            if any(
                k == w or w.startswith(k + " ") or w.startswith(k + ":")
                for k in kwset
            )
            else 0.0
        )
        for w in KEYWORDS
    ]
    feats += [
        min(float(card.get("dmg", 0)), 10.0) / 10.0,
        min(float(card.get("p1p1", 0)), 5.0) / 5.0,
        min(float(card.get("m1m1", 0)), 5.0) / 5.0,
    ]
    # Schema v5 (combat1): per-card combat assignment state, emitted by the
    # bridge from the Combat object and null-safe outside combat: atk/blk
    # flags and the number of blockers assigned to this attacker. Decisions
    # recorded before v5 lack the keys, so they encode as zeros.
    feats += [
        1.0 if card.get("atk") else 0.0,
        1.0 if card.get("blk") else 0.0,
        min(float(card.get("blockcnt", 0)), 5.0) / 5.0,
    ]
    # Schema v6 (net body): effective power/toughness, base stats plus the
    # raw +-1/+1 counter delta (not the capped v4 slots), and one slot for
    # quest and other persistent counters ("cnt"; the bridge does not emit
    # it yet, so it packs 0 until it does). Decisions recorded before v6
    # lack the counter keys, so the delta is 0 and the net body reduces to
    # the printed stats; only the persistent-counter slot encodes as zero.
    delta = float(card.get("p1p1", 0)) - float(card.get("m1m1", 0))
    feats += [
        min(max(float(card.get("power", 0)) + delta, 0.0), 15.0) / 10.0,
        min(max(float(card.get("toughness", 0)) + delta, 0.0), 15.0) / 10.0,
        min(float(card.get("cnt", 0)), 5.0) / 5.0,
    ]
    if schema < CARD_SCHEMA:
        return feats[:width]
    return feats


def global_features(d: Decision) -> List[float]:
    """Scalar game features from a decision's player-visible view."""
    life = d.get("life", [20, 20])
    lib = d.get("library", [0, 0])
    feats = [
        float(life[0]) / 20.0,
        float(life[1]) / 20.0,
        min(float(d.get("turn", 0)), 40.0) / 20.0,
        1.0 if d.get("active") else 0.0,
        float(len(d.get("hand", []))) / 7.0,
        float(d.get("opp_hand_size", 0)) / 7.0,
        float(lib[0]) / 60.0,
        float(lib[1]) / 60.0,
        float(len(d.get("graveyard", []))) / 20.0,
        float(len(d.get("opp_graveyard", []))) / 20.0,
    ]
    # Schema v4 (manamind feat1): the deciding seat's unspent mana pool,
    # six ints in WUBRGC order from the bridge's "mana" view key. Missing
    # (every decision recorded before v4) encodes as zeros.
    mana = d.get("mana") or [0, 0, 0, 0, 0, 0]
    feats += [min(float(v), 20.0) / 10.0 for v in list(mana)[:6]]
    feats += [0.0] * (6 - len(list(mana)[:6]))
    phase = str(d.get("phase", ""))
    feats += [1.0 if phase == p else 0.0 for p in PHASES]
    feats.append(0.0 if phase in PHASES else 1.0)
    feats += [1.0 if d.get("t") == t else 0.0 for t in DECISION_TYPES]
    return feats


def opp_history_features(d: Decision) -> List[float]:
    """Flatten a decision's optional ``opp_history`` summary (manamind #44).

    Reads the ``OpponentHistorySummary`` planar-nexus's tracker emits:
    ``HISTORY_TURN_BUCKETS`` turn buckets (oldest first), then the
    totals' observation count, the opponent mana pool and the live
    combat counts, laid out in :data:`HISTORY_FIELDS` order. Counts and
    mana scale by 10, hand size averages by 7 (the bucket's sum over its
    samples), samples by 16, observations by 200 and the graveyard by
    20. A decision with no ``opp_history`` (every buffer recorded before
    schema v3) maps to all zeros, so old data trains unchanged.
    """
    hist = d.get("opp_history") or {}
    feats: List[float] = []
    buckets = list(hist.get("buckets") or [])[:HISTORY_TURN_BUCKETS]
    buckets += [{}] * (HISTORY_TURN_BUCKETS - len(buckets))
    for bucket in buckets:
        samples = max(float(bucket.get("handSizeSamples", 0)), 1.0)
        feats += [
            float(bucket.get("landsPlayed", 0)) / 10.0,
            float(bucket.get("creaturesPlayed", 0)) / 10.0,
            float(bucket.get("otherPermanentsPlayed", 0)) / 10.0,
            float(bucket.get("creaturesToGraveyard", 0)) / 10.0,
            float(bucket.get("otherToGraveyard", 0)) / 10.0,
            float(bucket.get("handSizeSum", 0)) / samples / 7.0,
            float(bucket.get("handSizeSamples", 0)) / 16.0,
        ]
    totals = hist.get("totals") or {}
    feats.append(float(totals.get("observations", 0)) / 200.0)
    pool = hist.get("oppManaPool") or {}
    feats += [
        float(pool.get(c, 0)) / 10.0
        for c in ("W", "U", "B", "R", "G", "C", "other")
    ]
    feats += [
        float(hist.get("oppAttackersThisCombat", 0)) / 10.0,
        float(hist.get("oppBlockersThisCombat", 0)) / 10.0,
        float(hist.get("oppGraveyardSize", 0)) / 20.0,
    ]
    return feats


@dataclass
class ActOutput:
    """One decision's reply plus what training needs."""

    reply: str
    log_prob: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor


class ForgePointerNet(nn.Module):
    """Card/state encoder with pointer policy heads and a value head."""

    def __init__(
        self,
        card_dim: int = 64,
        state_dim: int = 128,
        matchup_decks: Optional[Sequence[str]] = None,
        card_schema: int = CARD_SCHEMA,
    ) -> None:
        super().__init__()
        self.card_dim = card_dim
        self.state_dim = state_dim
        self.card_schema = card_schema
        card_in = card_feature_width(card_schema) + NAME_DIM
        self.name_emb = nn.Embedding(NAME_BUCKETS, NAME_DIM)
        # Deck identity (manamind #96): one shared table for own and opponent
        # deck ids, zero-initialized so a v1 checkpoint loads bit-identically.
        self.deck_emb = nn.Embedding(DECK_BUCKETS, DECK_DIM)
        nn.init.zeros_(self.deck_emb.weight)
        self.card_mlp = nn.Sequential(
            nn.Linear(card_in, card_dim),
            nn.ReLU(),
            nn.Linear(card_dim, card_dim),
            nn.ReLU(),
        )
        # Opponent-board cross-attention (schema v6, manamind #96): the
        # own battlefield's pooled summary queries the opponent's per-card
        # embeddings, so which-card-matters survives instead of blurring
        # into the mean+max pool. The output projection starts at zero, so
        # a v6 net computes exactly what a v5 net computes at step 0 and
        # every older checkpoint loads unchanged.
        self._use_opp_attn = card_schema >= 6
        if self._use_opp_attn:
            self.opp_attn_heads = 2
            self.opp_attn_q = nn.Linear(2 * card_dim, card_dim, bias=False)
            self.opp_attn_k = nn.Linear(card_dim, card_dim, bias=False)
            self.opp_attn_v = nn.Linear(card_dim, card_dim, bias=False)
            self.opp_attn_out = nn.Linear(card_dim, card_dim, bias=False)
            nn.init.zeros_(self.opp_attn_out.weight)
        zones = 3 * 2 * card_dim + 2 * NAME_DIM
        state_in = zones + GLOBAL_FEATURES + 2 * DECK_DIM + HISTORY_FEATURES
        if self._use_opp_attn:
            state_in += card_dim
        self.state_mlp = nn.Sequential(
            nn.Linear(state_in, state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, state_dim),
            nn.ReLU(),
        )
        self.option_proj = nn.Linear(card_dim + 2, card_dim)
        self.pass_token = nn.Parameter(torch.zeros(card_dim))
        self.priority_head = self._scorer(state_dim + card_dim)
        self.attack_head = self._scorer(state_dim + card_dim)
        self.block_head = self._scorer(state_dim + 2 * card_dim)
        self.no_block_head = self._scorer(state_dim + card_dim)
        self.value_head = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        # Per-matchup value heads (manamind #96, deck identity v2): one
        # value head per (own, opponent) deck pairing among the configured
        # decks, each an exact copy of the base head at init so a shared-
        # head checkpoint loads bit-identically. Empty (default) leaves
        # the module byte-identical to the shared-head net.
        self.matchup_decks: Tuple[str, ...] = tuple(matchup_decks or ())
        if self.matchup_decks:
            buckets = [deck_bucket(n) for n in self.matchup_decks]
            combos = [(a, b) for a in buckets for b in buckets]
            self.matchup_value_heads = nn.ModuleList(
                [copy.deepcopy(self.value_head) for _ in combos]
            )
            route = torch.full(
                (DECK_BUCKETS * DECK_BUCKETS,), -1, dtype=torch.long
            )
            for i, (a, b) in enumerate(combos):
                route[a * DECK_BUCKETS + b] = i
            self.register_buffer("value_route", route)

    @staticmethod
    def _scorer(in_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    # -- encoders ---------------------------------------------------------
    def _device(self) -> torch.device:
        return self.pass_token.device

    def encode_cards(self, cards: Sequence[Dict[str, Any]]) -> torch.Tensor:
        """``[n, card_dim]`` embeddings (``[0, card_dim]`` when empty)."""
        dev = self._device()
        if not cards:
            return torch.zeros(0, self.card_dim, device=dev)
        feats = torch.tensor(
            [
                card_features(c, self.card_schema)
                for c in cards
            ],
            dtype=torch.float32,
            device=dev,
        )
        ids = torch.tensor(
            [name_bucket(str(c.get("name", ""))) for c in cards], device=dev
        )
        out: torch.Tensor = self.card_mlp(
            torch.cat([feats, self.name_emb(ids)], dim=-1)
        )
        return out

    def _pool(self, emb: torch.Tensor) -> torch.Tensor:
        if emb.shape[0] == 0:
            return torch.zeros(2 * self.card_dim, device=self._device())
        return torch.cat([emb.mean(0), emb.max(0).values])

    def _names(self, names: Sequence[str]) -> torch.Tensor:
        if not names:
            return torch.zeros(NAME_DIM, device=self._device())
        ids = torch.tensor(
            [name_bucket(str(n)) for n in names], device=self._device()
        )
        mean: torch.Tensor = self.name_emb(ids).mean(0)
        return mean

    def deck_identity(self, d: Decision) -> torch.Tensor:
        """Own and opponent deck vectors (manamind #96), ``[2 * DECK_DIM]``.

        Missing names land in bucket 0 (the unknown deck), so decisions
        recorded before deck identity train unchanged.
        """
        ids = [
            deck_bucket(str(d["deck"])) if d.get("deck") else 0,
            deck_bucket(str(d["opp_deck"])) if d.get("opp_deck") else 0,
        ]
        idx = torch.tensor(ids, dtype=torch.long, device=self._device())
        emb = self.deck_emb(idx)
        assert isinstance(emb, torch.Tensor)
        return emb.reshape(-1)

    def opp_attention(
        self, own_pool: torch.Tensor, opp_emb: torch.Tensor
    ) -> torch.Tensor:
        """Cross-attention of the own-board summary over opponent cards.

        The query is the own battlefield's pooled mean+max, the keys and
        values are the opponent's per-card embeddings, in
        ``opp_attn_heads`` heads at ``card_dim // heads`` each. The
        zero-initialized output projection makes this exactly zero at
        init, and an empty opponent board returns zero without running.
        """
        if opp_emb.shape[0] == 0:
            return torch.zeros(self.card_dim, device=self._device())
        heads = self.opp_attn_heads
        dk = self.card_dim // heads
        q = self.opp_attn_q(own_pool).view(heads, 1, dk)
        k = self.opp_attn_k(opp_emb).view(-1, heads, dk).transpose(0, 1)
        v = self.opp_attn_v(opp_emb).view(-1, heads, dk).transpose(0, 1)
        # [heads, n, dk] @ [heads, dk, 1] -> scores [heads, n]
        scores = torch.matmul(k, q.transpose(1, 2)).squeeze(-1)
        scores = scores / math.sqrt(dk)
        weights = torch.softmax(scores, dim=-1)
        # [heads, 1, n] @ [heads, n, dk] -> context [heads, dk]
        out = torch.matmul(weights.unsqueeze(1), v).squeeze(1)
        ctx: torch.Tensor = self.opp_attn_out(out.reshape(self.card_dim))
        return ctx

    def encode_state(self, d: Decision) -> torch.Tensor:
        """``[state_dim]`` embedding of the seat's visible view."""
        own_pool = self._pool(self.encode_cards(d.get("battlefield", [])))
        opp_cards = self.encode_cards(d.get("opp_battlefield", []))
        parts = [
            self._pool(self.encode_cards(d.get("hand", []))),
            own_pool,
            self._pool(opp_cards),
            self._names(d.get("graveyard", [])),
            self._names(d.get("opp_graveyard", [])),
            torch.tensor(
                global_features(d), dtype=torch.float32, device=self._device()
            ),
            self.deck_identity(d),
            torch.tensor(
                opp_history_features(d),
                dtype=torch.float32,
                device=self._device(),
            ),
        ]
        if self._use_opp_attn:
            # Appended LAST: the compat loader zero-pads old checkpoints
            # on the right, so the column order here is the load contract.
            parts.append(self.opp_attention(own_pool, opp_cards))
        state: torch.Tensor = self.state_mlp(torch.cat(parts))
        return state

    # -- heads ------------------------------------------------------------
    def deck_ids(self, d: Decision) -> Tuple[int, int]:
        """Hash buckets for the decision's own and opponent deck."""
        own = deck_bucket(str(d["deck"])) if d.get("deck") else 0
        opp = deck_bucket(str(d["opp_deck"])) if d.get("opp_deck") else 0
        return own, opp

    def value(
        self,
        state: torch.Tensor,
        own_bucket: Optional[int] = None,
        opp_bucket: Optional[int] = None,
    ) -> torch.Tensor:
        """Scalar value in [-1, 1] from the piped seat's view.

        With matchup heads on, the (own, opponent) deck pairing picks the
        head; pairings outside the configured decks fall to the shared
        base head, as do decisions with no deck recorded.
        """
        if self.matchup_decks and own_bucket is not None:
            opp = 0 if opp_bucket is None else opp_bucket
            route = cast(torch.Tensor, self.value_route)
            idx = int(route[own_bucket * DECK_BUCKETS + opp])
            heads = cast(Any, self.matchup_value_heads)
            head = heads[idx] if idx >= 0 else self.value_head
            return torch.tanh(head(state)).squeeze(-1)
        return torch.tanh(self.value_head(state)).squeeze(-1)

    def priority_logits(
        self, state: torch.Tensor, options: Sequence[Dict[str, Any]]
    ) -> torch.Tensor:
        """``[len(options) + 1]`` logits; the last one is pass."""
        opts: List[torch.Tensor] = [self.pass_token]
        if options:
            cards = self.encode_cards([o.get("card", {}) for o in options])
            flags = torch.tensor(
                [
                    [float(bool(o.get("land"))), float(bool(o.get("spell")))]
                    for o in options
                ],
                device=self._device(),
            )
            emb = self.option_proj(torch.cat([cards, flags], dim=-1))
            opts = list(emb) + opts
        stacked = torch.stack(opts)
        s = state.unsqueeze(0).expand(stacked.shape[0], -1)
        logits: torch.Tensor = self.priority_head(
            torch.cat([s, stacked], -1)
        ).squeeze(-1)
        return logits

    def attack_logits(
        self, state: torch.Tensor, creatures: Sequence[Dict[str, Any]]
    ) -> torch.Tensor:
        """``[n]`` attack logits, one per eligible creature."""
        emb = self.encode_cards(creatures)
        s = state.unsqueeze(0).expand(emb.shape[0], -1)
        logits: torch.Tensor = self.attack_head(
            torch.cat([s, emb], -1)
        ).squeeze(-1)
        return logits

    def block_logits(
        self,
        state: torch.Tensor,
        blockers: Sequence[Dict[str, Any]],
        attackers: Sequence[Dict[str, Any]],
    ) -> torch.Tensor:
        """``[n_blockers, n_attackers + 1]``; the last column is no block."""
        b = self.encode_cards(blockers)
        a = self.encode_cards(attackers)
        nb, na = b.shape[0], a.shape[0]
        s = state.view(1, 1, -1).expand(nb, na, -1)
        pair = torch.cat(
            [
                s,
                b.unsqueeze(1).expand(nb, na, -1),
                a.unsqueeze(0).expand(nb, na, -1),
            ],
            -1,
        )
        hit = self.block_head(pair).squeeze(-1)
        none = self.no_block_head(
            torch.cat([state.unsqueeze(0).expand(nb, -1), b], -1)
        )
        return torch.cat([hit, none], dim=1)

    def refresh_matchup_heads(self) -> None:
        """Re-copy the base value head into every matchup head.

        Used after loading a shared-head checkpoint into a matchup net
        (bit-identical start) and after a value-head reset.
        """
        if not self.matchup_decks:
            return
        for head in self.matchup_value_heads:
            head.load_state_dict(self.value_head.state_dict())

    # -- acting -----------------------------------------------------------
    def act(self, d: Decision, greedy: bool = False) -> ActOutput:
        """Pick a reply for one ForgeEnv decision."""
        state = self.encode_state(d)
        own, opp = self.deck_ids(d)
        value = self.value(state, own, opp)
        t = d.get("t")
        if t == "priority":
            options = d.get("options", [])
            dist = torch.distributions.Categorical(
                logits=self.priority_logits(state, options)
            )
            k = dist.probs.argmax() if greedy else dist.sample()
            idx = int(k)
            reply = "-1" if idx == len(options) else str(idx)
            return ActOutput(reply, dist.log_prob(k), dist.entropy(), value)
        if t == "attack":
            creatures = d.get("options", [])
            if not creatures:
                return ActOutput("", _zero(state), _zero(state), value)
            bern = torch.distributions.Bernoulli(
                logits=self.attack_logits(state, creatures)
            )
            pick = (bern.probs > 0.5).float() if greedy else bern.sample()
            reply = " ".join(str(i) for i, p in enumerate(pick) if p > 0.5)
            return ActOutput(
                reply,
                bern.log_prob(pick).sum(),
                bern.entropy().sum(),
                value,
            )
        if t == "block":
            blockers = d.get("blockers", [])
            attackers = d.get("attackers", [])
            if not blockers or not attackers:
                return ActOutput("", _zero(state), _zero(state), value)
            dist = torch.distributions.Categorical(
                logits=self.block_logits(state, blockers, attackers)
            )
            ch = dist.probs.argmax(-1) if greedy else dist.sample()
            reply = " ".join(
                f"{b}:{int(a)}"
                for b, a in enumerate(ch)
                if int(a) < len(attackers)
            )
            return ActOutput(
                reply,
                dist.log_prob(ch).sum(),
                dist.entropy().sum(),
                value,
            )
        raise ValueError(f"unknown decision type {t!r}")

    # -- imitation (#79) ----------------------------------------------------
    def imitate(self, d: Decision) -> "ImitateOutput":
        """Score Forge AI's own choice (``d["expert"]``) under this policy.

        ``labelled`` is False when the decision has no usable expert label
        (missing, or Forge's pick isn't one of the listed options);
        ``choice`` is False when there was only one legal reply.
        """
        state = self.encode_state(d)
        own, opp = self.deck_ids(d)
        value = self.value(state, own, opp)
        t = d.get("t")
        expert = d.get("expert")
        none = ImitateOutput(_zero(state), value, False, False, False)
        if expert is None:
            return none
        if t == "priority":
            options = d.get("options", [])
            k = int(expert)
            if k < 0 or k > len(options):
                return none
            logits = self.priority_logits(state, options)
            logp = F.log_softmax(logits, -1)[k]
            agree = int(logits.argmax()) == k
            return ImitateOutput(logp, value, True, len(options) > 0, agree)
        if t == "attack":
            creatures = d.get("options", [])
            if not creatures:
                return none
            target = state.new_zeros(len(creatures))
            for i in expert:
                if 0 <= int(i) < len(creatures):
                    target[int(i)] = 1.0
            logits = self.attack_logits(state, creatures)
            logp = -F.binary_cross_entropy_with_logits(
                logits, target, reduction="sum"
            )
            agree = bool(((logits > 0).float() == target).all())
            return ImitateOutput(logp, value, True, True, agree)
        if t == "block":
            blockers = d.get("blockers", [])
            attackers = d.get("attackers", [])
            if not blockers or not attackers:
                return none
            labels = [len(attackers)] * len(blockers)
            for pair in expert:
                b, a = int(pair[0]), int(pair[1])
                if 0 <= b < len(blockers) and 0 <= a < len(attackers):
                    labels[b] = a
            tgt = torch.tensor(labels, device=self._device())
            logits = self.block_logits(state, blockers, attackers)
            logp = -F.cross_entropy(logits, tgt, reduction="sum")
            agree = bool((logits.argmax(-1) == tgt).all())
            return ImitateOutput(logp, value, True, True, agree)
        raise ValueError(f"unknown decision type {t!r}")

    # -- search distillation (#87) ------------------------------------------
    def distill(self, d: Decision) -> "DistillOutput":
        """Soft cross-entropy of this policy against search target ``d["pi"]``.

        ``pi`` comes from Planar Nexus self-play (``selfplay-forge.ts``),
        folded onto the head for the decision: priority, options then pass;
        attack, one attack probability per creature; block, one row per
        blocker over the attackers then no block. ``used`` is False when the
        target is missing or doesn't match the decision's shape.
        """
        state = self.encode_state(d)
        own, opp = self.deck_ids(d)
        value = self.value(state, own, opp)
        t = d.get("t")
        pi = d.get("pi")
        none = DistillOutput(_zero(state), value, False)
        if pi is None:
            return none
        if t == "priority":
            options = d.get("options", [])
            if len(pi) != len(options) + 1:
                return none
            tgt = _normalised(state.new_tensor(pi))
            logp = F.log_softmax(self.priority_logits(state, options), -1)
            return DistillOutput(-(tgt * logp).sum(), value, True)
        if t == "attack":
            creatures = d.get("options", [])
            if not creatures or len(pi) != len(creatures):
                return none
            tgt = state.new_tensor(pi).clamp(0.0, 1.0)
            loss = F.binary_cross_entropy_with_logits(
                self.attack_logits(state, creatures), tgt, reduction="sum"
            )
            return DistillOutput(loss, value, True)
        if t == "block":
            blockers = d.get("blockers", [])
            attackers = d.get("attackers", [])
            if not blockers or not attackers or len(pi) != len(blockers):
                return none
            if any(len(row) != len(attackers) + 1 for row in pi):
                return none
            tgt = _normalised(state.new_tensor(pi))
            logp = F.log_softmax(
                self.block_logits(state, blockers, attackers), -1
            )
            return DistillOutput(-(tgt * logp).sum(), value, True)
        return none


def _normalised(t: torch.Tensor) -> torch.Tensor:
    """Rows of ``t`` clamped to >= 0 and scaled to sum to 1."""
    t = t.clamp(min=0.0)
    return t / t.sum(-1, keepdim=True).clamp(min=1e-8)


@dataclass
class DistillOutput:
    """Search-target cross-entropy for one decision plus its value."""

    policy: torch.Tensor
    value: torch.Tensor
    used: bool


def distill_loss(
    steps: Sequence[DistillOutput],
    returns: Sequence[float],
    value_coef: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """AlphaZero-style loss on self-play records (#87).

    Policy term: mean soft cross-entropy against the search's improved
    policy over decisions with a usable target. Value term: MSE against the
    game result from the deciding seat.
    """
    if not steps:
        raise ValueError("no steps to learn from")
    if len(returns) != len(steps):
        raise ValueError("need one return per step")
    val = torch.stack([s.value for s in steps])
    ret = val.new_tensor(list(returns))
    value = F.mse_loss(val, ret)
    used = [s for s in steps if s.used]
    if used:
        policy = torch.stack([s.policy for s in used]).mean()
    else:
        policy = value.new_zeros(())
    loss = policy + value_coef * value
    stats = {
        "loss": float(loss.detach()),
        "policy": float(policy.detach()),
        "value": float(value.detach()),
        "used_frac": len(used) / len(steps),
    }
    return loss, stats


@dataclass
class ImitateOutput:
    """Log-probability of Forge AI's choice plus what training needs."""

    log_prob: torch.Tensor
    value: torch.Tensor
    labelled: bool
    choice: bool
    agree: bool


def imitation_loss(
    steps: Sequence[ImitateOutput],
    returns: Sequence[float],
    value_coef: float = 0.5,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Behaviour-cloning loss on Forge AI's choices (#79).

    Policy term: mean negative log-likelihood of the expert's reply over
    labelled decisions that had more than one legal reply. Value term: MSE
    against the per-decision return of the game Forge AI played, so the
    value head also starts out calibrated.

    ``weights`` carries one weight per step (margin-reweighted BC, #96):
    the policy term becomes the weighted mean over the used rows, so an
    upweighted row pulls the policy harder toward that expert choice.
    All-ones weights reduce exactly to the unweighted mean; the value
    term and ``bc_acc`` are never weighted.
    """
    if not steps:
        raise ValueError("no steps to learn from")
    if len(returns) != len(steps):
        raise ValueError("need one return per step")
    if weights is None:
        w_seq: List[float] = [1.0] * len(steps)
    else:
        if len(weights) != len(steps):
            raise ValueError("need one weight per step")
        w_seq = [float(w) for w in weights]
    val = torch.stack([s.value for s in steps])
    ret = val.new_tensor(list(returns))
    value = F.mse_loss(val, ret)
    used = [(s, w) for s, w in zip(steps, w_seq) if s.labelled and s.choice]
    if used:
        ws = torch.stack([step.log_prob.new_tensor(w) for step, w in used])
        nll = (
            -(ws * torch.stack([s.log_prob for s, _ in used])).sum() / ws.sum()
        )
        acc = sum(s.agree for s, _ in used) / len(used)
    else:
        nll = value.new_zeros(())
        acc = 0.0
    loss = nll + value_coef * value
    stats = {
        "loss": float(loss.detach()),
        "bc_nll": float(nll.detach()),
        "bc_acc": float(acc),
        "value": float(value.detach()),
        "labelled_frac": len(used) / len(steps),
    }
    return loss, stats


def _zero(like: torch.Tensor) -> torch.Tensor:
    return like.new_zeros(())


def life_potential(d: Dict[str, Any]) -> float:
    """Life-total lead from the piped seat's view, in units of 20 life."""
    life = d.get("life", [20, 20])
    return (float(life[0]) - float(life[1])) / 20.0


def shaped_returns(
    reward: float,
    potentials: Optional[Sequence[float]] = None,
    gamma: float = 1.0,
    shaping_coef: float = 0.0,
) -> List[float]:
    """Per-decision returns for one game.

    Step ``k`` earns ``shaping_coef * (phi[k+1] - phi[k])`` (life-lead
    change until the next decision) and the last step also earns the game
    result. With ``gamma < 1`` a decision is credited mostly for what
    happens soon after it, instead of every decision in a ~150-decision
    game sharing the same final -1.
    """
    if potentials is None or shaping_coef == 0.0:
        n = len(potentials) if potentials is not None else 0
        rewards = [0.0] * n
    else:
        n = len(potentials)
        rewards = [
            shaping_coef * (potentials[k + 1] - potentials[k])
            for k in range(n - 1)
        ] + [0.0]
    if n == 0:
        return []
    rewards[-1] += float(reward)
    out = [0.0] * n
    g = 0.0
    for k in range(n - 1, -1, -1):
        g = rewards[k] + gamma * g
        out[k] = g
    return out


def actor_critic_loss(
    steps: Sequence[ActOutput],
    reward: float,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    potentials: Optional[Sequence[float]] = None,
    gamma: float = 1.0,
    shaping_coef: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Monte Carlo actor-critic loss for one finished game.

    With the defaults every decision gets the game result as its return
    (no discounting) and the value head is the baseline. ``potentials``
    (one :func:`life_potential` per decision), ``gamma`` and
    ``shaping_coef`` turn on life-lead shaping and discounting (#79).
    Decisions with a single legal reply carry no policy gradient and are
    left out of the policy and entropy terms.
    """
    if not steps:
        raise ValueError("no steps to learn from")
    if potentials is not None and len(potentials) != len(steps):
        raise ValueError("need one potential per step")
    logp = torch.stack([s.log_prob for s in steps])
    ent = torch.stack([s.entropy for s in steps])
    val = torch.stack([s.value for s in steps])
    if potentials is None and gamma == 1.0:
        ret = torch.full_like(val, float(reward))
    else:
        pots = (
            list(potentials) if potentials is not None else [0.0] * len(steps)
        )
        ret = val.new_tensor(shaped_returns(reward, pots, gamma, shaping_coef))
    adv = (ret - val).detach()
    choice = (ent.detach() > 1e-6).float()
    n_choice = choice.sum().clamp(min=1.0)
    policy = -(adv * logp * choice).sum() / n_choice
    value = F.mse_loss(val, ret)
    entropy = (ent * choice).sum() / n_choice
    loss = policy + value_coef * value - entropy_coef * entropy
    stats = {
        "loss": float(loss.detach()),
        "policy": float(policy.detach()),
        "value": float(value.detach()),
        "entropy": float(entropy.detach()),
        "adv_abs": float(adv.abs().mean()),
        "choice_frac": float(choice.mean()),
    }
    return loss, stats


def load_pointer_net(
    path: str,
    matchup_decks: Optional[Sequence[str]] = None,
    card_schema: Optional[int] = None,
) -> Tuple[ForgePointerNet, Optional[dict]]:
    """Load a checkpoint written by ``train_forge``.

    Checkpoints written before the deck-identity inputs (manamind #96) or
    the opponent-history inputs (manamind #44) carry a narrower
    ``state_mlp`` input projection (and no ``deck_emb`` for v1); their
    projection columns are zero-padded and the zero-initialized deck
    embeddings are left at zero, so the loaded net is exactly the older
    net at step 0. Loading a shared-head checkpoint into a matchup net
    (``matchup_decks`` given here, or carried in the checkpoint config)
    re-copies the loaded base value head into every matchup head, so the
    routed net starts exactly where the shared-head net left off.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(ckpt.get("config", {}))
    decks = (
        tuple(matchup_decks)
        if matchup_decks is not None
        else tuple(config.get("matchup_decks") or ())
    )
    if decks:
        config["matchup_decks"] = list(decks)
    elif "matchup_decks" in config:
        config.pop("matchup_decks")
    if card_schema is not None:
        # A pinned schema builds the net at that schema even when the
        # checkpoint predates the config field; width mismatches then
        # surface below instead of silently padding to v6.
        config["card_schema"] = int(card_schema)
    net = ForgePointerNet(**config)
    state = dict(ckpt["network"])
    cw = state.get("card_mlp.0.weight")
    cproj = net.card_mlp[0]
    assert isinstance(cproj, nn.Linear)
    if cw is not None and cw.shape[1] != cproj.in_features:
        # Widths by card-feature schema: v6 appends the net-body slots
        # (net power/toughness and the persistent-counter count); v5/v4/v3
        # are narrower still. The new card slots land BETWEEN the card
        # features and the name-embedding columns, so the zero pad is
        # inserted there, not appended at the end.
        widths = {card_feature_width(s) + NAME_DIM: s for s in (3, 4, 5)}
        if cw.shape[1] not in widths:
            raise ValueError(
                "card_mlp.0.weight has width "
                f"{cw.shape[1]}; expected {cproj.in_features} "
                f"(schema {net.card_schema}) or a zero-padded older "
                f"schema {sorted(widths.values())}"
            )
        cut = cw.shape[1] - NAME_DIM
        pad = torch.zeros(cw.shape[0], cproj.in_features - cw.shape[1])
        state["card_mlp.0.weight"] = torch.cat(
            [cw[:, :cut], pad, cw[:, cut:]], dim=1
        )
    w = state.get("state_mlp.0.weight")
    proj = net.state_mlp[0]
    assert isinstance(proj, nn.Linear)
    if w is not None and w.shape[1] != proj.in_features:
        # Widths by schema: v6 appends the opponent-attention output
        # (``card_dim`` wide) after the history inputs; v5/v2/v1 are
        # narrower still. The attention output is the LAST input column,
        # so every older checkpoint zero-pads on the right.
        older = [state_feature_width(s, net.card_dim) for s in (1, 2, 5)]
        if w.shape[1] not in older:
            raise ValueError(
                "state_mlp.0.weight has width "
                f"{w.shape[1]}; expected {proj.in_features} "
                f"(schema {net.card_schema}) or a zero-padded older "
                f"schema {sorted(set(older))}"
            )
        pad = torch.zeros(w.shape[0], proj.in_features - w.shape[1])
        state["state_mlp.0.weight"] = torch.cat([w, pad], dim=1)
    loaded = net.load_state_dict(state, strict=False)
    if net.matchup_decks and not any(
        k.startswith("matchup_value_heads.") for k in state
    ):
        net.refresh_matchup_heads()
    allowed = (
        "deck_emb.",
        "matchup_value_heads.",
        "value_route",
        "opp_attn",
    )
    bad_missing = [k for k in loaded.missing_keys if not k.startswith(allowed)]
    if bad_missing or loaded.unexpected_keys:
        # Surface the real mismatch instead of a silently partial load.
        net.load_state_dict(state, strict=True)
    return net, ckpt.get("meta")


class OppDeckProbe(nn.Module):
    """Auxiliary opponent-deck probe from history alone (manamind #44).

    A standalone diagnostic head: given only the packed ``opp_history``
    summary (the 39-wide ``hist`` input), it predicts the opponent's
    deck bucket. The policy and value paths never touch it, so
    checkpoints and the ONNX graph are unchanged and the base
    optimizer's updates are identical with the probe on or off; the
    probe keeps its own optimizer. Free supervision: in self-play the
    opponent's deck is known, and per-turn accuracy answers the issue's
    diagnostic, how many turns until the history identifies the deck.
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(HISTORY_FEATURES, hidden),
            nn.ReLU(),
            nn.Linear(hidden, DECK_BUCKETS),
        )

    def _device(self) -> torch.device:
        proj = self.mlp[0]
        assert isinstance(proj, nn.Linear)
        return proj.weight.device

    def logits(self, decisions: Sequence[Decision]) -> torch.Tensor:
        """``[n, DECK_BUCKETS]`` logits from the decisions' history."""
        feats = torch.tensor(
            [opp_history_features(d) for d in decisions],
            dtype=torch.float32,
            device=self._device(),
        )
        out: torch.Tensor = self.mlp(feats)
        return out


def opp_deck_labels(
    decisions: Sequence[Decision],
) -> List[Optional[int]]:
    """The probe's label per decision; ``None`` when the deck is unknown."""
    return [
        deck_bucket(str(d["opp_deck"])) if d.get("opp_deck") else None
        for d in decisions
    ]


def _opp_deck_turn_bucket(turn: int) -> str:
    """Turn bucket for the probe's accuracy diagnostic (#44)."""
    if turn <= 1:
        return "t01"
    if turn <= 3:
        return "t23"
    return "t4p"


_PROBE_TURN_BUCKETS = ("t01", "t23", "t4p")


def _majority_share(labels: Sequence[Optional[int]]) -> float:
    counts: Dict[int, int] = {}
    for lab in labels:
        if lab is None:
            continue
        counts[lab] = counts.get(lab, 0) + 1
    total = sum(counts.values())
    return max(counts.values()) / total if total else 0.0


def _probe_stats(
    correct: Sequence[float],
    turns: Sequence[int],
    loss_value: float = 0.0,
    labels: Optional[Sequence[Optional[int]]] = None,
) -> Dict[str, float]:
    """Accuracy by turn bucket, plus composition when labels are known.

    ``opp_deck_n_<bucket>`` counts the bucket's labeled rows and
    ``opp_deck_major_<bucket>`` the largest class's share of them
    (``opp_deck_major`` overall). A bucket's accuracy is only readable
    against its composition: a probe fed constant features (the
    no-history control) scores exactly one class's share, so an early
    bucket that is skewed reads far from 0.5 with no signal (#44).
    """
    stats: Dict[str, float] = {
        "opp_deck_loss": loss_value,
        "opp_deck_labeled": float(len(correct)),
        "opp_deck_acc": sum(correct) / len(correct) if correct else 0.0,
    }
    if labels is not None:
        stats["opp_deck_major"] = _majority_share(labels)
    for bucket in _PROBE_TURN_BUCKETS:
        sel = [
            c
            for c, t in zip(correct, turns)
            if _opp_deck_turn_bucket(t) == bucket
        ]
        stats[f"opp_deck_acc_{bucket}"] = sum(sel) / len(sel) if sel else 0.0
        stats[f"opp_deck_n_{bucket}"] = float(len(sel))
        if labels is not None:
            lab_sel = [
                lab
                for lab, t in zip(labels, turns)
                if _opp_deck_turn_bucket(t) == bucket
            ]
            stats[f"opp_deck_major_{bucket}"] = _majority_share(lab_sel)
    return stats


def opp_deck_loss(
    probe: OppDeckProbe,
    decisions: Sequence[Decision],
    weight: float = 1.0,
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Probe cross-entropy against each decision's known opponent deck.

    Rows without an opponent deck name (the unknown bucket) are masked
    out; ``loss`` is ``None`` when no row carries a label, so the
    caller skips the probe step. Stats always carry every key so batch
    means stay well-formed.
    """
    labels = opp_deck_labels(decisions)
    idx = [i for i, lab in enumerate(labels) if lab is not None]
    if not idx:
        return None, _probe_stats([], [])
    logits = probe.logits(decisions)
    target = logits.new_tensor([labels[i] for i in idx], dtype=torch.long)
    loss = weight * F.cross_entropy(logits[idx], target)
    with torch.no_grad():
        correct = (logits[idx].argmax(-1) == target).to(torch.float32).tolist()
        turns = [int(float(decisions[i].get("turn", 0))) for i in idx]
    return loss, _probe_stats(
        correct,
        turns,
        float(loss.detach()),
        [labels[i] for i in idx],
    )


def opp_deck_eval(
    probe: OppDeckProbe,
    decisions: Sequence[Decision],
    batch: int = 512,
) -> Dict[str, float]:
    """Probe accuracy stats without gradients, batched over rows."""
    was_training = probe.training
    probe.eval()
    labels = opp_deck_labels(decisions)
    idx = [i for i, lab in enumerate(labels) if lab is not None]
    correct: List[float] = []
    turns: List[int] = []
    if idx:
        with torch.no_grad():
            for start in range(0, len(idx), batch):
                chunk = idx[start : start + batch]
                logits = probe.logits([decisions[i] for i in chunk])
                target = logits.new_tensor(
                    [labels[i] for i in chunk], dtype=torch.long
                )
                correct += (
                    (logits.argmax(-1) == target).to(torch.float32).tolist()
                )
                turns += [
                    int(float(decisions[i].get("turn", 0))) for i in chunk
                ]
    if was_training:
        probe.train()
    stats = _probe_stats(correct, turns, labels=[labels[i] for i in idx])
    # Accuracy read: the loss key is a training-only stat.
    stats.pop("opp_deck_loss", None)
    return stats
