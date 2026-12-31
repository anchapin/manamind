"""The streaming self-play corpus: equivalence with the materialized path.

The earlyoom kills that ended three wide2 attempts (Dec 29-30, #96) all
fired while ``load_selfplay`` held every buffered game parsed in RAM.
``SelfplayCorpus`` + ``SelfplaySamples`` replace that with a byte-offset
corpus and a blocked streaming training pass that draws exactly as the
materialized path draws. These tests pin the equivalence.
"""

import gzip
import json
import random
from array import array
from pathlib import Path

import pytest
import torch

from manamind.models.forge_pointer import ForgePointerNet, OppDeckProbe
from manamind.training.train_selfplay import (
    SelfplayCorpus,
    SelfplaySamples,
    _epoch_draw,
    apply_expert_weight,
    apply_seat_weight,
    blend_value_targets,
    build_parser,
    carve_holdout_indexed,
    flatten,
    holdout_loss,
    kl_weights,
    load_selfplay,
    mix_expert_rows,
    run,
    search_value_targets,
    selfplay_files,
    train_epochs,
)

BEAR = {
    "name": "Grizzly Bears",
    "type": "Creature - Bear",
    "cost": "{1}{G}",
    "cmc": 2,
    "creature": True,
    "land": False,
    "power": 2,
    "toughness": 2,
    "tapped": False,
    "sick": False,
}
FOREST = {**BEAR, "name": "Forest", "type": "Basic Land - Forest"}
FOREST.update(creature=False, land=True, power=0, toughness=0, cmc=0)
VIEW = {
    "turn": 3,
    "phase": "MAIN1",
    "active": True,
    "life": [18, 20],
    "hand": [BEAR, FOREST],
    "opp_hand_size": 5,
    "battlefield": [BEAR],
    "opp_battlefield": [BEAR],
    "graveyard": [],
    "opp_graveyard": [],
    "library": [50, 50],
}
PRIORITY = {
    **VIEW,
    "t": "priority",
    "options": [
        {"card": BEAR, "spell": True, "land": False},
        {"card": FOREST, "spell": False, "land": True},
    ],
    "seat": 0,
    "pi": [0.1, 0.8, 0.1],
}
ATTACK = {**VIEW, "t": "attack", "options": [BEAR, BEAR], "pi": [0.9, 0.2]}
BLOCK = {
    **VIEW,
    "t": "block",
    "blockers": [BEAR],
    "attackers": [BEAR, BEAR],
    "pi": [[0.7, 0.1, 0.2]],
}


def _game(
    seed: int, source: str = None, root: float = None, deck: str = None
) -> dict:
    decisions = []
    for base in (PRIORITY, ATTACK, BLOCK):
        d = {**base}
        if source:
            d["source"] = source
        if root is not None and d["t"] != "block":
            d["rootValue"] = root
        if deck:
            d["deck"] = deck
        decisions.append(d)
    return {
        "seed": seed,
        "decisions": decisions,
        "returns": [1.0, -1.0, 1.0],
        "winner": 0,
    }


def _write_gz(path: Path, games) -> None:
    with gzip.open(path, "wt") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")


def _corpus_dir(tmp_path: Path, n_games: int = 6) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    games = [
        _game(
            i,
            source="expert" if i % 2 == 0 else None,
            root=0.25 * (i % 4) - 0.375,
            deck="red" if i % 3 == 0 else "green",
        )
        for i in range(n_games)
    ]
    _write_gz(tmp_path / "buf.jsonl.gz", games)
    return tmp_path


def test_corpus_matches_load_selfplay_records(tmp_path):
    """Every (decision, return) pair equals the materialized path's."""
    data = _corpus_dir(tmp_path)
    corpus = SelfplayCorpus([data], 100)
    listed = flatten(load_selfplay([data], 100))
    viewed = SelfplaySamples(corpus)
    assert len(corpus) == len(listed) == len(viewed)
    assert corpus.games == len(load_selfplay([data], 100))
    assert viewed.to_list() == listed
    for i in (0, 5, 17, len(listed) - 1):
        assert viewed[i] == listed[i]


def test_corpus_keeps_newest_buffer_games(tmp_path):
    """The cap keeps the newest games across files, as load_selfplay does."""
    data = _corpus_dir(tmp_path)
    corpus = SelfplayCorpus([data], 4)
    listed = flatten(load_selfplay([data], 4))
    assert corpus.games == 4
    assert SelfplaySamples(corpus).to_list() == listed
    seeds = [g["seed"] for g in load_selfplay([data], 4)]
    assert seeds == [2, 3, 4, 5]


def test_gz_decompress_reuse_and_dedup(tmp_path):
    """One-time plain sibling, reused; the .gz never counts twice."""
    data = _corpus_dir(tmp_path)
    assert [f.name for f in selfplay_files([data])] == ["buf.jsonl.gz"]
    corpus = SelfplayCorpus([data], 100)
    assert [f.name for f in corpus._plain] == ["buf.jsonl"]
    plain = data / "buf.jsonl"
    assert plain.exists()
    mtime = plain.stat().st_mtime
    assert [f.name for f in selfplay_files([data])] == ["buf.jsonl"]
    again = SelfplayCorpus([data], 100)
    assert again.games == corpus.games
    assert plain.stat().st_mtime == mtime, "reuse must not re-decompress"


def test_stale_tmp_cleaned_before_decompress(tmp_path):
    data = _corpus_dir(tmp_path)
    stale = data / "buf.jsonl.tmp"
    stale.write_text("garbage")
    SelfplayCorpus([data], 100)
    assert not stale.exists()
    assert (data / "buf.jsonl").exists()


def test_malformed_records_raise_like_load_selfplay(tmp_path):
    data = tmp_path
    bad = {"decisions": [{"t": "priority"}], "returns": [1.0, -1.0]}
    _write_gz(data / "bad.jsonl.gz", [bad])
    with pytest.raises(ValueError, match="decisions and returns differ"):
        load_selfplay([data], 10)
    with pytest.raises(ValueError, match="decisions and returns differ"):
        SelfplayCorpus([data], 10)


def test_corpus_holds_no_parsed_buffer(tmp_path):
    """The index stays O(games); nothing retains every parsed game."""
    data = _corpus_dir(tmp_path, n_games=8)
    corpus = SelfplayCorpus([data], 100)
    assert not hasattr(corpus, "lines")
    assert not hasattr(corpus, "_games")
    assert len(corpus._offsets) == corpus.games == 8
    assert len(corpus) == 8 * 3
    listed = SelfplaySamples(corpus)
    assert len(list(listed)) == len(corpus)
    assert corpus._game_cache is not None and corpus.games == 8


def test_epoch_draw_matches_the_list_path():
    """Same seed, same draws: weighted redraws and the uniform carry-over."""
    rng_a = random.Random(7)
    rng_b = random.Random(7)
    weights = [1.0 + 0.1 * i for i in range(50)]
    order_a = array("i", range(50))
    for _ in range(3):
        drawn_a = _epoch_draw(rng_a, 50, weights, order_a)
        drawn_b = rng_b.choices(range(50), weights=weights, k=50)
        assert list(drawn_a) == drawn_b
    order_b = array("i", range(50))
    for _ in range(3):
        drawn_a = _epoch_draw(rng_a, 50, None, order_a)
        rng_b.shuffle(order_b)
        assert list(drawn_a) == list(order_b)


class _CountingNet:
    """Delegates to a ForgePointerNet and counts distill calls."""

    def __init__(self, net):
        self.net = net
        self.calls = 0

    def distill(self, d):
        self.calls += 1
        return self.net.distill(d)

    def __getattr__(self, name):
        return getattr(self.net, name)


def _tiny_train_args():
    torch.manual_seed(0)
    net = ForgePointerNet()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    probe = OppDeckProbe()
    probe_opt = torch.optim.Adam(probe.parameters(), lr=0.01)
    return net, opt, probe, probe_opt


def test_streamed_single_block_equals_the_list_path(tmp_path):
    """One block serves the epoch's exact draw order: bitwise-equal stats."""
    data = _corpus_dir(tmp_path)
    listed = flatten(load_selfplay([data], 100))
    viewed = SelfplaySamples(SelfplayCorpus([data], 100))
    torch.manual_seed(9)
    net_a, opt_a, probe_a, probe_opt_a = _tiny_train_args()
    torch.manual_seed(9)
    net_b, opt_b, probe_b, probe_opt_b = _tiny_train_args()
    weights_a = apply_expert_weight(
        kl_weights(net_a, listed, 0.01), listed, 2.0
    )
    weights_b = apply_expert_weight(
        kl_weights(net_b, viewed, 0.01), viewed, 2.0
    )
    assert weights_a == weights_b
    hist_a, hist_b = [], []
    stats_a = train_epochs(
        net_a,
        opt_a,
        listed,
        epochs=2,
        batch=4,
        seed=13,
        log=hist_a,
        weights=weights_a,
        probe=probe_a,
        probe_opt=probe_opt_a,
        opp_deck_weight=0.5,
    )
    stats_b = train_epochs(
        net_b,
        opt_b,
        viewed,
        epochs=2,
        batch=4,
        seed=13,
        log=hist_b,
        weights=weights_b,
        probe=probe_b,
        probe_opt=probe_opt_b,
        opp_deck_weight=0.5,
    )
    assert stats_a == stats_b
    assert hist_a == hist_b


def test_streamed_multi_block_trains_every_slot_once(tmp_path):
    """Every slot is drawn exactly once per uniform epoch, any block size."""
    data = _corpus_dir(tmp_path)
    viewed = SelfplaySamples(SelfplayCorpus([data], 100))
    n = len(viewed)
    net, opt, _, _ = _tiny_train_args()
    counter = _CountingNet(net)
    train_epochs(
        counter, opt, viewed, epochs=2, batch=4, seed=3, stream_block=13
    )
    assert counter.calls == 2 * n


def test_kl_and_holdout_match_between_paths(tmp_path):
    data = _corpus_dir(tmp_path)
    listed = flatten(load_selfplay([data], 100))
    viewed = SelfplaySamples(SelfplayCorpus([data], 100))
    torch.manual_seed(1)
    net = ForgePointerNet()
    weights_list = kl_weights(net, listed, eps=0.01)
    weights_view = kl_weights(net, viewed, eps=0.01)
    assert weights_list == weights_view
    assert apply_expert_weight(
        weights_list, listed, 2.0
    ) == apply_expert_weight(weights_view, viewed, 2.0)
    assert apply_seat_weight(None, listed, 2.0, 0.5) == apply_seat_weight(
        None, viewed, 2.0, 0.5
    )
    train_l, hold_l, _ = carve_holdout_indexed(listed, 0.25, 11)
    train_v, hold_v, _ = carve_holdout_indexed(viewed, 0.25, 11)
    assert len(train_l) == len(train_v)
    assert [s for s in hold_l] == hold_v.to_list()
    assert holdout_loss(net, hold_l) == holdout_loss(net, hold_v)


def test_value_levers_and_mix_match_between_paths(tmp_path):
    """Search/blend/mix results equal the materialized path's values."""
    # a fixture with few expert rows so mix_expert_rows must append copies
    data = _corpus_dir(tmp_path)
    games = [
        json.loads(line)
        for line in gzip.open(next(data.glob("*.jsonl.gz")), "rt")
    ]
    games[1]["decisions"][0]["source"] = "expert"
    games[1]["decisions"][2]["source"] = "expert"
    for g in games[2:]:
        for d in g["decisions"]:
            d.pop("source", None)
    _write_gz(data / "buf.jsonl.gz", games)
    listed = flatten(load_selfplay([data], 100))
    viewed = SelfplaySamples(SelfplayCorpus([data], 100))
    train_l, _, _ = carve_holdout_indexed(listed, 0.2, 5)
    train_v, _, _ = carve_holdout_indexed(viewed, 0.2, 5)
    swapped_l = search_value_targets(train_l, True)
    swapped_v = search_value_targets(train_v, True)
    assert swapped_l[1] == swapped_v[1]
    assert swapped_l[0] == swapped_v[0].to_list()
    torch.manual_seed(5)
    net_a = ForgePointerNet()
    torch.manual_seed(5)
    net_b = ForgePointerNet()
    blended_l = blend_value_targets(net_a, train_l, 0.3)
    blended_v = blend_value_targets(net_b, train_v, 0.3)
    assert blended_l[1] == blended_v[1]
    assert blended_l[0] == blended_v[0].to_list()
    mixed_l = mix_expert_rows(train_l, 0.3)
    mixed_v = mix_expert_rows(train_v, 0.3)
    assert mixed_l[1] == mixed_v[1]
    assert mixed_l[2] == mixed_v[2]
    assert len(mixed_l[0]) == len(mixed_v[0])
    extra = len(mixed_l[0]) - len(train_l)
    assert extra > 0, "fixture should force appended expert copies"
    for k in range(extra):
        assert mixed_l[0][len(train_l) + k] == mixed_v[0][len(train_v) + k]


def test_run_streamed_end_to_end(tmp_path):
    data = _corpus_dir(tmp_path / "buffer")
    out = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "--data",
            str(data),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch",
            "4",
            "--seed",
            "0",
            "--kl-weighted",
            "--kl-eps",
            "0.01",
            "--expert-policy-weight",
            "2.0",
            "--imitation-epochs",
            "1",
            "--onnx",
        ]
    )
    meta = run(args)
    assert meta["stream_mode"] is True
    assert meta["buffer_games"] == 6
    assert meta["decisions"] == 18
    assert meta["expert_samples"] == 9
    assert (out / "last.pt").exists()
    assert (out / "selfplay_train.json").exists()
    assert (out / "forge_pointer.onnx").exists()
    assert meta["holdout_examples"] > 0


def test_run_materialized_lever_path_still_works(tmp_path):
    """--value-target-nstep keeps the materialized path and still trains."""
    data = _corpus_dir(tmp_path / "buffer")
    out = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "--data",
            str(data),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch",
            "4",
            "--seed",
            "0",
            "--value-target-nstep",
            "1",
        ]
    )
    meta = run(args)
    assert meta["stream_mode"] is False
    assert meta["value_target_nstep"] == 1
    assert meta["buffer_games"] == 6
    assert (out / "last.pt").exists()


def test_validate_decision_shapes_names_the_record():
    """Malformed decisions raise a pinpointed ValueError, not a crash (#96)."""
    from manamind.training.train_selfplay import validate_decision_shapes

    validate_decision_shapes({"battlefield": []}, "buf.jsonl line 3", 0)
    with pytest.raises(ValueError, match="line 3 decision #1: str"):
        validate_decision_shapes("nope", "buf.jsonl line 3", 1)
    with pytest.raises(ValueError, match=r"battlefield\[1\].*str"):
        validate_decision_shapes(
            {"battlefield": [{"name": "x"}, "Forest"]},
            "buf.jsonl line 3",
            0,
        )
    with pytest.raises(ValueError, match=r"hand is int, not a list"):
        validate_decision_shapes({"hand": 5}, "buf.jsonl line 4", 0)


def test_validate_decision_shapes_graveyard_names_are_strings():
    """Graveyard lists encode card-name strings, matching the writer (#96).

    planar-nexus player-view emits ``graveyard: string[]`` and the
    forge-pointer encode path buckets each entry through ``_names``;
    the Dec 31 netbody round-1 run died at the validator otherwise.
    """
    from manamind.training.train_selfplay import validate_decision_shapes

    validate_decision_shapes(
        {
            "battlefield": [{"name": "x"}],
            "hand": [{"name": "y"}],
            "graveyard": ["Burst Lightning"],
            "opp_graveyard": ["Forest"],
        },
        "buf.jsonl line 1",
        4,
    )
    with pytest.raises(
        ValueError, match=r"opp_graveyard\[0\].*card-name string"
    ):
        validate_decision_shapes(
            {"opp_graveyard": [{"name": "x"}]}, "buf.jsonl line 5", 0
        )
    with pytest.raises(ValueError, match=r"graveyard is int, not a list"):
        validate_decision_shapes({"graveyard": 3}, "buf.jsonl line 6", 0)


def test_corpus_rejects_malformed_card_with_location(tmp_path):
    """A non-dict card fails at index time with file/line/position (#96)."""
    path = _corpus_dir(tmp_path) / "buf.jsonl.gz"
    games = [_game(0)]
    games[0]["decisions"][0]["battlefield"] = [{"name": "x"}, "Forest"]
    poisoned = tmp_path / "poison.jsonl.gz"
    _write_gz(poisoned, games)
    with pytest.raises(ValueError, match=r"poison\.jsonl line 1 decision"):
        SelfplayCorpus([path, poisoned], buffer_games=100)
