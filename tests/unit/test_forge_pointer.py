"""ForgePointerNet encoding, heads, replies and one training step (#76)."""

import json
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from manamind.models.forge_pointer import (
    CARD_FEATURES,
    CARD_SCHEMA,
    card_feature_width,
    DECK_BUCKETS,
    DECK_DIM,
    GLOBAL_FEATURES,
    HISTORY_FEATURES,
    NAME_DIM,
    ActOutput,
    ForgePointerNet,
    ImitateOutput,
    actor_critic_loss,
    card_features,
    deck_bucket,
    global_features,
    imitation_loss,
    life_potential,
    load_pointer_net,
    opp_history_features,
    state_feature_width,
    shaped_returns,
)
from manamind.training.train_forge import (
    EXPERT_DATA,
    evaluate,
    load_expert_data,
    net_size_kwargs,
    train,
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
FOREST = {
    "name": "Forest",
    "type": "Basic Land - Forest",
    "cost": "no cost",
    "cmc": 0,
    "creature": False,
    "land": True,
    "power": 0,
    "toughness": 0,
    "tapped": False,
    "sick": False,
}
VIEW = {
    "turn": 3,
    "phase": "MAIN1",
    "active": True,
    "life": [18, 20],
    "hand": [BEAR, FOREST],
    "opp_hand_size": 5,
    "battlefield": [FOREST, BEAR],
    "opp_battlefield": [BEAR],
    "graveyard": ["Shock"],
    "opp_graveyard": [],
    "library": [50, 51],
}
PRIORITY = dict(
    VIEW,
    t="priority",
    options=[
        {
            "text": "Forest | play",
            "land": True,
            "spell": False,
            "card": FOREST,
        },
        {"text": "Bears | cast", "land": False, "spell": True, "card": BEAR},
    ],
)
ATTACK = dict(VIEW, t="attack", phase="COMBAT_DECLARE_ATTACKERS")
ATTACK["options"] = [BEAR, BEAR]
BLOCK = dict(
    VIEW,
    t="block",
    phase="COMBAT_DECLARE_BLOCKERS",
    attackers=[BEAR],
    blockers=[BEAR, BEAR, BEAR],
)


def _history_summary() -> dict:
    """A small but complete ``OpponentHistorySummary`` from the tracker."""
    return {
        "turn": 5,
        "buckets": [
            {
                "landsPlayed": 1,
                "creaturesPlayed": 1,
                "otherPermanentsPlayed": 0,
                "creaturesToGraveyard": 0,
                "otherToGraveyard": 0,
                "handSizeSum": 5,
                "handSizeSamples": 1,
            },
            {
                "landsPlayed": 1,
                "creaturesPlayed": 2,
                "otherPermanentsPlayed": 0,
                "creaturesToGraveyard": 1,
                "otherToGraveyard": 0,
                "handSizeSum": 12,
                "handSizeSamples": 2,
            },
            {},
            {},
        ],
        "totals": {
            "landsPlayed": 2,
            "creaturesPlayed": 3,
            "otherPermanentsPlayed": 0,
            "creaturesToGraveyard": 1,
            "otherToGraveyard": 0,
            "observations": 6,
        },
        "oppManaPool": {
            "W": 0,
            "U": 0,
            "B": 0,
            "R": 2,
            "G": 0,
            "C": 0,
            "other": 0,
        },
        "oppAttackersThisCombat": 0,
        "oppBlockersThisCombat": 0,
        "oppGraveyardSize": 3,
    }


def test_feature_sizes_and_pips() -> None:
    f = card_features(BEAR)
    assert len(f) == CARD_FEATURES
    assert f[1] == 1.0  # creature
    assert len(global_features(PRIORITY)) == GLOBAL_FEATURES
    hybrid = card_features(dict(BEAR, cost="{2}{G/W}{X}"))
    assert len(hybrid) == CARD_FEATURES


def test_schema_v5_combat_fields() -> None:
    # Pre-v5 decision dicts (no combat keys) encode the new slots as zeros.
    legacy = card_features(BEAR)
    # v6 net-body slots now sit after combat; check combat at [-6:-3].
    assert legacy[-6:-3] == [0.0, 0.0, 0.0]
    # v5 appends atk/blk/blockcnt per card; blockcnt saturates at 5
    # blockers.
    attacking = card_features(dict(BEAR, atk=True, blk=False, blockcnt=2))
    assert attacking[-6:-3] == [1.0, 0.0, 0.4]
    blocking = card_features(dict(BEAR, atk=False, blk=True, blockcnt=0))
    assert blocking[-6:-3] == [0.0, 1.0, 0.0]
    saturated = card_features(dict(BEAR, atk=True, blk=False, blockcnt=9))
    assert saturated[-6:-3] == [1.0, 0.0, 1.0]
    assert len(attacking) == CARD_FEATURES == 47
    assert len(global_features(PRIORITY)) == GLOBAL_FEATURES


def test_schema_v6_net_body_fields() -> None:
    # Pre-v6 decisions (no counter keys) reduce the net body to the
    # printed stats; only the persistent-counter slot encodes as zero.
    legacy = card_features(BEAR)
    assert legacy[-3:] == [0.2, 0.2, 0.0]
    # Mossborn Hydra: 0/0 printed body with three +1/+1 counters encodes
    # the 3/3 effective body the v3 layout could not see.
    hydra = card_features(dict(BEAR, power=0, toughness=0, p1p1=3))
    assert hydra[-3:] == [0.3, 0.3, 0.0]
    # The raw counter delta drives the net body, not the capped v4 slots.
    boosted = card_features(dict(BEAR, p1p1=9))
    assert boosted[-3:] == [1.1, 1.1, 0.0]
    # -1/-1 counters clamp the net body at zero, never negative.
    shrunk = card_features(dict(BEAR, m1m1=5))
    assert shrunk[-3:] == [0.0, 0.0, 0.0]
    # Quest and other persistent counters land in the cnt slot, saturated
    # at five; the bridge does not emit it yet.
    quest = card_features(dict(BEAR, cnt=9))
    assert quest[-1] == 1.0
    assert len(hydra) == CARD_FEATURES == 47
    assert len(global_features(PRIORITY)) == GLOBAL_FEATURES


def test_load_pointer_net_pads_old_card_widths(tmp_path: Path) -> None:
    net = ForgePointerNet()
    full = net.state_dict()["card_mlp.0.weight"]
    name_cols = full[:, full.shape[1] - NAME_DIM :]
    # v5/v4/v3 checkpoints carry a narrower card-feature block with the
    # name-embedding columns right after it; the net-body slots slot in
    # between, so the zero pad is inserted, not appended.
    for old_card, pad in ((44, 3), (41, 6), (23, 24)):
        state = dict(net.state_dict())
        state["card_mlp.0.weight"] = torch.cat(
            [full[:, :old_card], name_cols], dim=1
        )
        path = tmp_path / f"card{old_card}.pt"
        torch.save({"network": state, "config": {}}, path)
        loaded, _ = load_pointer_net(str(path))
        w = loaded.card_mlp[0].weight
        assert w.shape[1] == CARD_FEATURES + NAME_DIM
        assert torch.equal(w[:, :old_card], full[:, :old_card])
        assert torch.equal(
            w[:, old_card : old_card + pad],
            torch.zeros(w.shape[0], pad),
        )
        assert torch.equal(w[:, CARD_FEATURES:], name_cols)


def test_load_pointer_net_rejects_unknown_card_width(tmp_path: Path) -> None:
    net = ForgePointerNet()
    state = dict(net.state_dict())
    state["card_mlp.0.weight"] = net.state_dict()["card_mlp.0.weight"][:, :45]
    path = tmp_path / "bad.pt"
    torch.save({"network": state, "config": {}}, path)
    with pytest.raises(ValueError, match="card_mlp"):
        load_pointer_net(str(path))


def test_heads_shapes() -> None:
    net = ForgePointerNet()
    s = net.encode_state(PRIORITY)
    assert s.shape == (net.state_dim,)
    assert net.priority_logits(s, PRIORITY["options"]).shape == (3,)
    assert net.priority_logits(s, []).shape == (1,)
    assert net.attack_logits(s, ATTACK["options"]).shape == (2,)
    assert net.block_logits(
        s, BLOCK["blockers"], BLOCK["attackers"]
    ).shape == (
        3,
        2,
    )
    empty = net.encode_state({"t": "priority"})
    assert empty.shape == (net.state_dim,)


def test_replies_are_valid() -> None:
    torch.manual_seed(0)
    net = ForgePointerNet()
    for _ in range(20):
        r = net.act(PRIORITY).reply
        assert r in {"0", "1", "-1"}
        r = net.act(ATTACK).reply
        assert all(int(i) in (0, 1) for i in r.split())
        r = net.act(BLOCK).reply
        for pair in r.split():
            b, a = map(int, pair.split(":"))
            assert 0 <= b < 3 and a == 0
    g = net.act(PRIORITY, greedy=True)
    assert g.reply == net.act(PRIORITY, greedy=True).reply


def test_loss_backprops() -> None:
    net = ForgePointerNet()
    steps = [net.act(PRIORITY), net.act(ATTACK), net.act(BLOCK)]
    loss, stats = actor_critic_loss(steps, 1.0)
    loss.backward()
    assert net.pass_token.grad is not None
    assert {"loss", "policy", "value", "entropy"} <= set(stats)


_FAKE_SRC = """
    import json, sys
    VIEW = json.loads(sys.argv[1])
    def out(m):
        print("@@MM " + json.dumps(m), flush=True)
    out({"t": "ready"})
    n = 0
    for g in range(4):
        for kind in ("priority", "attack", "block"):
            out(VIEW[kind]); sys.stdin.readline(); n += 1
        out({"t": "game_over", "game": g,
             "result": "win" if g % 2 else "loss", "turns": 5})
    out({"t": "done", "decisions": n, "fallbacks": 0, "errors": 0})
    """
FAKE = textwrap.dedent(_FAKE_SRC)


def test_train_against_fake_bridge(tmp_path: Path) -> None:
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    views = json.dumps(
        {"priority": PRIORITY, "attack": ATTACK, "block": BLOCK}
    )
    out = tmp_path / "run"
    meta = train(
        [sys.executable, str(script), views],
        None,
        games=4,
        out_dir=out,
        update_every=2,
    )
    assert meta["games"] == 4 and meta["wins"] == 2
    lines = (out / "log.jsonl").read_text().splitlines()
    assert len(lines) == 4
    assert sum("updated" in json.loads(x) for x in lines) == 2
    net, m = load_pointer_net(str(out / "last.pt"))
    assert m["games"] == 4
    assert net.act(PRIORITY).reply in {"0", "1", "-1"}


def test_evaluate_scores_checkpoints_without_training(
    tmp_path: Path,
) -> None:
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    views = json.dumps(
        {"priority": PRIORITY, "attack": ATTACK, "block": BLOCK}
    )
    net = ForgePointerNet()
    ckpt = tmp_path / "bc.pt"
    torch.save(
        {
            "network": net.state_dict(),
            "config": {"card_dim": 64, "state_dim": 128},
            "meta": {"games": 1000},
        },
        ckpt,
    )
    before = {k: v.clone() for k, v in net.state_dict().items()}
    out = tmp_path / "eval"
    summary = evaluate(
        [sys.executable, str(script), views],
        None,
        [ckpt],
        games=4,
        out_dir=out,
        labels=["run/bc.pt"],
    )
    rows = summary["eval"]
    assert [r["mode"] for r in rows] == ["greedy", "sample"]
    for r in rows:
        assert r["ckpt"] == "run/bc.pt" and r["trained_games"] == 1000
        assert r["games"] == 4 and r["wins"] == 2 and r["win_rate"] == 0.5
        assert r["avg_turns"] == 5.0
    lines = [
        json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()
    ]
    assert len(lines) == 8 and all(x["phase"] == "eval" for x in lines)
    assert (out / "eval_summary.json").exists()
    assert not (out / "last.pt").exists()
    saved = torch.load(ckpt, weights_only=False)["network"]
    assert all(torch.equal(saved[k], before[k]) for k in before)


def test_evaluate_rejects_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        evaluate([], None, [], 1, tmp_path, modes=["argmax"])


def test_shaped_returns_default_is_game_result() -> None:
    assert shaped_returns(-1.0, [0.0, 0.0, 0.0]) == [-1.0, -1.0, -1.0]


def test_shaped_returns_credit_life_swings() -> None:
    # lead goes 0 -> +0.5 -> 0; result is a loss
    out = shaped_returns(-1.0, [0.0, 0.5, 0.0], gamma=0.5, shaping_coef=1.0)
    # r = [+0.5, -0.5, -1.0]
    assert out[2] == pytest.approx(-1.0)
    assert out[1] == pytest.approx(-0.5 + 0.5 * -1.0)
    assert out[0] == pytest.approx(0.5 + 0.5 * out[1])
    assert out[0] > out[1]


def test_life_potential() -> None:
    assert life_potential({"life": [18, 20]}) == pytest.approx(-0.1)
    assert life_potential({}) == 0.0


def test_loss_skips_single_choice_steps() -> None:
    v = torch.zeros((), requires_grad=True)
    lp = torch.zeros((), requires_grad=True)
    forced = ActOutput("-1", lp * 1.0, torch.zeros(()), v * 1.0)
    real = ActOutput("0", lp * 1.0 - 0.7, torch.tensor(0.69), v * 1.0)
    _, stats = actor_critic_loss(
        [forced, real],
        -1.0,
        potentials=[0.0, 0.1],
        gamma=0.9,
        shaping_coef=1.0,
    )
    assert stats["choice_frac"] == pytest.approx(0.5)
    assert stats["entropy"] == pytest.approx(0.69, abs=1e-4)
    assert stats["adv_abs"] > 0


# -- imitation warm start (#79) ---------------------------------------------
def _labelled() -> list:
    # ATTACK and BLOCK list identical bears, so only labels that treat them
    # alike are learnable: attack with both, block with none.
    return [
        dict(PRIORITY, expert=1),
        dict(ATTACK, expert=[0, 1]),
        dict(BLOCK, expert=[]),
    ]


def test_imitate_scores_expert_choice() -> None:
    net = ForgePointerNet()
    outs = [net.imitate(d) for d in _labelled()]
    assert all(o.labelled and o.choice for o in outs)
    assert all(float(o.log_prob.detach()) <= 0.0 for o in outs)
    # priority: log-prob of option 1 under the softmax over 2 options + pass
    state = net.encode_state(PRIORITY)
    ref = torch.log_softmax(
        net.priority_logits(state, PRIORITY["options"]), -1
    )[1]
    assert torch.allclose(outs[0].log_prob, ref)


def test_imitate_skips_unusable_labels() -> None:
    net = ForgePointerNet()
    assert not net.imitate(PRIORITY).labelled  # no expert field
    assert not net.imitate(dict(PRIORITY, expert=-2)).labelled
    passing = net.imitate(dict(PRIORITY, options=[], expert=0))
    assert passing.labelled and not passing.choice


def test_imitation_loss_backprops_and_learns() -> None:
    torch.manual_seed(0)
    net = ForgePointerNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    data = _labelled()
    first = None
    for _ in range(60):
        loss, stats = imitation_loss(
            [net.imitate(d) for d in data], [1.0, 1.0, 1.0]
        )
        first = stats["bc_nll"] if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert stats["bc_nll"] < 0.1 * first
    assert stats["bc_acc"] == 1.0 and stats["labelled_frac"] == 1.0
    assert net.act(data[0], greedy=True).reply == "1"
    assert net.act(data[1], greedy=True).reply == "0 1"
    assert net.act(data[2], greedy=True).reply == ""


_EXPERT_FAKE_SRC = """
    import json, sys
    VIEW = json.loads(sys.argv[1])
    expert = "-Dmanamind.expert=true" in sys.argv
    def out(m):
        print("@@MM " + json.dumps(m), flush=True)
    out({"t": "ready"})
    n = 0
    for g in range(6):
        for kind in ("priority", "attack", "block"):
            m = dict(VIEW[kind])
            if not expert:
                m.pop("expert", None)
            out(m)
            reply = sys.stdin.readline().strip()
            assert (reply == "e") == expert, reply
            n += 1
        out({"t": "game_over", "game": g,
             "result": "win" if g % 2 else "loss", "turns": 5})
    out({"t": "done", "decisions": n, "fallbacks": 0, "errors": 0})
    """
EXPERT_FAKE = textwrap.dedent(_EXPERT_FAKE_SRC)


def test_train_imitates_then_switches_to_rl(tmp_path: Path) -> None:
    script = tmp_path / "fake.py"
    script.write_text(EXPERT_FAKE)
    p, a, b = _labelled()
    views = json.dumps({"priority": p, "attack": a, "block": b})
    cmd = [sys.executable, str(script), views]
    out = tmp_path / "run"
    meta = train(
        cmd,
        None,
        games=6,
        out_dir=out,
        update_every=2,
        expert_command=cmd + ["-Dmanamind.expert=true"],
        expert_games=4,
        bc_epoch_count=2,
        bc_batch=4,
    )
    assert meta["games"] == 6 and meta["bc_done"]
    assert meta["rl_games_this_run"] == 2 and meta["wins"] == 1
    recs = [
        json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()
    ]
    phases = [r.get("phase") for r in recs if "game" in r]
    assert phases == ["imitate"] * 4 + ["rl"] * 2
    epochs = [r for r in recs if "bc_epoch" in r]
    assert [r["bc_epoch"] for r in epochs] == [1, 2]
    assert epochs[0]["train_rows"] == 12 and "val_rows" not in epochs[0]
    assert (out / "bc.pt").exists()
    games = load_expert_data(out / EXPERT_DATA)
    assert len(games) == 4 and len(games[0]["decisions"]) == 3
    assert games[1]["returns"] == [1.0, 1.0, 1.0]


def test_resume_past_imitation_goes_straight_to_rl(tmp_path: Path) -> None:
    script = tmp_path / "fake.py"
    script.write_text(EXPERT_FAKE)
    p, a, b = _labelled()
    cmd = [
        sys.executable,
        str(script),
        json.dumps({"priority": p, "attack": a, "block": b}),
    ]
    out = tmp_path / "run"
    train(
        cmd,
        None,
        games=2,
        out_dir=out,
        expert_command=cmd + ["-Dmanamind.expert=true"],
        expert_games=2,
    )
    meta = train(
        cmd,
        None,
        games=2,
        out_dir=out,
        resume=out / "last.pt",
        expert_command=cmd + ["-Dmanamind.expert=true"],
        expert_games=2,
    )
    assert meta["games"] == 4 and meta["rl_games_this_run"] == 2


def test_deck_bucket_matches_the_host_hash() -> None:
    assert deck_bucket("") == 0
    assert deck_bucket("red") == deck_bucket("RED")
    for name in ("red", "green", "deck-123456789"):
        assert 1 <= deck_bucket(name) < DECK_BUCKETS
    assert deck_bucket("red") != deck_bucket("green")


def test_deck_identity_zero_init_is_a_noop() -> None:
    net = ForgePointerNet()
    with torch.no_grad():
        base = net.encode_state(PRIORITY)
        named = net.encode_state(dict(PRIORITY, deck="red", opp_deck="green"))
    assert base.shape == (net.state_dim,)
    assert torch.equal(base, named)


def test_deck_identity_learns_deck_vectors() -> None:
    torch.manual_seed(0)
    net = ForgePointerNet()
    with torch.no_grad():
        net.deck_emb.weight.copy_(torch.randn_like(net.deck_emb.weight))
        a = net.encode_state(dict(PRIORITY, deck="red", opp_deck="green"))
        b = net.encode_state(dict(PRIORITY, deck="green", opp_deck="red"))
        legacy = net.encode_state(PRIORITY)
    assert a.shape == (net.state_dim,)
    assert not torch.equal(a, b)
    assert not torch.equal(a, legacy)


def test_load_pointer_net_pads_a_v1_checkpoint(tmp_path: Path) -> None:
    net = ForgePointerNet()
    zones = 3 * 2 * net.card_dim + 2 * NAME_DIM
    state = {
        k: v
        for k, v in net.state_dict().items()
        if not k.startswith("deck_emb.")
    }
    state["state_mlp.0.weight"] = state["state_mlp.0.weight"][
        :, : zones + GLOBAL_FEATURES
    ]
    path = tmp_path / "v1.pt"
    torch.save({"network": state, "config": {}}, path)
    loaded, _ = load_pointer_net(str(path))
    with torch.no_grad():
        # The zero-initialized deck embeddings make the loaded net exactly
        # the v1 net, deck names included: identity starts as no-op.
        moved = dict(PRIORITY, deck="red", opp_deck="green")
        assert torch.equal(
            loaded.encode_state(moved), net.encode_state(PRIORITY)
        )


def test_deck_dim_is_the_warm_start_pad() -> None:
    # Widths stack by schema: v6 adds the opponent-attention output
    # (card_dim wide) after the history inputs; deck identity and history
    # pad older checkpoints on the right the same way.
    zones = 3 * 2 * ForgePointerNet().card_dim + 2 * NAME_DIM
    net = ForgePointerNet()
    assert (
        net.state_mlp[0].in_features
        == zones
        + GLOBAL_FEATURES
        + 2 * DECK_DIM
        + HISTORY_FEATURES
        + net.card_dim
    )


def test_opp_history_features_layout() -> None:
    summary = _history_summary()
    feats = opp_history_features(dict(PRIORITY, opp_history=summary))
    assert len(feats) == HISTORY_FEATURES
    # Buckets are oldest first; a bucket's played count scales by 10.
    assert feats[0] == 1 / 10
    # Hand size average: the bucket's sum over its samples, scaled by 7.
    assert feats[5] == pytest.approx(5 / 1 / 7)
    assert feats[7 + 5] == pytest.approx(12 / 2 / 7)
    # Empty buckets flatten to zeros, as does a missing opp_history.
    assert feats[14:28] == [0.0] * 14
    assert opp_history_features(PRIORITY) == [0.0] * HISTORY_FEATURES
    assert (
        opp_history_features({"opp_history": {}}) == [0.0] * HISTORY_FEATURES
    )
    # Totals' observations open the tail; the mana pool follows, red
    # scaled by 10.
    assert feats[28] == pytest.approx(6 / 200)
    assert feats[28 + 4] == 0.2
    # Live combat counts and the graveyard close the vector.
    assert feats[-3:] == [0.0, 0.0, 3 / 20]


def test_opp_history_partial_summary_pads_to_zeros() -> None:
    summary = _history_summary()
    partial = opp_history_features(
        {"opp_history": {"buckets": summary["buckets"][:1]}}
    )
    full = opp_history_features({"opp_history": summary})
    assert partial[:7] == full[:7]
    assert partial[7:] == [0.0] * (HISTORY_FEATURES - 7)


def test_load_pointer_net_pads_a_v2_checkpoint(tmp_path: Path) -> None:
    net = ForgePointerNet()
    zones = 3 * 2 * net.card_dim + 2 * NAME_DIM
    state = net.state_dict()
    state["state_mlp.0.weight"] = state["state_mlp.0.weight"][
        :, : zones + GLOBAL_FEATURES + 2 * DECK_DIM
    ]
    path = tmp_path / "v2.pt"
    torch.save({"network": state, "config": {}}, path)
    loaded, _ = load_pointer_net(str(path))
    with torch.no_grad():
        # The zero-padded history columns make the loaded net exactly the
        # v2 net, opp_history included: identity starts as no-op.
        with_hist = dict(PRIORITY, opp_history=_history_summary())
        assert torch.equal(
            loaded.encode_state(with_hist), net.encode_state(PRIORITY)
        )
        assert torch.equal(
            loaded.encode_state(PRIORITY), net.encode_state(PRIORITY)
        )


def test_net_size_kwargs_defaults_empty() -> None:
    assert net_size_kwargs(None, None) == {}


def test_net_size_kwargs_widths_flow_into_net() -> None:
    kwargs = net_size_kwargs(96, 192)
    assert kwargs == {"card_dim": 96, "state_dim": 192}
    net = ForgePointerNet(**kwargs)
    assert net.card_dim == 96
    assert net.state_dim == 192


def test_net_size_kwargs_single_override() -> None:
    assert net_size_kwargs(None, 256) == {"state_dim": 256}
    assert net_size_kwargs(32, None) == {"card_dim": 32}


@pytest.mark.parametrize("bad", [0, -1])
def test_net_size_kwargs_rejects_nonpositive(bad: int) -> None:
    with pytest.raises(ValueError):
        net_size_kwargs(bad, None)
    with pytest.raises(ValueError):
        net_size_kwargs(None, bad)


def test_imitation_loss_weights_rescale_policy() -> None:
    steps = [
        ImitateOutput(torch.tensor(-0.2), torch.tensor(0.0), True, True, True),
        ImitateOutput(
            torch.tensor(-0.8), torch.tensor(0.0), True, True, False
        ),
        ImitateOutput(
            torch.tensor(-0.5), torch.tensor(0.0), False, False, False
        ),
    ]
    returns = [0.0, 0.0, 0.0]
    _, stats_w = imitation_loss(steps, returns, weights=[1.0, 3.0, 9.0])
    assert stats_w["bc_nll"] == pytest.approx((1.0 * 0.2 + 3.0 * 0.8) / 4.0)
    assert stats_w["bc_acc"] == pytest.approx(0.5)
    assert stats_w["labelled_frac"] == pytest.approx(2.0 / 3.0)
    _, stats_u = imitation_loss(steps, returns)
    assert stats_u["bc_nll"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        imitation_loss(steps, returns, weights=[1.0, 3.0])


def test_card_feature_widths_and_slices() -> None:
    for schema, width in ((3, 23), (4, 41), (5, 44), (6, 47)):
        assert len(card_features(BEAR, schema)) == width
    full = card_features(BEAR)
    for schema in (3, 4, 5):
        assert (
            card_features(BEAR, schema)
            == full[: card_feature_width(schema)]
        )
    with pytest.raises(ValueError, match="card schema"):
        card_features(BEAR, 7)
    with pytest.raises(ValueError, match="card schema"):
        card_feature_width(2)
    assert card_feature_width(CARD_SCHEMA) == CARD_FEATURES == 47


def test_net_pinned_schema_builds_narrow() -> None:
    net = ForgePointerNet(card_dim=8, state_dim=16, card_schema=5)
    assert net.card_mlp[0].in_features == 44 + NAME_DIM
    assert net.state_mlp[0].in_features == state_feature_width(5, 8)
    assert not hasattr(net, "opp_attn_q")
    s = net.encode_state(PRIORITY)
    assert s.shape == (16,)
    assert net.priority_logits(s, PRIORITY["options"]).shape == (3,)
    # The default net is unchanged: v6 width and the attention modules.
    wide = ForgePointerNet()
    assert wide.card_mlp[0].in_features == CARD_FEATURES + NAME_DIM
    assert wide.state_mlp[0].in_features == state_feature_width(6, 64)
    assert hasattr(wide, "opp_attn_q")


def test_load_pointer_net_pinned_schema_exact(tmp_path: Path) -> None:
    net = ForgePointerNet(card_dim=8, state_dim=16, card_schema=5)
    state = net.state_dict()
    # With the schema in the config and pinned: exact, no padding.
    path = tmp_path / "v5cfg.pt"
    torch.save(
        {
            "network": state,
            "config": {
                "card_dim": 8,
                "state_dim": 16,
                "card_schema": 5,
            },
        },
        path,
    )
    loaded, _ = load_pointer_net(str(path), card_schema=5)
    for key, tensor in state.items():
        assert torch.equal(loaded.state_dict()[key], tensor)
    # The wide2 case: a v5 checkpoint written before the config field,
    # loaded with the schema pinned from the CLI.
    path2 = tmp_path / "v5legacy.pt"
    # rounds/0009's case: card_dim/state_dim in the config, the schema
    # field predating it.
    torch.save(
        {"network": state, "config": {"card_dim": 8, "state_dim": 16}},
        path2,
    )
    loaded2, _ = load_pointer_net(str(path2), card_schema=5)
    assert loaded2.card_mlp[0].in_features == 44 + NAME_DIM
    assert torch.equal(
        loaded2.state_dict()["card_mlp.0.weight"],
        state["card_mlp.0.weight"],
    )
    assert torch.equal(
        loaded2.state_dict()["state_mlp.0.weight"],
        state["state_mlp.0.weight"],
    )


def test_load_pointer_net_pinned_state_pad(tmp_path: Path) -> None:
    net = ForgePointerNet(card_dim=8, state_dim=16, card_schema=5)
    state = dict(net.state_dict())
    full = state["state_mlp.0.weight"]
    v2 = full[:, : state_feature_width(2, 8)]
    state["state_mlp.0.weight"] = v2
    path = tmp_path / "v2.pt"
    torch.save(
        {"network": state, "config": {"card_dim": 8, "state_dim": 16}},
        path,
    )
    loaded, _ = load_pointer_net(str(path), card_schema=5)
    w = loaded.state_mlp[0].weight
    assert w.shape[1] == state_feature_width(5, 8)
    assert torch.equal(w[:, : v2.shape[1]], v2)
    assert torch.equal(
        w[:, v2.shape[1] :],
        torch.zeros(w.shape[0], full.shape[1] - v2.shape[1]),
    )


def test_load_pointer_net_pinned_rejects_wider(tmp_path: Path) -> None:
    wide = ForgePointerNet(card_dim=8, state_dim=16)
    path = tmp_path / "v6.pt"
    torch.save({"network": wide.state_dict(), "config": {}}, path)
    with pytest.raises(ValueError, match="card_mlp"):
        load_pointer_net(str(path), card_schema=5)
