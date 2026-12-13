"""ONNX export of ForgePointerNet for host engines (#86)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_forge_pointer import (  # noqa: E402
    ATTACK,
    BEAR,
    BLOCK,
    FOREST,
    PRIORITY,
    VIEW,
    _history_summary,
)

from manamind.models import forge_pointer_onnx as fo  # noqa: E402
from manamind.models.forge_pointer import (  # noqa: E402
    HISTORY_FEATURES,
    ForgePointerNet,
    opp_history_features,
)

TOL = 1e-5


def _net() -> ForgePointerNet:
    torch.manual_seed(0)
    return ForgePointerNet().eval()


def test_export_matches_pytorch_on_every_head(tmp_path: Path) -> None:
    net = _net()
    model = fo.export(net, tmp_path)
    assert fo.max_abs_diff(net, model, [PRIORITY, ATTACK, BLOCK]) < TOL


def test_empty_zones_and_lists_match(tmp_path: Path) -> None:
    net = _net()
    model = fo.export(net, tmp_path)
    bare = {"t": "priority", "turn": 1, "phase": "UPKEEP", "options": []}
    no_attackers = dict(VIEW, t="attack", options=[])
    no_blockers = dict(VIEW, t="block", blockers=[], attackers=[BEAR])
    decisions = [bare, no_attackers, no_blockers]
    assert fo.max_abs_diff(net, model, decisions) < TOL


def test_matchup_export_falls_back_outside_configured_decks(
    tmp_path: Path,
) -> None:
    """A pairing outside the configured decks uses the shared value head.

    Regression: the export trace sample decks (``red``/``green``) are not
    the run's configured matchup decks, so the route row was -1 and the
    gather crashed with ``IndexError: index out of range in self``.
    """
    torch.manual_seed(0)
    net = ForgePointerNet(
        matchup_decks=["red-aggro-gate", "green-ramp-gate"]
    ).eval()
    model = fo.export(net, tmp_path)
    configured = dict(
        PRIORITY, deck="red-aggro-gate", opp_deck="green-ramp-gate"
    )
    outside = dict(PRIORITY, deck="red", opp_deck="green")
    no_deck = dict(PRIORITY)
    assert fo.max_abs_diff(net, model, [configured, outside, no_deck]) < TOL


def test_sizes_other_than_the_trace_sample(tmp_path: Path) -> None:
    net = _net()
    model = fo.export(net, tmp_path)
    many = {"text": "x", "land": False, "spell": True, "card": BEAR}
    wide = dict(VIEW, hand=[BEAR] * 7, battlefield=[FOREST] * 9)
    decisions = [
        dict(wide, t="priority", options=[many] * 6),
        dict(wide, t="attack", options=[BEAR] * 5),
        dict(wide, t="block", blockers=[BEAR] * 4, attackers=[BEAR] * 3),
    ]
    assert fo.max_abs_diff(net, model, decisions) < TOL


def test_schema_lists_inputs_and_version(tmp_path: Path) -> None:
    net = _net()
    fo.export(net, tmp_path)
    schema = json.loads((tmp_path / "forge_pointer.schema.json").read_text())
    assert schema["schema_version"] == fo.SCHEMA_VERSION
    assert schema["inputs"] == list(fo.INPUT_NAMES)
    assert schema["outputs"] == list(fo.OUTPUT_NAMES)
    assert schema["card_dim"] == net.card_dim


def test_cli_exports_a_checkpoint_and_checks_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    net = _net()
    ckpt = tmp_path / "last.pt"
    torch.save({"config": {}, "network": net.state_dict()}, ckpt)
    check = tmp_path / "decisions.jsonl"
    check.write_text(
        "\n".join(json.dumps(d) for d in (PRIORITY, ATTACK, BLOCK)) + "\n"
    )
    out = tmp_path / "out"
    assert fo.main([str(ckpt), str(out), "--check", str(check)]) == 0
    assert (out / "forge_pointer.onnx").exists()
    printed = capsys.readouterr().out
    diff = float(printed.rsplit("=", 1)[1])
    assert diff < TOL


def test_pack_emits_deck_buckets() -> None:
    packed = fo.pack(dict(PRIORITY, deck="Red", opp_deck="green"))
    assert packed["own_deck"].tolist() == [fo.deck_bucket("red")]
    assert packed["opp_deck"].tolist() == [fo.deck_bucket("green")]
    legacy = fo.pack({"t": "priority"})
    assert legacy["own_deck"].tolist() == [0]
    assert legacy["opp_deck"].tolist() == [0]


def test_schema_and_graph_carry_deck_identity(tmp_path: Path) -> None:
    import onnx

    net = _net()
    path = fo.export(net, tmp_path)
    graph = onnx.load(str(path)).graph
    graph_inputs = [i.name for i in graph.input]
    assert graph_inputs[-2:] == ["own_deck", "opp_deck"]
    assert graph_inputs == list(fo.INPUT_NAMES)
    schema = json.loads((tmp_path / "forge_pointer.schema.json").read_text())
    assert schema["deck_buckets"] == 256
    assert schema["deck_fields"] == ["deck", "opp_deck"]


def test_pack_emits_history_vector() -> None:
    with_hist = dict(PRIORITY, opp_history=_history_summary())
    packed = fo.pack(with_hist)
    assert np.allclose(packed["hist"], opp_history_features(with_hist))
    legacy = fo.pack({"t": "priority"})
    assert legacy["hist"].tolist() == [0.0] * HISTORY_FEATURES


def test_schema_and_graph_carry_history(tmp_path: Path) -> None:
    import onnx

    net = _net()
    path = fo.export(net, tmp_path)
    graph = onnx.load(str(path)).graph
    graph_inputs = [i.name for i in graph.input]
    assert "hist" in graph_inputs
    assert graph_inputs == list(fo.INPUT_NAMES)
    schema = json.loads((tmp_path / "forge_pointer.schema.json").read_text())
    assert schema["schema_version"] == 3
    assert schema["history_features"] == HISTORY_FEATURES
    assert len(schema["history_fields"]) == HISTORY_FEATURES
    assert "opp_history" in schema["history_source"]


def test_export_with_history_matches_pytorch(tmp_path: Path) -> None:
    net = _net()
    model = fo.export(net, tmp_path)
    with_hist = dict(
        VIEW, t="priority", options=[], opp_history=_history_summary()
    )
    assert fo.max_abs_diff(net, model, [with_hist]) < TOL
