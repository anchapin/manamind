"""Opponent-board cross-attention (schema v6, manamind #96).

Covers the attention math, the zero-init v5 equivalence at step 0, the
compat loader's width chain, and ONNX export parity with the attention
active.
"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_forge_pointer import (  # noqa: E402
    PRIORITY,
    VIEW,
)

from manamind.models import forge_pointer_onnx as fo  # noqa: E402
from manamind.models.forge_pointer import (  # noqa: E402
    ForgePointerNet,
    global_features,
    load_pointer_net,
    opp_history_features,
)

SMALL = {"card_dim": 16, "state_dim": 32}
TOL = 1e-5


def _net() -> ForgePointerNet:
    torch.manual_seed(0)
    return ForgePointerNet(**SMALL).eval()


def _activate(net: ForgePointerNet) -> None:
    """Give the attention non-trivial weights (zero-init would hide it)."""
    with torch.no_grad():
        for lin in (
            net.opp_attn_q,
            net.opp_attn_k,
            net.opp_attn_v,
            net.opp_attn_out,
        ):
            lin.weight.copy_(torch.randn_like(lin.weight) * 0.5)


def test_attention_zero_at_init_and_on_empty_board() -> None:
    net = _net()
    own = net._pool(net.encode_cards(VIEW["battlefield"]))
    active = net.opp_attention(own, net.encode_cards(VIEW["opp_battlefield"]))
    assert torch.all(active == 0)
    empty = net.opp_attention(own, net.encode_cards([]))
    assert torch.all(empty == 0)


def _v5_parts(net: ForgePointerNet, d) -> list:
    """The pre-v6 state inputs, in loader column order."""
    return [
        net._pool(net.encode_cards(d["hand"])),
        net._pool(net.encode_cards(d["battlefield"])),
        net._pool(net.encode_cards(d["opp_battlefield"])),
        net._names(d["graveyard"]),
        net._names(d["opp_graveyard"]),
        torch.tensor(global_features(d), dtype=torch.float32),
        net.deck_identity(d),
        torch.tensor(opp_history_features(d), dtype=torch.float32),
    ]


def test_encode_state_equals_v5_formula_at_init() -> None:
    net = _net()
    # The v6 state input is the v5 layout plus a trailing attention slot,
    # which is zero at init; the equivalence is the load contract.
    v5 = net.state_mlp(
        torch.cat([*_v5_parts(net, VIEW), torch.zeros(net.card_dim)])
    )
    assert torch.equal(v5, net.encode_state(VIEW))


def test_attention_matches_manual_math() -> None:
    net = _net()
    _activate(net)
    own = net._pool(net.encode_cards(VIEW["battlefield"]))
    cards = net.encode_cards(VIEW["opp_battlefield"])
    heads = net.opp_attn_heads
    dk = net.card_dim // heads
    with torch.no_grad():
        q = net.opp_attn_q(own)
        k = net.opp_attn_k(cards)
        v = net.opp_attn_v(cards)
        manual = torch.zeros(net.card_dim)
        for h in range(heads):
            qs = q[h * dk : (h + 1) * dk]
            scores = (k[:, h * dk : (h + 1) * dk] @ qs) / math.sqrt(dk)
            weights = torch.softmax(scores, dim=-1)
            manual[h * dk : (h + 1) * dk] = (
                weights @ v[:, h * dk : (h + 1) * dk]
            )
        want = net.opp_attn_out(manual)
        got = net.opp_attention(own, cards)
    assert torch.allclose(want, got, atol=1e-6)


def test_v5_checkpoint_loads_bit_identical(tmp_path: Path) -> None:
    net = _net()
    _activate(net)
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for key in [k for k in state if k.startswith("opp_attn")]:
        del state[key]
    # A pre-v6 checkpoint's state projection is narrower by exactly the
    # trailing attention columns.
    w = state["state_mlp.0.weight"]
    state["state_mlp.0.weight"] = w[:, : w.shape[1] - net.card_dim].clone()
    path = tmp_path / "v5.pt"
    torch.save({"network": state, "config": dict(SMALL)}, path)
    loaded, meta = load_pointer_net(str(path))
    assert meta is None
    # The checkpoint's own semantics: v5 inputs plus a zero attention
    # slot (the loader pads the stripped columns back as zeros). Compare
    # against that formula, not against the active-attention source net.
    for d in (VIEW, PRIORITY):
        want = net.state_mlp(
            torch.cat([*_v5_parts(net, d), torch.zeros(net.card_dim)])
        )
        assert torch.equal(loaded.encode_state(d), want)
    assert torch.all(loaded.opp_attn_out.weight == 0)


def test_load_rejects_unknown_width(tmp_path: Path) -> None:
    net = _net()
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for key in [k for k in state if k.startswith("opp_attn")]:
        del state[key]
    state["state_mlp.0.weight"] = state["state_mlp.0.weight"][:, :-7].clone()
    path = tmp_path / "bad.pt"
    torch.save({"network": state, "config": dict(SMALL)}, path)
    with pytest.raises(ValueError):
        load_pointer_net(str(path))


def test_export_matches_pytorch_with_active_attention(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    net = _net()
    _activate(net)
    model = fo.export(net, tmp_path)
    assert fo.max_abs_diff(net, model, [PRIORITY]) < TOL
    empty = dict(PRIORITY, opp_battlefield=[])
    assert fo.max_abs_diff(net, model, [empty]) < TOL


def test_attention_gradients_flow() -> None:
    net = _net()
    own = net._pool(net.encode_cards(VIEW["battlefield"]))
    out = net.opp_attention(own, net.encode_cards(VIEW["opp_battlefield"]))
    out.sum().backward()
    out_grad = net.opp_attn_out.weight.grad
    assert out_grad is not None and out_grad.abs().sum() > 0
