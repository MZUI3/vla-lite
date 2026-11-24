"""Weight quantization on small CPU modules."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_lite.quantize import component_of, fake_quantize_weights, parse_spec, quantize_rows


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Linear(8, 8))
        self.text_model = nn.Linear(16, 16)
        self.lm_expert = nn.Linear(16, 16, dtype=torch.bfloat16)
        self.state_proj = nn.Linear(4, 16)
        self.norm = nn.LayerNorm(16)


def test_component_of():
    assert component_of("model.vlm.model.vision_model.encoder.layers.0.fc1") == "vision"
    assert component_of("model.vlm.model.text_model.layers.3.mlp.fc2") == "lm"
    assert component_of("model.vlm_with_expert.lm_expert.layers.3.self_attn.q_proj") == "expert"
    assert component_of("model.state_proj") == "other"


def test_parse_spec():
    assert parse_spec("expert:4") == ("expert", 4)
    assert parse_spec("all:8") == ("all", 8)
    for bad in ("expert", "expert:x", "gripper:4", "lm:1", "lm:32"):
        with pytest.raises(ValueError):
            parse_spec(bad)


@pytest.mark.parametrize("bits", [3, 4, 8])
def test_rows_use_at_most_2_pow_bits_levels_and_error_shrinks(bits):
    torch.manual_seed(0)
    rows = torch.randn(6, 400)
    q = quantize_rows(rows, bits)
    for row in q:
        assert row.unique().numel() <= 2**bits - 1  # symmetric grid: -qmax..qmax
    err = (q - rows).pow(2).mean().sqrt()
    coarser = (quantize_rows(rows, bits - 1) - rows).pow(2).mean().sqrt()
    assert err < coarser


def test_clipping_search_beats_max_scaling_with_outliers():
    torch.manual_seed(0)
    rows = torch.randn(4, 1000)
    rows[:, 0] = 25.0  # one outlier per row
    qmax = 7
    scale = rows.abs().amax(dim=1, keepdim=True) / qmax
    naive = (rows / scale).round().clamp(-qmax, qmax) * scale
    assert (quantize_rows(rows, 4) - rows).pow(2).sum() < (naive - rows).pow(2).sum()


def test_only_the_named_component_changes_and_dtype_is_kept():
    torch.manual_seed(0)
    model = Toy()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    info = fake_quantize_weights(model, "expert", 4)
    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"lm_expert.weight"}
    assert after["lm_expert.weight"].dtype == torch.bfloat16
    assert info["layers"] == 1 and info["params_m"] == pytest.approx(256e-6)
    assert 0 < info["relative_weight_error"] < 1


def test_all_covers_linear_and_conv_but_not_norms_or_biases():
    torch.manual_seed(0)
    model = Toy()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    info = fake_quantize_weights(model, "all", 4)
    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {
        "vision_model.0.weight",
        "vision_model.1.weight",
        "text_model.weight",
        "lm_expert.weight",
        "state_proj.weight",
    }
    assert info["layers"] == 5


def test_unknown_component_is_an_error():
    with pytest.raises(ValueError):
        fake_quantize_weights(nn.Sequential(nn.ReLU()), "expert", 4)
