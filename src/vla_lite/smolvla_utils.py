"""Loading and dummy inputs for SmolVLA."""

from collections import defaultdict

import torch
from lerobot.configs.types import FeatureType
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def load_smolvla(model: str, device: str = "cuda"):
    """Return (policy, preprocessor, postprocessor)."""
    policy = SmolVLAPolicy.from_pretrained(model).to(device).eval()
    try:
        pre, post = make_pre_post_processors(policy.config, pretrained_path=model)
    except Exception as e:  # noqa: BLE001 - checkpoints without saved processors
        print(f"[warn] no saved processors in {model} ({e}); using fresh ones without stats")
        pre, post = make_smolvla_pre_post_processors(policy.config, dataset_stats=None)
    return policy, pre, post


def dummy_observation(policy: SmolVLAPolicy, task: str, batch_size: int = 1) -> dict:
    """Random images / zero state shaped like the policy's inputs (before preprocessing)."""
    obs = {"task": [task] * batch_size}
    for key, feat in policy.config.input_features.items():
        if feat.type == FeatureType.VISUAL:
            obs[key] = torch.rand(batch_size, *feat.shape)  # float image in [0, 1], (B, C, H, W)
        elif feat.type == FeatureType.STATE:
            obs[key] = torch.zeros(batch_size, *feat.shape)
    return obs


def param_breakdown(policy: torch.nn.Module) -> dict[str, float]:
    """Parameter count (M) per SmolVLA component."""
    groups: dict[str, int] = defaultdict(int)
    for name, p in policy.named_parameters():
        if "vision_model" in name:
            key = "vision encoder"
        elif "lm_expert" in name:
            key = "action expert"
        elif "text_model" in name:
            key = "language model"
        else:
            key = "projections / other"
        groups[key] += p.numel()
    return {k: v / 1e6 for k, v in groups.items()}
