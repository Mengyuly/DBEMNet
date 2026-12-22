"""DINOv3 ConvNeXt-Tiny backbone loader for DBEMNet.

Constructs the `DINOv3ConvNextModel` computation graph (180 parameter tensors, 27,820,128
parameters, 4 hierarchical stages [96, 192, 384, 768] at strides [1/4, 1/8, 1/16, 1/32]):
  - `pretrained=True` (`init_mode="dinov3"`): Loads DINOv3 LVD-1689M pretrained weights from a local
    directory containing `config.json` + `model.safetensors`, or directly from Hugging Face Hub
    (`facebook/dinov3-convnext-tiny-pretrain-lvd1689m`) for training.
  - `pretrained=False` (`init_mode="config"`): Instantiates the backbone graph directly from bundled
    `configs/dinov3-convnext-tiny/config.json` without downloading external weights (used when
    loading a complete trained DBEMNet `.pth` checkpoint during evaluation and inference).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs" / "dinov3-convnext-tiny"
DEFAULT_HF_HUB_ID = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"


class HFConvNeXtBackbone(nn.Module):
    """Thin adapter exposing the 4 hierarchical DINOv3 ConvNeXt-Tiny stage feature maps to DBEMNet."""

    def __init__(self, model: nn.Module, source: str):
        super().__init__()
        self.model = model
        self.model_dir = source
        self.embed_dims = list(model.config.hidden_sizes)
        self.embed_dim = self.embed_dims[-1]
        self.backbone_name = model.config.model_type

    def forward(self, x: torch.Tensor):
        return self.model(pixel_values=x)

    def get_intermediate_layers(self, x: torch.Tensor, n=None):
        outputs = self.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None or len(hidden_states) < 5:
            raise RuntimeError("DINOv3 ConvNeXt backbone did not return the expected 4 stage feature maps.")
        # hidden_states[0] is stem input; 1..4 correspond to strides 1/4, 1/8, 1/16, 1/32
        return tuple(hidden_states[1:5])


def _resolve_local_dinov3_dir(dinov3_pretrained: str | Path | None) -> Path | None:
    candidates: list[Path] = []
    if dinov3_pretrained:
        p = Path(dinov3_pretrained)
        candidates.extend([p, p / "dinov3-convnext-tiny-pretrain-lvd1689m"])
    candidates.extend([
        REPO_ROOT / "weights" / "dinov3-convnext-tiny-pretrain-lvd1689m",
        REPO_ROOT / "checkpoints" / "dinov3-convnext-tiny-pretrain-lvd1689m",
    ])
    for cand in candidates:
        if (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
            return cand.resolve()
    return None


def _resolve_config_dir(config_dir: str | Path | None = None) -> Path:
    if config_dir is not None:
        p = Path(config_dir)
        for cand in (p, p / "dinov3-convnext-tiny-pretrain-lvd1689m"):
            if (cand / "config.json").is_file():
                return cand.resolve()
    if (DEFAULT_CONFIG_DIR / "config.json").is_file():
        return DEFAULT_CONFIG_DIR.resolve()
    raise FileNotFoundError(f"Missing ConvNeXt-Tiny config.json at {DEFAULT_CONFIG_DIR}")


def load_convnext_tiny_backbone(
    pretrained: bool = True,
    dinov3_pretrained: str | Path | None = None,
    config_dir: str | Path | None = None,
    quiet: bool = False,
) -> HFConvNeXtBackbone:
    """Instantiate DINOv3 `DINOv3ConvNextModel` either from pretrained weights or offline config."""
    try:
        from transformers import AutoConfig, AutoModel
    except ImportError as exc:
        raise ImportError(
            "transformers>=4.56.0 is required for DINOv3ConvNextModel (`pip install -r requirements.txt`)."
        ) from exc

    if pretrained:
        local_dir = _resolve_local_dinov3_dir(dinov3_pretrained)
        if local_dir is not None:
            source = str(local_dir)
            if not quiet:
                print(f"[Backbone] Loading local DINOv3 ConvNeXt-Tiny from: {source}", flush=True)
            model = AutoModel.from_pretrained(source, local_files_only=True, trust_remote_code=True)
        else:
            hub_id = str(dinov3_pretrained) if dinov3_pretrained else DEFAULT_HF_HUB_ID
            source = hub_id
            if not quiet:
                print(f"[Backbone] Loading DINOv3 ConvNeXt-Tiny from Hugging Face: {hub_id}", flush=True)
            model = AutoModel.from_pretrained(hub_id, trust_remote_code=True)
    else:
        cfg_dir = _resolve_config_dir(config_dir or dinov3_pretrained)
        source = str(cfg_dir)
        if not quiet:
            print(f"[Backbone] Constructing ConvNeXt-Tiny graph from config: {source}", flush=True)
        cfg = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=True)
        model = AutoModel.from_config(cfg, trust_remote_code=True)

    adapter = HFConvNeXtBackbone(model=model, source=source)
    if not quiet:
        print(
            f"[Backbone] Ready: {type(model).__name__} (stages={adapter.embed_dims}, "
            f"params={sum(p.numel() for p in adapter.parameters()):,})",
            flush=True,
        )
    return adapter
