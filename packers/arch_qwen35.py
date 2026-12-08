#!/usr/bin/env python3
"""arch_qwen35.py — Qwen3.5-hybrid HF naming & geometry adapter for the GOSS packer.

The packer is geometry-driven: d_model, d_ff, layer counts, head counts, RoPE,
and SSM dimensions all come from ``config.json``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen35Hybrid:
    arch_name: str = "qwen35-hybrid"
    tensor_prefix: str = "model.language_model"
    lm_head_name: str = "lm_head.weight"
    embed_name: str = "model.language_model.embed_tokens.weight"
    final_norm_name: str = "model.language_model.norm.weight"

    def layer_prefix(self, il: int) -> str:
        return f"{self.tensor_prefix}.layers.{il}"

    @staticmethod
    def extract_rope_and_norm(cfg: dict) -> tuple[int, float, float]:
        """Return (rope_dim, rope_theta, rms_norm_eps) from HF config.json."""
        tc = cfg.get("text_config", cfg)
        head_dim = int(tc["head_dim"])
        rope_params = tc.get("rope_parameters") or {}
        if "partial_rotary_factor" in rope_params:
            rope_dim = int(round(float(rope_params["partial_rotary_factor"]) * head_dim))
        elif "partial_rotary_factor" in tc:
            rope_dim = int(round(float(tc["partial_rotary_factor"]) * head_dim))
        elif "rotary_dim" in tc:
            rope_dim = int(tc["rotary_dim"])
        else:
            rope_dim = 64
        rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10000000.0)))
        rms_norm_eps = float(tc.get("rms_norm_eps", 1e-6))
        return rope_dim, rope_theta, rms_norm_eps

    def validate_config(self, cfg: dict) -> None:
        """Fail early when the config is not the supported hybrid inventory."""
        tc = cfg.get("text_config", cfg)
        required = (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "layer_types",
            "full_attention_interval",
            "linear_key_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_conv_kernel_dim",
        )
        missing = [k for k in required if k not in tc]
        if missing:
            raise ValueError(
                f"config.json[{self.arch_name}] is missing text_config keys: {missing}"
            )
        layer_types = tc["layer_types"]
        n_layers = int(tc["num_hidden_layers"])
        interval = int(tc["full_attention_interval"])
        if interval <= 0:
            raise ValueError("full_attention_interval must be nonzero")
        if len(layer_types) != n_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries, num_hidden_layers={n_layers}"
            )
        for il, lt in enumerate(layer_types):
            expect_full = ((il + 1) % interval) == 0
            if expect_full and lt != "full_attention":
                raise ValueError(
                    f"layer {il}: layer_types={lt!r} but full_attention_interval={interval}"
                )
            if not expect_full and lt != "linear_attention":
                raise ValueError(
                    f"layer {il}: layer_types={lt!r} but full_attention_interval={interval}"
                )
        if int(tc["hidden_size"]) % 1024 != 0 or int(tc["intermediate_size"]) % 1024 != 0:
            raise ValueError("hidden_size and intermediate_size must be multiples of h_block=1024")


ADAPTERS = {
    "qwen35-hybrid": Qwen35Hybrid(),
}


def get_adapter(name: str = "qwen35-hybrid") -> Qwen35Hybrid:
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown --arch {name!r}; available: {sorted(ADAPTERS)}"
        ) from exc
