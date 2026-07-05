#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model-level pseudo-quantization.

Given a model and a config list, this module:
  1. Fake-quantizes the weights of specified modules (in-place).
  2. Registers forward pre-hooks to fake-quantize activations on-the-fly.

Config list format:
  [ [module_name, weight_config, activation_config], ... ]

weight_config / activation_config can be:
  - A QuantConfig object
  - A preset string (e.g. "NVFP4", "INT8_tensor_min-max")
  - None (skip quantization for that component)

Usage:
  from quantize_models import quantize_model
  quantize_model(model, config_list)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# Ensure quantize_tensors is importable from the same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_tensors import fake_quantize, _parse_config


# ───────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────

def _get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    """Retrieve a submodule by its dot-separated name."""
    parts = name.split(".")
    mod = model
    for p in parts:
        if p.isdigit():
            mod = mod[int(p)]
        else:
            mod = getattr(mod, p)
    return mod


def _find_modules_by_pattern(model: nn.Module, pattern: str):
    """Find all module names matching a simple pattern.

    Supports:
      - Exact name: "model.layers.0.mlp.gate_proj"
      - Wildcard '*': "model.layers.*.mlp.gate_proj"
        (matches any single component)
      - Suffix '**': "**.gate_proj"
        (matches any prefix)
    """
    import re

    all_names = dict(model.named_modules())

    if "*" not in pattern:
        # Exact match
        if pattern in all_names:
            return [pattern]
        return []

    # Convert pattern to regex
    # Strategy: first handle **, then handle single *
    # Split on ** to handle multi-component wildcards
    parts = pattern.split("**")
    escaped_parts = [p.replace(".", r"\.").replace("*", r"[^.]+") for p in parts]
    regex_str = r".*".join(escaped_parts)
    regex_str = f"^{regex_str}$"

    regex = re.compile(regex_str)
    return [name for name in all_names if regex.match(name)]


# ───────────────────────────────────────────────────────────────────────
# Activation quantization hook
# ───────────────────────────────────────────────────────────────────────

class _ActivationQuantHook:
    """Forward pre-hook that fake-quantizes the first positional input."""

    def __init__(self, act_config):
        self.act_config = act_config

    def __call__(self, module, args):
        if not args:
            return args

        x = args[0]
        if not isinstance(x, torch.Tensor):
            return args

        x_fq = fake_quantize(x, self.act_config)
        # Return modified args tuple
        return (x_fq,) + args[1:]


# ───────────────────────────────────────────────────────────────────────
# Main API
# ───────────────────────────────────────────────────────────────────────

def quantize_model(model: nn.Module, config_list: list,
                   verbose: bool = True) -> list:
    """Apply pseudo-quantization to a model.

    Args:
        model: The PyTorch model (modified in-place).
        config_list: List of [module_name_pattern, weight_config, act_config].
        verbose: Print progress.

    Returns:
        List of registered hook handles (for later removal).
    """
    hooks = []
    total_w = 0
    total_a = 0

    for entry in config_list:
        if len(entry) == 3:
            pattern, w_config, a_config = entry
        elif len(entry) == 2:
            pattern, w_config = entry
            a_config = None
        else:
            raise ValueError(f"Config entry must have 2 or 3 elements, got {len(entry)}")

        # Find matching modules
        matched_names = _find_modules_by_pattern(model, pattern)
        if not matched_names and verbose:
            print(f"  [WARN] No modules matched pattern: {pattern}")

        for name in matched_names:
            mod = _get_module_by_name(model, name)

            # --- Weight quantization ---
            if w_config is not None:
                _fake_quantize_weight(mod, w_config)
                total_w += 1

            # --- Activation quantization hook ---
            if a_config is not None:
                hook = mod.register_forward_pre_hook(
                    _ActivationQuantHook(a_config)
                )
                hooks.append(hook)
                total_a += 1

    if verbose:
        print(f"[quantize_model] Quantized {total_w} weight(s), "
              f"{total_a} activation hook(s) installed.")
    return hooks


def _fake_quantize_weight(module: nn.Module, w_config):
    """Fake-quantize the weight parameter of a module in-place."""
    if not hasattr(module, "weight") or module.weight is None:
        return

    with torch.no_grad():
        w = module.weight.data
        w_fq = fake_quantize(w, w_config)
        module.weight.data.copy_(w_fq)


def remove_hooks(hooks: list):
    """Remove all registered hooks."""
    for h in hooks:
        h.remove()


# ───────────────────────────────────────────────────────────────────────
# Convenience: quantize all linear layers
# ───────────────────────────────────────────────────────────────────────

def quantize_all_linears(model: nn.Module, w_config=None, a_config=None,
                          exclude_patterns: list[str] | None = None,
                          verbose: bool = True) -> list:
    """Apply quantization to all nn.Linear layers in the model.

    Args:
        model: The model.
        w_config: Weight quantization config (str or QuantConfig).
        a_config: Activation quantization config.
        exclude_patterns: List of name patterns to exclude.
        verbose: Print progress.

    Returns:
        List of hook handles.
    """
    exclude_patterns = exclude_patterns or []
    config_list = []

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        # Check exclusions
        excluded = False
        for excl in exclude_patterns:
            if excl in name:
                excluded = True
                break
        if excluded:
            if verbose:
                print(f"  [SKIP] {name}")
            continue

        config_list.append([name, w_config, a_config])

    return quantize_model(model, config_list, verbose=verbose)


# ───────────────────────────────────────────────────────────────────────
# Self-test
# ───────────────────────────────────────────────────────────────────────

def _test_basic():
    """Test with a simple MLP."""
    print("\n" + "=" * 70)
    print("TEST: Basic Model Quantization")
    print("=" * 70)

    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 128)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(128, 32)

        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)))

    model = SimpleMLP().eval()
    x = torch.randn(2, 64)

    # Get baseline output
    with torch.no_grad():
        y_orig = model(x).clone()

    # Quantize weights only
    model2 = SimpleMLP().eval()
    model2.load_state_dict(model.state_dict())  # fresh copy won't work since model was modified... 
    # Let's just re-init
    model_w = SimpleMLP().eval()
    # Copy original weights
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    model_w.load_state_dict(sd)

    config_list = [
        ["fc1", "INT8_tensor_min-max", None],
        ["fc2", "INT8_tensor_min-max", None],
    ]
    hooks = quantize_model(model_w, config_list)

    with torch.no_grad():
        y_wq = model_w(x)

    diff_w = (y_orig - y_wq).abs().mean().item()
    print(f"  Weight-only INT8 quantization: output diff = {diff_w:.6f}")
    assert diff_w > 0, "Expected some quantization error"
    remove_hooks(hooks)

    # Quantize weights + activations
    model_wa = SimpleMLP().eval()
    model_wa.load_state_dict({k: v.clone() for k, v in sd.items()})

    config_list_wa = [
        ["fc1", "INT8_tensor_min-max", "INT8_tensor_min-max"],
        ["fc2", "INT8_tensor_min-max", "INT8_tensor_min-max"],
    ]
    hooks_wa = quantize_model(model_wa, config_list_wa)

    with torch.no_grad():
        y_waq = model_wa(x)

    diff_wa = (y_orig - y_waq).abs().mean().item()
    print(f"  W+A INT8 quantization: output diff = {diff_wa:.6f}")
    assert diff_wa > 0, "Expected some quantization error"
    remove_hooks(hooks_wa)

    print("  Basic model test PASSED ✓")


def _test_wildcard():
    """Test wildcard pattern matching."""
    print("\n" + "=" * 70)
    print("TEST: Wildcard Pattern Matching")
    print("=" * 70)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(32, 32)
            self.norm = nn.LayerNorm(32)

        def forward(self, x):
            return self.norm(self.fc(x))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block() for _ in range(3)])
            self.head = nn.Linear(32, 10)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return self.head(x)

    model = Model().eval()

    # Test wildcard matching
    matches = _find_modules_by_pattern(model, "layers.*.fc")
    print(f"  Pattern 'layers.*.fc' matched: {matches}")
    assert len(matches) == 3, f"Expected 3, got {len(matches)}"

    # Test ** wildcard
    matches2 = _find_modules_by_pattern(model, "**.fc")
    print(f"  Pattern '**.fc' matched: {matches2}")
    assert len(matches2) == 3

    # Test exact
    matches3 = _find_modules_by_pattern(model, "head")
    print(f"  Pattern 'head' matched: {matches3}")
    assert len(matches3) == 1

    # Now quantize with wildcards
    x = torch.randn(2, 32)
    with torch.no_grad():
        y_orig = model(x).clone()

    config_list = [
        ["layers.*.fc", "NVFP4", None],
        ["head", "INT8_tensor_min-max", "INT8_tensor_min-max"],
    ]
    hooks = quantize_model(model, config_list)
    with torch.no_grad():
        y_q = model(x)

    diff = (y_orig - y_q).abs().mean().item()
    print(f"  Wildcard quantization output diff = {diff:.6f}")
    assert diff > 0
    remove_hooks(hooks)

    print("  Wildcard pattern test PASSED ✓")


def _test_quantize_all_linears():
    """Test quantize_all_linears convenience function."""
    print("\n" + "=" * 70)
    print("TEST: quantize_all_linears")
    print("=" * 70)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(32, 64)
            self.proj = nn.Linear(64, 64)
            self.lm_head = nn.Linear(64, 100)

        def forward(self, x):
            return self.lm_head(self.proj(self.embed(x)))

    model = TinyModel().eval()
    x = torch.randn(2, 32)

    with torch.no_grad():
        y_orig = model(x).clone()

    hooks = quantize_all_linears(model, w_config="INT8_tensor_min-max",
                                  a_config="INT8_tensor_min-max",
                                  exclude_patterns=["lm_head"])

    with torch.no_grad():
        y_q = model(x)

    diff = (y_orig - y_q).abs().mean().item()
    print(f"  Output diff (lm_head excluded) = {diff:.6f}")
    remove_hooks(hooks)

    print("  quantize_all_linears test PASSED ✓")


def _test_fp4_model():
    """Test FP4 quantization on a model."""
    print("\n" + "=" * 70)
    print("TEST: FP4 Model Quantization")
    print("=" * 70)

    class SmallNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 128, bias=False)
            self.fc2 = nn.Linear(128, 64, bias=False)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    model = SmallNet().eval()
    x = torch.randn(2, 64)

    with torch.no_grad():
        y_orig = model(x).clone()

    for preset in ["NVFP4", "MXFP4", "MXFP8"]:
        m = SmallNet().eval()
        m.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
        hooks = quantize_all_linears(m, w_config=preset, verbose=False)
        with torch.no_grad():
            y_q = m(x)
        diff = (y_orig - y_q).abs().mean().item()
        print(f"  {preset:10s} weight-only | output diff = {diff:.6f}")
        remove_hooks(hooks)

    print("  FP4 model test PASSED ✓")


if __name__ == "__main__":
    print("=" * 70)
    print("quantize_models.py — Self-Test")
    print("=" * 70)

    _test_basic()
    _test_wildcard()
    _test_quantize_all_linears()
    _test_fp4_model()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)