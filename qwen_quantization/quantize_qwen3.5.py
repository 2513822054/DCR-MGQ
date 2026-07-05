#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Quantize Qwen3.5-0.8B-Base with various configurations and evaluate PPL.

This script:
  1. Loads the Qwen3.5-0.8B-Base model
  2. Evaluates baseline (BF16) PPL
  3. For each quantization config, loads a fresh model, applies pseudo-quantization,
     evaluates PPL, and collects results
  4. Prints a summary table

Usage:
  python quantize_qwen3_5.py [--seq_len N] [--device cuda]
"""

from __future__ import annotations

import sys
import copy
import time
import argparse
from pathlib import Path

# Use local transformers build

import os
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import warnings
warnings.filterwarnings("ignore")

import torch
import logging
logging.getLogger("torch").setLevel(logging.ERROR)

import ctypes
import io

# Permanently redirect C-level stderr to suppress PyTorch C++ legacy autograd warnings
# These come from flash-linear-attention's autograd.Function subclasses
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
_saved_stderr_fd = os.dup(2)

def _suppress_stderr():
    """Redirect C-level stderr to /dev/null."""
    sys.stderr.flush()
    os.dup2(_devnull_fd, 2)

def _restore_stderr():
    """Restore C-level stderr."""
    sys.stderr.flush()
    os.dup2(_saved_stderr_fd, 2)

from transformers import AutoModelForCausalLM, AutoTokenizer

from test_ppl import PPLEvaluator
from quantize_models import quantize_model, quantize_all_linears, remove_hooks

# Layers that should NOT be quantized (gated delta net internals)
# in_proj_z: gate projection for delta net
# in_proj_b, in_proj_a: beta/alpha projections for delta net
# conv1d: short convolution in linear attention
EXCLUDE_PATTERNS = ["in_proj_z", "in_proj_b", "in_proj_a", "conv1d"]


MODEL_PATH = "/path/to/qwen3.5"
RESULTS_FILE = Path(__file__).resolve().parent / "quantize_results.txt"


def load_model(device="cuda"):
    """Load Qwen3.5-0.8B-Base model."""
    print(f"[INFO] Loading model from {MODEL_PATH} ...")
    _suppress_stderr()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = model.to(device).eval()
    _restore_stderr()
    print(f"[INFO] Model loaded on {device}")
    return model


def get_state_dict_clone(model):
    """Clone the state dict for later restoration."""
    return {k: v.clone() for k, v in model.state_dict().items()}


def restore_model(model, state_dict):
    """Restore model weights from a cloned state dict."""
    model.load_state_dict({k: v.clone() for k, v in state_dict.items()})


# ───────────────────────────────────────────────────────────────────────
# Define quantization experiments
# ───────────────────────────────────────────────────────────────────────

def get_experiments():
    """Return a list of (name, config_fn) pairs.

    config_fn(model) -> hooks list
    Each config_fn applies quantization to the model and returns hooks.
    """
    experiments = []

    # --- 1. Weight-only quantization (all target linears) ---

    # --- 1. Weight-only per-tensor quantization (all target linears) ---

    # INT8 weight-only
    experiments.append((
        "W-INT8 (per-tensor, min-max)",
        lambda m: quantize_all_linears(m, w_config="INT8_tensor_min-max",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # MXFP8 weight-only
    experiments.append((
        "W-MXFP8",
        lambda m: quantize_all_linears(m, w_config="MXFP8",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-tensor, min-max)",
        lambda m: quantize_all_linears(m, w_config="INT4_tensor_min-max",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-tensor, min-KL)",
        lambda m: quantize_all_linears(m, w_config="INT4_tensor_min-KL",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-tensor, ACIQ)",
        lambda m: quantize_all_linears(m, w_config="INT4_tensor_ACIQ",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-tensor, percentile)",
        lambda m: quantize_all_linears(m, w_config="INT4_tensor_percentile",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-channel, min-max)",
        lambda m: quantize_all_linears(m, w_config="INT4_channel_min-max",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-channel, min-KL)",
        lambda m: quantize_all_linears(m, w_config="INT4_channel_min-KL",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-channel, ACIQ)",
        lambda m: quantize_all_linears(m, w_config="INT4_channel_ACIQ",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # INT4 weight-only
    experiments.append((
        "W-INT4 (per-channel, percentile)",
        lambda m: quantize_all_linears(m, w_config="INT4_channel_percentile",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # INT4 weight-only DCR
    experiments.append((
        "W-INT4 (per-tensor, DCR)",
        lambda m: quantize_all_linears(m, w_config="INT4_tensor_DCR",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # INT4 weight-only DCR per-channel
    experiments.append((
        "W-INT4 (per-channel, DCR)",
        lambda m: quantize_all_linears(m, w_config="INT4_channel_DCR",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # # W8A8 INT
    # experiments.append((
    #     "W4A4-INT (per-channel, min-max)",
    #     lambda m: quantize_all_linears(m, w_config="INT8_channel_min-max",
    #                                     a_config="INT8_channel_min-max",
    #                                     exclude_patterns=EXCLUDE_PATTERNS,
    #                                     verbose=False),
    # ))
    
    # experiments.append((
    #     "W4A4-INT (per-channel, min-KL)",
    #     lambda m: quantize_all_linears(m, w_config="INT4_channel_min-KL",
    #                                     a_config="INT4_channel_min-KL",
    #                                     exclude_patterns=EXCLUDE_PATTERNS,
    #                                     verbose=False),
    # ))

    # experiments.append((
    #     "W4A4-INT (per-channel, min-ACIQ)",
    #     lambda m: quantize_all_linears(m, w_config="INT4_channel_ACIQ",
    #                                     a_config="INT4_channel_ACIQ",
    #                                     exclude_patterns=EXCLUDE_PATTERNS,
    #                                     verbose=False),
    # ))

    # experiments.append((
    #     "W4A4-INT (per-channel, min-percentile)",
    #     lambda m: quantize_all_linears(m, w_config="INT4_channel_percentile",
    #                                     a_config="INT4_channel_percentile",
    #                                     exclude_patterns=EXCLUDE_PATTERNS,
    #                                     verbose=False),
    # ))
    
    # experiments.append((
    #     "W4A4-INT (per-channel, DCR)",
    #     lambda m: quantize_all_linears(m, w_config="INT4_channel_DCR",
    #                                     a_config="INT4_channel_DCR",
    #                                     exclude_patterns=EXCLUDE_PATTERNS,
    #                                     verbose=False),
    # ))

    # INT4 weight-only
    experiments.append((
        "W-MXFP4",
        lambda m: quantize_all_linears(m, w_config="MXFP4",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # INT4 weight-only
    experiments.append((
        "W-NVFP4",
        lambda m: quantize_all_linears(m, w_config="NVFP4",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # INT4 weight-only
    experiments.append((
        "W-NVFP4_4or6",
        lambda m: quantize_all_linears(m, w_config="NVFP4_4or6",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))
    
    # INT4 weight-only
    experiments.append((
        "W-NVFP4_BSTO",
        lambda m: quantize_all_linears(m, w_config="NVFP4_BSTO",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),             
    ))

    # W8A8 INT
    experiments.append((
        "W4A4 NVFP4",
        lambda m: quantize_all_linears(m, w_config="NVFP4",
                                        a_config="NVFP4",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))

    # W8A8 INT
    experiments.append((
        "W4A4 NVFP4 4or6",
        lambda m: quantize_all_linears(m, w_config="NVFP4_4or6",
                                        a_config="NVFP4_4or6",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))
    
    experiments.append((
        "W4A4 NVFP4 BSTO",
        lambda m: quantize_all_linears(m, w_config="NVFP4_BSTO",
                                        a_config="NVFP4_BSTO",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))


    # --- 2. Weight + Activation quantization ---

    # W8A8 INT
    experiments.append((
        "W8A8-INT (per-tensor, min-max)",
        lambda m: quantize_all_linears(m, w_config="INT8_tensor_min-max",
                                        a_config="INT8_tensor_min-max",
                                        exclude_patterns=EXCLUDE_PATTERNS,
                                        verbose=False),
    ))
    # W4A8 NVFP4-weight + FP8-activation
    experiments.append((
        "W4A8: W-NVFP4, A-FP8_E4M3",
        lambda m: quantize_all_linears(
            m, w_config="NVFP4",
            a_config={"format": "FP8_E4M3", "scaler1_type": "FP32",
                       "scaler1_granularity": "per-tensor"},
            exclude_patterns=EXCLUDE_PATTERNS,
            verbose=False),
    ))

    # --- 3. MLP-only quantization ---

    # NVFP4 MLP-only
    experiments.append((
        "W-NVFP4 (MLP only: gate/up/down_proj)",
        lambda m: quantize_model(m, [
            ["model.layers.*.mlp.gate_proj", "NVFP4", None],
            ["model.layers.*.mlp.up_proj", "NVFP4", None],
            ["model.layers.*.mlp.down_proj", "NVFP4", None],
        ], verbose=False),
    ))

    # --- 4. Attention-only quantization ---
    # Only QKV proj + out proj, NOT gated delta net layers (in_proj_z/b/a)

    experiments.append((
        "W-NVFP4 (Attn only: qkv/o_proj)",
        lambda m: quantize_model(m, [
            ["model.layers.*.linear_attn.in_proj_qkv", "NVFP4", None],
            ["model.layers.*.linear_attn.out_proj", "NVFP4", None],
            ["model.layers.*.self_attn.q_proj", "NVFP4", None],
            ["model.layers.*.self_attn.k_proj", "NVFP4", None],
            ["model.layers.*.self_attn.v_proj", "NVFP4", None],
            ["model.layers.*.self_attn.o_proj", "NVFP4", None],
        ], verbose=False),
    ))

    return experiments


# ───────────────────────────────────────────────────────────────────────
# Helper: wrap dict/QuantConfig for quantize_all_linears
# ───────────────────────────────────────────────────────────────────────

def _wrap_config(cfg):
    """Convert dict to QuantConfig if needed."""
    from quantize_tensors import QuantConfig
    if isinstance(cfg, dict):
        return QuantConfig(**cfg)
    return cfg


# Monkey-patch quantize_all_linears to accept dicts
_orig_quantize_all_linears = quantize_all_linears
def _patched_quantize_all_linears(model, w_config=None, a_config=None, **kwargs):
    if isinstance(w_config, dict):
        from quantize_tensors import QuantConfig
        w_config = QuantConfig(**w_config)
    if isinstance(a_config, dict):
        from quantize_tensors import QuantConfig
        a_config = QuantConfig(**a_config)
    return _orig_quantize_all_linears(model, w_config=w_config,
                                       a_config=a_config, **kwargs)

# Override for this script
quantize_all_linears = _patched_quantize_all_linears


# Similarly patch quantize_model to handle dicts in config_list
_orig_quantize_model = quantize_model
def _patched_quantize_model(model, config_list, **kwargs):
    from quantize_tensors import QuantConfig
    new_list = []
    for entry in config_list:
        new_entry = list(entry)
        for i in range(1, len(new_entry)):
            if isinstance(new_entry[i], dict):
                new_entry[i] = QuantConfig(**new_entry[i])
        new_list.append(new_entry)
    return _orig_quantize_model(model, new_list, **kwargs)

quantize_model = _patched_quantize_model


# ───────────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=2048,
                        help="Sliding window size in tokens (default: 2048 for quick test)")
    parser.add_argument("--max_tokens", type=int, default=4096,
                        help="Max total tokens to evaluate (default: 16384 for quick test)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = args.device
    seq_len = args.seq_len
    max_tokens = args.max_tokens

    print(f"{'='*70}")
    print(f"Qwen3.5-0.8B-Base Pseudo-Quantization PPL Study")
    print(f"seq_len={seq_len}  max_tokens={max_tokens or 'all'}  device={device}")
    print(f"{'='*70}")

    # Create PPL evaluator
    evaluator = PPLEvaluator(
        tokenizer_path=MODEL_PATH,
        seq_len=seq_len,
        max_tokens=max_tokens,
        device=device,
    )

    # Load model and get baseline
    model = load_model(device=device)
    original_sd = get_state_dict_clone(model)

    print(f"\n{'='*70}")
    print("Baseline (BF16) evaluation")
    print(f"{'='*70}")
    _suppress_stderr()
    baseline = evaluator.evaluate(model)
    _restore_stderr()
    results = [("Baseline (BF16)", baseline["ppl"], baseline["loss"], 0.0)]

    # Run each experiment
    experiments = get_experiments()
    for i, (name, config_fn) in enumerate(experiments):
        print(f"\n{'='*70}")
        print(f"Experiment {i+1}/{len(experiments)}: {name}")
        print(f"{'='*70}")

        # Restore original weights
        print(f"  [1/3] Restoring original weights ...")
        restore_model(model, original_sd)

        t0 = time.time()
        try:
            print(f"  [2/3] Applying quantization ...")
            hooks = config_fn(model)
            dt_quant = time.time() - t0
            print(f"  [2/3] Quantization done in {dt_quant:.1f}s")

            print(f"  [3/3] Evaluating PPL ...")
            t1 = time.time()
            _suppress_stderr()
            result = evaluator.evaluate(model)
            _restore_stderr()
            dt_eval = time.time() - t1

            ppl = result["ppl"]
            loss = result["loss"]
            ppl_diff = ppl - baseline["ppl"]

            results.append((name, ppl, loss, ppl_diff))
            print(f"  PPL={ppl:.2f}  loss={loss:.4f}  "
                  f"(Δppl={ppl_diff:+.2f})  "
                  f"[quant: {dt_quant:.1f}s, eval: {dt_eval:.1f}s]")

            # Clean up hooks
            if hooks:
                remove_hooks(hooks)

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, float('nan'), float('nan'), float('nan')))

    # Print summary table
    print(f"\n\n{'='*90}")
    print("RESULTS SUMMARY")
    print(f"{'='*90}")
    print(f"{'Experiment':<55s} {'PPL':>8s} {'Loss':>8s} {'ΔPPL':>8s}")
    print(f"{'-'*55} {'-'*8} {'-'*8} {'-'*8}")
    for name, ppl, loss, dppl in results:
        print(f"{name:<55s} {ppl:>8.2f} {loss:>8.4f} {dppl:>+8.2f}")
    print(f"{'='*90}")

    # Save results to file
    with open(RESULTS_FILE, "w") as f:
        f.write(f"Qwen3.5-0.8B-Base Pseudo-Quantization PPL Results\n")
        f.write(f"seq_len={seq_len}  device={device}\n")
        f.write(f"{'='*90}\n")
        f.write(f"{'Experiment':<55s} {'PPL':>8s} {'Loss':>8s} {'ΔPPL':>8s}\n")
        f.write(f"{'-'*55} {'-'*8} {'-'*8} {'-'*8}\n")
        for name, ppl, loss, dppl in results:
            f.write(f"{name:<55s} {ppl:>8.2f} {loss:>8.4f} {dppl:>+8.2f}\n")
        f.write(f"{'='*90}\n")

    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()