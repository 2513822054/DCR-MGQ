#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pseudo-quantization library for torch tensors.

Simulates quantization effects using FP32/BF16 arithmetic. Supports:
  - INT8/INT4 (symmetric), UINT8/UINT4 (asymmetric)
  - FP8 (E4M3, E5M2)
  - FP4 (E2M1) with NVFP4 / MXFP4 block-scaled presets
  - MXFP8 block-scaled preset

Key APIs:
  quantize(tensor_or_list, config) -> (qtensor, qparams)
  dequantize(qtensor, qparams, config) -> tensor
  fake_quantize(tensor, config) -> tensor
  get_error(t1, t2) -> dict
  get_quantize_error(tensor, config) -> dict
"""

from __future__ import annotations

import math
import copy
from dataclasses import dataclass, field
from typing import Any

import torch

# ───────────────────────────────────────────────────────────────────────
# FP4 E2M1 representable values (unsigned, 0-15 index)
#   bit layout: S E1 E0 M0
#   values: 0, 0.5, 1, 1.5, 2, 3, 4, 6  (positive)
# ───────────────────────────────────────────────────────────────────────
FP4_E2M1_POS_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_E2M1_MAX = 6.0

# FP8 E4M3: max representable = 448.0
FP8_E4M3_MAX = 448.0
# FP8 E5M2: max representable = 57344.0
FP8_E5M2_MAX = 57344.0

# E8M0: exponent-only format, stores 2^(val - 127), val in [0..254], 255=NaN
# Range: 2^-127 to 2^127


# ───────────────────────────────────────────────────────────────────────
# Configuration
# ───────────────────────────────────────────────────────────────────────

# Supported format strings
FORMATS = {
    "FP8", "FP8_E4M3", "FP8_E5M2",
    "FP4",     # E2M1
    "INT8", "INT4",       # symmetric
    "UINT8", "UINT4",     # asymmetric
}

SCALER_TYPES = {None, "none", "FP32", "BF16", "E4M3", "E8M0", "FP8_E4M3"}

CALI_ALGOS = {None, "none", "min-max", "min-KL", "ACIQ", "percentile",
              "DCR", "base", "4or6", "BSTO"}

# Preset strings
PRESETS = {
    "NVFP4",        # NVFP4 standard: data=E2M1, block=16, scale2=FP8_E4M3, global_scale=FP32, cali=base
    "NVFP4_4or6",   # NVFP4 4or6 variant
    "NVFP4_BSTO",   # NVFP4 BSTO variant (新增)
    "MXFP4",        # MXFP4: data=E2M1, block=32, scale2=E8M0, no global scale
    "MXFP8",        # MXFP8: data=FP8_E4M3, block=32, scale2=E8M0, no global scale
}



@dataclass
class QuantConfig:
    """Quantization configuration."""
    format: str = "FP8"                     # data format
    scaler1_type: str | None = None         # global/traditional scale type
    scaler1_granularity: str | None = None  # per-tensor / per-channel
    scaler2_type: str | None = None         # block scale type
    scaler2_granularity: int | None = None  # block size (8,16,32,64,128...)
    cali_algo: str | None = None            # calibration algorithm

    @staticmethod
    def from_string(preset: str) -> "QuantConfig":
        """Create config from preset string or INT-style shorthand."""
        preset = preset.strip()

        # ---- built-in presets ----
        if preset == "NVFP4":
            return QuantConfig(
                format="FP4",
                scaler1_type="FP32",
                scaler1_granularity="per-tensor",
                scaler2_type="FP8_E4M3",
                scaler2_granularity=16,
                cali_algo="base",
            )
        if preset == "NVFP4_4or6":
            return QuantConfig(
                format="FP4",
                scaler1_type="FP32",
                scaler1_granularity="per-tensor",
                scaler2_type="FP8_E4M3",
                scaler2_granularity=16,
                cali_algo="4or6",
            )
        if preset == "MXFP4":
            return QuantConfig(
                format="FP4",
                scaler1_type=None,
                scaler1_granularity=None,
                scaler2_type="E8M0",
                scaler2_granularity=32,
                cali_algo="base",
            )
        if preset == "MXFP8":
            return QuantConfig(
                format="FP8_E4M3",
                scaler1_type=None,
                scaler1_granularity=None,
                scaler2_type="E8M0",
                scaler2_granularity=32,
                cali_algo="base",
            )
        if preset == "NVFP4_BSTO":
            return QuantConfig(
                format="FP4",
                scaler1_type="FP32",
                scaler1_granularity="per-tensor",
                scaler2_type="FP8_E4M3",
                scaler2_granularity=16,
                cali_algo="BSTO",
            )

        # ---- INT-style shorthand: {format}_{granularity}_{cali_algo} ----
        parts = preset.split("_")
        if len(parts) == 3:
            fmt, gran, cali = parts
            fmt = fmt.upper()
            gran_lower = gran.lower()
            if gran_lower in ("per-tensor", "tensor"):
                gran_norm = "per-tensor"
            elif gran_lower in ("per-channel", "channel"):
                gran_norm = "per-channel"
            else:
                raise ValueError(f"Unknown granularity: {gran}")
            return QuantConfig(
                format=fmt,
                scaler1_type="FP32",
                scaler1_granularity=gran_norm,
                scaler2_type=None,
                scaler2_granularity=None,
                cali_algo=cali,
            )

        raise ValueError(f"Unknown preset: {preset}")


def _parse_config(config) -> QuantConfig:
    if isinstance(config, str):
        return QuantConfig.from_string(config)
    if isinstance(config, QuantConfig):
        return config
    raise TypeError(f"config must be str or QuantConfig, got {type(config)}")


# ───────────────────────────────────────────────────────────────────────
# Low-level helpers
# ───────────────────────────────────────────────────────────────────────

def _round_to_even(x: torch.Tensor) -> torch.Tensor:
    """Banker's rounding (round-half-to-even), matching IEEE default."""
    return torch.round(x)   # PyTorch round() uses round-half-to-even


def _clamp_to_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Clamp and round x to representable FP8 E4M3 values.

    E4M3 format: 1 sign, 4 exponent, 3 mantissa bits.
    Range: [-448, 448], smallest subnormal = 2^-9 = 1/512.
    """
    x = x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    # Use torch's built-in FP8 if available, else simulate
    if hasattr(torch, "float8_e4m3fn"):
        orig_dtype = x.dtype
        x = x.to(torch.float8_e4m3fn).to(orig_dtype)
    else:
        x = _simulate_fp_round(x, exp_bits=4, man_bits=3, max_val=FP8_E4M3_MAX)
    return x


def _clamp_to_fp8_e5m2(x: torch.Tensor) -> torch.Tensor:
    """Clamp and round x to representable FP8 E5M2 values."""
    x = x.clamp(-FP8_E5M2_MAX, FP8_E5M2_MAX)
    if hasattr(torch, "float8_e5m2"):
        orig_dtype = x.dtype
        x = x.to(torch.float8_e5m2).to(orig_dtype)
    else:
        x = _simulate_fp_round(x, exp_bits=5, man_bits=2, max_val=FP8_E5M2_MAX)
    return x


def _simulate_fp_round(x: torch.Tensor, exp_bits: int, man_bits: int,
                        max_val: float) -> torch.Tensor:
    """Software-simulate rounding to a low-bit FP format."""
    sign = x.sign()
    abs_x = x.abs().clamp(max=max_val)
    # Compute exponent
    log2_x = torch.floor(torch.log2(abs_x.clamp(min=2**-(2**(exp_bits-1)-2+man_bits))))
    bias = 2**(exp_bits-1) - 1
    max_exp = 2**exp_bits - 2 - bias  # max normal exponent
    log2_x = log2_x.clamp(-bias+1, max_exp)
    # Quantize mantissa
    scale = 2.0 ** (log2_x - man_bits)
    rounded = _round_to_even(abs_x / scale) * scale
    rounded = rounded.clamp(max=max_val)
    # Handle zeros
    result = sign * rounded
    result[x == 0] = 0.0
    return result


def _clamp_to_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round x to nearest E2M1 representable value using LUT.

    Positive E2M1 values: [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    """
    sign = x.sign()
    abs_x = x.abs()
    lut = torch.tensor(FP4_E2M1_POS_VALUES, dtype=x.dtype, device=x.device)
    # Expand dims for broadcasting: abs_x [...] vs lut [8]
    shape = abs_x.shape
    flat = abs_x.reshape(-1, 1)  # (N, 1)
    diffs = (flat - lut.unsqueeze(0)).abs()  # (N, 8)
    indices = diffs.argmin(dim=1)
    quantized = lut[indices].reshape(shape)
    return sign * quantized


def _round_to_e8m0(x: torch.Tensor) -> torch.Tensor:
    """Round positive values to nearest E8M0 representable value (power of 2).

    E8M0 stores exponent only: value = 2^(stored - 127).
    We ceil to the nearest power of 2 (following MX spec: round-up).
    """
    x = x.float().abs().clamp(min=1e-38, max=1e+38)
    # ceil to power of 2: 2^ceil(log2(x))
    log2_x = torch.log2(x)
    exp = torch.ceil(log2_x)
    exp = exp.clamp(-127, 127)
    return 2.0 ** exp


# ───────────────────────────────────────────────────────────────────────
# Calibration algorithms (for INT types)
# ───────────────────────────────────────────────────────────────────────

def _compute_scale_minmax(tensor: torch.Tensor, symmetric: bool,
                          per_channel: bool):
    """Min-max calibration."""
    if per_channel:
        # per output channel (dim 0)
        if tensor.dim() < 2:
            per_channel = False

    if per_channel:
        flat = tensor.reshape(tensor.shape[0], -1)
        tmax = flat.max(dim=1).values
        tmin = flat.min(dim=1).values
    else:
        tmax = tensor.max()
        tmin = tensor.min()

    if symmetric:
        amax = torch.maximum(tmax.abs(), tmin.abs())
        return amax, None  # scale = amax / qmax, zero_point = 0
    else:
        return tmax, tmin


def _compute_scale_percentile(tensor: torch.Tensor, symmetric: bool,
                              per_channel: bool, percentile: float = 99.99):
    """Percentile calibration: clip extreme values."""
    # torch.quantile() requires tensor numel <= 2^24; sample when exceeded
    _QUANTILE_MAX_ELEMS = 1 << 24

    p_low = (100.0 - percentile) / 2.0
    p_high = 100.0 - p_low

    if per_channel and tensor.dim() >= 2:
        flat = tensor.reshape(tensor.shape[0], -1).float()  # (C, D)
        C, D = flat.shape
        if D <= _QUANTILE_MAX_ELEMS:
            # vectorized: sort once, index into sorted values
            sorted_vals, _ = flat.sort(dim=1)
            idx_low = max(0, min(int(p_low / 100.0 * D), D - 1))
            idx_high = max(0, min(int(p_high / 100.0 * D), D - 1))
            q_low = sorted_vals[:, idx_low]
            q_high = sorted_vals[:, idx_high]
        else:
            # sample columns to stay within quantile limit
            sample_idx = torch.randperm(D, device=tensor.device)[:_QUANTILE_MAX_ELEMS]
            sampled = flat[:, sample_idx]  # (C, sample_size)
            sorted_vals, _ = sampled.sort(dim=1)
            S = sampled.shape[1]
            idx_low = max(0, min(int(p_low / 100.0 * S), S - 1))
            idx_high = max(0, min(int(p_high / 100.0 * S), S - 1))
            q_low = sorted_vals[:, idx_low]
            q_high = sorted_vals[:, idx_high]
    else:
        flat = tensor.reshape(-1).float()
        if flat.numel() > _QUANTILE_MAX_ELEMS:
            idx = torch.randperm(flat.numel(), device=flat.device)[:_QUANTILE_MAX_ELEMS]
            flat = flat[idx]
        q_low = torch.quantile(flat, p_low / 100.0)
        q_high = torch.quantile(flat, p_high / 100.0)

    if symmetric:
        amax = torch.maximum(q_high.abs(), q_low.abs())
        return amax, None
    else:
        return q_high, q_low


def _compute_scale_kl(tensor: torch.Tensor, symmetric: bool,
                      per_channel: bool, num_bins: int = 2048):
    """Min-KL divergence calibration (TensorRT style).

    Find the threshold that minimizes KL divergence between the original
    distribution and the quantized distribution.
    Uses MSE as a proxy for KL divergence.
    """
    n_bits = 8  # default; for INT4, caller adjusts via config

    if symmetric:
        if per_channel and tensor.dim() >= 2:
            flat = tensor.reshape(tensor.shape[0], -1).float()  # (C, D)
            amax = flat.abs().max(dim=1).values  # (C,)

            # Handle zero channels
            zero_mask = amax == 0
            amax = amax.clamp(min=1e-12)

            qmax = 2**(n_bits - 1) - 1

            # Normalize all channels to [-1, 1] so thresholds are shared
            normalized = flat / amax.unsqueeze(1)  # (C, D)

            # Candidate thresholds as fraction of amax: from 0.5 to 1.0
            n_candidates = num_bins // 2 + 1
            # Use a coarser search grid to keep it fast
            t_fracs = torch.linspace(0.5, 1.0, n_candidates,
                                     device=tensor.device)  # (T,)

            best_mse = torch.full((flat.shape[0],), float('inf'),
                                  device=tensor.device)
            best_idx = torch.zeros(flat.shape[0], dtype=torch.long,
                                   device=tensor.device)

            # Batch search: iterate thresholds, vectorize across channels
            for ti, t_frac in enumerate(t_fracs):
                scale = t_frac / qmax
                clipped = normalized.clamp(-t_frac.item(), t_frac.item())
                quantized = _round_to_even(clipped / scale) * scale
                mse = ((normalized - quantized) ** 2).mean(dim=1)  # (C,)

                improved = mse < best_mse
                best_mse = torch.where(improved, mse, best_mse)
                best_idx = torch.where(improved, ti, best_idx)

            # Convert best threshold fractions back to absolute scale
            best_t_frac = t_fracs[best_idx]  # (C,)
            result = best_t_frac * amax
            result[zero_mask] = 0.0
            return result, None
        else:
            flat = tensor.reshape(-1).float()
            amax_val = flat.abs().max().item()
            if amax_val == 0:
                return torch.tensor(0.0, device=tensor.device), None

            qmax = 2**(n_bits - 1) - 1
            normalized = flat / amax_val

            n_candidates = num_bins // 2 + 1
            t_fracs = torch.linspace(0.5, 1.0, n_candidates,
                                     device=tensor.device)

            best_mse = float('inf')
            best_threshold = amax_val

            for t_frac in t_fracs:
                scale = t_frac / qmax
                clipped = normalized.clamp(-t_frac.item(), t_frac.item())
                quantized = _round_to_even(clipped / scale) * scale
                mse = ((normalized - quantized) ** 2).mean().item()
                if mse < best_mse:
                    best_mse = mse
                    best_threshold = t_frac.item() * amax_val

            return torch.tensor(best_threshold, device=tensor.device), None
    else:
        # For asymmetric, fall back to min-max
        return _compute_scale_minmax(tensor, symmetric=False,
                                     per_channel=per_channel)


def _compute_scale_aciq(tensor: torch.Tensor, symmetric: bool,
                        per_channel: bool, n_bits: int = 8):
    """ACIQ calibration: Analytical Clipping for Integer Quantization.

    Finds optimal clipping threshold assuming Gaussian/Laplacian distribution.
    For Gaussian: alpha_opt ≈ b * sqrt(2 * ln(N)) where b = std, N = numel.
    """
    if per_channel and tensor.dim() >= 2:
        flat = tensor.reshape(tensor.shape[0], -1)
        std = flat.float().std(dim=1)
        n = flat.shape[1]
    else:
        flat = tensor.reshape(-1).float()
        std = flat.std()
        n = flat.numel()

    # ACIQ optimal clipping for Gaussian: alpha = std * sqrt(2 * ln(n))
    # Adjusted by bit-width
    alpha = std * math.sqrt(2 * math.log(max(n, 2)))

    # Clamp alpha to be at most the actual max
    if per_channel and tensor.dim() >= 2:
        actual_max = flat.abs().max(dim=1).values
        alpha = torch.minimum(alpha, actual_max)
    else:
        actual_max = flat.abs().max()
        alpha = torch.minimum(alpha, actual_max)

    if symmetric:
        return alpha.to(tensor.dtype), None
    else:
        return alpha.to(tensor.dtype), (-alpha).to(tensor.dtype)


def _compute_scale_dcr(tensor: torch.Tensor, symmetric: bool,
                       per_channel: bool, n_bits: int = 8,
                       lr: float = 0.01, num_iters: int = 200):
    """DCR calibration: Differentiable Clipping Range optimization.

    Finds the optimal clipping range [q_min, q_max] by minimizing an
    estimated quantization error via gradient descent.  The loss is:

        L = sum_{V_-}(q_min - v)^2 + sum_{V_+}(v - q_max)^2
            + n/12 * ((q_max - q_min) / (2^k - 1))^2

    where V_- / V_+ are clipped elements and n = |V_r| (in-range count).

    Reference: DCR – Differentiable Clipping Range for quantization.
    """
    k = n_bits
    levels = 2 ** k - 1  # number of quantization intervals

    if per_channel and tensor.dim() >= 2:
        flat = tensor.reshape(tensor.shape[0], -1).float()  # (C, D)
    else:
        flat = tensor.reshape(1, -1).float()  # (1, D)

    # ── Initialise q_min / q_max from min-max ──
    if symmetric:
        amax = flat.abs().max(dim=1).values.clamp(min=1e-12)  # (C,)
        q_min = -amax
        q_max = amax.clone()
    else:
        q_min = flat.min(dim=1).values.clone()  # (C,)
        q_max = flat.max(dim=1).values.clone()  # (C,)

    # Adaptive learning-rate: scale lr by initial range so updates are
    # proportional regardless of tensor magnitude.
    init_range = (q_max - q_min).clamp(min=1e-12)
    lr_scaled = lr * init_range  # (C,)

    for _ in range(num_iters):
        q_min_e = q_min.unsqueeze(1)  # (C, 1)
        q_max_e = q_max.unsqueeze(1)  # (C, 1)

        # Decompose tensor into V_-, V_r, V_+
        mask_minus = flat <= q_min_e      # (C, D)
        mask_plus  = flat >= q_max_e      # (C, D)
        mask_r     = ~mask_minus & ~mask_plus

        n = mask_r.float().sum(dim=1).clamp(min=1.0)  # (C,)

        # ── Gradient w.r.t. q_min  (eq 19) ──
        # sum_{V_-} 2*(q_min - v_i)  −  n*(q_max − q_min) / (6*levels^2)
        diff_minus = (q_min_e - flat) * mask_minus.float()
        grad_qmin = 2.0 * diff_minus.sum(dim=1) \
                    - n * (q_max - q_min) / (6.0 * levels ** 2)

        # ── Gradient w.r.t. q_max  (eq 20) ──
        # −sum_{V_+} 2*(v_i − q_max)  +  n*(q_max − q_min) / (6*levels^2)
        diff_plus = (flat - q_max_e) * mask_plus.float()
        grad_qmax = -2.0 * diff_plus.sum(dim=1) \
                    + n * (q_max - q_min) / (6.0 * levels ** 2)

        if symmetric:
            # q_min = −amax, q_max = amax  →  d/damax = grad_qmax − grad_qmin
            grad_amax = grad_qmax - grad_qmin
            amax = amax - lr_scaled * grad_amax
            amax = amax.clamp(min=1e-12)
            q_min = -amax
            q_max = amax.clone()
        else:
            q_min = q_min - lr_scaled * grad_qmin
            q_max = q_max - lr_scaled * grad_qmax
            # Ensure q_min < q_max
            mid = (q_min + q_max) * 0.5
            half = ((q_max - q_min) * 0.5).clamp(min=1e-8)
            q_min = mid - half
            q_max = mid + half

    # ── Return in the same format as other calibration functions ──
    if symmetric:
        result = amax
        if not (per_channel and tensor.dim() >= 2):
            result = result.squeeze(0)
        return result, None
    else:
        if not (per_channel and tensor.dim() >= 2):
            q_max = q_max.squeeze(0)
            q_min = q_min.squeeze(0)
        return q_max, q_min


# ───────────────────────────────────────────────────────────────────────
# Core quantization functions
# ───────────────────────────────────────────────────────────────────────

def _get_int_range(fmt: str):
    """Return (qmin, qmax) for integer formats."""
    if fmt == "INT8":
        return -128, 127
    elif fmt == "INT4":
        return -8, 7
    elif fmt == "UINT8":
        return 0, 255
    elif fmt == "UINT4":
        return 0, 15
    else:
        raise ValueError(f"Not an integer format: {fmt}")


def _is_symmetric(fmt: str) -> bool:
    return fmt.startswith("INT")


def _quantize_int(tensor: torch.Tensor, config: QuantConfig):
    """Quantize tensor with INT/UINT format and traditional single-scale."""
    fmt = config.format
    qmin, qmax = _get_int_range(fmt)
    symmetric = _is_symmetric(fmt)
    per_channel = (config.scaler1_granularity == "per-channel")
    cali = config.cali_algo or "min-max"

    # Compute calibration range
    if cali == "min-max":
        amax_or_high, low = _compute_scale_minmax(tensor, symmetric, per_channel)
    elif cali == "percentile":
        amax_or_high, low = _compute_scale_percentile(tensor, symmetric, per_channel)
    elif cali == "min-KL":
        amax_or_high, low = _compute_scale_kl(tensor, symmetric, per_channel)
    elif cali == "ACIQ":
        n_bits = 8 if "8" in fmt else 4
        amax_or_high, low = _compute_scale_aciq(tensor, symmetric, per_channel,
                                                 n_bits=n_bits)
    elif cali == "DCR":
        n_bits = 8 if "8" in fmt else 4
        amax_or_high, low = _compute_scale_dcr(tensor, symmetric, per_channel,
                                                n_bits=n_bits)
    else:
        raise ValueError(f"Unknown calibration algorithm: {cali}")

    orig_dtype = tensor.dtype

    if symmetric:
        amax = amax_or_high.float()
        amax = amax.clamp(min=1e-12)
        scale = amax / max(abs(qmin), abs(qmax))

        # Reshape scale for per-channel broadcasting
        if per_channel and scale.dim() >= 1:
            shape = [1] * tensor.dim()
            shape[0] = -1
            scale = scale.reshape(shape)

        qtensor = _round_to_even(tensor.float() / scale)
        qtensor = qtensor.clamp(qmin, qmax)
        qparams = {"scale": scale.to(orig_dtype), "zero_point": None,
                    "format": fmt}
    else:
        high = amax_or_high.float()
        low_val = low.float()
        scale = (high - low_val).clamp(min=1e-12) / (qmax - qmin)
        zero_point = _round_to_even(qmin - low_val / scale)
        zero_point = zero_point.clamp(qmin, qmax)

        if per_channel and scale.dim() >= 1:
            shape = [1] * tensor.dim()
            shape[0] = -1
            scale = scale.reshape(shape)
            zero_point = zero_point.reshape(shape)

        qtensor = _round_to_even(tensor.float() / scale) + zero_point
        qtensor = qtensor.clamp(qmin, qmax)
        qparams = {"scale": scale.to(orig_dtype),
                    "zero_point": zero_point.to(orig_dtype),
                    "format": fmt}

    return qtensor.to(orig_dtype), qparams


def _dequantize_int(qtensor: torch.Tensor, qparams: dict):
    """Dequantize INT/UINT quantized tensor."""
    scale = qparams["scale"].float()
    zp = qparams.get("zero_point")
    if zp is not None:
        zp = zp.float()
        return ((qtensor.float() - zp) * scale).to(qtensor.dtype)
    else:
        return (qtensor.float() * scale).to(qtensor.dtype)


def _quantize_fp8(tensor: torch.Tensor, config: QuantConfig):
    """Quantize to FP8 (E4M3 or E5M2) format.

    If block-scaled (MXFP8), uses E8M0 block scales with block_size along last dim.
    Otherwise, per-tensor or per-channel scaling.
    """
    fmt = config.format
    if fmt in ("FP8", "FP8_E4M3"):
        fp_max = FP8_E4M3_MAX
        round_fn = _clamp_to_fp8_e4m3
    elif fmt == "FP8_E5M2":
        fp_max = FP8_E5M2_MAX
        round_fn = _clamp_to_fp8_e5m2
    else:
        raise ValueError(f"Unknown FP8 format: {fmt}")

    orig_dtype = tensor.dtype
    has_block_scale = config.scaler2_type is not None and config.scaler2_type.lower() != "none"

    if has_block_scale:
        # Block-scaled FP8 (e.g., MXFP8)
        block_size = config.scaler2_granularity or 32
        return _quantize_block_fp8(tensor, block_size, config.scaler2_type,
                                    round_fn, fp_max)
    else:
        # Simple per-tensor or per-channel FP8
        per_channel = (config.scaler1_granularity == "per-channel")
        if per_channel and tensor.dim() >= 2:
            flat = tensor.reshape(tensor.shape[0], -1)
            amax = flat.float().abs().max(dim=1).values.clamp(min=1e-12)
            scale = amax / fp_max
            shape = [1] * tensor.dim()
            shape[0] = -1
            scale = scale.reshape(shape)
        else:
            amax = tensor.float().abs().max().clamp(min=1e-12)
            scale = amax / fp_max

        scaled = tensor.float() / scale
        qtensor = round_fn(scaled)

        qparams = {"scale": scale.to(orig_dtype), "format": fmt}
        return qtensor.to(orig_dtype), qparams


def _quantize_block_fp8(tensor: torch.Tensor, block_size: int,
                         scale_type: str, round_fn, fp_max: float):
    """Block-scaled FP8 quantization (MXFP8 style)."""
    orig_dtype = tensor.dtype
    orig_shape = tensor.shape
    last_dim = orig_shape[-1]

    # Pad last dim to multiple of block_size
    pad_size = (block_size - last_dim % block_size) % block_size
    if pad_size > 0:
        tensor = torch.nn.functional.pad(tensor, (0, pad_size))

    # Reshape to expose blocks
    new_shape = list(tensor.shape[:-1]) + [tensor.shape[-1] // block_size, block_size]
    blocks = tensor.float().reshape(new_shape)

    # Compute per-block amax
    amax = blocks.abs().max(dim=-1).values.clamp(min=1e-12)  # (..., n_blocks)
    scale = amax / fp_max

    # Quantize scale to E8M0 or keep as-is
    if scale_type.upper() == "E8M0":
        scale = _round_to_e8m0(scale)

    # Scale and round data
    scaled = blocks / scale.unsqueeze(-1)
    qblocks = round_fn(scaled)

    # Reshape back
    qtensor = qblocks.reshape(tensor.shape)
    # Remove padding
    if pad_size > 0:
        qtensor = qtensor[..., :last_dim]

    qparams = {
        "scale": scale.to(orig_dtype),
        "format": "FP8_block",
        "block_size": block_size,
        "scale_type": scale_type,
        "orig_shape": orig_shape,
        "pad_size": pad_size,
    }
    return qtensor.to(orig_dtype), qparams


def _dequantize_fp8(qtensor: torch.Tensor, qparams: dict):
    """Dequantize FP8 quantized tensor."""
    fmt = qparams.get("format", "")
    if fmt == "FP8_block":
        return _dequantize_block_fp8(qtensor, qparams)
    scale = qparams["scale"].float()
    return (qtensor.float() * scale).to(qtensor.dtype)


def _dequantize_block_fp8(qtensor: torch.Tensor, qparams: dict):
    """Dequantize block-scaled FP8."""
    block_size = qparams["block_size"]
    scale = qparams["scale"].float()
    orig_shape = qparams["orig_shape"]
    pad_size = qparams["pad_size"]

    # Pad qtensor back if needed
    if pad_size > 0:
        qtensor = torch.nn.functional.pad(qtensor, (0, pad_size))

    new_shape = list(qtensor.shape[:-1]) + [qtensor.shape[-1] // block_size, block_size]
    qblocks = qtensor.float().reshape(new_shape)

    # Dequantize
    result = qblocks * scale.unsqueeze(-1)
    result = result.reshape(qtensor.shape)

    # Remove padding
    if pad_size > 0:
        result = result[..., :orig_shape[-1]]

    return result.to(qtensor.dtype)


def _compute_bsto_target(scaled_blocks: torch.Tensor, scale2_type: str, lr: float = 0.5, num_iters: int = 10) -> torch.Tensor:
    """BSTO: Block Scale Target Optimization using bitwise branchless lookup."""
    block_amax = scaled_blocks.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-12)

    # 1. 采用 4or6 作为初始值 T^(0)
    def get_mse_for_T(T_val):
        scale2 = block_amax / T_val
        if scale2_type in ("FP8_E4M3", "E4M3"):
            scale2 = _clamp_to_fp8_e4m3(scale2)
        elif scale2_type == "E8M0":
            scale2 = _round_to_e8m0(scale2)
        norm = scaled_blocks / scale2
        q = _clamp_to_fp4_e2m1(norm)
        return ((norm - q) ** 2).mean(dim=-1, keepdim=True)

    mse_4 = get_mse_for_T(4.0)
    mse_6 = get_mse_for_T(6.0)
    T = torch.where(mse_4 < mse_6, 
                    torch.tensor(4.0, device=scaled_blocks.device, dtype=scaled_blocks.dtype),
                    torch.tensor(6.0, device=scaled_blocks.device, dtype=scaled_blocks.dtype))

    # 2. 位运算常量准备
    abs_x = scaled_blocks.abs()
    P_tensor = torch.tensor(0x66644220, dtype=torch.int32, device=scaled_blocks.device)
    magic_or = torch.tensor(0x40000000, dtype=torch.int32, device=scaled_blocks.device)

    # 3. 梯度下降迭代优化 T
    for _ in range(num_iters):
        # 计算归一化值 u
        u = abs_x * (T / block_amax)
        u_int = u.float().view(torch.int32)

        # 位域索引与无分支查找表还原舍入格点 c
        shift = (u_int >> 19) & 0x1C
        c_int = ((P_tensor >> shift) & 0x07) << 21
        c_int = c_int | magic_or
        
        # 掩码 mask：利用算术右移，将 u < 2 (E_7=0) 的元素全置为0
        mask = (u_int << 1) >> 31
        c_int = c_int & mask
        
        # 重新解释为float32，恢复浮点型格点
        c = c_int.view(torch.float32).to(u.dtype)

        # 归一化梯度计算与更新
        g = c * (u - c)
        G_sum = g.sum(dim=-1, keepdim=True)
        G = (2.0 / (T ** 3)) * G_sum
        T = torch.clamp(T - lr * G, 3.0, 8.0)

    return T

def _quantize_fp4(tensor: torch.Tensor, config: QuantConfig):
    """Quantize to FP4 E2M1 with block scaling (NVFP4 or MXFP4).

    NVFP4: block=16, scale2=FP8_E4M3, has global scale (scaler1=FP32 per-tensor)
    MXFP4: block=32, scale2=E8M0, no global scale
    """
    orig_dtype = tensor.dtype
    orig_shape = tensor.shape
    block_size = config.scaler2_granularity or 16
    scale2_type = (config.scaler2_type or "FP8_E4M3").upper()
    has_global_scale = (config.scaler1_type is not None and
                        config.scaler1_type.lower() != "none")
    cali_algo = (config.cali_algo or "base").lower()

    last_dim = orig_shape[-1]
    pad_size = (block_size - last_dim % block_size) % block_size
    if pad_size > 0:
        tensor = torch.nn.functional.pad(tensor, (0, pad_size))

    padded_last = tensor.shape[-1]
    new_shape = list(tensor.shape[:-1]) + [padded_last // block_size, block_size]
    blocks = tensor.float().reshape(new_shape)

    if has_global_scale:
        # NVFP4-style double quantization
        # Step 1: compute global amax and global scale
        global_amax = tensor.float().abs().max().clamp(min=1e-12)
        # global_scale = global_amax / (FP4_MAX * FP8_E4M3_MAX) = global_amax / (6 * 448)
        # This maps the tensor range so that block scales fit in FP8 range
        global_scale = global_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX)

        # Step 2: scale tensor by global_scale to bring values into FP8*FP4 range
        scaled_blocks = blocks / global_scale

        if cali_algo == "4or6":
            # Try scaling each block to both 4 and 6, pick best MSE
            block_amax = scaled_blocks.abs().max(dim=-1).values.clamp(min=1e-12)
            #print("-------------------------------------------------------------active 4or6")
            # Option A: scale to 6
            scale2_6 = block_amax / FP4_E2M1_MAX
            if scale2_type in ("FP8_E4M3", "E4M3"):
                scale2_6 = _clamp_to_fp8_e4m3(scale2_6)
            elif scale2_type == "E8M0":
                scale2_6 = _round_to_e8m0(scale2_6)
            norm_6 = scaled_blocks / scale2_6.unsqueeze(-1)
            q6 = _clamp_to_fp4_e2m1(norm_6)
            mse_6 = ((norm_6 - q6) ** 2).mean(dim=-1)

            # Option B: scale to 4
            scale2_4 = block_amax / 4.0
            if scale2_type in ("FP8_E4M3", "E4M3"):
                scale2_4 = _clamp_to_fp8_e4m3(scale2_4)
            elif scale2_type == "E8M0":
                scale2_4 = _round_to_e8m0(scale2_4)
            norm_4 = scaled_blocks / scale2_4.unsqueeze(-1)
            q4 = _clamp_to_fp4_e2m1(norm_4)
            mse_4 = ((norm_4 - q4) ** 2).mean(dim=-1)

            # Pick the one with smaller MSE
            use_4 = mse_4 < mse_6
            scale2 = torch.where(use_4, scale2_4, scale2_6)
            qblocks = torch.where(use_4.unsqueeze(-1), q4, q6)
        elif cali_algo == "bsto":
            # ================= 新增的 BSTO 分支 =================
            # 调用 BSTO 算法搜索最优缩放目标 T
            #print("----------------------------------------------------------active BSTO")
            T_opt = _compute_bsto_target(scaled_blocks, scale2_type)
            block_amax = scaled_blocks.abs().max(dim=-1).values.clamp(min=1e-12)
            
            # 使用最优的 T 计算 block scale
            scale2 = block_amax / T_opt.squeeze(-1)
            
            # 缩放因子本身的量化
            if scale2_type in ("FP8_E4M3", "E4M3"):
                scale2 = _clamp_to_fp8_e4m3(scale2)
            elif scale2_type == "E8M0":
                scale2 = _round_to_e8m0(scale2)
                
            norm = scaled_blocks / scale2.unsqueeze(-1)
            qblocks = _clamp_to_fp4_e2m1(norm)
        
        else:
            # Standard: scale each block to FP4 range (max 6)
            block_amax = scaled_blocks.abs().max(dim=-1).values.clamp(min=1e-12)
            scale2 = block_amax / FP4_E2M1_MAX

            # Quantize scale2
            if scale2_type in ("FP8_E4M3", "E4M3"):
                scale2 = _clamp_to_fp8_e4m3(scale2)
            elif scale2_type == "E8M0":
                scale2 = _round_to_e8m0(scale2)

            norm = scaled_blocks / scale2.unsqueeze(-1)
            qblocks = _clamp_to_fp4_e2m1(norm)

        qparams = {
            "global_scale": torch.tensor(global_scale.item() if isinstance(global_scale, torch.Tensor) else global_scale, dtype=orig_dtype),
            "block_scale": scale2.to(orig_dtype),
            "format": "FP4_NVFP4",
            "block_size": block_size,
            "scale2_type": scale2_type,
            "orig_shape": orig_shape,
            "pad_size": pad_size,
        }
    else:
        # MXFP4-style: no global scale, E8M0 block scale
        block_amax = blocks.abs().max(dim=-1).values.clamp(min=1e-12)
        scale2 = block_amax / FP4_E2M1_MAX

        if scale2_type == "E8M0":
            scale2 = _round_to_e8m0(scale2)
        elif scale2_type in ("FP8_E4M3", "E4M3"):
            scale2 = _clamp_to_fp8_e4m3(scale2)

        norm = blocks / scale2.unsqueeze(-1)
        qblocks = _clamp_to_fp4_e2m1(norm)

        qparams = {
            "block_scale": scale2.to(orig_dtype),
            "format": "FP4_MXFP4",
            "block_size": block_size,
            "scale2_type": scale2_type,
            "orig_shape": orig_shape,
            "pad_size": pad_size,
        }

    # Reshape back
    qtensor = qblocks.reshape(tensor.shape)
    if pad_size > 0:
        qtensor = qtensor[..., :last_dim]

    return qtensor.to(orig_dtype), qparams


def _dequantize_fp4(qtensor: torch.Tensor, qparams: dict):
    """Dequantize FP4 (NVFP4 or MXFP4) quantized tensor."""
    fmt = qparams["format"]
    block_size = qparams["block_size"]
    orig_shape = qparams["orig_shape"]
    pad_size = qparams["pad_size"]

    # Pad back
    if pad_size > 0:
        qtensor = torch.nn.functional.pad(qtensor, (0, pad_size))

    new_shape = list(qtensor.shape[:-1]) + [qtensor.shape[-1] // block_size, block_size]
    qblocks = qtensor.float().reshape(new_shape)

    block_scale = qparams["block_scale"].float()
    result = qblocks * block_scale.unsqueeze(-1)

    if fmt == "FP4_NVFP4":
        global_scale = qparams["global_scale"].float()
        result = result * global_scale

    result = result.reshape(qtensor.shape)
    if pad_size > 0:
        result = result[..., :orig_shape[-1]]

    return result.to(qtensor.dtype)


# ───────────────────────────────────────────────────────────────────────
# Public API
# ───────────────────────────────────────────────────────────────────────

def quantize(tensor_or_list, config) -> tuple:
    """Quantize tensor(s).

    Args:
        tensor_or_list: A single tensor or a list of tensors.
        config: QuantConfig or preset string.

    Returns:
        (quantized_tensor_or_list, qparams_or_list)
    """
    cfg = _parse_config(config)

    if isinstance(tensor_or_list, (list, tuple)):
        return _quantize_list(tensor_or_list, cfg)
    else:
        return _quantize_single(tensor_or_list, cfg)


def _quantize_single(tensor: torch.Tensor, cfg: QuantConfig):
    """Quantize a single tensor."""
    fmt = cfg.format.upper()

    if fmt in ("INT8", "INT4", "UINT8", "UINT4"):
        return _quantize_int(tensor, cfg)
    elif fmt in ("FP8", "FP8_E4M3", "FP8_E5M2"):
        return _quantize_fp8(tensor, cfg)
    elif fmt == "FP4":
        return _quantize_fp4(tensor, cfg)
    else:
        raise ValueError(f"Unsupported format: {fmt}")


def _quantize_list(tensors: list[torch.Tensor], cfg: QuantConfig):
    """Quantize a list of tensors.

    Tensors with the same shape are concatenated along dim 0 before
    quantization, then split back.
    """
    if not tensors:
        return [], []

    # Group by shape
    from collections import defaultdict
    groups = defaultdict(list)  # shape -> [(index, tensor)]
    for i, t in enumerate(tensors):
        groups[t.shape].append((i, t))

    results = [None] * len(tensors)
    qparams_list = [None] * len(tensors)

    for shape, items in groups.items():
        indices = [idx for idx, _ in items]
        ts = [t for _, t in items]

        if len(ts) > 1:
            # Concat along dim 0
            concat = torch.cat(ts, dim=0)
            q_concat, qp = _quantize_single(concat, cfg)
            # Split back
            split_sizes = [t.shape[0] for t in ts]
            q_splits = torch.split(q_concat, split_sizes, dim=0)

            # Split qparams that are per-element/per-block along dim 0
            for split_idx, (idx, qs) in enumerate(zip(indices, q_splits)):
                results[idx] = qs
                qp_i = _split_qparams(qp, split_sizes, split_idx, shape)
                qparams_list[idx] = qp_i
        else:
            idx = indices[0]
            q, qp = _quantize_single(ts[0], cfg)
            results[idx] = q
            qparams_list[idx] = qp

    return results, qparams_list


def _split_qparams(qp: dict, split_sizes: list, split_idx: int,
                    orig_shape: tuple) -> dict:
    """Split qparams along dim 0 for one member of a concat group."""
    qp_i = copy.deepcopy(qp)
    fmt = qp.get("format", "")

    # Compute slice range along dim 0
    start = sum(split_sizes[:split_idx])
    end = start + split_sizes[split_idx]

    # Split tensor-valued params along dim 0
    for key in ("scale", "zero_point", "block_scale"):
        if key in qp_i and isinstance(qp_i[key], torch.Tensor):
            val = qp_i[key]
            if val.dim() >= 1 and val.shape[0] > 1:
                qp_i[key] = val[start:end]

    # Update orig_shape
    if "orig_shape" in qp_i:
        qp_i["orig_shape"] = orig_shape

    return qp_i


def dequantize(qtensor_or_list, qparams_or_list, config=None):
    """Dequantize quantized tensor(s).

    Args:
        qtensor_or_list: Quantized tensor or list of quantized tensors.
        qparams_or_list: Quantization parameters (or list).
        config: Optional QuantConfig (not strictly needed, format is in qparams).

    Returns:
        Dequantized tensor(s).
    """
    if isinstance(qtensor_or_list, (list, tuple)):
        return [dequantize(q, p, config)
                for q, p in zip(qtensor_or_list, qparams_or_list)]

    qparams = qparams_or_list
    fmt = qparams.get("format", "")

    if fmt in ("INT8", "INT4", "UINT8", "UINT4"):
        return _dequantize_int(qtensor_or_list, qparams)
    elif fmt.startswith("FP8") or fmt == "FP8_block":
        return _dequantize_fp8(qtensor_or_list, qparams)
    elif fmt.startswith("FP4"):
        return _dequantize_fp4(qtensor_or_list, qparams)
    else:
        raise ValueError(f"Cannot dequantize format: {fmt}")


def fake_quantize(tensor_or_list, config):
    """Quantize then immediately dequantize (simulate quantization noise).

    Returns tensor(s) with the same shape/dtype as input.
    """
    q, qp = quantize(tensor_or_list, config)
    return dequantize(q, qp, config)


def get_error(t1: torch.Tensor, t2: torch.Tensor) -> dict:
    """Compute various error metrics between two tensors.

    Returns dict with keys: mse, rmse, mae, max_abs_error,
                            cosine_similarity, snr_db, relative_error
    """
    diff = (t1.float() - t2.float())
    mse = (diff ** 2).mean().item()
    rmse = math.sqrt(mse)
    mae = diff.abs().mean().item()
    max_abs = diff.abs().max().item()

    # Cosine similarity
    flat1 = t1.float().reshape(-1)
    flat2 = t2.float().reshape(-1)
    cos_sim = torch.nn.functional.cosine_similarity(
        flat1.unsqueeze(0), flat2.unsqueeze(0)).item()

    # SNR in dB
    signal_power = (t1.float() ** 2).mean().item()
    noise_power = mse
    if noise_power > 0 and signal_power > 0:
        snr_db = 10 * math.log10(signal_power / noise_power)
    else:
        snr_db = float('inf')

    # Relative error
    denom = t1.float().abs().clamp(min=1e-12)
    rel_err = (diff.abs() / denom).mean().item()

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_abs,
        "cosine_similarity": cos_sim,
        "snr_db": snr_db,
        "relative_error": rel_err,
    }


def get_quantize_error(tensor, config) -> dict:
    """Quantize+dequantize a tensor and compute error metrics.

    Args:
        tensor: Original tensor.
        config: QuantConfig or preset string.

    Returns:
        dict with error metrics.
    """
    dq = fake_quantize(tensor, config)
    if isinstance(dq, list):
        # If input was a single tensor but returned as list
        if isinstance(tensor, torch.Tensor):
            dq = dq[0]
            return get_error(tensor, dq)
        # Multiple tensors
        errors = []
        for t_orig, t_dq in zip(tensor, dq):
            errors.append(get_error(t_orig, t_dq))
        return errors
    return get_error(tensor, dq)


# ───────────────────────────────────────────────────────────────────────
# Main: comprehensive tests
# ───────────────────────────────────────────────────────────────────────

def _test_int_quantization():
    """Test INT8/INT4/UINT8/UINT4 quantization."""
    print("\n" + "="*70)
    print("TEST: INT Quantization")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(4, 64, dtype=torch.float32)

    for fmt in ["INT8", "INT4", "UINT8", "UINT4"]:
        for gran in ["per-tensor", "per-channel"]:
            for cali in ["min-max", "percentile", "ACIQ"]:
                cfg = QuantConfig(
                    format=fmt,
                    scaler1_type="FP32",
                    scaler1_granularity=gran,
                    cali_algo=cali,
                )
                q, qp = quantize(x, cfg)
                dq = dequantize(q, qp)
                err = get_error(x, dq)

                # Verify shapes match
                assert q.shape == x.shape, f"Shape mismatch: {q.shape} vs {x.shape}"
                assert dq.shape == x.shape, f"DQ shape mismatch"
                assert q.dtype == x.dtype, f"Dtype mismatch: {q.dtype} vs {x.dtype}"

                # Verify quantized values are in range
                qmin, qmax = _get_int_range(fmt)
                assert q.min() >= qmin, f"Below qmin: {q.min()} < {qmin}"
                assert q.max() <= qmax, f"Above qmax: {q.max()} > {qmax}"

                print(f"  {fmt:6s} {gran:12s} {cali:10s} | "
                      f"MSE={err['mse']:.6f}  cos={err['cosine_similarity']:.6f}  "
                      f"SNR={err['snr_db']:.1f}dB")

    # Test INT shorthand presets
    print("\n  --- Preset shorthand ---")
    for preset in ["INT8_tensor_min-max", "INT4_channel_percentile",
                    "UINT8_per-tensor_ACIQ"]:
        q, qp = quantize(x, preset)
        dq = dequantize(q, qp)
        err = get_error(x, dq)
        print(f"  {preset:30s} | MSE={err['mse']:.6f}  cos={err['cosine_similarity']:.6f}")

    print("  INT quantization tests PASSED ✓")


def _test_fp8_quantization():
    """Test FP8 quantization."""
    print("\n" + "="*70)
    print("TEST: FP8 Quantization")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(4, 128, dtype=torch.float32)

    # Simple per-tensor FP8
    for fmt in ["FP8_E4M3", "FP8_E5M2"]:
        cfg = QuantConfig(
            format=fmt,
            scaler1_type="FP32",
            scaler1_granularity="per-tensor",
        )
        q, qp = quantize(x, cfg)
        dq = dequantize(q, qp)
        err = get_error(x, dq)
        assert q.shape == x.shape
        assert dq.shape == x.shape
        print(f"  {fmt:12s} per-tensor | "
              f"MSE={err['mse']:.6f}  cos={err['cosine_similarity']:.6f}  "
              f"SNR={err['snr_db']:.1f}dB")

    # FP8 per-channel
    cfg = QuantConfig(format="FP8_E4M3", scaler1_type="FP32",
                      scaler1_granularity="per-channel")
    q, qp = quantize(x, cfg)
    dq = dequantize(q, qp)
    err = get_error(x, dq)
    print(f"  FP8_E4M3   per-channel | "
          f"MSE={err['mse']:.6f}  cos={err['cosine_similarity']:.6f}  "
          f"SNR={err['snr_db']:.1f}dB")

    print("  FP8 quantization tests PASSED ✓")


def _test_mxfp8_quantization():
    """Test MXFP8 block-scaled quantization."""
    print("\n" + "="*70)
    print("TEST: MXFP8 Block-Scaled Quantization")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(4, 128, dtype=torch.float32)

    cfg = QuantConfig.from_string("MXFP8")
    q, qp = quantize(x, cfg)
    dq = dequantize(q, qp)
    err = get_error(x, dq)
    assert q.shape == x.shape
    assert dq.shape == x.shape
    print(f"  MXFP8 (block=32, E8M0 scale) | "
          f"MSE={err['mse']:.6f}  cos={err['cosine_similarity']:.6f}  "
          f"SNR={err['snr_db']:.1f}dB")

    print("  MXFP8 quantization tests PASSED ✓")


def _test_fp4_quantization():
    """Test FP4 E2M1 quantization (NVFP4 and MXFP4)."""
    print("\n" + "="*70)
    print("TEST: FP4 (NVFP4/MXFP4) Quantization")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(4, 64, dtype=torch.float32)

    for preset in ["NVFP4", "NVFP4_4or6", "MXFP4"]:
        cfg = QuantConfig.from_string(preset)
        q, qp = quantize(x, cfg)
        dq = dequantize(q, qp)
        err = get_error(x, dq)
        assert q.shape == x.shape, f"{preset}: shape mismatch {q.shape} vs {x.shape}"
        assert dq.shape == x.shape, f"{preset}: dq shape mismatch"
        print(f"  {preset:14s} | MSE={err['mse']:.6f}  "
              f"cos={err['cosine_similarity']:.6f}  SNR={err['snr_db']:.1f}dB")

    # Test E2M1 rounding correctness
    print("\n  --- E2M1 rounding check ---")
    test_vals = torch.tensor([0.0, 0.3, 0.7, 1.2, 1.8, 2.5, 3.5, 5.0, 7.0])
    rounded = _clamp_to_fp4_e2m1(test_vals)
    expected = torch.tensor([0.0, 0.5, 0.5, 1.0, 2.0, 2.0, 3.0, 4.0, 6.0])
    assert torch.allclose(rounded, expected), f"E2M1 rounding: got {rounded}, expected {expected}"
    print(f"  Input:    {test_vals.tolist()}")
    print(f"  Rounded:  {rounded.tolist()}")
    print(f"  Expected: {expected.tolist()}")

    # Negative values
    neg_vals = -test_vals
    neg_rounded = _clamp_to_fp4_e2m1(neg_vals)
    assert torch.allclose(neg_rounded, -expected), "E2M1 negative rounding failed"
    print(f"  Neg ok ✓")

    print("  FP4 quantization tests PASSED ✓")


def _test_bf16_input():
    """Test with BF16 input tensors."""
    print("\n" + "="*70)
    print("TEST: BF16 Input Tensors")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(4, 64, dtype=torch.bfloat16)

    for preset in ["INT8_tensor_min-max", "NVFP4", "MXFP4", "MXFP8"]:
        q, qp = quantize(x, preset)
        dq = dequantize(q, qp)
        assert q.dtype == x.dtype, f"{preset}: dtype should be {x.dtype}, got {q.dtype}"
        assert dq.dtype == x.dtype, f"{preset}: dq dtype should be {x.dtype}, got {dq.dtype}"
        err = get_error(x, dq)
        print(f"  {preset:20s} (BF16) | MSE={err['mse']:.6f}  "
              f"cos={err['cosine_similarity']:.6f}")

    print("  BF16 input tests PASSED ✓")


def _test_list_quantization():
    """Test list-of-tensors quantization."""
    print("\n" + "="*70)
    print("TEST: List-of-Tensors Quantization")
    print("="*70)

    torch.manual_seed(42)
    tensors = [torch.randn(4, 64) for _ in range(5)]

    for preset in ["INT8_tensor_min-max", "NVFP4"]:
        qs, qps = quantize(tensors, preset)
        dqs = dequantize(qs, qps)
        assert len(qs) == len(tensors)
        assert len(dqs) == len(tensors)
        for i in range(len(tensors)):
            assert qs[i].shape == tensors[i].shape
            assert dqs[i].shape == tensors[i].shape
        errs = [get_error(t, dq) for t, dq in zip(tensors, dqs)]
        avg_mse = sum(e["mse"] for e in errs) / len(errs)
        print(f"  {preset:20s} list[5] | avg_MSE={avg_mse:.6f}")

    print("  List quantization tests PASSED ✓")


def _test_fake_quantize():
    """Test fake_quantize API."""
    print("\n" + "="*70)
    print("TEST: Fake Quantize")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(4, 64)

    for preset in ["INT8_tensor_min-max", "INT4_channel_min-max",
                    "NVFP4", "MXFP4", "MXFP8"]:
        fq = fake_quantize(x, preset)
        assert fq.shape == x.shape
        assert fq.dtype == x.dtype
        err = get_error(x, fq)
        print(f"  {preset:25s} | MSE={err['mse']:.6f}  "
              f"cos={err['cosine_similarity']:.6f}")

    print("  Fake quantize tests PASSED ✓")


def _test_get_quantize_error():
    """Test get_quantize_error API."""
    print("\n" + "="*70)
    print("TEST: get_quantize_error")
    print("="*70)

    torch.manual_seed(42)
    x = torch.randn(8, 128)

    presets = ["INT8_tensor_min-max", "INT4_tensor_min-max",
               "UINT8_tensor_min-max", "UINT4_tensor_min-max",
               "NVFP4", "NVFP4_4or6", "MXFP4", "MXFP8"]

    for preset in presets:
        err = get_quantize_error(x, preset)
        print(f"  {preset:25s} | MSE={err['mse']:.6f}  "
              f"cos={err['cosine_similarity']:.6f}  SNR={err['snr_db']:.1f}dB")

    print("  get_quantize_error tests PASSED ✓")


def _test_edge_cases():
    """Test edge cases."""
    print("\n" + "="*70)
    print("TEST: Edge Cases")
    print("="*70)

    # All zeros
    z = torch.zeros(4, 32)
    for preset in ["INT8_tensor_min-max", "NVFP4", "MXFP4"]:
        fq = fake_quantize(z, preset)
        assert torch.allclose(fq, z, atol=1e-6), f"Zeros failed for {preset}"
    print("  All-zeros tensor: PASSED ✓")

    # Very small values
    tiny = torch.ones(4, 32) * 1e-10
    for preset in ["INT8_tensor_min-max", "NVFP4"]:
        fq = fake_quantize(tiny, preset)
        assert fq.shape == tiny.shape
    print("  Very small values: PASSED ✓")

    # Single element (1D)
    single = torch.tensor([3.14])
    fq = fake_quantize(single, "INT8_tensor_min-max")
    assert fq.shape == single.shape
    print("  Single element: PASSED ✓")

    # Non-divisible last dim (padding test)
    odd = torch.randn(2, 33)
    for preset in ["NVFP4", "MXFP4", "MXFP8"]:
        fq = fake_quantize(odd, preset)
        assert fq.shape == odd.shape, f"Shape mismatch for odd dim: {fq.shape} vs {odd.shape}"
    print("  Non-divisible dim (padding): PASSED ✓")

    print("  Edge case tests PASSED ✓")

def _test_bsto_quantization():
    """Test NVFP4 Block Scale Target Optimization (BSTO)."""
    print("\n" + "="*70)
    print("TEST: NVFP4 BSTO Quantization")
    print("="*70)

    torch.manual_seed(42)
    # 构建包含长尾和均匀分布的混合测试数据
    x_uniform = torch.rand(2, 128) * 2 - 1
    x_longtail = torch.randn(2, 128) * 3
    x = torch.cat([x_uniform, x_longtail], dim=0).float()

    for preset in ["NVFP4", "NVFP4_4or6", "NVFP4_BSTO"]:
        cfg = QuantConfig.from_string(preset)
        q, qp = quantize(x, cfg)
        dq = dequantize(q, qp)
        err = get_error(x, dq)
        print(f"  {preset:14s} | MSE={err['mse']:.6f}  "
              f"cos={err['cosine_similarity']:.6f}  SNR={err['snr_db']:.1f}dB")

    print("  BSTO quantization tests PASSED ✓")

if __name__ == "__main__":
    print("=" * 70)
    print("quantize_tensors.py — Comprehensive Self-Test")
    print("=" * 70)

    _test_int_quantization()
    _test_fp8_quantization()
    _test_mxfp8_quantization()
    _test_fp4_quantization()
    _test_bsto_quantization()
    _test_bf16_input()
    _test_list_quantization()
    _test_fake_quantize()
    _test_get_quantize_error()
    _test_edge_cases()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)