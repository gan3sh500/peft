# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Triton kernel for LoRA residual merge: base_out + scaling * (h @ lora_B.T)."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "GROUP_M": 4}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "GROUP_M": 8}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        ],
        key=["M", "N", "R"],
    )
    @triton.jit
    def _fused_lora_add_fwd_kernel(
        base_ptr,
        h_ptr,
        b_ptr,
        out_ptr,
        M,
        N,
        R,
        stride_bm,
        stride_hm,
        stride_bn,
        stride_om,
        scaling,
        BLOCK_R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_r = tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_r = offs_r < R

        h = tl.load(
            h_ptr + offs_m[:, None] * stride_hm + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        b_t = tl.load(
            b_ptr + offs_n[None, :] * stride_bn + offs_r[:, None],
            mask=mask_n[None, :] & mask_r[:, None],
            other=0.0,
        )
        base = tl.load(
            base_ptr + offs_m[:, None] * stride_bm + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        lora = tl.dot(h, b_t)
        out = base + scaling * lora
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def use_fused_lora_add() -> bool:
    return HAS_TRITON and os.environ.get("PEFT_USE_FUSED_LORA_ADD", "0") == "1"


def _fused_lora_add_forward_impl(
    base_out: torch.Tensor,
    h: torch.Tensor,
    lora_B_weight: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    base_c = base_out.contiguous()
    h_c = h.contiguous()
    b_c = lora_B_weight.contiguous()
    orig_shape = base_c.shape
    N = orig_shape[-1]
    R = h_c.shape[-1]
    base_2d = base_c.view(-1, N)
    h_2d = h_c.view(-1, R)
    M = base_2d.shape[0]
    out = torch.empty_like(base_2d)
    block_r = max(16, triton.next_power_of_2(R))
    _fused_lora_add_fwd_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)](
        base_2d,
        h_2d,
        b_c,
        out,
        M,
        N,
        R,
        base_2d.stride(0),
        h_2d.stride(0),
        b_c.stride(0),
        out.stride(0),
        scaling,
        BLOCK_R=block_r,
    )
    return out.view(orig_shape)


class _FusedLoRAAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base_out: torch.Tensor, h: torch.Tensor, lora_B_weight: torch.Tensor, scaling: float):
        ctx.save_for_backward(h, lora_B_weight)
        ctx.scaling = scaling
        return _fused_lora_add_forward_impl(base_out, h, lora_B_weight, scaling)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h, lora_B_weight = ctx.saved_tensors
        s = ctx.scaling
        N = dy.shape[-1]
        R = h.shape[-1]
        dy_2d = dy.contiguous().view(-1, N)
        h_2d = h.contiguous().view(-1, R)
        dh = (torch.matmul(dy_2d, lora_B_weight) * s).view(h.shape)
        dB = torch.matmul(dy_2d.transpose(0, 1), h_2d) * s
        return dy, dh, dB, None


def fused_lora_add(
    base_out: torch.Tensor,
    h: torch.Tensor,
    lora_B_weight: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Compute base_out + scaling * (h @ lora_B_weight.T) without materializing lora_out in HBM."""
    if not HAS_TRITON or not base_out.is_cuda or h.shape[-1] > 128 or base_out.dtype != h.dtype or h.dtype != lora_B_weight.dtype:
        return base_out + F.linear(h, lora_B_weight) * scaling
    if torch.is_grad_enabled() and (base_out.requires_grad or h.requires_grad or lora_B_weight.requires_grad):
        return _FusedLoRAAddFn.apply(base_out, h, lora_B_weight, scaling)
    return _fused_lora_add_forward_impl(base_out, h, lora_B_weight, scaling)
