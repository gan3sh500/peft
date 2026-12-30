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
import os

import pytest
import torch
import torch.nn as nn

from peft import LoraConfig, get_peft_model
from peft.tuners.lora._fused_lora_add import HAS_TRITON


@pytest.mark.skipif(not torch.cuda.is_available() or not HAS_TRITON, reason="Requires CUDA + Triton")
@pytest.mark.parametrize("r", [8, 12, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_lora_add_matches_eager(r, dtype, monkeypatch):
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(256, 512, bias=False)).to(device="cuda", dtype=dtype)
    config = LoraConfig(r=r, lora_alpha=2 * r, target_modules=["0"], lora_dropout=0.0)
    model = get_peft_model(base, config).to(device="cuda", dtype=dtype)
    # Initialize lora_B non-zero so the LoRA branch is non-trivial
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)

    x = torch.randn((2, 64, 256), device="cuda", dtype=dtype)
    dy = torch.randn((2, 64, 512), device="cuda", dtype=dtype) * 0.1

    # Eager reference
    monkeypatch.setenv("PEFT_USE_FUSED_LORA_ADD", "0")
    x_ref = x.clone().requires_grad_(True)
    y_ref = model(x_ref)
    y_ref.backward(dy)
    grads_ref = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    dx_ref = x_ref.grad.clone()
    model.zero_grad()

    # Fused Triton path
    monkeypatch.setenv("PEFT_USE_FUSED_LORA_ADD", "1")
    x_fused = x.clone().requires_grad_(True)
    y_fused = model(x_fused)
    y_fused.backward(dy)
    grads_fused = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    dx_fused = x_fused.grad.clone()

    atol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
    rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 2e-3)
    assert torch.allclose(y_fused, y_ref, atol=atol, rtol=rtol)
    assert torch.allclose(dx_fused, dx_ref, atol=atol * 2, rtol=rtol * 2)
    for k in grads_ref:
        assert torch.allclose(grads_fused[k], grads_ref[k], atol=atol * 2, rtol=rtol * 2), f"Mismatch in {k}"
