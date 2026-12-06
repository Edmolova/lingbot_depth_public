#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探索式精简前向：验证去掉 normal/mask/seg 头后，depth 输出是否逐位等价，并测耗时。

构建三档：
  full  : encoder + neck + depth_head + normal/mask/seg + high_res_branch（现状）
  slim  : encoder + neck + depth_head + high_res_branch（去掉 normal/mask/seg）
  bare  : encoder + neck + depth_head（再去掉 high_res_branch，depth 会变，仅作对照）

对同一 checkpoint 加载后，在若干真实样本上前向，比较 depth_surface/depth_residual
的最大绝对差（slim vs full 应≈0，bare 预期有差），并测单帧耗时。
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from akai_lingbot_depth import MDMModel  # noqa: E402
from lingbot_depth.crack_geometry.model_io import load_state_dict_adaptive  # noqa: E402
from lingbot_depth.data.crack_depth_unified import UnifiedCrackDepthDataset, dynamic_num_tokens  # noqa: E402


def build(cfg, ckpt, device, variant):
    pre = torch.load(cfg["model"]["pretrained"], map_location="cpu", weights_only=True)
    mcfg = copy.deepcopy(pre["model_config"])
    mcfg["depth_head"]["dim_out"][-1] = 2
    mcfg["residual_scale"] = float(cfg["model"].get("residual_scale", 1.0))
    mcfg["residual_normalized"] = bool(cfg["model"].get("residual_normalized", True))
    mcfg["high_res_branch"] = cfg["model"]["high_res_branch"]
    # 关键：不构建未使用的头（构造函数已支持 None）
    if variant in ("slim", "bare"):
        mcfg["normal_head"] = None
        mcfg["mask_head"] = None
        mcfg["seg_head"] = None
    if variant == "bare":
        mcfg["high_res_branch"] = None
    model = MDMModel(**mcfg)
    load_state_dict_adaptive(model, pre["model"])
    load_state_dict_adaptive(model, torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval()


def run_model(model, ds, idxs, device):
    outs = []
    with torch.no_grad():
        for i in idxs:
            b = ds[i]
            rgb = b["rgb"][None].to(device); depth = b["depth"][None].to(device)
            _, _, h, w = rgb.shape
            o = model.forward(rgb, num_tokens=dynamic_num_tokens(h, w), depth=depth)
            outs.append((o["depth_surface"].cpu(), o["depth_residual"].cpu()))
    return outs


def time_model(model, ds, idx, device, reps=8):
    b = ds[idx]
    rgb = b["rgb"][None].to(device); depth = b["depth"][None].to(device)
    _, _, h, w = rgb.shape
    nt = dynamic_num_tokens(h, w)
    with torch.no_grad():
        for _ in range(3):  # warmup
            model.forward(rgb, num_tokens=nt, depth=depth)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            model.forward(rgb, num_tokens=nt, depth=depth)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t0) / reps * 1000.0


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MDM 精简前向探索")
    ap.add_argument("--config", default="config/crack_depth_scaled_main.yaml")
    ap.add_argument("--checkpoint", default="./data_root/models/checkpoints/crack_depth_scaled_main/checkpoints/best_model.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = UnifiedCrackDepthDataset(cfg["data"]["root"], args.split, augment=False,
                                  resize_long_side=int(cfg["data"].get("resize_long_side", 0)))
    idxs = [i for i in range(min(args.n, len(ds)))]

    models = {v: build(cfg, args.checkpoint, device, v) for v in ("full", "slim", "bare")}
    ref = run_model(models["full"], ds, idxs, device)
    for v in ("slim", "bare"):
        outs = run_model(models[v], ds, idxs, device)
        ds_max = max(float((a[0] - b[0]).abs().max()) for a, b in zip(ref, outs))
        dr_max = max(float((a[1] - b[1]).abs().max()) for a, b in zip(ref, outs))
        ds_rel = ds_max / max(float(np.mean([a[0].abs().mean() for a in ref])), 1e-9)
        dr_rel = dr_max / max(float(np.mean([a[1].abs().mean() for a in ref])), 1e-9)
        print(f"\n[{v}] surface max|Δ|={ds_max:.3e} (rel {ds_rel:.2e}) | residual max|Δ|={dr_max:.3e} (rel {dr_rel:.2e})")
        print(f"       params={n_params(models[v])/1e6:.1f}M | 单帧 {time_model(models[v], ds, idxs[0], device):.1f} ms")

    print(f"\n[full] params={n_params(models['full'])/1e6:.1f}M | 单帧 {time_model(models['full'], ds, idxs[0], device):.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
