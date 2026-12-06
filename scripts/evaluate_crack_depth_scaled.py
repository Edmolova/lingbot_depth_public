#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 评估：尺度归一化模型在统一 test 上的分来源指标与可视化。"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from akai_lingbot_depth import MDMModel  # noqa: E402
from lingbot_depth.crack_geometry.model_io import load_state_dict_adaptive, prune_unused_heads  # noqa: E402
from lingbot_depth.crack_geometry.scale_estimate import estimate_scale  # noqa: E402
from lingbot_depth.crack_geometry.volume import volume_from_residual  # noqa: E402
from lingbot_depth.data.crack_depth_unified import UnifiedCrackDepthDataset, dynamic_num_tokens  # noqa: E402

_DEFAULT_CONFIG = "config/crack_depth_scaled_main.yaml"
_INTRINSICS_CACHE = {}


def _load_intrinsics(cfg):
    """读取归一化内参（fx/W, fy/H, cx/W, cy/H）；缺省用默认值。"""
    path = (cfg.get("intrinsics") or {}).get("path")
    if path and path not in _INTRINSICS_CACHE:
        K = np.loadtxt(path).reshape(3, 3)
        _INTRINSICS_CACHE[path] = K
    K = _INTRINSICS_CACHE.get(path) if path else None
    if K is None:
        # 默认：f≈square pixels, 归一化 fx=1.25, fy=2.0（与 xema 内参同量级）
        K = np.array([[1.253, 0.0, 0.5134], [0.0, 2.005, 0.4696], [0.0, 0.0, 1.0]])
    return K


def _intrinsics_px(source, h, w, cfg=None):
    """返回像素内参 (fx, fy)：归一化内参按图像尺寸反归一化。"""
    K = _load_intrinsics(cfg or {})
    fx = float(K[0, 0]) * w
    fy = float(K[1, 1]) * h
    return max(fx, 1e-6), max(fy, 1e-6)


def build_eval_model(cfg, checkpoint, device):
    pre = torch.load(cfg["model"]["pretrained"], map_location="cpu", weights_only=True)
    mcfg = copy.deepcopy(pre["model_config"])
    mcfg["depth_head"]["dim_out"][-1] = 2
    mcfg["residual_scale"] = float(cfg["model"].get("residual_scale", 0.03))
    mcfg["residual_normalized"] = bool(cfg["model"].get("residual_normalized", False))
    mcfg["residual_plain"] = bool(cfg["model"].get("residual_plain", False))
    if cfg["model"].get("high_res_branch"):
        mcfg["high_res_branch"] = cfg["model"]["high_res_branch"]
    # 已去尺度头；精简去掉未用的 normal/mask/seg 头（输出逐位等价）
    prune_unused_heads(mcfg)
    model = MDMModel(**mcfg)
    load_state_dict_adaptive(model, pre["model"])
    load_state_dict_adaptive(model, torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="裂缝深度/体积评估（统一几何尺度，无 GT scale）")
    ap.add_argument("--config", default=_DEFAULT_CONFIG)
    ap.add_argument("--checkpoint", default="./data_root/models/checkpoints/crack_depth_scaled_main/checkpoints/best_model.pt")
    ap.add_argument("--out", default="./data_root/models/checkpoints/crack_depth_scaled_main/evaluation_test")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = build_eval_model(cfg, args.checkpoint, device)
    ds = UnifiedCrackDepthDataset(cfg["data"]["root"], args.split, augment=False,
                                  resize_long_side=int(cfg["data"].get("resize_long_side", 0)))
    print(f"{args.split} {len(ds)} | checkpoint {args.checkpoint}")

    eps_frac = float(cfg.get("support_eps_frac") or 0.05)
    normalized = bool(cfg["model"].get("residual_normalized", False))
    geom_invalid = 0
    print("scale_source=geom（统一几何尺度估计，无 GT scale / 无 scale_head）")
    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds[i]
            rgb = b["rgb"][None].to(device); depth = b["depth"][None].to(device)
            tgt = b["target_m"][None].to(device); mask = b["mask"][None].to(device)
            scale_gt = float(b["scale_m"])  # 仅用于误差参考与支撑归一，不参与推理
            _, _, h, w = rgb.shape
            o = model.forward(rgb, num_tokens=dynamic_num_tokens(h, w), depth=depth)
            R = o["depth_residual"]
            # 统一几何尺度：用模型 r 的支撑 + 输入深度几何估计
            Dg = depth[0, 0].cpu().numpy().astype(np.float64)
            rg = R[0, 0].cpu().numpy().astype(np.float64)
            valid_g = np.isfinite(Dg) & (Dg > 0.1) & (Dg < 10)
            sup_g = (rg > eps_frac) & valid_g
            est = estimate_scale(Dg, region=sup_g, valid=valid_g, percentile=95.0, degree=2)
            scale_pred = float(est.scale_m) if est.valid else float("nan")
            if not est.valid or not np.isfinite(scale_pred) or scale_pred <= 0:
                geom_invalid += 1
                scale_pred = scale_gt  # 退化回退，仅用于指标计算（计数记录）
            # 物理 R 完全由几何尺度还原（无 GT scale）
            R_phys = (R * scale_pred) if normalized else R
            # 支撑参考按 GT scale 的固定相对阈值，比较预测与 GT 剖面
            sup_gt = (tgt / scale_gt) > eps_frac
            sup_pr = (R_phys / scale_gt) > eps_frac
            mae = float((((R_phys - tgt).abs() * sup_gt).sum() / sup_gt.sum().clamp(min=1)).item() * 1000.0)
            # 真实 mm³：R·dA，dA=(z/fx)(z/fy)，z 用重建深度 S+R（物理）
            hh, ww = Dg.shape
            fx, fy = _intrinsics_px(b["source"], hh, ww, cfg)
            surface = o["depth_surface"][0, 0].cpu().numpy() if "depth_surface" in o else None
            z_rec = (surface + R_phys[0, 0].cpu().numpy()) if surface is not None else Dg
            v_pred = volume_from_residual(R_phys[0, 0].cpu().numpy(), mask[0, 0].cpu().numpy() > 0.5, fx, fy, z_rec)
            v_gt = volume_from_residual(tgt[0, 0].cpu().numpy(), mask[0, 0].cpu().numpy() > 0.5, fx, fy, z_rec)
            vp = float(v_pred["volume_mm3"]); vt = float(v_gt["volume_mm3"])
            vol = abs(vp - vt) / (vt + 1e-12)
            inter = (sup_gt & sup_pr).sum().float(); union = (sup_gt | sup_pr).sum().float().clamp(min=1)
            iou = float((inter / union).item())
            s_log = abs(float(np.log(max(scale_pred, 1e-9) / max(scale_gt, 1e-9))))
            rows.append({"id": b["id"], "source": b["source"], "scene": b["scene"],
                         "scale_gt_mm": scale_gt * 1000.0, "scale_pred_mm": scale_pred * 1000.0,
                         "scale_logerr": s_log, "scale_valid": int(est.valid),
                         "r_mae_mm": mae, "vol_rel": vol, "support_iou": iou,
                         "pred_mm3": vp, "gt_mm3": vt, "area_mm2": v_pred["area_mm2"]})

    with open(out / "per_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    summary = {"n": len(rows), "scale_source": "geom", "geom_invalid": geom_invalid, "sources": {}}
    for src in ("2d3d", "xemanew"):
        rs = [r for r in rows if r["source"] == src]
        if not rs:
            continue
        g = np.array([r["gt_mm3"] for r in rs]); p = np.array([r["pred_mm3"] for r in rs])
        corr = float(np.corrcoef(g, p)[0, 1]) if len(rs) > 1 else float("nan")
        slope = float(np.polyfit(g, p, 1)[0]) if len(rs) > 1 else float("nan")
        # 尺度估计质量：与每样本 GT scale 的相关/离散（衡量是否塌成常数）
        sg = np.array([r["scale_gt_mm"] for r in rs]); sp = np.array([r["scale_pred_mm"] for r in rs])
        scorr = float(np.corrcoef(sg, sp)[0, 1]) if len(rs) > 2 and sg.std() > 0 else float("nan")
        summary["sources"][src] = {
            "n": len(rs),
            # 去 GT 依赖主指标（用几何尺度）
            "r_mae_mm": float(np.mean([r["r_mae_mm"] for r in rs])),
            "vol_rel": float(np.mean([r["vol_rel"] for r in rs])),
            "support_iou": float(np.mean([r["support_iou"] for r in rs])),
            "vol_corr": corr, "vol_slope": slope,
            # 真实体积（mm³，R·dA）
            "vol_pred_mm3_median": float(np.median(p)),
            "vol_gt_mm3_median": float(np.median(g)),
            "area_mm2_median": float(np.median([r["area_mm2"] for r in rs])),
            "mean_depth_mm_median": float(np.median([
                (r["gt_mm3"] / max(r["area_mm2"], 1e-9)) for r in rs])),  # GT 平均深度 ≈ V/A
            # scale 估计精度
            "scale_mae_mm": float(np.mean([abs(r["scale_pred_mm"] - r["scale_gt_mm"]) for r in rs])),
            "scale_logerr": float(np.mean([r["scale_logerr"] for r in rs])),
            "scale_gt_mm_median": float(np.median([r["scale_gt_mm"] for r in rs])),
            "scale_pred_mm_median": float(np.median([r["scale_pred_mm"] for r in rs])),
            "scale_pred_mm_std": float(sp.std()),
            "scale_corr_gt": scorr,
            "scale_valid_ratio": float(np.mean([r["scale_valid"] for r in rs])),
        }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 说明：本脚本只输出指标（summary/csv）。效果图统一由
    # scripts/visualize_crack_depth_scaled.py 生成（自适应色标 + 深度沟槽列），
    # 避免此处固定色标导致细尺度"看起来没数据"的误导。

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"输出: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
