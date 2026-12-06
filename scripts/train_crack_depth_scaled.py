#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3：尺度归一化训练（统一 363 帧，细+粗混合，一个 MDMModel）。

模型 residual 输出无量纲 r（residual_normalized=True），损失在 r 上计算；
物理 R = scale · r，体积用物理 R。scale 为每样本 R 的 P95（米），由数据集提供。
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from akai_lingbot_depth import MDMModel  # noqa: E402
from lingbot_depth.crack_geometry.model_io import load_state_dict_adaptive, prune_unused_heads  # noqa: E402
from lingbot_depth.crack_geometry.scale_estimate import estimate_scale  # noqa: E402
from lingbot_depth.data.crack_depth_unified import (  # noqa: E402
    UnifiedCrackDepthDataset,
    dynamic_num_tokens,
)
from lingbot_depth.data.seg_visualization import _times_font  # noqa: E402,F401

import matplotlib.pyplot as plt  # noqa: E402

_DEFAULT_CONFIG = "config/crack_depth_scaled_main.yaml"


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(cfg, device):
    pre = torch.load(cfg["model"]["pretrained"], map_location="cpu", weights_only=True)
    mcfg = copy.deepcopy(pre["model_config"])
    mcfg["depth_head"]["dim_out"][-1] = 2
    mcfg["residual_scale"] = float(cfg["model"].get("residual_scale", 0.03))
    mcfg["residual_normalized"] = bool(cfg["model"].get("residual_normalized", False))
    mcfg["residual_plain"] = bool(cfg["model"].get("residual_plain", False))
    if cfg["model"].get("high_res_branch"):
        mcfg["high_res_branch"] = cfg["model"]["high_res_branch"]
    # 精简：裂缝任务只需 depth_head(+high_res)，去掉未用的 normal/mask/seg 头
    prune_unused_heads(mcfg)
    model = MDMModel(**mcfg)
    load_state_dict_adaptive(model, pre["model"])
    init = cfg["model"].get("init_checkpoint")
    if init:
        print(f"初始化: {init}")
        load_state_dict_adaptive(model, torch.load(init, map_location="cpu", weights_only=False)["model"])
    else:
        model.zero_init_residual_channel()
    # 可选：显式设定 residual 通道 bias（物理 plain 消融时避免 softplus(0)=0.69 的巨大初值）
    bias0 = cfg["model"].get("residual_bias_init")
    if bias0 is not None:
        conv = model.depth_head.output_blocks[-1]
        if conv.out_channels == 2:
            conv.bias.data[1].fill_(float(bias0))
            print(f"residual bias 初始化为 {float(bias0)}")

    if bool(cfg["training"].get("freeze_backbone", True)):
        for p in model.parameters():
            p.requires_grad = False
        for n, p in model.named_parameters():
            if n.startswith(("depth_head.", "high_res_branch.")):
                p.requires_grad = True
    model.to(device)
    model.eval()
    model.depth_head.train()
    if hasattr(model, "high_res_branch"):
        model.high_res_branch.train()
    return model


def geometric_scale_from_depth(depth_np, r_np, eps_frac):
    """由深度几何估计尺度（GT-free）。region 用预测 r 的支撑。返回 (s_m, valid)。"""
    D = np.nan_to_num(depth_np.astype(np.float64))
    valid = np.isfinite(D) & (D > 0.1) & (D < 10)
    sup = (r_np > eps_frac) & valid
    est = estimate_scale(D, region=sup, valid=valid, percentile=95.0, degree=2)
    return est.scale_m, est.valid


def criterion(out, depth, target, mask, scale, cfg):
    normalized = bool(cfg["model"].get("residual_normalized", False))
    surf = out["depth_surface"]
    R = out["depth_residual"]
    valid = (depth > 0.1) & (depth < 10.0)
    healthy = valid & (mask < 0.5)
    l_surf = ((surf - depth).abs() * healthy).sum() / healthy.sum().clamp(min=1e-6)
    gx = (surf[:, :, :, 1:] - surf[:, :, :, :-1]).abs().mean()
    gy = (surf[:, :, 1:, :] - surf[:, :, :-1, :]).abs().mean()
    l_smooth = gx + gy

    # P1：S 在缝内应成为合格"盖子"（光滑延拓），避免自由外推导致 D≠S+R。
    # (1) 缝内平滑：仅对 mask 内 S 的空间梯度惩罚（TV），使其趋于平缓外推。
    def _masked_tv(x):
        e = (mask[:, :, :, 1:] * mask[:, :, :, :-1]).clamp(0, 1)
        ex = ((x[:, :, :, 1:] - x[:, :, :, :-1]).abs() * e).sum() / e.sum().clamp(min=1e-6)
        f = (mask[:, :, 1:, :] * mask[:, :, :-1, :]).clamp(0, 1)
        ey = ((x[:, :, 1:, :] - x[:, :, :-1, :]).abs() * f).sum() / f.sum().clamp(min=1e-6)
        return ex + ey
    l_seam_smooth = _masked_tv(surf)

    # 归一化模式：模型输出无量纲 r；物理 R(米) = s · r，s 为几何尺度。
    # 训练中的 s 由深度几何估计（不读 GT scale）；尺度在 batch 内逐样本计算。
    if normalized:
        r_pred = R
        R_phys = R * scale
    else:
        r_pred = R / scale
        R_phys = R
    r_gt = target / scale
    l_res = ((r_pred - r_gt).abs() * mask).sum() / mask.sum().clamp(min=1e-6)
    l_bg = (r_pred.abs() * (1.0 - mask)).sum() / (1.0 - mask).sum().clamp(min=1e-6)

    # 缝内分解自洽：|(S + R_phys) − D|，使 D=S+R 在缝内成立（不压制 R 幅值）
    l_seam_cont = (((surf + R_phys) - depth).abs() * mask).sum() / mask.sum().clamp(min=1e-6)

    vp = (R_phys * mask).sum(dim=(1, 2, 3))
    vt = (target * mask).sum(dim=(1, 2, 3))
    vol = ((vp - vt).abs() / (vt + 1e-9)).mean()

    eps_frac = cfg.get("support_eps_frac")
    if eps_frac is not None:
        # 尺度归一化支撑阈值：细/粗统一在无量纲 r 上取固定比例
        eps_r = float(eps_frac) * torch.ones_like(scale)
        sup_gt = (r_gt > float(eps_frac)).float()
    else:
        eps_m = float(cfg["support_eps_mm"]) / 1000.0
        eps_r = eps_m / scale
        sup_gt = (target > eps_m).float()
    p = torch.sigmoid((r_pred - eps_r) / (0.5 * eps_r + 1e-12))
    dice = 1.0 - (2.0 * (p * sup_gt).sum() + 1.0) / (p.sum() + sup_gt.sum() + 1.0)

    L = cfg["loss"]
    loss = (float(L["surface_weight"]) * l_surf
            + float(L["smooth_weight"]) * l_smooth
            + float(L["residual_weight"]) * l_res
            + float(L["bg_weight"]) * l_bg
            + float(L["volume_weight"]) * vol
            + float(L["support_weight"]) * dice
            + float(L.get("seam_smooth_weight", 0.0)) * l_seam_smooth
            + float(L.get("seam_cont_weight", 0.0)) * l_seam_cont)
    return loss, float(l_surf), float(l_res), float(vol), float(dice), float(l_seam_smooth), float(l_seam_cont)


def evaluate(model, loader, device, cfg):
    model.eval()
    normalized = bool(cfg["model"].get("residual_normalized", False))
    eps_frac = float(cfg.get("support_eps_frac") or 0.05)
    acc = {}
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            target = batch["target_m"].to(device)
            mask = batch["mask"].to(device)
            scale_gt = batch["scale_m"].to(device).view(-1, 1, 1, 1)  # 仅误差参考
            src = batch["source"][0]
            _, _, h, w = rgb.shape
            out = model.forward(rgb, num_tokens=dynamic_num_tokens(h, w), depth=depth)
            R = out["depth_residual"]
            # 用深度几何估计尺度（GT-free）
            s_geo, s_ok = geometric_scale_from_depth(depth[0, 0].cpu().numpy(),
                                                     R[0, 0].cpu().numpy(), eps_frac)
            if not s_ok or not np.isfinite(s_geo) or s_geo <= 0:
                s_geo = float(scale_gt.item())
            R_phys = (R * s_geo) if normalized else R
            sup_gt = (target / scale_gt) > eps_frac
            sup_pr = (R_phys / scale_gt) > eps_frac
            mae = float((((R_phys - target).abs() * sup_gt).sum()
                         / sup_gt.sum().clamp(min=1)).item() * 1000.0)
            vp = (R_phys * mask).sum(dim=(1, 2, 3))
            vt = (target * mask).sum(dim=(1, 2, 3))
            vol = float(((vp - vt).abs() / (vt + 1e-9)).mean().item())
            inter = (sup_gt & sup_pr).sum().float()
            union = (sup_gt | sup_pr).sum().float().clamp(min=1)
            iou = float((inter / union).item())
            srel = abs(float(np.log(max(s_geo, 1e-9) / max(float(scale_gt.item()), 1e-9))))
            for key in (src, "all"):
                d = acc.setdefault(key, {"n": 0, "mae": 0.0, "vol": 0.0, "iou": 0.0, "srel": 0.0})
                d["n"] += 1; d["mae"] += mae; d["vol"] += vol; d["iou"] += iou; d["srel"] += srel
    for d in acc.values():
        n = max(d["n"], 1)
        d["mae"] /= n; d["vol"] /= n; d["iou"] /= n; d["srel"] /= n
    return acc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="尺度归一化训练")
    ap.add_argument("--config", default=_DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)

    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(cfg["training"].get("device", "cuda")
                          if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    train_ds = UnifiedCrackDepthDataset(cfg["data"]["root"], "train",
                                        augment=bool(cfg["data"].get("augment", True)),
                                        resize_long_side=int(cfg["data"].get("resize_long_side", 0)))
    val_ds = UnifiedCrackDepthDataset(cfg["data"]["root"], "val",
                                      augment=False,
                                      resize_long_side=int(cfg["data"].get("resize_long_side", 0)))
    print(f"train {len(train_ds)} | val {len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=int(cfg["training"]["batch_size"]),
                              shuffle=True, num_workers=int(cfg["training"].get("num_workers", 0)))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=int(cfg["training"].get("num_workers", 0)))

    model = build_model(cfg, device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"可训练参数: {sum(p.numel() for p in params)}")
    optimizer = optim.AdamW(params, lr=float(cfg["training"]["lr"]),
                            weight_decay=float(cfg["training"].get("weight_decay", 1e-4)))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["training"]["epochs"]))

    out_dir = Path(cfg["training"]["output"]); ckpt = out_dir / "checkpoints"; ckpt.mkdir(parents=True, exist_ok=True)
    best_vol = float("inf"); best_mae = float("inf")
    history = []
    for epoch in range(int(cfg["training"]["epochs"])):
        model.depth_head.train()
        if hasattr(model, "high_res_branch"):
            model.high_res_branch.train()
        running = 0.0; nb = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch in pbar:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            target = batch["target_m"].to(device)
            mask = batch["mask"].to(device)
            scale_gt = batch["scale_m"].to(device).view(-1, 1, 1, 1)  # 仅作尺度误差参考
            _, _, h, w = rgb.shape
            optimizer.zero_grad()
            out = model.forward(rgb, num_tokens=dynamic_num_tokens(h, w), depth=depth)
            # 训练用几何尺度（GT-free）：由深度 + 当前 r 支撑估计；失败回退 GT（计数已隐含）
            R_np = out["depth_residual"][0, 0].detach().cpu().numpy()
            s_geo, s_ok = geometric_scale_from_depth(depth[0, 0].cpu().numpy(), R_np, float(cfg.get("support_eps_frac") or 0.05))
            if not s_ok or not np.isfinite(s_geo) or s_geo <= 0:
                s_geo = float(scale_gt.item())
            scale_use = torch.full_like(scale_gt, s_geo)
            loss, l_surf, l_res, vol, dice, _ss, _sc = criterion(out, depth, target, mask, scale_use, cfg)
            loss.backward(); optimizer.step()
            running += float(loss); nb += 1
            pbar.set_postfix({"loss": f"{float(loss):.4f}"})
        scheduler.step()
        acc = evaluate(model, val_loader, device, cfg)
        row = {"epoch": epoch + 1, "train_loss": running / max(nb, 1), "val": acc}
        history.append(row)
        line = f"Epoch {epoch+1:3d} | Train {running/max(nb,1):.4f} | "
        line += f"ALL R-MAE {acc['all']['mae']:.3f}mm VolRel {acc['all']['vol']:.3f} IoU {acc['all']['iou']:.3f} ScaleErr {acc['all']['srel']:.3f}"
        for src in ("2d3d", "xemanew"):
            if src in acc:
                line += f" | {src} MAE {acc[src]['mae']:.3f} Vol {acc[src]['vol']:.3f} sErr {acc[src]['srel']:.3f}"
        print(line)
        if acc["all"]["vol"] < best_vol:
            best_vol = acc["all"]["vol"]
            torch.save({"epoch": epoch, "model": model.state_dict()}, ckpt / "best_model.pt")
        if acc["all"]["mae"] < best_mae:
            best_mae = acc["all"]["mae"]
            torch.save({"epoch": epoch, "model": model.state_dict()}, ckpt / "best_mae_model.pt")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = [h["epoch"] for h in history]
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train loss")
    axes[1].plot(ep, [h["val"]["all"]["mae"] for h in history], label="val R-MAE (mm)")
    axes[1].plot(ep, [h["val"]["all"]["vol"] for h in history], label="val VolRel")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend()
    axes[0].set_title("Train loss"); axes[1].set_title("Validation")
    fig.tight_layout(); fig.savefig(out_dir / "training_curves.png", dpi=180); plt.close(fig)

    print(f"\n训练完成。best VolRel {best_vol:.4f} | best R-MAE {best_mae:.4f} mm\n输出: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
