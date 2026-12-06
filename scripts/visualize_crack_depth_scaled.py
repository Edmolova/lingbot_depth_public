#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""裂缝深度/体积可视化：逐样本自适应色标的 2D 对比 + GT-vs-Pred 标定 + 3D 高度面。

复用 Step 3 的统一数据集与归一化模型。默认用 GT-scale 上界模型；
若 checkpoint 含尺度头（scale_head），自动改用预测 scale（端到端），并在标题标注。

输出（默认写到 <checkpoint 目录>/visualization/）：
  - samples_grid.png      细+粗各若干样本：RGB | GT R | Pred R | |误差| | 支撑叠加
  - scatter_gt_vs_pred.png 每来源 mask 内像素 GT vs Pred R 的标定散点（含 y=x 与拟合斜率）
  - surface3d_fine.png      细尺度 3D 高度面（GT vs Pred）
  - surface3d_coarse.png    粗尺度 3D 高度面（GT vs Pred）
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from akai_lingbot_depth import MDMModel  # noqa: E402
from lingbot_depth.crack_geometry.model_io import load_state_dict_adaptive, prune_unused_heads  # noqa: E402
from lingbot_depth.data.crack_depth_unified import UnifiedCrackDepthDataset, dynamic_num_tokens  # noqa: E402
from lingbot_depth.data.seg_visualization import _times_font  # noqa: E402,F401

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402

_DEFAULT_CONFIG = "config/crack_depth_scaled_main.yaml"


def build_model(cfg, checkpoint, device):
    pre = torch.load(cfg["model"]["pretrained"], map_location="cpu", weights_only=True)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mcfg = copy.deepcopy(pre["model_config"])
    mcfg["depth_head"]["dim_out"][-1] = 2
    mcfg["residual_scale"] = float(cfg["model"].get("residual_scale", 0.03))
    mcfg["residual_normalized"] = bool(cfg["model"].get("residual_normalized", False))
    mcfg["residual_plain"] = bool(cfg["model"].get("residual_plain", False))
    if cfg["model"].get("high_res_branch"):
        mcfg["high_res_branch"] = cfg["model"]["high_res_branch"]
    # 仅当 checkpoint 真正含尺度头权重时才构建，否则会误用随机初始化头
    has_scale = any(k.startswith("scale_head.") for k in ck["model"].keys())
    if cfg["model"].get("scale_head") and has_scale:
        mcfg["scale_head"] = cfg["model"]["scale_head"]
    prune_unused_heads(mcfg)
    model = MDMModel(**mcfg)
    load_state_dict_adaptive(model, pre["model"])
    load_state_dict_adaptive(model, ck["model"])
    return model.to(device).eval()


def pick_samples(ds, per_source=3):
    """每来源按 scale 分位挑 min/median/max，覆盖尺度范围。"""
    by = {}
    for i, s in enumerate(ds.samples):
        by.setdefault(s["source"], []).append(i)
    picked = []
    for src, idxs in by.items():
        idxs = sorted(idxs, key=lambda j: ds.samples[j]["scale_mm"])
        if len(idxs) <= per_source:
            sel = idxs
        else:
            q = np.linspace(0, len(idxs) - 1, per_source).round().astype(int)
            sel = [idxs[k] for k in q]
        picked += sel
    return picked


def fit_baseline_quadratic(depth, mask, valid):
    """健康区二次曲面基线（与粗尺度定义一致），用于显示输入深度的沟槽。"""
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    idx = np.nonzero((~mask) & valid)
    if idx[0].size < 50:
        return np.full_like(depth, float(np.median(depth[valid])) if valid.any() else 0.0)
    if idx[0].size > 200000:
        st = max(1, idx[0].size // 200000); idx = (idx[0][::st], idx[1][::st])
    u = xx[idx].astype(float); v = yy[idx].astype(float); z = depth[idx].astype(float)
    A = np.column_stack([u * u, v * v, u * v, u, v, np.ones_like(u)])
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    return (c[0] * xx * xx + c[1] * yy * yy + c[2] * xx * yy + c[3] * xx + c[4] * yy + c[5])


def infer(model, ds, idx, device, scale_source="gt", eps_frac=0.05):
    b = ds[idx]
    rgb = b["rgb"][None].to(device); depth = b["depth"][None].to(device)
    _, _, h, w = rgb.shape
    with torch.no_grad():
        o = model.forward(rgb, num_tokens=dynamic_num_tokens(h, w), depth=depth)
    normalized = getattr(model, "residual_normalized", False)
    R = o["depth_residual"]
    ms = o.get("metric_scale")
    scale_gt = float(b["scale_m"])
    D = depth[0, 0].cpu().numpy().astype(np.float64)
    mask = b["mask"][0].cpu().numpy() > 0.5
    valid = np.isfinite(D) & (D > 0.1) & (D < 10)

    # 输入深度沟槽（毫米）：D − 二次基线，展示"构造米制深度里确有槽"
    base = fit_baseline_quadratic(D, mask, valid)
    relief_mm = np.clip(D - base, 0, None) * 1000.0

    # 尺度来源
    if scale_source == "gt":
        scale_use = scale_gt
    elif scale_source == "learned" and ms is not None:
        scale_use = float(ms.view(-1)[0].item())
    else:  # geom（GT-free）
        rg = R[0, 0].cpu().numpy().astype(np.float64)
        sup = (rg > eps_frac) & valid
        if sup.sum() >= 20:
            rel = np.clip(D - fit_baseline_quadratic(D, sup, valid), 0, None)
            scale_use = float(np.percentile(rel[sup], 95))
        else:
            scale_use = scale_gt
    R_phys = (R * scale_use) if normalized else R
    return {
        "id": b["id"], "source": b["source"],
        "rgb": b["rgb"].permute(1, 2, 0).cpu().numpy(),
        "relief_mm": relief_mm,
        "gt_mm": b["target_m"][0].cpu().numpy() * 1000.0,
        "pred_mm": R_phys[0, 0].cpu().numpy() * 1000.0,
        "mask": mask,
        "scale_gt": scale_gt, "scale_pred": scale_use,
        "has_scale_head": ms is not None, "scale_source": scale_source,
    }


# ---------------------------------------------------------------------------
# Publication-style plotting (adapted from a user-proposed layout): horizontal
# slim colorbars under each map so they never squeeze the image; one header row
# of column titles; row labels on the far left.
# ---------------------------------------------------------------------------
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402

INK = "#203248"
MUTED = "#66778a"
LINE = "#dbe3eb"
BLUE = "#2764a5"
BG = "#ffffff"
DEPTH_CMAP = "viridis"
ERROR_CMAP = "magma"


def _figure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif",
                       "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": LINE,
        "axes.linewidth": 0.8,
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
    })


def _clean_image_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.75); spine.set_edgecolor(LINE)


def _mini_colorbar(fig, ax, image, maxval):
    """Compact horizontal bar below each map, never squeezing the image."""
    cb_ax = inset_axes(ax, width="88%", height="4.5%", loc="lower center",
                       bbox_to_anchor=(0, -0.13, 1, 1), bbox_transform=ax.transAxes,
                       borderpad=0)
    cb = fig.colorbar(image, cax=cb_ax, orientation="horizontal")
    cb.set_ticks([0, maxval]); cb.ax.set_xticklabels(["0", f"{maxval:.2g}"])
    cb.ax.tick_params(labelsize=6.5, length=0, pad=2, colors=MUTED)
    cb.outline.set_visible(False)


def plot_grid(samples, out_path, title_fs=9, tick_fs=7):
    """Six-column gallery; column titles on top row only, row labels far left.

    figsize 取接近正文显示宽度（6.9in），缩放≈1，字号即显示字号。
    """
    if not samples:
        return
    _figure_style()
    n = len(samples); ncol = 6
    fig, axes = plt.subplots(n, ncol, figsize=(6.9, max(1.6, 1.5 * n + 0.4)),
                             squeeze=False, facecolor=BG)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.905, bottom=0.045,
                        wspace=0.14, hspace=0.30)
    col_titles = ["Input", "Depth\nrelief", "Measured\n$R$", "Predicted\n$R$", "Error", "Support"]
    for k, s in enumerate(samples):
        gt = np.nan_to_num(np.asarray(s["gt_mm"], float))
        pr = np.nan_to_num(np.asarray(s["pred_mm"], float))
        mk = np.asarray(s["mask"], bool)
        relief = np.nan_to_num(np.asarray(s["relief_mm"], float))
        rgb = np.clip(np.nan_to_num(s["rgb"]), 0, 1)
        vmax = max(float(gt.max()), float(pr.max()), 1e-6) * 1.05
        rmax = max(float(relief.max()), 1e-6) * 1.05
        err = np.abs(gt - pr) * mk; emax = max(float(err.max()), 1e-6)
        row = axes[k]
        # aspect="auto"：让图像拉伸填满子图槽位，避免宽高比不同（方形/横向）造成行内空白。
        row[0].imshow(rgb, interpolation="nearest", aspect="auto")
        im1 = row[1].imshow(relief, cmap=DEPTH_CMAP, vmin=0, vmax=rmax, aspect="auto")
        im2 = row[2].imshow(gt, cmap=DEPTH_CMAP, vmin=0, vmax=vmax, aspect="auto")
        im3 = row[3].imshow(pr, cmap=DEPTH_CMAP, vmin=0, vmax=vmax, aspect="auto")
        im4 = row[4].imshow(err, cmap=ERROR_CMAP, vmin=0, vmax=emax, aspect="auto")
        support = (pr > 0.05 * max(float(pr.max()), 1e-6)).astype(np.uint8)
        cnts, _ = cv2.findContours(support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.drawContours(overlay, cnts, -1, (65, 200, 115), 1)
        row[5].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), aspect="auto")
        for j, ax in enumerate(row):
            _clean_image_ax(ax)
            if k == 0:
                unit = " (mm)" if 1 <= j <= 4 else ""
                ax.set_title(col_titles[j] + unit, loc="center", fontsize=title_fs, color=INK, pad=9)
        for j, im, mx in [(1, im1, rmax), (2, im2, vmax), (3, im3, vmax), (4, im4, emax)]:
            _mini_colorbar(fig, row[j], im, mx)
        kind = "Fine crack" if s["source"] == "2d3d" else "Wide groove"
        pos = row[0].get_position(); cy = (pos.y0 + pos.y1) / 2
        fig.text(0.012, cy + 0.013, kind, fontsize=8.5, weight="bold", color=INK,
                 ha="left", va="center", rotation=90)
        fig.text(0.030, cy, f"$s\\approx${s['scale_gt']*1000:.2g} mm", fontsize=7.5,
                 color=MUTED, ha="left", va="center", rotation=90)
    fig.savefig(out_path, dpi=300, facecolor=BG, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_scatter(samples, out_path):
    """Density calibration panels with a consistent 1:1 reference."""
    if not samples:
        return
    _figure_style()
    by = {}
    for s in samples:
        by.setdefault(s["source"], []).append(s)
    n = len(by)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.9), squeeze=False)
    axes = axes.ravel()
    rng = np.random.default_rng(0)
    for ax, (src, ss) in zip(axes, by.items()):
        g = np.concatenate([s["gt_mm"][s["mask"]] for s in ss])
        p = np.concatenate([s["pred_mm"][s["mask"]] for s in ss])
        v = np.isfinite(g) & np.isfinite(p); g, p = g[v], p[v]
        name = "Fine crack" if src == "2d3d" else "Wide groove"
        if g.size:
            if g.size > 60000:
                sel = rng.choice(g.size, 60000, replace=False); g, p = g[sel], p[sel]
            lim = max(float(g.max()), float(p.max()), 1e-6) * 1.035
            ax.hexbin(g, p, gridsize=55, mincnt=1, cmap="Blues", extent=(0, lim, 0, lim),
                      linewidths=0)
            ax.plot([0, lim], [0, lim], "--", lw=1.2, color="#e48d65", label="Ideal 1:1", zorder=3)
            if g.size > 2 and g.std() > 1e-9:
                sl, ic = np.polyfit(g, p, 1); cr = np.corrcoef(g, p)[0, 1]
                ax.plot([0, lim], ic + sl * np.array([0, lim]), color=BLUE, lw=1.4, label="Linear fit")
                ax.text(0.03, 1.04, f"slope={sl:.3f}  r={cr:.3f}", transform=ax.transAxes,
                        fontsize=7.5, color=MUTED)
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            ax.set_aspect("equal", adjustable="box")
        ax.set_title(name, loc="left", fontsize=9, weight="semibold")
        ax.set_xlabel("Measured $R$ (mm)"); ax.set_ylabel("Predicted $R$ (mm)")
        ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(color=LINE, linewidth=0.6, alpha=0.8); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_surface3d(sample, out_path):
    """Matched measured/predicted 3-D panels, shared color scale and view."""
    _figure_style()
    gt = np.asarray(sample["gt_mm"]); pr = np.asarray(sample["pred_mm"])
    mk = np.asarray(sample["mask"], bool)
    ys, xs = np.nonzero(mk & np.isfinite(gt) & np.isfinite(pr))
    if ys.size == 0:
        return
    step = max(1, int(np.ceil(ys.size / 35000))); ys, xs = ys[::step], xs[::step]
    zg, zp = gt[ys, xs], pr[ys, xs]
    zmax = max(float(zg.max()), float(zp.max()), 1e-6) * 1.05
    fig = plt.figure(figsize=(6.9, 3.2), facecolor=BG)
    norm = mcolors.Normalize(vmin=0, vmax=zmax)
    for k, (z, title) in enumerate([(zg, "Measured $R$"), (zp, "Predicted $R$")]):
        ax = fig.add_axes([0.03 + k * 0.49, 0.18, 0.44, 0.66], projection="3d")
        ax.scatter(xs, ys, z, c=z, cmap=DEPTH_CMAP, norm=norm, s=1.6, depthshade=False,
                   rasterized=True)
        ax.set_title(title, loc="left", fontsize=9, color=INK, pad=6)
        ax.set_xlabel("x (px)", fontsize=7.5); ax.set_ylabel("y (px)", fontsize=7.5)
        ax.set_zlabel("R (mm)", fontsize=7.5)
        ax.set_xlim(0, gt.shape[1]); ax.set_ylim(gt.shape[0], 0); ax.set_zlim(0, zmax)
        ax.view_init(elev=49, azim=-63); ax.tick_params(labelsize=7, pad=0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False; axis.pane.set_edgecolor(LINE)
        ax.grid(False)
    cax = fig.add_axes([0.32, 0.06, 0.36, 0.02])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=DEPTH_CMAP), cax=cax,
                      orientation="horizontal")
    cb.set_label("R (mm)", fontsize=7.5, color=MUTED); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0, colors=MUTED)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="裂缝深度/体积可视化")
    ap.add_argument("--config", default=_DEFAULT_CONFIG)
    ap.add_argument("--checkpoint", default="./data_root/models/checkpoints/crack_depth_scaled_main/checkpoints/best_model.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-source", type=int, default=3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scale-source", choices=["gt", "learned", "geom"], default="gt",
                    help="Pred R 使用的尺度来源；geom 为 GT-free 几何估计")
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out) if args.out else (Path(args.checkpoint).resolve().parents[1] / "visualization")
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg, args.checkpoint, device)
    ds = UnifiedCrackDepthDataset(cfg["data"]["root"], args.split, augment=False,
                                  resize_long_side=int(cfg["data"].get("resize_long_side", 0)))
    idxs = pick_samples(ds, per_source=args.per_source)
    eps_frac = float(cfg.get("support_eps_frac", 0.05))
    print(f"split {args.split} | 样本 {len(idxs)} | scale_source {args.scale_source} | out {out}")
    samples = [infer(model, ds, i, device, scale_source=args.scale_source, eps_frac=eps_frac) for i in idxs]

    plot_grid(samples, out / "samples_grid.png")
    plot_scatter(samples, out / "scatter_gt_vs_pred.png")
    fine = [s for s in samples if s["source"] == "2d3d"]
    coarse = [s for s in samples if s["source"] == "xemanew"]
    if fine:
        plot_surface3d(fine[len(fine) // 2], out / "surface3d_fine.png")
    if coarse:
        plot_surface3d(coarse[len(coarse) // 2], out / "surface3d_coarse.png")
    print("已生成:", ", ".join(p.name for p in sorted(out.glob("*.png"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
