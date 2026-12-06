#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构造"米制深度"数据集变体：fine 深度 = D0 + residual_mm/1000。

统一虚拟相机假设：所有 fine 用同一 D0（米）。沟槽幅度等于已测量残差，
因此尺度可由深度几何观测（与粗尺度定义一致）。其余通道软链复用。
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

_DEFAULT_CONFIG = "config/crack_depth_metric_dataset.yaml"
_CHANNELS = ("rgb", "seg", "residual_mm", "residual_norm")


def link_or_copy(src: Path, dst: Path, mode: str):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(str(src.resolve()), str(dst))
    else:
        shutil.copy2(src, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构造米制深度数据集变体")
    ap.add_argument("--config", default=_DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    src_root = Path(cfg["source_root"])
    out_root = Path(cfg["output_root"])
    base = float(cfg["base_depth_m"])
    fine_src = cfg["fine_source"]
    mode = cfg.get("link_mode", "symlink")

    with open(src_root / "dataset_manifest.yaml", "r", encoding="utf-8") as f:
        man = yaml.safe_load(f)

    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        for sub in ("rgb", "seg", "depth", "residual_mm", "residual_norm"):
            (out_root / split / sub).mkdir(parents=True, exist_ok=True)

    n_construct = n_link = 0
    ratios = []
    for s in man["samples"]:
        split = s["split"]
        for sub in _CHANNELS:
            link_or_copy(src_root / s[sub], out_root / split / sub / Path(s[sub]).name, mode)
            n_link += 1
        depth_dst = out_root / split / "depth" / Path(s["depth"]).name
        if s["source"] == fine_src:
            # 构造米制深度：D0 + residual(mm)/1000
            residual_mm = np.load(src_root / s["residual_mm"]).astype(np.float32)
            depth_m = (base + residual_mm / 1000.0).astype(np.float32)
            np.save(depth_dst, depth_m)
            # 一致性自检：深度相对基准的高通 P95 应≈scale
            est = float(np.percentile(np.abs(depth_m - base)[residual_mm > 0], 95) * 1000.0) if np.any(residual_mm > 0) else 0.0
            ratios.append(est / max(s["scale_mm"], 1e-9))
            n_construct += 1
        else:
            link_or_copy(src_root / s["depth"], depth_dst, mode)
            n_link += 1

    # 复制清单与汇总（相对路径结构一致，可直接复用）
    shutil.copy2(src_root / "dataset_manifest.yaml", out_root / "dataset_manifest.yaml")
    if (src_root / "summary.json").exists():
        shutil.copy2(src_root / "summary.json", out_root / "summary.json")

    # 抽样校验 depth 与 rgb 形状一致
    bad = 0
    for s in man["samples"][:20]:
        d = np.load(out_root / s["depth"])
        rgb = cv2.imread(str(out_root / s["rgb"]))
        if rgb is None or d.shape[:2] != rgb.shape[:2]:
            bad += 1
    print(f"fine 构造深度 {n_construct} | 软链/复制 {n_link} | 形状不匹配抽样 {bad}")
    print(f"构造深度一致性 近基准P95/scale 中位 {np.median(ratios):.3f} (p10 {np.percentile(ratios,10):.3f} p90 {np.percentile(ratios,90):.3f})")
    print(f"输出: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
