#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2：构建统一裂缝深度数据集（细 PLY + 粗点云/深度，含 R 与 scale）。

输出结构::

    datasets/crack_depth_unified/
      train|val|test/{rgb,seg,depth,residual_mm,residual_norm}/
      dataset_manifest.yaml
      summary.json

尺度归一化: 每样本 residual_norm = R_mm / scale_mm，scale_mm 取 R 在 mask 内的 P95。
训练时 R = scale_mm · r；体积 = scale_mm · ∫r dA。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from lingbot_depth.data.crack_depression import compute_depression  # noqa: E402

_DEFAULT_CONFIG = "config/crack_depth_unified_dataset.yaml"


def load_yaml(p):
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fit_baseline(depth_mm: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """mask 外健康深度的二次表面 baseline。"""
    h, w = depth_mm.shape
    yy, xx = np.mgrid[0:h, 0:w]
    idx = np.nonzero((~mask) & valid)
    if idx[0].size > 200000:
        step = max(1, idx[0].size // 200000)
        idx = (idx[0][::step], idx[1][::step])
    u = xx[idx].astype(np.float64); v = yy[idx].astype(np.float64); z = depth_mm[idx].astype(np.float64)
    A = np.column_stack([u*u, v*v, u*v, u, v, np.ones_like(u)])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return (coef[0]*xx*xx + coef[1]*yy*yy + coef[2]*xx*yy +
            coef[3]*xx + coef[4]*yy + coef[5]).astype(np.float32)


def fine_samples(cfg):
    f = cfg["fine"]
    man = load_yaml(f["crack_manifest"])
    split_of = {s["id"]: (s["split"], s.get("scene", "2d3d")) for s in man["samples"]}
    quality = {}
    with open(f["ply_summary"], "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            quality[row["sample"]] = (row["quality"], float(row["depth_corr"]))
    out = []
    for sid, (q, corr) in sorted(quality.items()):
        if q != "ok" or corr < float(f["min_depth_corr"]):
            continue
        mid = f"2d3d_{sid}"
        if mid not in split_of:
            continue
        split, scene = split_of[mid]
        rgb = Path(f["rgb_dir"]) / f"{sid}.png"
        mask = Path(f["mask_dir"]) / f"{sid}.png"
        depth = Path(f["depth_dir"]) / f"{sid}.npy"
        height = Path(f["height_root"]) / sid / "height_mm.npy"
        ply = Path(f["ply_dir"]) / f"{sid}.ply"
        if not all(p.exists() for p in (rgb, mask, depth, height)):
            continue
        out.append({"id": mid, "source": f["source"], "scene": scene, "split": split,
                    "rgb": rgb, "seg": mask, "depth": depth, "height": height,
                    "ply": ply if ply.exists() else None, "depth_kind": "pseudo_metric"})
    return out


def coarse_samples(cfg):
    c = cfg["coarse"]
    man = load_yaml(c["crack_manifest"])
    out = []
    for s in man["samples"]:
        if s.get("scene") != c["prefix"]:
            continue
        sid = s["id"]
        split = s["split"]
        root = Path(c["rgb_root"]) / split
        rgb = root / "rgb" / f"{sid}.png"
        seg = root / "seg" / f"{sid}.png"
        depth = root / "depth" / f"{sid}.npy"
        ply = Path(c["ply_dir"]) / f"{sid}.ply"
        if not (rgb.exists() and seg.exists() and depth.exists()):
            continue
        out.append({"id": sid, "source": c["source"], "scene": "xemanew", "split": split,
                    "rgb": rgb, "seg": seg, "depth": depth, "height": None,
                    "ply": ply if ply.exists() else None, "depth_kind": "metric_m"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建统一裂缝深度数据集")
    ap.add_argument("--config", default=_DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    out_root = Path(cfg["output"]["root"])
    if cfg["output"].get("clean", True) and out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        for sub in ("rgb", "seg", "depth", "residual_mm", "residual_norm"):
            (out_root / split / sub).mkdir(parents=True, exist_ok=True)

    records = fine_samples(cfg) + coarse_samples(cfg)
    print(f"raw candidates: {len(records)}")

    samples = []
    skipped = {"empty_R": 0, "shape_mismatch": 0, "missing": 0, "low_scale": 0}
    for r in records:
        rgb = cv2.imread(str(r["rgb"]))
        mask = cv2.imread(str(r["seg"]), cv2.IMREAD_GRAYSCALE) > 127
        depth_m = np.load(r["depth"]).astype(np.float32)
        if rgb is None or mask is None or depth_m is None:
            skipped["missing"] += 1; continue
        if rgb.shape[:2] != mask.shape or depth_m.shape != mask.shape:
            skipped["shape_mismatch"] += 1; continue
        depth_mm = depth_m * 1000.0
        valid = np.isfinite(depth_mm) & (depth_mm > 100) & (depth_mm < 10000)
        if r["source"] != cfg["fine"]["source"] and not valid.any():
            skipped["empty_R"] += 1
            continue

        if r["source"] == cfg["fine"]["source"]:
            height = np.load(r["height"]).astype(np.float32)
            if height.shape != mask.shape:
                skipped["shape_mismatch"] += 1; continue
            R = compute_depression(height, mask, int(cfg["fine"]["baseline_kernel_px"]),
                                   float(cfg["fine"]["clip_mm"]))
        else:
            base = fit_baseline(depth_mm, mask, valid)
            R = np.where(valid, np.maximum(depth_mm - base, 0.0), 0.0).astype(np.float32)
            R = np.clip(R, 0.0, float(cfg["coarse"]["clip_mm"]))
            R[~mask] = 0.0

        if not np.any(R > 0):
            skipped["empty_R"] += 1; continue
        scale = float(np.percentile(R[mask], 95))
        min_default = float(cfg["output"].get("min_scale_mm", 1e-3))
        min_by_src = cfg["output"].get("min_scale_mm_by_source", {}) or {}
        min_scale = float(min_by_src.get(r["source"], min_default))
        if scale < min_scale:
            skipped["low_scale"] += 1
            continue
        r_norm = (R / scale).astype(np.float32)

        name = r["id"]
        split = r["split"]
        rgb_dst = out_root / split / "rgb" / f"{name}.png"
        seg_dst = out_root / split / "seg" / f"{name}.png"
        depth_dst = out_root / split / "depth" / f"{name}.npy"
        r_dst = out_root / split / "residual_mm" / f"{name}.npy"
        rn_dst = out_root / split / "residual_norm" / f"{name}.npy"
        shutil.copy2(r["rgb"], rgb_dst)
        shutil.copy2(r["seg"], seg_dst)
        shutil.copy2(r["depth"], depth_dst)
        np.save(r_dst, R.astype(np.float32))
        np.save(rn_dst, r_norm)

        samples.append({
            "id": name, "source": r["source"], "scene": r["scene"], "split": split,
            "depth_kind": r["depth_kind"], "scale_mm": scale,
            "r_p95_mm": float(np.percentile(R[mask], 95)),
            "r_max_mm": float(R.max()),
            "n_pixels": int(mask.sum()),
            "rgb": str(rgb_dst.relative_to(out_root)),
            "seg": str(seg_dst.relative_to(out_root)),
            "depth": str(depth_dst.relative_to(out_root)),
            "residual_mm": str(r_dst.relative_to(out_root)),
            "residual_norm": str(rn_dst.relative_to(out_root)),
            "ply": str(r["ply"]) if r["ply"] else None,
        })

    if not samples:
        print("错误: 无有效样本")
        return 1

    # 汇总
    by_split = {sp: [s for s in samples if s["split"] == sp] for sp in ("train", "val", "test")}
    by_source = {}
    for s in samples:
        by_source.setdefault(s["source"], []).append(s)

    def stats(vals):
        v = np.asarray(vals, dtype=float)
        return {"mean": float(v.mean()), "median": float(np.median(v)),
                "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}

    summary = {
        "n_samples": len(samples),
        "splits": {sp: {"n": len(v), "sources": {src: sum(1 for x in v if x["source"] == src)
                                                for src in by_source}} for sp, v in by_split.items()},
        "sources": {src: {
            "n": len(v),
            "split_counts": {sp: sum(1 for x in v if x["split"] == sp) for sp in ("train", "val", "test")},
            "scale_mm": stats([x["scale_mm"] for x in v]),
            "r_p95_mm": stats([x["r_p95_mm"] for x in v]),
            "r_max_mm": stats([x["r_max_mm"] for x in v]),
        } for src, v in by_source.items()},
        "skipped": skipped,
    }

    manifest = {
        "generated_by": "scripts/build_unified_crack_depth_dataset.py",
        "scale_definition": "scale_mm = percentile(R_mm[mask], 95); residual_norm = R_mm / scale_mm",
        "splits": summary["splits"],
        "samples": samples,
    }
    with open(out_root / "dataset_manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, allow_unicode=True, sort_keys=False)
    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 校验
    for sp in ("train", "val", "test"):
        stems = {p.stem for p in (out_root / sp / "rgb").glob("*.png")}
        for sub in ("seg", "depth", "residual_mm", "residual_norm"):
            ext = ".png" if sub == "seg" else ".npy"
            other = {p.stem for p in (out_root / sp / sub).glob(f"*{ext}")}
            assert stems == other, f"{sp}/{sub} 未配对: {len(stems)} vs {len(other)}"
    # 抽检 residual_norm 形状/尺度
    for s in samples[:3]:
        rn = np.load(out_root / s["residual_norm"])
        rm = np.load(out_root / s["residual_mm"])
        assert rn.shape == rm.shape
        assert abs(float(rn.max()) - float(rm.max() / s["scale_mm"])) < 1e-4

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n输出: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
