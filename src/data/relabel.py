"""
src/data/relabel.py
-------------------
Computes the Real-World Crack Severity Index (RW-CSI) for every cracked image
across all available source datasets and writes annotation JSON files.

RW-CSI formula:
    score = alpha * norm_crack_thickness
          + beta  * crack_density
          + gamma * crack_length_ratio

    norm_crack_thickness = max crack width in pixels / image width
    crack_density        = crack pixel count / total image pixels
    crack_length_ratio   = longest crack skeleton path / image diagonal

Severity thresholds (from rw_csi_weights.yaml):
    0.000          → Class 0: No Crack   (uncracked images — assigned directly)
    0.001 – 0.015  → Class 1: Manageable
    0.016 – 0.060  → Class 2: Severe
    > 0.060        → Class 3: Very Severe

Usage:
    python src/data/relabel.py --config configs/rw_csi_weights.yaml

    Optional flags:
    --sdnet-root   path/to/sdnet2018   (default: data/raw/sdnet2018)
    --ccic-root    path/to/ccic        (default: data/raw/ccic)
    --omni-root    path/to/omnicrack30k (skipped if folder doesn't exist)
    --rdd-root     path/to/rdd2022      (skipped if folder doesn't exist)
    --out-dir      data/annotations     (default)
    --workers      8                    (parallel workers, default: cpu_count//2)
    --preview      show 20 sample images with their RW-CSI scores

Outputs:
    data/annotations/train_labels.json   ← written by split.py (after this)
    data/annotations/val_labels.json
    data/annotations/test_labels.json
    data/annotations/all_labels.json     ← written HERE (full unsplit dataset)
    data/annotations/domain_map.json     ← written HERE
    outputs/plots/rw_csi_distribution.png
"""

import argparse
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

SEVERITY_LABELS = {
    0: "No Crack",
    1: "Manageable",
    2: "Severe",
    3: "Very Severe",
}

# ── Source dataset definitions ────────────────────────────────────────────────
# Each entry: (relative_folder, domain_tag, is_cracked)
# is_cracked=False → assigned Class 0 directly, RW-CSI not computed
def build_source_map(sdnet_root, ccic_root, omni_root, rdd_root):
    sources = []

    # SDNET2018
    if sdnet_root.exists():
        sources += [
            (sdnet_root / "D" / "CD", "bridge",   True,  "sdnet2018"),
            (sdnet_root / "D" / "UD", "bridge",   False, "sdnet2018"),
            (sdnet_root / "P" / "CP", "pavement", True,  "sdnet2018"),
            (sdnet_root / "P" / "UP", "pavement", False, "sdnet2018"),
            (sdnet_root / "W" / "CW", "wall",     True,  "sdnet2018"),
            (sdnet_root / "W" / "UW", "wall",     False, "sdnet2018"),
        ]
    else:
        print(f"[WARN] SDNET2018 not found at {sdnet_root} — skipping")

    # CCIC
    if ccic_root.exists():
        sources += [
            (ccic_root / "Positive", "wall", True,  "ccic"),
            (ccic_root / "Negative", "wall", False, "ccic"),
        ]
    else:
        print(f"[WARN] CCIC not found at {ccic_root} — skipping")

    # OmniCrack30k (optional — skipped if not downloaded yet)
    if omni_root and omni_root.exists():
        img_dir = omni_root / "images"
        if img_dir.exists():
            sources.append((img_dir, "multi", True, "omnicrack30k"))
            print(f"[INFO] OmniCrack30k found — {count_images(img_dir):,} images")
    else:
        print(f"[INFO] OmniCrack30k not available yet — will be added when downloaded")

    # RDD2022 (optional — skipped if not downloaded yet)
    if rdd_root and rdd_root.exists():
        for country_dir in rdd_root.iterdir():
            img_dir = country_dir / "images"
            if img_dir.is_dir():
                sources.append((img_dir, "road", True, "rdd2022"))
        print(f"[INFO] RDD2022 found")
    else:
        print(f"[INFO] RDD2022 not available yet — will be added when downloaded")

    return sources


def count_images(folder: Path) -> int:
    return sum(1 for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS)


# ── RW-CSI computation ────────────────────────────────────────────────────────

def compute_rw_csi(img_path: Path, alpha: float, beta: float, gamma: float) -> dict:
    """
    Compute the three RW-CSI components for a single cracked image.

    Returns dict with keys: rw_csi, norm_crack_thickness, crack_density,
                             crack_length_ratio, width, height
    Returns None if image cannot be read.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    h, w = img.shape
    total_pixels = h * w

    # ── Step 1: Binarize cracks via adaptive thresholding ─────────────────────
    # Adaptive threshold handles uneven illumination better than Otsu for
    # SDNET grayscale images (which have dark backgrounds with lighter cracks
    # AND bright backgrounds with darker cracks depending on surface type).
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # Try Otsu first
    _, binary_otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    # Adaptive as fallback/refinement
    binary_adapt = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11, C=2
    )
    # Use whichever picks up more crack pixels (conservative: take the union)
    binary = cv2.bitwise_or(binary_otsu, binary_adapt)

    # Morphological cleanup — remove tiny noise specks
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    crack_pixels = int(np.sum(binary > 0))

    # ── Component 1: crack_density ────────────────────────────────────────────
    crack_density = crack_pixels / total_pixels

    # ── Component 2: norm_crack_thickness ─────────────────────────────────────
    # Find the widest crack by scanning horizontal and vertical profiles
    max_thickness_px = 0
    # Horizontal scan — find longest run of crack pixels per row
    for row in binary:
        run = 0
        max_run = 0
        for px in row:
            if px > 0:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        max_thickness_px = max(max_thickness_px, max_run)
    # Vertical scan — some cracks are more vertical than horizontal
    for col in binary.T:
        run = 0
        max_run = 0
        for px in col:
            if px > 0:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        max_thickness_px = max(max_thickness_px, max_run)

    norm_crack_thickness = max_thickness_px / w

    # ── Component 3: crack_length_ratio ───────────────────────────────────────
    # Skeletonize the binary mask to get crack centerline, measure longest path
    try:
        from skimage.morphology import skeletonize
        skeleton = skeletonize(binary > 0).astype(np.uint8) * 255
        crack_length_px = int(np.sum(skeleton > 0))
    except ImportError:
        # skimage not available — estimate from contour arc length
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        crack_length_px = max((cv2.arcLength(c, False) for c in contours), default=0)

    image_diagonal = math.sqrt(h**2 + w**2)
    crack_length_ratio = crack_length_px / image_diagonal

    # ── Final RW-CSI score ────────────────────────────────────────────────────
    rw_csi = (
        alpha * norm_crack_thickness
        + beta  * crack_density
        + gamma * crack_length_ratio
    )

    return {
        "rw_csi":               round(float(rw_csi), 6),
        "norm_crack_thickness": round(float(norm_crack_thickness), 6),
        "crack_density":        round(float(crack_density), 6),
        "crack_length_ratio":   round(float(crack_length_ratio), 6),
        "width":  w,
        "height": h,
    }


def score_to_severity(rw_csi: float, thresholds: dict) -> int:
    """Map RW-CSI score to severity class 1, 2, or 3."""
    if rw_csi <= thresholds["manageable_max"]:
        return 1
    elif rw_csi <= thresholds["severe_max"]:
        return 2
    else:
        return 3


# ── Worker function (runs in subprocess for multiprocessing) ──────────────────

def _process_one(args):
    """Worker: compute RW-CSI for a single image. Returns a label record or None."""
    img_path, domain, source, alpha, beta, gamma, thresholds = args
    result = compute_rw_csi(img_path, alpha, beta, gamma)
    if result is None:
        return None
    severity = score_to_severity(result["rw_csi"], thresholds)
    return {
        "image":   img_path.name,
        "path":    str(img_path),
        "severity": severity,
        "label":   SEVERITY_LABELS[severity],
        "rw_csi":  result["rw_csi"],
        "norm_crack_thickness": result["norm_crack_thickness"],
        "crack_density":        result["crack_density"],
        "crack_length_ratio":   result["crack_length_ratio"],
        "domain":  domain,
        "source":  source,
        "split":   None,   # assigned later by split.py
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compute RW-CSI labels for crack images")
    parser.add_argument("--config",     default="configs/rw_csi_weights.yaml")
    parser.add_argument("--sdnet-root", default="data/raw/sdnet2018")
    parser.add_argument("--ccic-root",  default="data/raw/ccic")
    parser.add_argument("--omni-root",  default="data/raw/omnicrack30k")
    parser.add_argument("--rdd-root",   default="data/raw/rdd2022")
    parser.add_argument("--out-dir",    default="data/annotations")
    parser.add_argument("--workers",    type=int, default=max(1, os.cpu_count() // 2))
    parser.add_argument("--preview",    action="store_true",
                        help="Show 20 sample images with RW-CSI scores after processing")
    args = parser.parse_args()

    # ── Load config ───────────────────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[ERROR] Config not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    alpha      = cfg["rw_csi"]["alpha"]
    beta       = cfg["rw_csi"]["beta"]
    gamma      = cfg["rw_csi"]["gamma"]
    thresholds = cfg["rw_csi"]["thresholds"]

    print(f"\nRW-CSI weights: alpha={alpha}, beta={beta}, gamma={gamma}")
    print(f"Thresholds: manageable_max={thresholds['manageable_max']}, "
          f"severe_max={thresholds['severe_max']}")

    # ── Build source map ──────────────────────────────────────────────────────
    sdnet_root = Path(args.sdnet_root)
    ccic_root  = Path(args.ccic_root)
    omni_root  = Path(args.omni_root)
    rdd_root   = Path(args.rdd_root)
    out_dir    = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = build_source_map(sdnet_root, ccic_root, omni_root, rdd_root)

    if not sources:
        print("[ERROR] No source datasets found. Check folder paths.")
        sys.exit(1)

    # ── Process each source ───────────────────────────────────────────────────
    all_records = []
    domain_map  = {}

    for folder, domain, is_cracked, source_name in sources:
        if not folder.exists():
            print(f"[WARN] Folder not found: {folder} — skipping")
            continue

        img_files = sorted(
            f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS
        )

        if not img_files:
            print(f"[WARN] No images found in {folder} — skipping")
            continue

        folder_key = f"{source_name}/{folder.relative_to(folder.parents[len(folder.parts) - len(Path(source_name).parts) - 1])}"

        print(f"\n[{source_name.upper()} | {domain} | {'CRACK' if is_cracked else 'NO CRACK'}]")
        print(f"  Folder : {folder}")
        print(f"  Images : {len(img_files):,}")

        if not is_cracked:
            # All uncracked images → Class 0, no RW-CSI computation needed
            for img_path in tqdm(img_files, desc="  Assigning Class 0", leave=False):
                all_records.append({
                    "image":    img_path.name,
                    "path":     str(img_path),
                    "severity": 0,
                    "label":    "No Crack",
                    "rw_csi":   0.0,
                    "norm_crack_thickness": 0.0,
                    "crack_density":        0.0,
                    "crack_length_ratio":   0.0,
                    "domain":   domain,
                    "source":   source_name,
                    "split":    None,
                })
            domain_map[folder_key] = {
                "domain": domain, "binary": "no_crack",
                "source": source_name, "count": len(img_files)
            }
        else:
            # Cracked images → compute RW-CSI in parallel
            worker_args = [
                (img_path, domain, source_name, alpha, beta, gamma, thresholds)
                for img_path in img_files
            ]

            records = []
            errors  = 0
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(_process_one, a): a for a in worker_args}
                for future in tqdm(as_completed(futures), total=len(futures),
                                   desc="  Computing RW-CSI", leave=False):
                    result = future.result()
                    if result is not None:
                        records.append(result)
                    else:
                        errors += 1

            if errors:
                print(f"  [WARN] {errors} images could not be read — skipped")

            # Severity distribution for this folder
            from collections import Counter
            dist = Counter(r["severity"] for r in records)
            print(f"  Severity distribution:")
            for sev in sorted(dist):
                pct = dist[sev] / len(records) * 100
                print(f"    Class {sev} ({SEVERITY_LABELS[sev]:12s}): "
                      f"{dist[sev]:5,}  ({pct:.1f}%)")

            all_records.extend(records)
            domain_map[folder_key] = {
                "domain": domain, "binary": "crack",
                "source": source_name, "count": len(records),
                "severity_dist": dict(dist)
            }

    # ── Global severity distribution ──────────────────────────────────────────
    from collections import Counter
    total_dist = Counter(r["severity"] for r in all_records)
    print(f"\n{'='*55}")
    print(f"TOTAL RECORDS: {len(all_records):,}")
    print(f"{'='*55}")
    for sev in sorted(total_dist):
        pct = total_dist[sev] / len(all_records) * 100
        print(f"  Class {sev} ({SEVERITY_LABELS[sev]:12s}): "
              f"{total_dist[sev]:6,}  ({pct:.1f}%)")
    print(f"{'='*55}")

    # ── Save all_labels.json ──────────────────────────────────────────────────
    all_labels_path = out_dir / "all_labels.json"
    with open(all_labels_path, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"\nSaved all_labels.json → {all_labels_path}  ({len(all_records):,} records)")

    # ── Save domain_map.json ──────────────────────────────────────────────────
    domain_map_path = out_dir / "domain_map.json"
    with open(domain_map_path, "w") as f:
        json.dump(domain_map, f, indent=2)
    print(f"Saved domain_map.json → {domain_map_path}")

    # ── RW-CSI distribution plot ──────────────────────────────────────────────
    _plot_rw_csi_distribution(all_records, thresholds)

    # ── Preview ───────────────────────────────────────────────────────────────
    if args.preview:
        _preview_samples(all_records, n=20)

    print("\nNext step: run  python src/data/split.py  to create train/val/test folders.")


def _plot_rw_csi_distribution(records: list, thresholds: dict):
    """Save a histogram of RW-CSI scores split by severity class."""
    try:
        import matplotlib.pyplot as plt

        plots_dir = Path("outputs/plots")
        plots_dir.mkdir(parents=True, exist_ok=True)

        cracked = [r for r in records if r["severity"] > 0]
        if not cracked:
            return

        scores = np.array([r["rw_csi"] for r in cracked])
        colors_map = {1: "#F1C40F", 2: "#E67E22", 3: "#E74C3C"}

        fig, ax = plt.subplots(figsize=(10, 4))
        for sev in [1, 2, 3]:
            subset = scores[[r["severity"] == sev for r in cracked]]
            if len(subset):
                ax.hist(subset, bins=50, alpha=0.65, label=SEVERITY_LABELS[sev],
                        color=colors_map[sev], edgecolor="white")

        ax.axvline(thresholds["manageable_max"], color="orange", linestyle="--",
                   linewidth=1.8, label=f"Manageable threshold ({thresholds['manageable_max']})")
        ax.axvline(thresholds["severe_max"], color="red", linestyle="--",
                   linewidth=1.8, label=f"Severe threshold ({thresholds['severe_max']})")

        ax.set_xlabel("RW-CSI Score")
        ax.set_ylabel("Image Count")
        ax.set_title("RW-CSI Score Distribution by Severity Class", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        out_path = plots_dir / "rw_csi_distribution.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved plot → {out_path}")
    except ImportError:
        print("[INFO] matplotlib not available — skipping plot")


def _preview_samples(records: list, n: int = 20):
    """Show n random sample images with their RW-CSI score and severity label."""
    try:
        import matplotlib.pyplot as plt

        sample = random.sample(records, min(n, len(records)))
        cols = 5
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
        axes = axes.flatten()

        color_map = {0: "green", 1: "#ccaa00", 2: "orange", 3: "red"}

        for i, rec in enumerate(sample):
            ax = axes[i]
            img = cv2.imread(rec["path"])
            if img is not None:
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                img = cv2.resize(img, (224, 224))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
            ax.set_title(
                f"C{rec['severity']} — {rec['rw_csi']:.4f}\n{rec['domain']}",
                fontsize=7,
                color=color_map[rec["severity"]]
            )
            ax.axis("off")

        for j in range(len(sample), len(axes)):
            axes[j].axis("off")

        plt.suptitle("RW-CSI Preview — Random Sample", fontweight="bold")
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("[INFO] matplotlib not available — skipping preview")


if __name__ == "__main__":
    main()