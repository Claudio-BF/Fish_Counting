import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, List, Generator, Dict
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import napari
from tifffile import TiffFile
from scipy.signal import find_peaks
from scipy.ndimage import (
    uniform_filter1d,
    gaussian_filter1d,
    gaussian_filter,
)
from skimage import measure

# Ensure Qt6 is used for Vispy/Napari


# === Configuration ===
@dataclass(frozen=True)
class Config:
    file_paths: List[Tuple[Path, str]] = field(
        default_factory=lambda: [
            (Path("../materials/stage_1_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_2_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_3_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_4_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_5_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_6_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_7_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_8_hyperstack.ome.tif"), "control"),
            (Path("../materials/stage_9_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_10_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_11_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_12_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_13_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_14_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_15_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_16_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_17_hyperstack.ome.tif"), "condition"),
            (Path("../materials/stage_18_hyperstack.ome.tif"), "condition"),
            # Add more paths and labels as needed
        ]
    )

    threshold: float = 0.7
    log_threshold: float = 0.02

    red_thresh: float = 1.0
    window_size: int = 3
    visualize: bool = False
    green_threshold = 500000
    red_threshold = 1
    max_blob_size: int = 1000


def load_hyperstack(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Loads TIFF and returns (Green, Brightfield, Red) channels."""
    print(f"Loading data from {path}...")
    with TiffFile(path) as tif:
        data = tif.asarray()
    return (
        data[:, 0].astype(np.float64),
        data[:, 1].astype(np.float64),
    )


def get_temporal_bgr_subtracted(stack: np.ndarray, window: int) -> np.ndarray:
    print("Calculating background subtraction...")
    avg = uniform_filter1d(stack, size=window, axis=0, mode="nearest")
    return np.clip(stack - avg, 0, None)


def equalize(stack: np.ndarray):
    for i, img in enumerate(stack):
        hist, bins = np.histogram(img.ravel(), bins=1250, range=(750, 2000))
        hist_smooth = gaussian_filter1d(hist.astype(float), sigma=20.0)
        centers = (bins[:-1] + bins[1:]) / 2

        peaks, _ = find_peaks(hist_smooth, height=np.max(hist) * 0.05)
        peak_centers = centers[peaks]

        print(f"  Peaks at: {peak_centers}")
        plt.hist(img.ravel(), bins=1250, range=(750, 2000), color="gray")
        for pc in peak_centers:
            plt.axvline(pc, color="red", linestyle="--", linewidth=1)
        plt.title("Brightness Histogram")
        plt.show()


def normalize(stack: np.ndarray):
    p1, p99 = np.percentile(stack, (1, 99))
    stack -= p1
    diff = p99 - p1
    stack /= diff
    np.clip(stack, 0, 1, out=stack)


def process_frames(
    bgr_stack: np.ndarray, green_stack: np.ndarray, red_stack: np.ndarray, cfg: Config
) -> Generator[Tuple[int, np.ndarray, List[tuple]], None, None]:
    """Generator that yields (index, labeled_frame, centroids) with merged touching regions."""
    print("Processing frames...")
    total_frames = len(bgr_stack)

    for i, (green_frame, bgr_frame, red_frame) in enumerate(
        zip(green_stack, bgr_stack, red_stack)
    ):
        mask = (green_frame > cfg.threshold) & (red_frame < cfg.red_thresh)
        label_mask = measure.label(mask)
        regions = measure.regionprops(label_mask, intensity_image=bgr_frame)

        # keep regions that have a certain size and intersect the background subtracted with a certain intensity
        valid_regions = [
            r
            for r in regions
            if r.area <= cfg.max_blob_size
            and np.sum(r.intensity_image[r.image] >= 0.15) >= 60
            and np.mean(r.intensity_image[r.image] >= 0.15) >= 0.2
        ]

        # Reconstruct mask with only valid regions
        label_mask = np.zeros_like(label_mask)
        for r in valid_regions:
            label_mask[r.slice][r.image] = r.label
        regions = measure.regionprops(label_mask)
        final_centroids = [r.centroid for r in regions]

        print(f"Frame {i}/{total_frames} | Found {len(final_centroids)}")
        yield i, label_mask, final_centroids


# === Visualization ===


def plot_counts(counts_data: Dict[str, dict]):
    # 1. Flatten the dictionary into a neat Pandas DataFrame
    records = [
        {"Sample": name, "Group": data["group"], "Frame": f, "Count": c}
        for name, data in counts_data.items()
        for f, c in zip(data["frames"], data["counts"])
    ]
    df = pd.DataFrame(records)

    # Map colors to groups
    palette = {"control": "blue", "condition": "red"}

    with plt.style.context("seaborn-v0_8-darkgrid"):
        # --- First Plot: Individual Sample Counts ---
        plt.figure(figsize=(10, 5))
        sns.lineplot(
            data=df,
            x="Frame",
            y="Count",
            hue="Group",
            units="Sample",
            estimator=None,
            palette=palette,
            marker="o",
            markersize=3,
            linewidth=1.5,
        )
        plt.title("Blob Detection Over Time (Individual Samples)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.show()

        # --- Second Plot: Average Expressions and Quartiles ---
        plt.figure(figsize=(10, 5))
        # errorbar=('pi', 50) automatically calculates the middle 50% (25th to 75th percentile)
        sns.lineplot(
            data=df,
            x="Frame",
            y="Count",
            hue="Group",
            palette=palette,
            errorbar=("pi", 50),
            linewidth=2,
        )
        plt.title("Average Blob Detection Over Time (with Quartiles)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.show()


def view_napari(green, red, bgr, blobs, points):
    print("Launching Napari...")
    v = napari.Viewer()

    # 4D arrays (Fish, Time, Y, X) automatically get a slider for the fish
    v.add_image(
        green,
        colormap="green",
        contrast_limits=(0, 1.5),
        blending="additive",
        name="Green",
    )
    v.add_image(red, colormap="red", visible=False, name="Red")
    v.add_image(
        bgr,
        visible=False,
        contrast_limits=(0, 0.1),
        blending="additive",
        name="Subtracted",
    )
    v.add_image(
        (blobs > 0), colormap="blue", opacity=1.0, blending="additive", name="Blobs"
    )

    if points.size > 0:
        # Points have 4 coordinates: [fish_idx, frame_idx, y, x] mapping to our 4D layers
        v.add_points(points, face_color="red", size=5, name="Centroids")

    napari.run()


# === Main ===


def main():
    cfg = Config()

    all_green, all_red, all_bgr, all_blobs = [], [], [], []
    counts_data = {}
    all_centroids = []

    # Process each fish and track its group
    for f_idx, (file_path, group) in enumerate(cfg.file_paths):
        if not file_path.exists():
            print(f"Warning: {file_path} not found. Skipping.")
            continue

        print(f"\n--- Processing {file_path.name} ({group}) ---")
        green, red = load_hyperstack(file_path)

        total_frames = len(green)
        normalize(green)
        normalize(red)
        green_sums = green.sum(axis=(1, 2))
        red_sums = red.sum(axis=(1, 2))
        valid_indices = np.where(
            (green_sums > cfg.green_threshold) & (red_sums > cfg.red_threshold)
        )[0]
        dropped_count = total_frames - len(valid_indices)
        print(f"Dropped {dropped_count}/{total_frames} frames due to low brightness.")
        valid_green = green[valid_indices].copy()
        valid_red = red[valid_indices].copy()
        bgr_sub = get_temporal_bgr_subtracted(
            gaussian_filter(valid_green, sigma=(0, 3, 3)), cfg.window_size
        )

        blob_stack = np.zeros_like(green, dtype=np.int32)

        counts = []

        for j, labels, cents in process_frames(bgr_sub, valid_green, valid_red, cfg):
            # Map 'j' (the index in our clean stack) back to 'orig_i' (the true timeline)
            orig_i = valid_indices[j]
            blob_stack[orig_i] = labels
            counts.append(len(cents))

            if cfg.visualize:
                all_centroids.extend([[f_idx, orig_i, *c] for c in cents])

        # Store both counts and their corresponding original indices for plotting
        counts_data[file_path.name] = {
            "counts": counts,
            "frames": valid_indices,
            "group": group,
        }

        if cfg.visualize:
            all_green.append(green)
            all_red.append(red)

            # Map BGR back to original length array so it displays perfectly in Napari
            full_bgr = np.zeros_like(green)
            for j, orig_i in enumerate(valid_indices):
                full_bgr[orig_i] = bgr_sub[j]
            all_bgr.append(full_bgr)

            all_blobs.append(blob_stack)

    if (not all_green) and cfg.visualize:
        print("No valid files were processed.")
        return

    points = np.array(all_centroids) if all_centroids else np.empty((0, 4))

    # Output Plot
    plot_counts(counts_data)

    # Output Visualization
    if cfg.visualize:
        stacked_green = np.stack(all_green)
        stacked_red = np.stack(all_red)
        stacked_bgr = np.stack(all_bgr)
        stacked_blobs = np.stack(all_blobs)
        view_napari(
            stacked_green,
            stacked_red,
            stacked_bgr,
            stacked_blobs,
            points,
        )


if __name__ == "__main__":
    main()
