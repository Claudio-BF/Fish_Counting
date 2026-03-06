from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    uniform_filter1d,
    center_of_mass,
)
from scipy.signal import find_peaks
from skimage import measure
from tifffile import TiffFile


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
        ]
    )

    threshold: float = 0.7
    log_threshold: float = 0.02
    red_thresh: float = 1.0
    window_size: int = 3
    visualize: bool = False
    green_threshold: float = 500000
    red_threshold: float = 1
    max_blob_size: int = 1000
    max_workers: Optional[int] = 10


@dataclass
class FishResult:
    name: str
    group: str
    frames: np.ndarray
    counts: List[int]
    green: Optional[np.ndarray] = None
    red: Optional[np.ndarray] = None
    bgr: Optional[np.ndarray] = None
    blobs: Optional[np.ndarray] = None
    centroids: Optional[np.ndarray] = None  # shape: (N, 3) -> [frame, y, x]


def load_hyperstack(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load TIFF and return the green and red channels."""
    print(f"Loading data from {path}...")
    with TiffFile(path) as tif:
        channels = tif.asarray()[:, :2].astype(np.float32, copy=False)
    return channels[:, 0], channels[:, 1]


def get_temporal_bgr_subtracted(stack: np.ndarray, window: int) -> np.ndarray:
    print("Calculating background subtraction...")
    avg = uniform_filter1d(stack, size=window, axis=0, mode="nearest")
    stack -= avg
    return np.clip(stack, 0, None, out=stack)


def equalize(stack: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    for img in stack:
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


def normalize(stack: np.ndarray) -> None:
    p1, p99 = np.percentile(stack, (1, 99))
    stack -= p1
    stack /= p99 - p1
    np.clip(stack, 0, 1, out=stack)


def valid_frame_indices(green: np.ndarray, red: np.ndarray, cfg: Config) -> np.ndarray:
    green_sums = green.sum(axis=(1, 2))
    red_sums = red.sum(axis=(1, 2))
    return np.flatnonzero(
        (green_sums > cfg.green_threshold) & (red_sums > cfg.red_threshold)
    )


def process_frames(
    bgr_stack: np.ndarray,
    green_stack: np.ndarray,
    red_stack: np.ndarray,
    cfg: Config,
    store_labels: bool = True,
) -> Generator[Tuple[int, Optional[np.ndarray], List[Tuple[float, float]]], None, None]:
    print("Processing frames...")
    for i, (green, bgr, red) in enumerate(zip(green_stack, bgr_stack, red_stack)):
        labels = measure.label((green > cfg.threshold) & (red < cfg.red_thresh))
        num_labels = labels.max()

        if num_labels == 0:
            yield i, (np.zeros_like(labels) if store_labels else None), []
            continue

        areas = np.bincount(labels.ravel())[1:]
        bright_sums = np.bincount(labels.ravel(), weights=(bgr >= 0.15).ravel())[1:]

        valid_idx = (
            np.flatnonzero(
                (areas <= cfg.max_blob_size)
                & (bright_sums >= 60)
                & ((bright_sums / areas) >= 0.2)
            )
            + 1
        )

        final_labels = None
        if store_labels:
            lut = np.zeros(num_labels + 1, dtype=labels.dtype)
            lut[valid_idx] = valid_idx
            final_labels = lut[labels]

        centroids = (
            center_of_mass(np.ones_like(labels), labels, valid_idx)
            if valid_idx.size
            else []
        )

        print(f"Frame {i}/{len(bgr_stack)} | Found {len(centroids)}")
        yield i, final_labels, list(centroids)


def process_fish(file_path: Path, group: str, cfg: Config) -> FishResult:
    print(f"\n--- Processing {file_path.name} ({group}) ---")
    green, red = load_hyperstack(file_path)

    total_frames = len(green)
    normalize(green)
    normalize(red)

    valid_indices = valid_frame_indices(green, red, cfg)
    dropped_count = total_frames - len(valid_indices)
    print(f"Dropped {dropped_count}/{total_frames} frames due to low brightness.")

    valid_green = green[valid_indices]
    valid_red = red[valid_indices]

    if not cfg.visualize:
        del green, red
        green, red = None, None
    bgr_sub = get_temporal_bgr_subtracted(
        gaussian_filter(valid_green, sigma=(0, 3, 3)),
        cfg.window_size,
    )

    blob_stack = (
        np.zeros((total_frames, *valid_green.shape[1:]), dtype=np.int32)
        if cfg.visualize
        else None
    )
    centroids = [] if cfg.visualize else None
    counts = []

    for j, labels, cents in process_frames(
        bgr_sub,
        valid_green,
        valid_red,
        cfg,
        store_labels=cfg.visualize,
    ):
        orig_i = valid_indices[j]
        counts.append(len(cents))

        if cfg.visualize:
            blob_stack[orig_i] = labels
            centroids.extend([[orig_i, *c] for c in cents])

    full_bgr = None
    if cfg.visualize:
        full_bgr = np.zeros((total_frames, *valid_green.shape[1:]), dtype=np.float32)
        full_bgr[valid_indices] = bgr_sub

    return FishResult(
        name=file_path.name,
        group=group,
        frames=valid_indices,
        counts=counts,
        green=green,
        red=red,
        bgr=full_bgr,
        blobs=blob_stack,
        centroids=(
            np.asarray(centroids, dtype=float)
            if cfg.visualize and centroids
            else np.empty((0, 3), dtype=float)
            if cfg.visualize
            else None
        ),
    )


# === Visualization ===
def plot_counts(counts_data: Dict[str, dict]) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    records = [
        {"Sample": name, "Group": data["group"], "Frame": frame, "Count": count}
        for name, data in counts_data.items()
        for frame, count in zip(data["frames"], data["counts"])
    ]
    df = pd.DataFrame.from_records(records)

    palette = {"control": "blue", "condition": "red"}

    with plt.style.context("seaborn-v0_8-darkgrid"):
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

        plt.figure(figsize=(10, 5))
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


def view_napari(green, red, bgr, blobs, points) -> None:
    import napari

    print("Launching Napari...")
    viewer = napari.Viewer()

    viewer.add_image(
        green,
        colormap="green",
        contrast_limits=(0, 1.5),
        blending="additive",
        name="Green",
    )
    viewer.add_image(red, colormap="red", visible=False, name="Red")
    viewer.add_image(
        bgr,
        visible=False,
        contrast_limits=(0, 0.1),
        blending="additive",
        name="Subtracted",
    )
    viewer.add_image(
        blobs > 0,
        colormap="blue",
        opacity=1.0,
        blending="additive",
        name="Blobs",
    )

    if points.size > 0:
        viewer.add_points(points, face_color="red", size=5, name="Centroids")

    napari.run()


# === Main ===
def main() -> None:
    cfg = Config()

    jobs = []
    for file_path, group in cfg.file_paths:
        if file_path.exists():
            jobs.append((file_path, group))
        else:
            print(f"Warning: {file_path} not found. Skipping.")

    if not jobs:
        print("No valid files were processed.")
        return

    all_green, all_red, all_bgr, all_blobs = [], [], [], []
    counts_data = {}
    all_centroids = []

    paths, groups = zip(*jobs)

    # executor.map preserves input order, so all_* lists stay aligned.
    with ProcessPoolExecutor(max_workers=cfg.max_workers) as executor:
        results = executor.map(process_fish, paths, groups, repeat(cfg))

        for fish_idx, result in enumerate(results):
            counts_data[result.name] = {
                "counts": result.counts,
                "frames": result.frames,
                "group": result.group,
            }

            if cfg.visualize:
                all_green.append(result.green)
                all_red.append(result.red)
                all_bgr.append(result.bgr)
                all_blobs.append(result.blobs)

                if result.centroids.size > 0:
                    all_centroids.extend([[fish_idx, *c] for c in result.centroids])

    plot_counts(counts_data)

    if cfg.visualize:
        points = np.array(all_centroids) if all_centroids else np.empty((0, 4))
        view_napari(
            np.stack(all_green),
            np.stack(all_red),
            np.stack(all_bgr),
            np.stack(all_blobs),
            points,
        )


if __name__ == "__main__":
    main()
