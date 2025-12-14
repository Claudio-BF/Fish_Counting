import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Generator

import numpy as np
import matplotlib.pyplot as plt
import napari
import vispy.app
from tifffile import TiffFile
from scipy.ndimage import convolve1d, maximum_filter
from skimage import measure, morphology

# Ensure Qt6 is used for Vispy/Napari
vispy.app.use_app("pyqt6")


# === Configuration ===
@dataclass(frozen=True)
class Config:
    file_path: Path = Path("../materials/stage_1_filtered.ome.tif")
    threshold: int = 100

    # Merges blobs if they are within this many pixels of each other
    merge_distance: int = 8
    # The pixels between blobs must be at least this bright to allow a merge
    connectivity_threshold: int = 1300

    # Window size (radius). The full kernel width will be 2 * window_size + 1.
    # A window of 2 means looking 2 frames back and 2 frames forward.
    window_size: int = 2

    min_blob_size: int = 80
    red_thresh: int = 1500
    delete_thresh: int = 1000


def load_hyperstack(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads TIFF and returns (Green, Brightfield, Red) channels."""
    print(f"Loading data from {path}...")
    with TiffFile(path) as tif:
        data = tif.asarray()
    return (
        data[:, 1].astype(np.float64),
        data[:, 0].astype(np.float64),
        data[:, 2].astype(np.float64),
    )


def get_temporal_bgr_subtracted(
    stack: np.ndarray, window: int, frame_indices: list[int] = None
) -> np.ndarray:
    """
    Calculates temporal background subtraction using a Triangular (Linear) Weighted
    moving average. Center frame has highest weight; edges have lowest.
    """
    print(f"Calculating background subtraction (Triangular window={window})...")

    # 1. Create a Triangular Kernel (e.g. window=2 -> [1, 2, 3, 2, 1])
    #    This ensures closer frames are weighted more heavily than distant ones.
    radius = window
    kernel_size = 2 * radius + 1
    kernel = np.bartlett(kernel_size + 2)[1:-1]  # Create triangle shape
    kernel = kernel / kernel.sum()  # Normalize so sum is 1.0

    # If no indices provided, assume continuous 0..N (Simple Convolution)
    if frame_indices is None:
        avg = convolve1d(stack, weights=kernel, axis=0, mode="nearest")
        return np.clip(stack - avg, 0, None)

    # === Normalized Convolution for Gapped Data ===

    # 2. Determine full timeline dimensions
    max_time = max(frame_indices) + 1
    full_shape = (max_time, *stack.shape[1:])

    # 3. Expand stack and create validity mask
    expanded_stack = np.zeros(full_shape, dtype=np.float64)
    mask = np.zeros(full_shape, dtype=np.float64)

    # Fill known data
    expanded_stack[frame_indices] = stack
    mask[frame_indices] = 1.0

    # 4. Apply Triangular Kernel to Data and Mask separately
    #    mode='constant', cval=0.0 prevents edge artifacts
    smooth_data = convolve1d(
        expanded_stack, weights=kernel, axis=0, mode="constant", cval=0.0
    )
    smooth_mask = convolve1d(mask, weights=kernel, axis=0, mode="constant", cval=0.0)

    # 5. Normalize (Data / Mask) to get the true weighted average
    #    This corrects for the fact that some "weights" fell on empty gaps.
    full_background = np.divide(
        smooth_data,
        smooth_mask,
        out=np.zeros_like(smooth_data),
        where=smooth_mask > 1e-6,
    )

    # 6. Extract only the original frames to match input shape
    actual_background = full_background[frame_indices]

    return np.clip(stack - actual_background, 0, None)


def apply_distance_merge(
    binary: np.ndarray, intensity: np.ndarray, cfg: Config
) -> np.ndarray:
    """
    Merges blobs that are spatially close and sit on a reasonably bright background.
    """
    labels = measure.label(binary)
    if labels.max() == 0:
        return labels

    valid_background = intensity > cfg.connectivity_threshold
    dilated_blobs = maximum_filter(binary, size=cfg.merge_distance)

    bridges = dilated_blobs & valid_background
    bridge_labels = measure.label(bridges)

    if bridge_labels.max() == 0:
        return labels

    lookup = np.arange(labels.max() + 1) + bridge_labels.max()
    lookup[0] = 0

    for prop in measure.regionprops(bridge_labels):
        coords = tuple(zip(*prop.coords))
        blobs_in_bridge = np.unique(labels[coords])
        blobs_in_bridge = blobs_in_bridge[blobs_in_bridge > 0]

        if len(blobs_in_bridge) > 0:
            lookup[blobs_in_bridge] = prop.label

    return lookup[labels]


def process_frames(
    bgr_stack: np.ndarray, green_stack: np.ndarray, red_stack: np.ndarray, cfg: Config
) -> Generator[Tuple[int, np.ndarray, List[tuple]], None, None]:
    """Generator that yields (index, labeled_frame, centroids) for each timepoint."""

    print("Processing frames...")
    total_frames = len(bgr_stack)

    for i, (bgr_frame, red_frame) in enumerate(zip(bgr_stack, red_stack)):
        binary = (bgr_frame > cfg.threshold) & (red_frame < cfg.red_thresh)
        binary = morphology.remove_small_objects(binary, min_size=cfg.min_blob_size)

        merged_labels = apply_distance_merge(binary, green_stack[i], cfg)

        regions = measure.regionprops(merged_labels)
        centroids = [r.centroid for r in regions]

        if i % 10 == 0:
            print(f"Processed frame {i}/{total_frames}")

        yield i, merged_labels, centroids


# === Visualization ===


def plot_counts(counts: List[int]):
    with plt.style.context("seaborn-v0_8-darkgrid"):
        plt.figure(figsize=(10, 5))
        plt.plot(counts, "-o", color="teal", markersize=3, linewidth=1.5)
        plt.title("Blob Detection Over Time")
        plt.xlabel("Frame")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.show()


def view_napari(green, bright, red, bgr, blobs, points):
    print("Launching Napari...")
    v = napari.Viewer()
    v.add_image(
        green,
        colormap="green",
        contrast_limits=(800, 1700),
        blending="additive",
        name="Green",
    )
    v.add_image(bright, visible=False, name="Brightfield")
    v.add_image(red, colormap="red", visible=False, name="Red")
    v.add_image(
        bgr,
        visible=False,
        contrast_limits=(0, 50),
        blending="additive",
        name="Subtracted",
    )
    v.add_image(
        (blobs > 0), colormap="blue", opacity=1.0, blending="additive", name="Blobs"
    )

    if points.size > 0:
        v.add_points(points, face_color="red", size=5, name="Centroids")
    napari.run()


# === Main ===


def main():
    cfg = Config()

    # 1. Load & Preprocess
    green, bright, red = load_hyperstack(cfg.file_path)
    bgr_sub = get_temporal_bgr_subtracted(green, cfg.window_size)

    # 2. Allocate Output Arrays
    blob_stack = np.zeros_like(bgr_sub, dtype=np.int32)
    all_centroids = []
    counts = []

    # 3. Run Pipeline
    for i, labels, cents in process_frames(bgr_sub, green, red, cfg):
        blob_stack[i] = labels
        counts.append(len(cents))
        all_centroids.extend([i, *c] for c in cents)

    # 4. Finalize
    points = np.array(all_centroids) if all_centroids else np.empty((0, 3))

    # 5. Output
    plot_counts(counts)
    view_napari(green, bright, red, bgr_sub, blob_stack, points)


if __name__ == "__main__":
    main()
