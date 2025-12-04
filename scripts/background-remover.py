import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Generator

import numpy as np
import matplotlib.pyplot as plt
import napari
import vispy.app
from tifffile import TiffFile, imwrite
from scipy.ndimage import uniform_filter1d, maximum_filter
from skimage import measure, morphology

# Ensure Qt6 is used for Vispy/Napari
vispy.app.use_app("pyqt6")


# === Configuration ===
@dataclass(frozen=True)
class Config:
    file_path: Path = Path("../materials/stage_1_hyperstack.ome.tif")
    threshold: int = 150

    # Merges blobs if they are within this many pixels of each other
    merge_distance: int = 15
    # The pixels between blobs must be at least this bright to allow a merge
    connectivity_threshold: int = 1300

    window_size: int = 3
    min_blob_size: int = 70
    red_thresh: int = 1500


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


def get_temporal_bgr_subtracted(stack: np.ndarray, window: int) -> np.ndarray:
    """Calculates temporal background subtraction."""
    print("Calculating background subtraction...")
    avg = uniform_filter1d(stack, size=window, axis=0, mode="nearest")
    return np.clip(stack - avg, 0, None)


def apply_distance_merge(
    binary: np.ndarray, intensity: np.ndarray, cfg: Config
) -> np.ndarray:
    """
    Merges blobs that are spatially close and sit on a reasonably bright background.
    """
    labels = measure.label(binary)
    if labels.max() == 0:
        return labels

    #    The background must be 'okay' (not pitch black), but doesn't need to be super bright.
    valid_background = intensity > cfg.connectivity_threshold

    #    Dilate blobs by 'merge_distance'. If they touch after dilation, they are close.
    #    maximum_filter is a very fast way to do binary dilation.
    dilated_blobs = maximum_filter(binary, size=cfg.merge_distance)

    # 3. Create Bridges
    #    A connection exists if we are close (dilated) AND the path is valid (background)
    #    This prevents merging through dark gaps even if they are close.
    bridges = dilated_blobs & valid_background
    bridge_labels = measure.label(bridges)

    if bridge_labels.max() == 0:
        return labels

    #    If two blobs touch the same Bridge ID, they get merged.
    # Init lookup: Map every label to a unique new ID (shifted to avoid collision)
    lookup = np.arange(labels.max() + 1) + bridge_labels.max()
    lookup[0] = 0

    # Find which blobs touch which bridges
    for prop in measure.regionprops(bridge_labels):
        coords = tuple(zip(*prop.coords))

        # Get all blob IDs under this bridge
        blobs_in_bridge = np.unique(labels[coords])
        blobs_in_bridge = blobs_in_bridge[blobs_in_bridge > 0]

        # Assign them all to the bridge's label
        if len(blobs_in_bridge) > 0:
            lookup[blobs_in_bridge] = prop.label

    # Apply lookup to the whole image
    return lookup[labels]


def process_frames(
    bgr_stack: np.ndarray, green_stack: np.ndarray, red_stack: np.ndarray, cfg: Config
) -> Generator[Tuple[int, np.ndarray, List[tuple]], None, None]:
    """Generator that yields (index, labeled_frame, centroids) for each timepoint."""

    print("Processing frames...")
    total_frames = len(bgr_stack)

    for i, (bgr_frame, red_frame) in enumerate(zip(bgr_stack, red_stack)):
        # Create Binary Mask
        binary = (bgr_frame > cfg.threshold) & (red_frame < cfg.red_thresh)
        binary = morphology.remove_small_objects(binary, min_size=cfg.min_blob_size)

        merged_labels = apply_distance_merge(binary, green_stack[i], cfg)

        # Calculate centroids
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

    # set opacity to 1.0, and blending to translucent so it sits solid on top.
    v.add_image(
        (blobs > 0), colormap="blue", opacity=1.0, blending="additive", name="Blobs"
    )
    # --- END MODIFIED SECTION ---

    if points.size > 0:
        v.add_points(points, face_color="red", size=5, name="Centroids")
    napari.run()


# === Main ===


def main():
    cfg = Config()

    # 1. Load & Preprocess
    green, bright, red = load_hyperstack(cfg.file_path)
    bgr_sub = get_temporal_bgr_subtracted(green, cfg.window_size)
    imwrite("bgr_subtracted.tif", bgr_sub.astype(np.float64))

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
