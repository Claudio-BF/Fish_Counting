import sys
import numpy as np
from pathlib import Path
from tifffile import TiffFile, imwrite

input_path = Path("../materials/stage_1_hyperstack.ome.tif")
output_path = Path("../materials/stage_1_filtered.ome.tif")

channel_thresholds = [
    (1, 1000000000),  # Channel 1 needs sum >= 1,000,000,000
    (2, 5),  # Channel 2 needs sum >= 5
]


def main():
    if not input_path.exists():
        sys.exit("Input file not found.")

    print(f"Loading {input_path}...")

    with TiffFile(input_path) as tif:
        data = tif.asarray()

        try:
            p = tif.pages[0]
            res = (p.tags["XResolution"].value, p.tags["YResolution"].value)
        except:
            res = None

    print(f"Original shape: {data.shape}")

    num_frames = data.shape[0]
    final_keep_mask = np.ones(num_frames, dtype=bool)

    for ch_idx, threshold in channel_thresholds:
        print(f"Applying filter: Channel {ch_idx} sum >= {threshold}")

        channel_sums = np.sum(data[:, ch_idx], axis=(-2, -1))

        channel_pass_mask = channel_sums >= threshold

        final_keep_mask = final_keep_mask & channel_pass_mask

    filtered_data = data[final_keep_mask]

    dropped = len(data) - len(filtered_data)
    print(f"Dropped {dropped} frames.")
    print(f"New shape: {filtered_data.shape}")

    imwrite(
        output_path,
        filtered_data,
        imagej=True,
        resolution=res,
        metadata={"axes": "TCYX"},
    )
    print("Done.")


if __name__ == "__main__":
    main()
