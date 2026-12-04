import tifffile
import numpy as np
from pathlib import Path

data_dir = Path("data/source/masks")

for file in data_dir.glob("*.tif"):
    arr = tifffile.imread(file)

    print(file)
    print("shape:", arr.shape)
    print("dtype:", arr.dtype)
    print("min/max:", arr.min(), arr.max())

    uniques = np.unique(arr)
    if len(uniques) > 10:
        print("unique values:", uniques[:10])
    else:
        print("unique values:", uniques)
    print()