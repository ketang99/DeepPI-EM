from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tifffile import imread, imwrite
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from model import initialize_model
from config import device, TEST_MODEL_PATH


# --------------------------------------------------
# Paths/settings
# --------------------------------------------------

image_path = Path(
    "data/inference/image_stack.ome.tif"
)

gt_path = Path(
    "data/inference/ground_truth_stack.ome.tif"
)

output_dir = Path(
    "runs/experiment/stack_evaluation"
)
output_dir.mkdir(parents=True, exist_ok=True)

sample_cnt = 4
threshold = 0.25


# --------------------------------------------------
# Metric calculation
# --------------------------------------------------

def calculate_metrics(gt, pred):

    # Convert masks to binary
    gt = gt > 0
    pred = pred > 0

    # Confusion matrix
    tp = np.sum(gt & pred)
    tn = np.sum(~gt & ~pred)
    fp = np.sum(~gt & pred)
    fn = np.sum(gt & ~pred)

    # Metrics
    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) != 0
        else 1.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) != 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) != 0
        else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) != 0
        else 0.0
    )

    # True positive rate / sensitivity
    tpr = recall

    # True negative rate / specificity
    tnr = (
        tn / (tn + fp)
        if (tn + fp) != 0
        else 0.0
    )

    # False positive rate
    fpr = (
        fp / (fp + tn)
        if (fp + tn) != 0
        else 0.0
    )

    # False negative rate
    fnr = (
        fn / (fn + tp)
        if (fn + tp) != 0
        else 0.0
    )

    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tpr": tpr,
        "tnr": tnr,
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# --------------------------------------------------
# Load 3D image and ground truth
# --------------------------------------------------

image_stack = imread(image_path)
gt_stack = imread(gt_path)

image_stack = np.squeeze(image_stack)
gt_stack = np.squeeze(gt_stack)

print(f"Image stack shape: {image_stack.shape}")
print(f"GT stack shape:    {gt_stack.shape}")


if image_stack.ndim != 3:
    raise ValueError(
        f"Expected image stack with shape [Z, Y, X], "
        f"got {image_stack.shape}"
    )

if gt_stack.ndim != 3:
    raise ValueError(
        f"Expected ground truth stack with shape [Z, Y, X], "
        f"got {gt_stack.shape}"
    )

if image_stack.shape != gt_stack.shape:
    raise ValueError(
        f"Image and ground truth shapes do not match:\n"
        f"Image: {image_stack.shape}\n"
        f"GT:    {gt_stack.shape}"
    )


# Current inference.py assumes uint8 input:
# uint8 [0,255] -> float32 [0,1] through to_tensor.
if image_stack.dtype != np.uint8:
    raise ValueError(
        f"Expected uint8 image stack, got {image_stack.dtype}. "
        f"Convert/normalize the stack to uint8 before inference."
    )


# --------------------------------------------------
# Load model
# --------------------------------------------------

model = initialize_model()

checkpoint = torch.load(
    TEST_MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["state_dict"],
    strict=False
)

model.to(device)
model.eval()

print(f"\nLoaded model from:")
print(TEST_MODEL_PATH)


# --------------------------------------------------
# Prediction stack
# --------------------------------------------------

prediction_stack = np.zeros(
    image_stack.shape,
    dtype=np.uint8
)

slice_results = []


# --------------------------------------------------
# Run inference slice-by-slice
# --------------------------------------------------

with torch.no_grad():

    for z in tqdm(
        range(image_stack.shape[0]),
        desc="Predicting slices"
    ):

        image_np = image_stack[z]
        gt_np = gt_stack[z]

        # Same conversion as current inference.py:
        # [H, W] uint8 -> [1, H, W] float32 [0,1]
        image = to_tensor(image_np).float()

        # [1, 1, H, W]
        image = image.unsqueeze(0).to(device)

        # No user clicks.
        # Dummy positive + negative sentinel points.
        points = torch.tensor(
            [[
                [-1, -1, -1],
                [-1, -1, -1],
            ]],
            dtype=torch.float32,
            device=device,
        )

        # Forward pass
        output = model(
            image=image,
            points=points,
            sample_cnt=sample_cnt,
            training=False,
        )

        # Sigmoid each probabilistic sample,
        # then average them.
        samples = [
            torch.sigmoid(sample)
            for sample in output["samples"]
        ]

        prob_mask = torch.stack(samples).mean(dim=0)

        # [1, 1, H, W] -> [H, W]
        prob_mask = prob_mask[0, 0].cpu().numpy()

        # Binary prediction
        pred_mask = (
            prob_mask >= threshold
        ).astype(np.uint8) * 255

        prediction_stack[z] = pred_mask

        # Metrics for this slice
        metrics = calculate_metrics(
            gt_np,
            pred_mask
        )

        slice_results.append({
            "slice": z,
            **metrics,
        })


# --------------------------------------------------
# Output filenames
# --------------------------------------------------

# e.g.
# image_stack.ome.tif
# ->
# pred_image_stack.ome.tif

pred_path = output_dir / f"pred_{image_path.name}"


if image_path.name.endswith(".ome.tif"):
    base_name = image_path.name[:-8]
else:
    base_name = image_path.stem


slice_metrics_path = (
    output_dir /
    f"pred_{base_name}_slice_metrics.csv"
)

cumulative_metrics_path = (
    output_dir /
    f"pred_{base_name}_cumulative_metrics.csv"
)


# --------------------------------------------------
# Save prediction stack as OME-TIFF
# --------------------------------------------------

imwrite(
    pred_path,
    prediction_stack,
    ome=True,
    metadata={"axes": "ZYX"},
    photometric="minisblack",
)

print(f"\nSaved prediction stack:")
print(pred_path)


# --------------------------------------------------
# Save per-slice metrics
# --------------------------------------------------

slice_df = pd.DataFrame(slice_results)

slice_df.to_csv(
    slice_metrics_path,
    index=False
)

print("\nPer-slice metrics:")
print(slice_df)

print(f"\nSaved per-slice metrics:")
print(slice_metrics_path)


# --------------------------------------------------
# Cumulative metrics over entire 3D stack
# --------------------------------------------------
#
# We sum TP/TN/FP/FN across slices first,
# then calculate the metrics from those totals.
# This treats the complete stack as one large
# segmentation volume.
# --------------------------------------------------

TP = slice_df["tp"].sum()
TN = slice_df["tn"].sum()
FP = slice_df["fp"].sum()
FN = slice_df["fn"].sum()


iou = (
    TP / (TP + FP + FN)
    if (TP + FP + FN) != 0
    else 1.0
)

precision = (
    TP / (TP + FP)
    if (TP + FP) != 0
    else 0.0
)

recall = (
    TP / (TP + FN)
    if (TP + FN) != 0
    else 0.0
)

f1 = (
    2 * TP / (2 * TP + FP + FN)
    if (2 * TP + FP + FN) != 0
    else 0.0
)

tpr = recall

tnr = (
    TN / (TN + FP)
    if (TN + FP) != 0
    else 0.0
)

fpr = (
    FP / (FP + TN)
    if (FP + TN) != 0
    else 0.0
)

fnr = (
    FN / (FN + TP)
    if (FN + TP) != 0
    else 0.0
)


cumulative_df = pd.DataFrame([{
    "num_slices": image_stack.shape[0],
    "iou": iou,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "tpr": tpr,
    "tnr": tnr,
    "fpr": fpr,
    "fnr": fnr,
    "tp": TP,
    "tn": TN,
    "fp": FP,
    "fn": FN,
}])


cumulative_df.to_csv(
    cumulative_metrics_path,
    index=False
)


print("\nCumulative 3D metrics:")
print(cumulative_df)

print(f"\nSaved cumulative metrics:")
print(cumulative_metrics_path)

print("\nDone.")