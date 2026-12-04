from pathlib import Path

import numpy as np
import torch
from tifffile import imread, imwrite
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from model import initialize_model
from config import device, TEST_MODEL_PATH


# --------------------------------------------------
# Settings
# --------------------------------------------------

data_dir = Path("data/inference")
image_name = "image_stack.ome.tif"
image_path = Path(data_dir / "color" / image_name)

output_dir = Path(data_dir / "prediction")
output_dir.mkdir(parents=True, exist_ok=True)

sample_cnt = 4
threshold = 0.25


# --------------------------------------------------
# Load 3D stack
# --------------------------------------------------

image_stack = imread(image_path)
image_stack = np.squeeze(image_stack)

print(f"Input shape: {image_stack.shape}")
print(f"Input dtype: {image_stack.dtype}")

if image_stack.ndim != 3:
    raise ValueError(
        f"Expected stack with shape [Z, Y, X], "
        f"got {image_stack.shape}"
    )

def pad_to_multiple(image, multiple=32):
    h, w = image.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    padded = np.pad(
        image,
        (
            (pad_top, pad_bottom),
            (pad_left, pad_right),
        ),
        mode="constant",
        constant_values=0,
    )

    return padded, (pad_top, pad_bottom, pad_left, pad_right)


image_stack = image_stack.astype(np.float32)

image_stack = (
    (image_stack - image_stack.min())
    / (image_stack.max() - image_stack.min())
    * 255
).astype(np.uint8)


# --------------------------------------------------
# Load model
# --------------------------------------------------

model = initialize_model()

checkpoint = torch.load(
    TEST_MODEL_PATH,
    map_location=device,
)

model.load_state_dict(
    checkpoint["state_dict"],
    strict=False,
)

model.to(device)
model.eval()

print(f"Loaded model from {TEST_MODEL_PATH}")


# --------------------------------------------------
# Create output stack
# --------------------------------------------------

prediction_stack = np.zeros(
    image_stack.shape,
    dtype=np.uint8,
)


# --------------------------------------------------
# Inference slice-by-slice
# --------------------------------------------------

with torch.no_grad():

    for z in tqdm(
        range(image_stack.shape[0]),
        desc="Running inference",
    ):

        image_np = image_stack[z]

        image_np = image_stack[z]

        original_h, original_w = image_np.shape

        image_np, padding = pad_to_multiple(
            image_np,
            multiple=32,
        )

        # [H, W] uint8
        # ->
        # [1, H, W] float32 in range [0, 1]
        image = to_tensor(image_np).float()

        # [1, 1, H, W]
        image = image.unsqueeze(0).to(device)

        # Dummy points = no user clicks
        points = torch.tensor(
            [[
                [-1, -1, -1],
                [-1, -1, -1],
            ]],
            dtype=torch.float32,
            device=device,
        )

        output = model(
            image=image,
            points=points,
            sample_cnt=sample_cnt,
            training=False,
        )

        # Convert each probabilistic sample to probabilities
        samples = [
            torch.sigmoid(sample)
            for sample in output["samples"]
        ]

        # Average probabilistic samples
        prob_mask = torch.stack(samples).mean(dim=0)

        # [1, 1, H, W] -> [H, W]
        prob_mask = prob_mask[0, 0].cpu().numpy()

        # Threshold and save as binary uint8 mask: 0 / 255
        pred_mask = (
            prob_mask >= threshold
        ).astype(np.uint8) * 255

        pad_top, pad_bottom, pad_left, pad_right = padding

        pred_mask = pred_mask[
            pad_top : pad_top + original_h,
            pad_left : pad_left + original_w,
        ]

        prediction_stack[z] = pred_mask


# --------------------------------------------------
# Save 3D prediction as OME-TIFF
# --------------------------------------------------

imwrite(
    output_dir / image_name,
    prediction_stack,
    ome=True,
    metadata={"axes": "ZYX"},
    photometric="minisblack",
)


print(f"\nSaved prediction:")
print(output_dir / image_name)
print(f"Output shape: {prediction_stack.shape}")
