# DeepPI-EM: Deep learning-driven automated mitochondrial segmentation for analysis of complex transmission electron microscopy images
Authors : Chan Jang, Hojun Lee, [Jaejun Yoo](https://scholar.google.co.kr/citations?hl=en&user=7NBlQw4AAAAJ), [Haejin Yoon](https://scholar.google.co.kr/citations?user=1paFUdEAAAAJ&hl=en&oi=ao)

📄 [Publication](https://doi.org/10.1038/s41598-025-03311-1)

## Abstract
> Mitochondria are central to cellular energy production and regulation, with their morphology tightly linked to functional performance. Precise analysis of mitochondrial ultrastructure is crucial for understanding cellular bioenergetics and pathology. While transmission electron microscopy (TEM) remains the gold standard for such analyses, traditional manual segmentation methods are time-consuming and prone to error. In this study, we introduce a novel deep learning framework that combines probabilistic interactive segmentation with automated quantification of mitochondrial morphology. Leveraging uncertainty analysis and real-time user feedback, the model achieves comparable segmentation accuracy while reducing analysis time by 90% compared to manual methods. Evaluated on both benchmark Lucchi++ datasets and real-world TEM images of mouse skeletal muscle, the pipeline not only improved efficiency but also identified key pathological differences in mitochondrial morphology between wild-type and mdx mouse models of Duchenne muscular dystrophy. This automated approach offers a powerful, scalable tool for mitochondrial analysis, enabling high-throughput and reproducible insights into cellular function and disease mechanisms.

## Repository Structure

- `pi_seg/`: Contains core modules for image segmentation and processing.
- `config.py`: Configuration settings for model training and evaluation.
- `dataset.py`: Scripts for dataset loading and preprocessing.
- `main.py`: Entry point for training and evaluating the model.
- `model.py`: Definitions of the neural network architectures used.
- `test.py`: Scripts for testing the trained models.
- `train_validate.py`: Procedures for training and validating the models.
- `gui/`: Contains interactive segmentation logic and user interface components.
- `run_gui.py`: Launches the graphical user interface for interactive image annotation and analysis.

- `prepare_data/`: Dataset inspection, normalization, stack conversion, and mask conversion helpers.
- `inference/`: Automatic 2D and slice-by-slice 3D prediction scripts, plus prediction metrics.

## Usage
### Installation

To set up the environment, follow these steps:

#### 1️⃣ Clone the repository

```bash
git clone https://github.com/LAIT-CVLab/DeepPI-EM.git
cd DeepPI-EM
```

#### 2️⃣ Create a virtual environment (optional but recommended)
```bash
python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

#### 3️⃣ Install the required packages
If you are using **CPU** or already have a compatible CUDA setup, install the default requirements:

```bash
pip install -r requirements.txt
```

If you are using CUDA 11.3 with PyTorch 1.11.0, install the CUDA-compatible version instead:
```bash
pip install -r requirements-cu113.txt
```
> `requirements-cu113.txt` includes dependencies optimized for CUDA 11.3, such as `torch==1.11.0+cu113` and `mmcv-full`, which are not available on the default PyPI index.


### Preparing the data

Run the commands below from the repository root with your environment activated. These helper scripts use paths/settings defined inside each file, rather than command-line arguments. Their example paths are relative to the repository root (for example `data/source` and `data/test/input`); adjust them for your data before running, and keep a copy of the original data. Paths in `config.py` are resolved from the location of that file, so they also work after cloning the repository elsewhere.

#### Required format and folder structure

Training and evaluation use **single-channel 2D images and matching 2D segmentation masks**, with the same height and width for each pair. Prepare input intensities as `uint8` (0–255). Masks should have background 0 and mitochondria 255; the loaders treat every nonzero mask pixel as foreground, merging any instance IDs into one foreground class.

The accepted extensions depend on `DATASET_NAME` in `config.py`:

| Dataset loader | Input images | Target masks |
| --- | --- | --- |
| `SkeletalMuscle` (current configuration) | `.tif` | `.png` |
| `Lucchi` | `.png` | `.png` |

This fork was run successfully with the `SkeletalMuscle` loader. The `Lucchi` loader was not used in this fork's workflow, so its stability has not been verified here.

TIFF masks are **not loaded** by either loader. PNG inputs are supported by the Lucchi loader, but are **not loaded** by the SkeletalMuscle loader. The extension searches are case-sensitive; `.tiff` is not included. Convert OME-TIFF exports to simple filenames such as `sample_000.tif` and `sample_000.png` before training, avoiding extra dots in mask names.

Arrange the final files manually as follows, and set `DATASET_DIR` to the directory containing `train/` and `test/`:

```text
dataset/
├── train/
│   ├── input/
│   │   ├── sampleA_000.tif
│   │   └── sampleA_001.tif
│   └── target/
│       ├── sampleA_000.png
│       └── sampleA_001.png
└── test/
    ├── input/
    │   └── sampleB_000.tif
    └── target/
        └── sampleB_000.png
```

Use the same base name for each image/mask pair, with consistent zero-padding for slice numbers. The loaders sort image and mask lists separately and pair them **by position**, without checking that names match. Check equal file counts and corresponding sorted order yourself. Keep only the intended files in these folders; an extra or missing file can shift the pairing.

The preparation scripts do not create a train/test split or move files into this structure. Keep each image with its mask when moving files. Prefer splitting by source volume/specimen before assigning planes, so neighboring slices of the same volume do not leak across splits. The folder named `test` is also used for validation during training, so reserve an additional independent dataset if you need a final held-out evaluation.

#### Preparation workflow

1. **Inspect the source data.** Set `data_dir` in `prepare_data/examine_images.py`, then run:

   ```bash
   python prepare_data/examine_images.py
   ```

   This prints shape, dtype, intensity range, and unique values for each `*.tif` file, including `.ome.tif` files. Use this to identify 2D images versus stacks and check mask values. It does not modify files.

2. **Normalize input intensities and make mitochondria dark.** Maintain the same contrast convention across training, validation, and inference. If mitochondria are bright, invert the input image intensities; keep masks as foreground mitochondria on background 0. No active standalone script currently performs inversion. For already-2D images, invert in your image-processing tool and export as `uint8`.

   `prepare_data/normalize_raw_crops.py` optionally min–max normalizes each `*.ome.tif` file to `uint8` 0–255, preserving its shape and filename. Set `src_dir` and `dst_dir`, then run:

   ```bash
   python prepare_data/normalize_raw_crops.py
   ```

   This normalizes over the entire file (the entire volume for a stack), **does not invert**, and does not process masks. For the per-plane normalization in the next step, this separate normalization is usually unnecessary.

3. **If the source is a 3D stack, export matching 2D image and mask planes.** `prepare_data/stack_3dto2d.py` contains the intended conversion. Set `src_root` (with `images/` and `masks/`), `dst_root`, and matching image/mask files. It selects only the first `*.ome.tif` in each source folder, so process one known pair at a time and confirm the pairing. Inputs must be aligned `[Z, Y, X]` stacks with identical shapes and slice order.

   **As committed, the export loop is commented out:** running the script only creates output directories, reads the stacks, and prints their shapes and mask values. To use its conversion, enable the commented block from `for z in range(image.shape[0]):` through the final save messages in your working copy, or export the planes manually in an image-processing tool. The block normalizes each input plane independently to 0–255, then inverts it (`255 - img_norm`), and saves image and binary 0/1 mask planes as TIFFs in `dst_root/input` and `dst_root/target`. Inversion therefore happens **during plane conversion**, after normalization. If the source was already inverted or already has dark mitochondria, skip that inversion line to avoid reversing the contrast again.

   ```bash
   python prepare_data/stack_3dto2d.py
   ```

   The generated image and mask prefixes come from their source filenames and may differ; rename them to matching base names before placing them in the final dataset. Repeat for each stack, using distinct names to avoid overwriting earlier outputs.

4. **Convert exports to the loader's formats.** Choose the relevant route:

   | Script | Settings to update | What it does |
   | --- | --- | --- |
   | `prepare_data/convert_data.py` | `src_dir`, `dst_dir` | Converts `*.ome.tif` input exports into plain `.tif` files after squeezing singleton axes. Requires a 2D `uint8` result; it does not split stacks or normalize. Leaves originals in place. |
   | `prepare_data/convert_labels.py` | `src_dir`, `dst_dir` | Converts 2D `*.ome.tif` masks to 0/255 PNGs using `mask > 0`, removing `.ome.tif` from the name. Squeezes singleton axes but does not split stacks. Leaves originals in place. |
   | `prepare_data/tif_to_png_mask.py` | `mask_dir` | Converts 2D `*.tif` masks containing **0/1** to 0/255 PNGs, then **deletes each original TIFF**. This is the route for mask planes from `stack_3dto2d.py`. It multiplies by 255 rather than binarizing; do not use it on arbitrary label IDs or already-0/255 masks. |

   Run only the scripts needed for your exports, for example:

   ```bash
   python prepare_data/convert_data.py
   python prepare_data/convert_labels.py
   # For 0/1 TIFF mask planes instead of OME-TIFF masks:
   python prepare_data/tif_to_png_mask.py
   ```

   `convert_data.py` keeps its source `.ome.tif` files, which also match the loader's `*.tif` search. Keep the final input folder free of these duplicate source exports. The helpers do not include a general TIFF-to-PNG input converter for the Lucchi loader; export those inputs as PNGs separately.

5. **Arrange and verify the final dataset.** Move matching 2D images/masks into `train/input`, `train/target`, `test/input`, and `test/target` as shown above. Set `img_dir` in `prepare_data/verify_data.py` to each target folder in turn and run:

   ```bash
   python prepare_data/verify_data.py
   ```

   The active code reads PNG masks with OpenCV, prints shape/dtype/range/unique values, and warns about unreadable files, non-2D data, or non-`uint8` data. A separate TIFF input inspection block exists at the top but is commented out; use `examine_images.py` for TIFF inspection or enable that block locally. `verify_data.py` does **not** check image/mask correspondence, matching dimensions, or the split, so check these manually and visually inspect a few overlays. For training, both image dimensions must remain larger than 256 after resizing: the current pipeline reduces the longest side to at most 1280, then samples 256×256 crops.

### Training & Evaluation
All training and testing parameters can be configured in [`config.py`](config.py). And pre-trained models required for training and evaluation can be downloaded from the following links:
  - [CEM500k pre-trained model](https://github.com/volume-em/cem-dataset)
  - [Our model (DeepPI-EM)](https://drive.google.com/drive/folders/1n2ZqbJEHPyMB_6a6OTBBACt5Jct2PZJc?usp=sharing)

If you want to train the model with a new dataset, please define the dataset by following the template in the ['pi_seg/data/datasets'](pi_seg/data/datasets) folder. Afterward, add the dataset object to the ['pi_seg/data/datasets/__init__.py'](pi_seg/data/datasets/__init__.py) file before proceeding.

#### Training

`main.py` is the training entry point. Before running it, update the following in `config.py`:

| Setting | What to enter |
| --- | --- |
| `DATASET_NAME` | `"SkeletalMuscle"` for TIFF inputs/PNG masks, or `"Lucchi"` for PNG inputs/PNG masks. These are the two choices currently implemented in `dataset.py`; `PapSmear` is not supported there. An existing loader can be reused for a new dataset with the same format. |
| `DATASET_DIR` | Your dataset root containing `train/` and `test/`, for example `'/path/to/dataset'`. |
| `SAVE_DIR` | A writable run directory for checkpoints, for example `'/path/to/runs/my_experiment'`. Use a separate directory for each experiment. |
| `device` | Explicitly choose `'cuda'` for an available NVIDIA GPU or `'cpu'` for CPU training. The current value is `'cpu'`; automatic device selection is commented out. |
| `BATCH_SIZE`, `VAL_BATCH_SIZE` | Batch sizes appropriate for your image sizes and available memory. |
| `NUM_EPOCHS`, `LEARNING_RATE`, `WEIGHT_DECAY` | Total training epochs and Adam optimizer settings. |
| `VALIDATION_STEP` | How many epochs to run between validations. |
| `NUM_MAX_POINTS`, `SAMPLE_CNT` | Maximum simulated interaction points and probabilistic samples per forward pass. |
| `MIN_OBJECT_AREA` | Minimum object area for the dataset filter; 0 disables the area cutoff. |
| `RESUME_TRAINING` | `False` for a new run; `True` to restore model/optimizer/history from `SAVE_DIR/model_latest.pth` if present. `NUM_EPOCHS` remains the total target epoch count. |
| `PRE_TRAINED`, `PRE_TRAINED_PATH` | Optional encoder initialization in `model.py`; enable only with a compatible checkpoint and set its path. This is separate from the full-model checkpoint loaded in `main.py`. |
| `TRAIN_MODEL_PATH` | Full DeepPI initialization checkpoint for `main.py`; defaults to `models/pretrained_deepPI_skeletalMuscle_deploy.pth` under the repository root. Download/provide the checkpoint separately. |

`main.py` always loads the full DeepPI checkpoint specified by `TRAIN_MODEL_PATH` in `config.py`, even when `PRE_TRAINED = False` and before attempting resume. Set it to an available compatible checkpoint containing a `state_dict` (for example the downloaded skeletal-muscle deployment model). Changing `PRE_TRAINED_PATH` alone does not change this load. Training from random initialization would require changing that loading block; the current entry point starts from pretrained weights.

Run from the repository root in the activated environment:

```bash
python main.py
```

Training uses `train/` with augmentation and periodically evaluates on `test/`. It saves `model_latest.pth` after each epoch and `model_best_iou.pth` when validation IoU improves, under `SAVE_DIR`.

#### Evaluating

In `config.py`, set `DATASET_NAME` and `DATASET_DIR` for the prepared dataset, `TEST_MODEL_PATH` to the trained checkpoint (usually `SAVE_DIR/model_best_iou.pth`), `TEST_SAVE_DIR` to a separate results directory, and `NUM_MAX_POINTS` to the maximum simulated clicks. `test.py` currently calls evaluation utilities that explicitly use CUDA, so this evaluation requires a working CUDA setup and `device = 'cuda'` despite the CPU setting currently in the config. The model initializer also honors `PRE_TRAINED`; leave it `False` unless the optional initialization checkpoint is available and intended.

```bash
python test.py
```

`test.py` runs **interactive segmentation evaluation on the labeled `test/` split**, using ground-truth masks to simulate corrective clicks; it saves the final binary predictions as `pred_mask_000.png`, etc., and logs mean IoU by click count and number-of-clicks metrics to `TEST_SAVE_DIR/test_results.log`. It currently uses 16 probabilistic samples per evaluation call, independently of `SAMPLE_CNT` in the config. This differs from automatic inference on unlabeled images. Large images may be resized by the dataset transforms, so saved predictions may be smaller than the original masks.

### Automatic inference and prediction metrics

The scripts below live in `inference/`. Run them **as modules from the repository root** so imports of `model`, `config`, and `pi_seg` resolve. Each script uses settings inside the file rather than command-line flags. Set `device` and `TEST_MODEL_PATH` in `config.py` to the desired device and a compatible DeepPI checkpoint with a `state_dict`; keep `PRE_TRAINED = False` unless you also intend to load the optional initialization checkpoint. Match the input contrast to your training data (dark mitochondria for the preparation workflow above); these inference scripts do not invert inputs.

All three prediction scripts use no user clicks, average sigmoid probabilities from `sample_cnt` samples, and threshold at `threshold` (currently 4 samples and 0.25). Predictions are binary `uint8` masks containing 0/255. The 3D scripts apply the **2D model independently to each Z plane**; they do not train or run a volumetric model.

#### Predict a folder of 2D images

In `inference/inference.py`, set `src_dir`, an explicit output `labels_dir`, `sample_cnt`, and `threshold`, then run:

```bash
python -m inference.inference
```

Use single-channel 2D `uint8` TIFF/OME-TIFF images. The file search selects `.ome.tif` files first, falls back to `.tif` only if none are found, and then tries `.png`. However, reading always uses `tifffile.imread`, so the PNG fallback does not provide a working PNG-reading path; use TIFF inputs. Keep each input dimension a multiple of 32 for the encoder; this script does not pad images.

**Choose a separate prediction directory:** the default `labels_dir` is the sibling `target/` folder and can overwrite ground-truth masks. For `sample.ome.tif`, the output is `sample.png`; for a plain `sample.tif`, the output is `sample.tif.png`. Rename outputs as needed when matching them to reference masks.

#### Predict an unlabeled 3D TIFF stack

In `inference/inference_3d.py`, set `data_dir`, `image_name`, `image_path` (currently `data_dir / "color" / image_name`), and `output_dir`. Adjust `sample_cnt` and `threshold` if needed, then run:

```bash
python -m inference.inference_3d
```

Input must squeeze to `[Z, Y, X]`. The script normalizes the entire stack to `uint8` 0–255, pads each plane to multiples of 32, predicts, removes the padding, and writes a 0/255 OME-TIFF stack with the input filename under `output_dir`. The stack must have a nonzero intensity range because this normalization has no constant-image guard. Use an output directory separate from the source directory. No reference masks are needed.

#### Predict a labeled 3D stack and calculate metrics

In `inference/infer_eval_3d.py`, set `image_path`, `gt_path`, `output_dir`, `sample_cnt`, and `threshold`, then run:

```bash
python -m inference.infer_eval_3d
```

Both stacks must squeeze to identical `[Z, Y, X]` shapes with aligned planes; input images must already be `uint8`. Reference-mask pixels greater than 0 are foreground. This script does not normalize or pad: prepare intensities beforehand and use Y/X dimensions that are multiples of 32. It writes `pred_<input filename>` as an OME-TIFF prediction stack, `pred_<base>_slice_metrics.csv`, and `pred_<base>_cumulative_metrics.csv` under `output_dir`.

The CSVs report IoU, precision, recall/sensitivity (TPR), F1, specificity (TNR), FPR, FNR, and TP/TN/FP/FN counts. Cumulative metrics are calculated from confusion counts summed across all slices, rather than averaging slice scores.

#### Calculate metrics for existing 2D predictions

`inference/obtain_pred_metrics.py` evaluates saved predictions without running the model. Set `gt_dir` to the reference PNG masks and `pred_dir` to an existing folder containing only the corresponding prediction PNGs, then run:

```bash
python -m inference.obtain_pred_metrics
```

The script requires equal file counts and matching image dimensions, and pairs the two sorted filename lists **by position**, not by name. Check this order carefully, especially for `test.py` outputs or predictions named `sample.tif.png`. If `test.py` resized inputs, its saved masks may not match the original target dimensions; this metrics script does not resize or align them.

It writes `image_mask_metrics.csv` with per-pair metrics and `class_cumulative_metrics.csv` with metrics calculated from confusion counts pooled by class. A reference filename containing `mut` (case-insensitive) is classified as `Mut`; every other filename is classified as `Control`. This grouping is specific to that naming convention. Reported metrics are IoU, precision, recall/TPR, F1, TNR, FPR, FNR, and confusion counts.

### Graphical User Interface (GUI)
We provide a simple GUI for evaluating the trained model and enabling practical interaction. A demo using the Lucchi++ dataset is available **[here](https://caf65f85bdb3d2cb0f.gradio.live)**.
Users can specify any trained model within [`run_gui.py`](run_gui.py) and launch the interface as follows:
```bash
python run_gui.py
```

## Dataset

This project uses publicly available **electron microscopy datasets**:
- [Lucchi++ Dataset](https://casser.io/connectomics/)
- [Kasthuri Dataset](https://casser.io/connectomics/)
- [MitoEM-H](https://mitoem.grand-challenge.org/)
- [Skeletal Muscle TEM Dataset](https://drive.google.com/drive/folders/1n2ZqbJEHPyMB_6a6OTBBACt5Jct2PZJc?usp=sharing)
  : A custom dataset developed by our team for mitochondria segmentation in skeletal muscle transmission electron microscopy (TEM) images.  

📌 **Note**: These datasets are publicly accessible and can be used for research purposes.  
