from pathlib import Path

import torch

# Resolve configured defaults relative to this repository, wherever it is cloned.
# Replace individual paths below with absolute paths if your data is stored elsewhere.
PROJECT_ROOT = Path(__file__).resolve().parent

# --- Device Selection ---
# Select explicitly: 'cpu' for CPU training or 'cuda' for an available NVIDIA GPU.
# Automatic selection below is disabled. test.py currently requires CUDA because
# its evaluation utilities call .cuda() directly.
device = 'cpu'
# try:
#     if torch.backends.mps.is_available():
#         device = 'mps'
# except:
#     if torch.cuda.is_available():
#         device = 'cuda'


# --- Pre-training Configuration ---
# Optional encoder initialization in model.py; use a compatible encoder checkpoint.
# This flag does not control the full DeepPI checkpoint loaded by main.py below.
PRE_TRAINED = False
# Used only when PRE_TRAINED is True. Download/provide this checkpoint separately.
PRE_TRAINED_PATH = str(PROJECT_ROOT / 'models' / 'cem500k_mocov2_resnet50_200ep.pth.tar')

# Full DeepPI model checkpoint used by main.py to initialize training.
# Must contain a 'state_dict'. Loaded even when PRE_TRAINED is False and before
# restoring a resumed run. Download the deployment model and set this path.
TRAIN_MODEL_PATH = str(PROJECT_ROOT / 'models' / 'pretrained_deepPI_skeletalMuscle_deploy.pth')


# --- Resume Training Configuration ---
# If True, the script will look for the latest checkpoint in 'SAVE_DIR' and resume training from there.
# If False, or if no checkpoint is found, start a new run from TRAIN_MODEL_PATH.
# NUM_EPOCHS is the total target epoch count, including epochs already completed.
RESUME_TRAINING = False


# --- Core Training Hyperparameters ---
BATCH_SIZE = 2              # Number of samples per batch during training.
VAL_BATCH_SIZE = 1          # Number of samples per batch during validation.
NUM_EPOCHS = 100           # Total number of epochs to train the model.
LEARNING_RATE = 2e-5        # The learning rate for the Adam optimizer.
WEIGHT_DECAY = 0            # Weight decay (L2 penalty) for the optimizer.
MIN_OBJECT_AREA = 0         # Minimum pixel area for an object to be considered valid (0 to disable).


# --- Validation and Logging ---
# Defines how often to run a validation cycle.
VALIDATION_STEP = 5        # Run validation every 5 epochs.


# --- Point Sampling for Interactive Segmentation ---
# Parameters related to simulating user clicks for interactive segmentation models.
NUM_MAX_POINTS = 5         # Maximum simulated clicks per image; also used by test.py.


# --- Inference Parameters ---
# Probabilistic samples per training/validation forward pass.
# test.py uses 16 directly; inference scripts define their own sample_cnt.
SAMPLE_CNT = 4


# --- Dataset Configuration ---
# SkeletalMuscle: 2D .tif inputs + .png masks (verified in this fork).
# Lucchi: 2D .png inputs + .png masks (not verified in this fork).
# These are the only loaders selected by dataset.py; PapSmear is not supported.
DATASET_NAME = "SkeletalMuscle"
# Root containing train/input, train/target, test/input, and test/target.
# Images/masks are paired by sorted order; use matching, zero-padded base names.
DATASET_DIR = str(PROJECT_ROOT / 'data')


# --- Save Directory ---
# Training creates this directory and writes model_latest.pth / model_best_iou.pth.
# Choose a separate run name for each experiment; resume uses this same directory.
SAVE_DIR = str(PROJECT_ROOT / 'runs' / 'experiment')


# --- Test Configuration ---
# test.py evaluates the labeled test split using simulated corrective clicks.
# Keep prediction/log output separate from ground-truth target folders.
TEST_SAVE_DIR = str(Path(SAVE_DIR) / 'test_results')
# Checkpoint used by test.py and inference scripts. Point to a deployment model
# instead if you want inference without first training your own model.
TEST_MODEL_PATH = str(Path(SAVE_DIR) / 'model_best_iou.pth')
