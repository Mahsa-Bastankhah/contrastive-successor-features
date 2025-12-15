# Using Pretrained METRA Representations for Downstream SAC Training

## Overview
This documents how to use pretrained METRA trajectory encoder representations (φ(s)) for downstream SAC training on the maze environment.

## What Was Changed

### 1. Added Command-Line Arguments
- `--use_metra_rep` (0 or 1): Enable using pretrained METRA encoder
- `--metra_encoder_path` (str): Path to the saved trajectory encoder checkpoint

### 2. Architecture Changes
When `--use_metra_rep=1`:
- Loads pretrained METRA trajectory encoder from checkpoint
- Freezes encoder parameters (set to eval mode, requires_grad=False)
- Policy and Q-functions operate on **φ(s)** instead of raw observations **s**
- Encoder output dimension is automatically detected from checkpoint

### 3. Custom SAC Class
Created `SACWithMetraEncoding` that:
- Wraps the standard SAC class
- Intercepts all observations and encodes them with the frozen METRA encoder
- Overrides `_sample_replay_buffer()` to encode sampled transitions
- Overrides `_flatten_data()` to encode trajectory data

### 4. Data Flow

**Without METRA representations (default):**
```
Environment → s → Policy(s) → action
                 → Q(s,a) → Q-value
```

**With METRA representations (--use_metra_rep=1):**
```
Environment → s → φ(s) [frozen encoder] → Policy(φ(s)) → action
                                         → Q(φ(s),a) → Q-value
```

## Usage

### Basic Example (no METRA):
```bash
python run/train_sac_maze.py \
    --seed 0 \
    --n_epochs 2000 \
    --use_gpu 1
```

### With METRA Representations:
```bash
python run/train_sac_maze.py \
    --seed 0 \
    --n_epochs 2000 \
    --use_gpu 1 \
    --use_metra_rep 1 \
    --metra_encoder_path /home/mb6458/contrastive-successor-features/exp/metra_maze/sd003_s_2937990.0.1765675459_maze_metra/traj_encoder2000.pt
```

### With METRA + Noise Dimension:
```bash
python run/train_sac_maze.py \
    --seed 0 \
    --n_epochs 2000 \
    --use_gpu 1 \
    --use_metra_rep 1 \
    --metra_encoder_path /path/to/traj_encoder.pt \
    --maze_add_noise_dim 1 \
    --maze_noise_std 20.0
```

## Important Notes

1. **Encoder is frozen**: The METRA encoder parameters are not updated during SAC training
2. **Dimension matching**: The encoder input dimension must match the environment observation dimension
3. **Device handling**: Encoder is automatically moved to the correct device (CPU/GPU)
4. **No gradients through encoder**: Observations are encoded with `torch.no_grad()` for efficiency

## Benefits

Training on φ(s) instead of s:
- Leverages pretrained METRA representations that capture task-relevant structure
- Can learn downstream policies faster with structured representations
- Separates representation learning from policy optimization
- Allows comparing different representation learning methods (METRA, DIAYN, etc.)

## File Structure

Modified files:
- `run/train_sac_maze.py`: Main training script with METRA support

Key code sections:
- Lines ~128-134: Command-line arguments
- Lines ~194-239: Loading and setting up encoder
- Lines ~270-290: Policy/Q-function with phi_dim
- Lines ~346-390: Custom SACWithMetraEncoding class
