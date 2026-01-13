# LoRA Fine-Tuning for Avatar Models - Complete Implementation---

# HOW TO RUN - STEP BY STEP

## PREREQUISITES

```bash
# 1. Install required packages
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers peft accelerate
pip install opencv-python mediapipe
pip install numpy pillow tqdm
pip install datasets  # For HuggingFace datasets
```

## STEP 1: PREPARE YOUR VIDEO

```bash
# Option A: Use your own video
# Place video at: ./data/user_video.mp4
# Requirements: 2-5 minutes, good lighting, front-facing, clear face

# Option B: Download sample from HuggingFace
pip install huggingface_hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='CVPR/CelebV-HQ',
    filename='sample_video.mp4',
    local_dir='./data'
)
"
```

## STEP 2: CONFIGURE TRAINING

```python
# Edit the configuration in the script or create config.py:

VIDEO_PATH = "./data/user_video.mp4"  # Your video path
OUTPUT_DIR = "./lora_models"          # Where to save models
MODEL_TYPE = "wav2lip"                # Base model type
LORA_RANK = 16                        # LoRA rank (16 recommended)
EPOCHS = 75                           # Training epochs (50-100)
BATCH_SIZE = 8                        # Adjust based on GPU memory
LEARNING_RATE = 1e-4                  # Learning rate
```

## STEP 3: RUN TRAINING

```bash
# Run the training script
python lora_avatar_finetuning.py

# Expected output:
# [1/5] Preparing Dataset...
# Extracting frames: 100%|████████| 500/500
# ✓ Extracted 487 valid frames with face landmarks
# ✓ Train samples: 438, Validation samples: 49
#
# [2/5] Loading Base Model...
# ✓ Base model loaded: wav2lip
#
# [3/5] Applying LoRA Adapters...
# trainable params: 1,024,000 || all params: 45,678,000 || trainable%: 2.24
#
# [4/5] Setting up Training...
# [5/5] Training for 75 epochs...
# Epoch 1/75 [Train]: 100%|████| loss: 0.0234
# Epoch 1/75 Summary:
#   Train Loss: 0.0234
#   Val Loss:   0.0198
#   Val PSNR:   32.45 dB
#   Val SSIM:   0.8756
# ✓ Best model saved at epoch 1
```

## STEP 4: MONITOR TRAINING

Training outputs real-time metrics:
- **Train Loss**: Should decrease steadily
- **Val Loss**: Should decrease (if increases = overfitting)
- **PSNR**: Higher is better (>30 dB = good quality)
- **SSIM**: Closer to 1.0 = better similarity (>0.85 = good)

Training time: **30-90 minutes** on NVIDIA RTX 3090/4090

## STEP 5: VERIFY OUTPUT

```bash
# Check generated files
ls -lh ./lora_models/

# Expected files:
# best_lora_model.pt         (~50-200 MB)  ← Use this for inference
# final_lora_model.pt        (~50-200 MB)
# checkpoint_epoch_25.pt     (~50-200 MB)
# checkpoint_epoch_50.pt     (~50-200 MB)
# checkpoint_epoch_75.pt     (~50-200 MB)
# training_metrics.json      (Metrics history)
```

## STEP 6: LOAD TRAINED MODEL FOR INFERENCE

```python
from lora_avatar_finetuning import load_lora_model
import torch

# Load trained model
model = load_lora_model(
    checkpoint_path='./lora_models/best_lora_model.pt',
    model_type='wav2lip',
    device='cuda'
)

# Run inference
with torch.no_grad():
    # input_frame: [batch, 3, 256, 256]
    # identity_emb: [batch, 10] (from dataset)
    output = model(input_frame, identity_emb)
    
# Output shape: [batch, 3, 256, 256]
# Ready for lip-sync generation
```

## TROUBLESHOOTING

### GPU Out of Memory
```python
# Reduce batch size
BATCH_SIZE = 4  # or 2
```

### Poor Quality Results
```python
# Increase epochs
EPOCHS = 100

# Increase LoRA rank
LORA_RANK = 32

# Use higher quality video (better lighting, more expressions)
```

### Training Too Slow
```python
# Reduce max frames
dataset = AvatarDataset(video_path, max_frames=300)

# Use mixed precision training
# Add to train_lora_avatar():
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

# In training loop:
with autocast():
    output = model(frames, identity_emb)
    loss = compute_loss(output, frames)
scaler.scale(loss).backward()
```

## VALIDATION METRICS GUIDE

- **PSNR (Peak Signal-to-Noise Ratio)**
  - <25 dB: Poor quality
  - 25-30 dB: Acceptable
  - 30-35 dB: Good
  - >35 dB: Excellent

- **SSIM (Structural Similarity Index)**
  - <0.7: Poor
  - 0.7-0.85: Acceptable
  - 0.85-0.95: Good
  - >0.95: Excellent

## ESTIMATED TRAINING TIME

- **RTX 3090/4090**: 30-60 minutes
- **A100**: 20-40 minutes
- **RTX 3060**: 90-120 minutes
- **CPU only**: Not recommended (12+ hours)

## NEXT STEPS

After training completes:
1. Model saved to `./lora_models/best_lora_model.pt`
2. Model size: 50-200 MB (vs 5GB full model)
3. Ready for integration with real-time inference pipeline
4. Can be loaded instantly (<100ms) during inference

Yes, **exactly**! The dataset is **ONE customer video** (2-5 minutes).

Here's how it works:

## Single Video → Training Dataset

```python
# INPUT: One customer video
VIDEO_PATH = "./customer_john_doe.mp4"  # 2-5 minute video

# The script automatically:
# 1. Extracts ~500 frames from this ONE video
# 2. Detects face in each frame
# 3. Extracts 468 facial landmarks per frame
# 4. Creates training dataset from these frames

# RESULT: 500 training samples from ONE video
# - Train set: ~450 frames (90%)
# - Validation set: ~50 frames (10%)
```

## Why This Works

Each video frame provides:
- **Different expressions** (talking, smiling, neutral)
- **Different mouth shapes** (various phonemes)
- **Different head poses** (slight rotations)
- **Consistent identity** (same person's face)

The LoRA model learns:
- ✅ **Identity features** (this specific person's face structure)
- ✅ **Facial geometry** (unique proportions, features)
- ✅ **Expression patterns** (how this person's face moves)

## Video Requirements

```
✅ GOOD VIDEO:
- Duration: 2-5 minutes
- Person talking/moving naturally
- Multiple expressions (smiling, serious, surprised)
- Good lighting
- Clear front-facing view
- Minimal background movement

❌ POOR VIDEO:
- Too short (<1 minute = not enough variation)
- Static photo (no motion data)
- Side profile only
- Dark/blurry
- Multiple people in frame
```

## The Training Process

```
ONE customer video (3 mins)
         ↓
Extract 500 frames with faces
         ↓
Each frame = one training sample
         ↓
Train LoRA to learn THIS person's face
         ↓
Save custom model (~100MB)
         ↓
Use for all future interactions with this customer
```

## Per-Customer Workflow

```python
# Customer 1 uploads video
train_lora_avatar("customer1_video.mp4", output_dir="./models/customer1")
# → Creates: ./models/customer1/best_lora_model.pt

# Customer 2 uploads video  
train_lora_avatar("customer2_video.mp4", output_dir="./models/customer2")
# → Creates: ./models/customer2/best_lora_model.pt

# Customer 3 uploads video
train_lora_avatar("customer3_video.mp4", output_dir="./models/customer3")
# → Creates: ./models/customer3/best_lora_model.pt

# Each customer gets their own personalized avatar model
```

**So yes, one video per customer = one custom avatar model!** 🎯

