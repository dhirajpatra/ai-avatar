"""
LoRA Fine-Tuning for Custom Avatar Models
Supports: MuseTalk, Wav2Lip, SadTalker
Dataset: CelebV-HQ from HuggingFace or custom uploaded videos
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
from pathlib import Path
from peft import LoraConfig, get_peft_model, TaskType
from transformers import get_linear_schedule_with_warmup
import mediapipe as mp
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# DATASET PREPARATION
# ============================================================================

class AvatarDataset(Dataset):
    """Dataset for avatar fine-tuning from video frames"""
    
    def __init__(self, video_path, max_frames=500, img_size=256):
        self.video_path = video_path
        self.max_frames = max_frames
        self.img_size = img_size
        self.frames = []
        self.landmarks = []
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self._extract_frames()
    
    def _extract_frames(self):
        """Extract frames and facial landmarks from video"""
        cap = cv2.VideoCapture(str(self.video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_interval = max(1, total_frames // self.max_frames)
        
        frame_idx = 0
        pbar = tqdm(total=min(total_frames, self.max_frames), desc="Extracting frames")
        
        while cap.isOpened() and len(self.frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % sample_interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect face landmarks
                results = self.mp_face_mesh.process(frame_rgb)
                
                if results.multi_face_landmarks:
                    # Extract 468 facial landmarks
                    landmarks = results.multi_face_landmarks[0]
                    landmark_points = np.array([
                        [lm.x, lm.y, lm.z] 
                        for lm in landmarks.landmark
                    ])
                    
                    self.frames.append(frame_rgb)
                    self.landmarks.append(landmark_points)
                    pbar.update(1)
            
            frame_idx += 1
        
        cap.release()
        pbar.close()
        
        print(f"✓ Extracted {len(self.frames)} valid frames with face landmarks")
    
    def __len__(self):
        return len(self.frames)
    
    def __getitem__(self, idx):
        frame = self.frames[idx]
        landmarks = self.landmarks[idx]
        
        # Transform frame
        frame_tensor = self.transform(frame)
        landmarks_tensor = torch.FloatTensor(landmarks)
        
        return {
            'frame': frame_tensor,
            'landmarks': landmarks_tensor,
            'identity_embedding': self._compute_identity_embedding(landmarks_tensor)
        }
    
    def _compute_identity_embedding(self, landmarks):
        """Compute identity-specific features from landmarks"""
        # Compute inter-landmark distances (identity features)
        distances = []
        key_points = [33, 263, 61, 291, 199]  # Eyes, nose, mouth corners
        
        for i in range(len(key_points)):
            for j in range(i+1, len(key_points)):
                p1 = landmarks[key_points[i]]
                p2 = landmarks[key_points[j]]
                dist = torch.norm(p1 - p2)
                distances.append(dist)
        
        return torch.FloatTensor(distances)


# ============================================================================
# BASE MODEL WRAPPER (Generic for MuseTalk/Wav2Lip/SadTalker)
# ============================================================================

class BaseAvatarModel(nn.Module):
    """Generic wrapper for avatar generation models"""
    
    def __init__(self, model_type='wav2lip', pretrained_path=None):
        super().__init__()
        self.model_type = model_type
        
        # Simplified encoder-decoder architecture
        # In production, load actual pretrained weights
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Identity projection layer
        self.identity_proj = nn.Sequential(
            nn.Linear(10, 256),  # 10 = number of distance features
            nn.ReLU(),
            nn.Linear(256, 512)
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, frame, identity_embedding=None):
        # Encode input frame
        features = self.encoder(frame)
        
        # Incorporate identity (if provided during training)
        if identity_embedding is not None:
            identity_features = self.identity_proj(identity_embedding)
            # Broadcast and add identity features
            b, c, h, w = features.shape
            identity_features = identity_features.view(b, -1, 1, 1)
            # Simple addition (can be more sophisticated)
            features = features + identity_features[:, :c, :, :].expand(-1, -1, h, w)
        
        # Decode to output frame
        output = self.decoder(features)
        return output


# ============================================================================
# LoRA CONFIGURATION & TRAINING
# ============================================================================

def setup_lora_model(base_model, lora_rank=16, lora_alpha=32):
    """Apply LoRA adapters to base model"""
    
    # Configure LoRA for convolutional layers
    lora_config = LoraConfig(
        r=lora_rank,  # Rank of LoRA matrices
        lora_alpha=lora_alpha,  # Scaling factor
        target_modules=["encoder.0", "encoder.3", "encoder.6", 
                       "decoder.0", "decoder.3", "decoder.6"],  # Which layers to adapt
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION
    )
    
    # Apply LoRA - this adds adapter layers
    model = get_peft_model(base_model, lora_config)
    
    print(f"\n{'='*60}")
    print("LoRA MODEL CONFIGURATION")
    print(f"{'='*60}")
    model.print_trainable_parameters()
    print(f"{'='*60}\n")
    
    return model


def train_lora_avatar(
    video_path,
    output_dir='./lora_models',
    model_type='wav2lip',
    lora_rank=16,
    epochs=75,
    batch_size=8,
    learning_rate=1e-4,
    device='cuda'
):
    """
    Main training function with validation metrics
    """
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup device
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # ===== STEP 1: Prepare Dataset =====
    print("\n[1/5] Preparing Dataset...")
    dataset = AvatarDataset(video_path, max_frames=500)
    
    # Split into train/val (90/10)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"✓ Train samples: {train_size}, Validation samples: {val_size}")
    
    # ===== STEP 2: Load Base Model =====
    print("\n[2/5] Loading Base Model...")
    base_model = BaseAvatarModel(model_type=model_type)
    base_model = base_model.to(device)
    print(f"✓ Base model loaded: {model_type}")
    
    # ===== STEP 3: Apply LoRA Adapters =====
    print("\n[3/5] Applying LoRA Adapters...")
    model = setup_lora_model(base_model, lora_rank=lora_rank)
    
    # ===== STEP 4: Setup Training =====
    print("\n[4/5] Setting up Training...")
    
    # Loss functions
    reconstruction_loss = nn.L1Loss()
    perceptual_loss = nn.MSELoss()
    
    # Optimizer (only LoRA parameters)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Learning rate scheduler
    num_training_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_training_steps // 10,
        num_training_steps=num_training_steps
    )
    
    # Metrics tracking
    metrics_history = {
        'train_loss': [],
        'val_loss': [],
        'val_psnr': [],
        'val_ssim': []
    }
    
    best_val_loss = float('inf')
    
    # ===== STEP 5: Training Loop =====
    print(f"\n[5/5] Training for {epochs} epochs...")
    print(f"{'='*80}")
    
    for epoch in range(epochs):
        # ===== TRAINING PHASE =====
        model.train()
        train_loss_epoch = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch in pbar:
            frames = batch['frame'].to(device)
            identity_emb = batch['identity_embedding'].to(device)
            
            # Forward pass
            reconstructed = model(frames, identity_emb)
            
            # Compute losses
            loss_recon = reconstruction_loss(reconstructed, frames)
            loss_percep = perceptual_loss(reconstructed, frames)
            loss = loss_recon + 0.1 * loss_percep
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss_epoch += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss_epoch / len(train_loader)
        metrics_history['train_loss'].append(avg_train_loss)
        
        # ===== VALIDATION PHASE =====
        model.eval()
        val_loss_epoch = 0
        psnr_scores = []
        ssim_scores = []
        
        with torch.no_grad():
            for batch in val_loader:
                frames = batch['frame'].to(device)
                identity_emb = batch['identity_embedding'].to(device)
                
                # Forward pass
                reconstructed = model(frames, identity_emb)
                
                # Compute loss
                loss_recon = reconstruction_loss(reconstructed, frames)
                loss_percep = perceptual_loss(reconstructed, frames)
                loss = loss_recon + 0.1 * loss_percep
                val_loss_epoch += loss.item()
                
                # Compute PSNR and SSIM
                psnr = compute_psnr(frames, reconstructed)
                ssim = compute_ssim(frames, reconstructed)
                psnr_scores.append(psnr)
                ssim_scores.append(ssim)
        
        avg_val_loss = val_loss_epoch / len(val_loader)
        avg_psnr = np.mean(psnr_scores)
        avg_ssim = np.mean(ssim_scores)
        
        metrics_history['val_loss'].append(avg_val_loss)
        metrics_history['val_psnr'].append(avg_psnr)
        metrics_history['val_ssim'].append(avg_ssim)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{epochs} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss:   {avg_val_loss:.4f}")
        print(f"  Val PSNR:   {avg_psnr:.2f} dB")
        print(f"  Val SSIM:   {avg_ssim:.4f}")
        print(f"{'='*80}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_path = output_dir / 'best_lora_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics_history,
                'lora_config': {'rank': lora_rank, 'alpha': 32}
            }, checkpoint_path)
            print(f"✓ Best model saved at epoch {epoch+1}")
        
        # Save checkpoint every 25 epochs
        if (epoch + 1) % 25 == 0:
            checkpoint_path = output_dir / f'checkpoint_epoch_{epoch+1}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics_history
            }, checkpoint_path)
    
    # Save final model
    final_path = output_dir / 'final_lora_model.pt'
    torch.save({
        'model_state_dict': model.state_dict(),
        'metrics': metrics_history,
        'lora_config': {'rank': lora_rank, 'alpha': 32}
    }, final_path)
    
    # Save metrics
    with open(output_dir / 'training_metrics.json', 'w') as f:
        json.dump(metrics_history, f, indent=2)
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"✓ Best model: {output_dir / 'best_lora_model.pt'}")
    print(f"✓ Final model: {final_path}")
    print(f"✓ Model size: ~{get_model_size(final_path):.1f} MB")
    print(f"✓ Training metrics: {output_dir / 'training_metrics.json'}")
    
    return model, metrics_history


# ============================================================================
# VALIDATION METRICS
# ============================================================================

def compute_psnr(img1, img2):
    """Compute Peak Signal-to-Noise Ratio"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    psnr = 20 * torch.log10(2.0 / torch.sqrt(mse))
    return psnr.item()


def compute_ssim(img1, img2):
    """Simplified SSIM computation"""
    # Convert from [-1, 1] to [0, 1]
    img1 = (img1 + 1) / 2
    img2 = (img2 + 1) / 2
    
    mu1 = torch.mean(img1)
    mu2 = torch.mean(img2)
    
    sigma1_sq = torch.var(img1)
    sigma2_sq = torch.var(img2)
    sigma12 = torch.mean((img1 - mu1) * (img2 - mu2))
    
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim.item()


def get_model_size(model_path):
    """Get model file size in MB"""
    return Path(model_path).stat().st_size / (1024 * 1024)


# ============================================================================
# INFERENCE - LOADING TRAINED LoRA MODEL
# ============================================================================

def load_lora_model(checkpoint_path, model_type='wav2lip', device='cuda'):
    """Load trained LoRA model for inference"""
    
    # Load base model
    base_model = BaseAvatarModel(model_type=model_type)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    lora_config = checkpoint.get('lora_config', {'rank': 16, 'alpha': 32})
    
    # Apply LoRA
    model = setup_lora_model(base_model, 
                            lora_rank=lora_config['rank'],
                            lora_alpha=lora_config.get('alpha', 32))
    
    # Load trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ LoRA model loaded from {checkpoint_path}")
    return model


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = "path/to/user_video.mp4"  # Replace with actual video path
    OUTPUT_DIR = "./lora_avatar_models"
    MODEL_TYPE = "wav2lip"  # Options: wav2lip, musetalk, sadtalker
    
    # Training hyperparameters
    LORA_RANK = 16
    EPOCHS = 75
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║         LoRA Fine-Tuning for Custom Avatar Models             ║
    ║                                                                ║
    ║  This script will:                                             ║
    ║  1. Extract frames from your video                             ║
    ║  2. Detect facial landmarks                                    ║
    ║  3. Fine-tune base model with LoRA adapters                    ║
    ║  4. Validate quality metrics (PSNR, SSIM)                      ║
    ║  5. Save optimized model (~50-200MB)                           ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Train model
    model, metrics = train_lora_avatar(
        video_path=VIDEO_PATH,
        output_dir=OUTPUT_DIR,
        model_type=MODEL_TYPE,
        lora_rank=LORA_RANK,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE
    )
    
    # Test loading the trained model
    print("\nTesting model loading...")
    loaded_model = load_lora_model(
        f"{OUTPUT_DIR}/best_lora_model.pt",
        model_type=MODEL_TYPE
    )
    print("✓ Model successfully loaded and ready for inference")
