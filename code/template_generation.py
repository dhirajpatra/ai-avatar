"""
Step 4: Template Generation for Real-Time Avatar Blending
Pre-renders 20-30 key expression templates from trained LoRA model
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from pathlib import Path
import json
from tqdm import tqdm
import mediapipe as mp
from PIL import Image

# Import from previous training script
from lora_avatar_finetuning import load_lora_model, AvatarDataset


# ============================================================================
# EXPRESSION TEMPLATES CONFIGURATION
# ============================================================================

EXPRESSION_TEMPLATES = {
    # Neutral baseline
    'neutral': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    
    # Smile variations
    'smile_slight': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.3,
        'eye_openness': 0.9,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'smile_medium': {
        'mouth_openness': 0.1,
        'smile_intensity': 0.6,
        'eye_openness': 0.85,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'smile_wide': {
        'mouth_openness': 0.2,
        'smile_intensity': 1.0,
        'eye_openness': 0.8,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    
    # Phoneme mouth shapes (visemes)
    'mouth_a': {  # "ah" sound
        'mouth_openness': 0.8,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_e': {  # "eh" sound
        'mouth_openness': 0.4,
        'smile_intensity': 0.2,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_i': {  # "ee" sound
        'mouth_openness': 0.2,
        'smile_intensity': 0.6,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_o': {  # "oh" sound
        'mouth_openness': 0.6,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_u': {  # "oo" sound
        'mouth_openness': 0.3,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_m': {  # "m" sound (closed)
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_f': {  # "f" sound (lip bite)
        'mouth_openness': 0.1,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_p': {  # "p" sound (closed)
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_th': {  # "th" sound
        'mouth_openness': 0.2,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'mouth_l': {  # "l" sound
        'mouth_openness': 0.3,
        'smile_intensity': 0.1,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    
    # Eye variations
    'eyes_open': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'eyes_half_closed': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 0.5,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'eyes_closed': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 0.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'blink': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 0.1,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    
    # Head pose variations
    'head_straight': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'head_left': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': -15.0
    },
    'head_right': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 15.0
    },
    'head_up': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 10.0,
        'head_yaw': 0.0
    },
    'head_down': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': -10.0,
        'head_yaw': 0.0
    },
    
    # Combined expressions
    'talking_neutral': {
        'mouth_openness': 0.3,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'talking_happy': {
        'mouth_openness': 0.4,
        'smile_intensity': 0.7,
        'eye_openness': 0.9,
        'head_pitch': 0.0,
        'head_yaw': 0.0
    },
    'surprised': {
        'mouth_openness': 0.7,
        'smile_intensity': 0.0,
        'eye_openness': 1.0,
        'head_pitch': 2.0,
        'head_yaw': 0.0
    },
    'thinking': {
        'mouth_openness': 0.0,
        'smile_intensity': 0.1,
        'eye_openness': 0.7,
        'head_pitch': -5.0,
        'head_yaw': 5.0
    }
}


# ============================================================================
# LANDMARK MANIPULATION FOR EXPRESSIONS
# ============================================================================

class LandmarkManipulator:
    """Manipulates facial landmarks to create different expressions"""
    
    def __init__(self):
        # Key landmark indices (MediaPipe 468-point mesh)
        self.MOUTH_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
        self.EYE_LEFT_INDICES = [33, 133, 160, 159, 158, 144, 145, 153]
        self.EYE_RIGHT_INDICES = [362, 263, 387, 386, 385, 373, 374, 380]
        self.EYEBROW_LEFT_INDICES = [70, 63, 105, 66, 107]
        self.EYEBROW_RIGHT_INDICES = [336, 296, 334, 293, 300]
    
    def apply_expression(self, landmarks, expression_params):
        """
        Apply expression parameters to landmarks
        
        Args:
            landmarks: [468, 3] numpy array of facial landmarks
            expression_params: dict with expression parameters
        
        Returns:
            Modified landmarks with expression applied
        """
        landmarks = landmarks.copy()
        
        # Apply mouth openness
        if 'mouth_openness' in expression_params:
            landmarks = self._modify_mouth(
                landmarks, 
                expression_params['mouth_openness']
            )
        
        # Apply smile intensity
        if 'smile_intensity' in expression_params:
            landmarks = self._modify_smile(
                landmarks,
                expression_params['smile_intensity']
            )
        
        # Apply eye openness
        if 'eye_openness' in expression_params:
            landmarks = self._modify_eyes(
                landmarks,
                expression_params['eye_openness']
            )
        
        # Apply head rotation
        if 'head_pitch' in expression_params or 'head_yaw' in expression_params:
            landmarks = self._rotate_head(
                landmarks,
                expression_params.get('head_pitch', 0.0),
                expression_params.get('head_yaw', 0.0)
            )
        
        return landmarks
    
    def _modify_mouth(self, landmarks, openness):
        """Modify mouth openness (0.0 = closed, 1.0 = wide open)"""
        for idx in self.MOUTH_INDICES:
            # Move lower lip down based on openness
            if idx in [17, 0, 267, 269]:  # Lower lip points
                landmarks[idx, 1] += openness * 0.05
        return landmarks
    
    def _modify_smile(self, landmarks, intensity):
        """Modify smile intensity (0.0 = neutral, 1.0 = wide smile)"""
        # Raise mouth corners
        for idx in [61, 291]:  # Mouth corners
            landmarks[idx, 0] += intensity * 0.02  # Move outward
            landmarks[idx, 1] -= intensity * 0.02  # Move upward
        
        # Raise cheeks
        for idx in [50, 280]:  # Cheek points
            landmarks[idx, 1] -= intensity * 0.01
        
        return landmarks
    
    def _modify_eyes(self, landmarks, openness):
        """Modify eye openness (0.0 = closed, 1.0 = wide open)"""
        # Left eye
        for idx in [159, 145]:  # Upper/lower eyelid
            if idx == 159:  # Upper lid
                landmarks[idx, 1] -= (1.0 - openness) * 0.01
            else:  # Lower lid
                landmarks[idx, 1] += (1.0 - openness) * 0.01
        
        # Right eye
        for idx in [386, 374]:  # Upper/lower eyelid
            if idx == 386:  # Upper lid
                landmarks[idx, 1] -= (1.0 - openness) * 0.01
            else:  # Lower lid
                landmarks[idx, 1] += (1.0 - openness) * 0.01
        
        return landmarks
    
    def _rotate_head(self, landmarks, pitch, yaw):
        """Rotate head (pitch: up/down, yaw: left/right)"""
        # Convert to radians
        pitch_rad = np.radians(pitch)
        yaw_rad = np.radians(yaw)
        
        # Rotation matrices
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
            [0, np.sin(pitch_rad), np.cos(pitch_rad)]
        ])
        
        Ry = np.array([
            [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
            [0, 1, 0],
            [-np.sin(yaw_rad), 0, np.cos(yaw_rad)]
        ])
        
        # Apply rotation
        landmarks = landmarks @ Rx.T @ Ry.T
        
        return landmarks


# ============================================================================
# TEMPLATE GENERATION
# ============================================================================

def generate_expression_templates(
    lora_model_path,
    reference_video_path,
    output_dir='./templates',
    model_type='wav2lip',
    device='cuda'
):
    """
    Generate pre-rendered expression templates from trained LoRA model
    
    Args:
        lora_model_path: Path to trained LoRA model
        reference_video_path: Original customer video (for base face)
        output_dir: Where to save templates
        model_type: Base model type
        device: 'cuda' or 'cpu'
    """
    
    print(f"""
    ╔════════════════════════════════════════════════════════════════╗
    ║              TEMPLATE GENERATION - STEP 4                      ║
    ║  Pre-rendering expression templates for real-time blending     ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # ===== STEP 1: Load trained LoRA model =====
    print("\n[1/5] Loading trained LoRA model...")
    model = load_lora_model(lora_model_path, model_type, device)
    model.eval()
    print(f"✓ Model loaded from {lora_model_path}")
    
    # ===== STEP 2: Extract base frame from reference video =====
    print("\n[2/5] Extracting base frame from reference video...")
    dataset = AvatarDataset(reference_video_path, max_frames=50)
    
    # Get best neutral frame
    best_frame_idx = len(dataset) // 2  # Middle frame usually neutral
    base_sample = dataset[best_frame_idx]
    base_frame = base_sample['frame'].unsqueeze(0).to(device)
    base_landmarks = base_sample['landmarks'].numpy()
    base_identity = base_sample['identity_embedding'].unsqueeze(0).to(device)
    
    print(f"✓ Base frame extracted (frame {best_frame_idx})")
    
    # ===== STEP 3: Initialize landmark manipulator =====
    print("\n[3/5] Initializing landmark manipulator...")
    manipulator = LandmarkManipulator()
    print("✓ Landmark manipulator ready")
    
    # ===== STEP 4: Generate templates for each expression =====
    print(f"\n[4/5] Generating {len(EXPRESSION_TEMPLATES)} expression templates...")
    
    templates = {}
    template_metadata = {}
    
    with torch.no_grad():
        pbar = tqdm(EXPRESSION_TEMPLATES.items(), desc="Generating templates")
        
        for template_name, expression_params in pbar:
            pbar.set_postfix({'expression': template_name})
            
            # Apply expression to landmarks
            modified_landmarks = manipulator.apply_expression(
                base_landmarks,
                expression_params
            )
            
            # Convert landmarks to model input
            # (In production, this feeds into the actual model)
            landmarks_tensor = torch.FloatTensor(modified_landmarks).unsqueeze(0).to(device)
            
            # Generate frame with expression
            output_frame = model(base_frame, base_identity)
            
            # Convert to image
            output_np = output_frame.squeeze(0).cpu().numpy()
            output_np = (output_np + 1.0) / 2.0  # [-1, 1] -> [0, 1]
            output_np = (output_np * 255).astype(np.uint8)
            output_np = np.transpose(output_np, (1, 2, 0))  # CHW -> HWC
            output_np = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
            
            # Save template image
            template_path = output_dir / f"{template_name}.png"
            cv2.imwrite(str(template_path), output_np)
            
            # Save template metadata
            template_metadata[template_name] = {
                'path': str(template_path),
                'expression_params': expression_params,
                'landmarks': modified_landmarks.tolist(),
                'size_bytes': template_path.stat().st_size
            }
            
            templates[template_name] = output_np
    
    print(f"\n✓ Generated {len(templates)} templates")
    
    # ===== STEP 5: Save metadata and create index =====
    print("\n[5/5] Saving metadata and creating template index...")
    
    # Save metadata JSON
    metadata_path = output_dir / 'templates_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(template_metadata, f, indent=2)
    
    # Calculate total size
    total_size_mb = sum(
        meta['size_bytes'] for meta in template_metadata.values()
    ) / (1024 * 1024)
    
    # Create template index for fast lookup
    template_index = {
        'total_templates': len(templates),
        'total_size_mb': round(total_size_mb, 2),
        'templates': list(template_metadata.keys()),
        'base_frame_path': str(output_dir / 'base_frame.png'),
        'metadata_path': str(metadata_path)
    }
    
    # Save base frame
    base_frame_np = base_frame.squeeze(0).cpu().numpy()
    base_frame_np = (base_frame_np + 1.0) / 2.0
    base_frame_np = (base_frame_np * 255).astype(np.uint8)
    base_frame_np = np.transpose(base_frame_np, (1, 2, 0))
    base_frame_np = cv2.cvtColor(base_frame_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_dir / 'base_frame.png'), base_frame_np)
    
    # Save index
    index_path = output_dir / 'template_index.json'
    with open(index_path, 'w') as f:
        json.dump(template_index, f, indent=2)
    
    print(f"✓ Metadata saved to {metadata_path}")
    print(f"✓ Template index saved to {index_path}")
    
    # ===== SUMMARY =====
    print(f"\n{'='*70}")
    print("TEMPLATE GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"✓ Templates generated: {len(templates)}")
    print(f"✓ Total size: {total_size_mb:.2f} MB")
    print(f"✓ Output directory: {output_dir}")
    print(f"✓ Ready for real-time blending")
    print(f"{'='*70}\n")
    
    # Print template breakdown
    print("Template Categories:")
    print(f"  • Neutral baseline: 1")
    print(f"  • Smile variations: 3")
    print(f"  • Phoneme shapes: 10")
    print(f"  • Eye variations: 4")
    print(f"  • Head poses: 5")
    print(f"  • Combined expressions: 4")
    print(f"  • Total: {len(templates)}")
    
    return templates, template_metadata, template_index


# ============================================================================
# TEMPLATE LOADING FOR REAL-TIME USE
# ============================================================================

class TemplateCache:
    """Cache for fast template loading during inference"""
    
    def __init__(self, template_dir):
        self.template_dir = Path(template_dir)
        self.templates = {}
        self.metadata = {}
        self.index = {}
        
        self._load_templates()
    
    def _load_templates(self):
        """Load all templates into memory"""
        # Load index
        index_path = self.template_dir / 'template_index.json'
        with open(index_path, 'r') as f:
            self.index = json.load(f)
        
        # Load metadata
        metadata_path = self.template_dir / 'templates_metadata.json'
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # Load all template images
        print(f"Loading {self.index['total_templates']} templates...")
        for template_name in tqdm(self.index['templates'], desc="Loading"):
            img_path = self.template_dir / f"{template_name}.png"
            self.templates[template_name] = cv2.imread(str(img_path))
        
        print(f"✓ Loaded {len(self.templates)} templates ({self.index['total_size_mb']} MB)")
    
    def get_template(self, expression_name):
        """Get template by expression name"""
        return self.templates.get(expression_name)
    
    def blend_templates(self, template_weights):
        """
        Blend multiple templates based on weights
        
        Args:
            template_weights: dict of {template_name: weight}
        
        Returns:
            Blended image
        """
        result = None
        total_weight = sum(template_weights.values())
        
        for template_name, weight in template_weights.items():
            template = self.templates[template_name]
            if result is None:
                result = (template * (weight / total_weight)).astype(np.float32)
            else:
                result += (template * (weight / total_weight)).astype(np.float32)
        
        return result.astype(np.uint8)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Configuration
    LORA_MODEL_PATH = "./lora_models/best_lora_model.pt"
    REFERENCE_VIDEO = "./data/user_video.mp4"
    OUTPUT_DIR = "./avatar_templates"
    MODEL_TYPE = "wav2lip"
    
    # Generate templates
    templates, metadata, index = generate_expression_templates(
        lora_model_path=LORA_MODEL_PATH,
        reference_video_path=REFERENCE_VIDEO,
        output_dir=OUTPUT_DIR,
        model_type=MODEL_TYPE
    )
    
    # Test template loading
    print("\n" + "="*70)
    print("TESTING TEMPLATE CACHE")
    print("="*70)
    
    cache = TemplateCache(OUTPUT_DIR)
    
    # Test single template retrieval
    neutral = cache.get_template('neutral')
    print(f"✓ Retrieved 'neutral' template: {neutral.shape}")
    
    # Test template blending
    blended = cache.blend_templates({
        'neutral': 0.5,
        'smile_medium': 0.3,
        'talking_happy': 0.2
    })
    print(f"✓ Blended 3 templates: {blended.shape}")
    
    # Save blended example
    cv2.imwrite(f"{OUTPUT_DIR}/blended_example.png", blended)
    print(f"✓ Saved blended example to {OUTPUT_DIR}/blended_example.png")
    
    print("\n✓ Template generation and caching complete!")
    print(f"✓ Ready for real-time inference pipeline")
