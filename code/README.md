Great catch! You need **Step 4: Template Generation** code. This creates pre-rendered expression templates from the trained LoRA model for fast real-time blending.---

# HOW TO RUN STEP 4 - TEMPLATE GENERATION

## STEP 1: Prerequisites (Already Installed)

```bash
# These should already be installed from Step 3
pip install torch torchvision opencv-python mediapipe numpy tqdm
```

## STEP 2: Ensure You Have Completed Step 3

```bash
# You should have these files from Step 3:
ls -lh ./lora_models/
# Expected: best_lora_model.pt (your trained model)

ls -lh ./data/
# Expected: user_video.mp4 (original customer video)
```

## STEP 3: Configure Template Generation

```python
# Edit configuration in the script:

LORA_MODEL_PATH = "./lora_models/best_lora_model.pt"  # From Step 3
REFERENCE_VIDEO = "./data/user_video.mp4"              # Original video
OUTPUT_DIR = "./avatar_templates"                      # Where to save
MODEL_TYPE = "wav2lip"                                 # Same as Step 3
```

## STEP 4: Run Template Generation

```bash
python template_generation.py

# Expected output:
# ╔════════════════════════════════════════════════════════════════╗
# ║              TEMPLATE GENERATION - STEP 4                      ║
# ║  Pre-rendering expression templates for real-time blending     ║
# ╚════════════════════════════════════════════════════════════════╝
#
# [1/5] Loading trained LoRA model...
# ✓ Model loaded from ./lora_models/best_lora_model.pt
#
# [2/5] Extracting base frame from reference video...
# Extracting frames: 100%|████████| 50/50
# ✓ Base frame extracted (frame 25)
#
# [3/5] Initializing landmark manipulator...
# ✓ Landmark manipulator ready
#
# [4/5] Generating 27 expression templates...
# Generating templates: 100%|████| 27/27
# ✓ Generated 27 templates
#
# [5/5] Saving metadata and creating template index...
# ✓ Metadata saved to ./avatar_templates/templates_metadata.json
# ✓ Template index saved to ./avatar_templates/template_index.json
#
# ======================================================================
# TEMPLATE GENERATION COMPLETE
# ======================================================================
# ✓ Templates generated: 27
# ✓ Total size: 2.8 MB
# ✓ Output directory: ./avatar_templates
# ✓ Ready for real-time blending
```

## STEP 5: Verify Generated Templates

```bash
# Check generated files
ls -lh ./avatar_templates/

# Expected files (27 templates + metadata):
# neutral.png                    (~100 KB)
# smile_slight.png              (~100 KB)
# smile_medium.png              (~100 KB)
# smile_wide.png                (~100 KB)
# mouth_a.png                   (~100 KB)
# mouth_e.png                   (~100 KB)
# mouth_i.png                   (~100 KB)
# mouth_o.png                   (~100 KB)
# mouth_u.png                   (~100 KB)
# mouth_m.png                   (~100 KB)
# mouth_f.png                   (~100 KB)
# mouth_p.png                   (~100 KB)
# mouth_th.png                  (~100 KB)
# mouth_l.png                   (~100 KB)
# eyes_open.png                 (~100 KB)
# eyes_half_closed.png          (~100 KB)
# eyes_closed.png               (~100 KB)
# blink.png                     (~100 KB)
# head_straight.png             (~100 KB)
# head_left.png                 (~100 KB)
# head_right.png                (~100 KB)
# head_up.png                   (~100 KB)
# head_down.png                 (~100 KB)
# talking_neutral.png           (~100 KB)
# talking_happy.png             (~100 KB)
# surprised.png                 (~100 KB)
# thinking.png                  (~100 KB)
# base_frame.png                (~100 KB)
# templates_metadata.json       (~15 KB)
# template_index.json           (~2 KB)
# blended_example.png           (~100 KB)
#
# Total: ~2-3 MB for all templates
```

## STEP 6: Test Template Loading

```python
from template_generation import TemplateCache

# Load all templates into memory (fast!)
cache = TemplateCache('./avatar_templates')
# Output: Loading 27 templates...
#         ✓ Loaded 27 templates (2.8 MB)

# Get single template
neutral_frame = cache.get_template('neutral')
print(neutral_frame.shape)  # (256, 256, 3)

# Blend multiple templates (real-time blending)
blended = cache.blend_templates({
    'neutral': 0.6,
    'smile_medium': 0.3,
    'mouth_a': 0.1
})
# This creates smooth transitions between expressions!
```

## WHAT EACH TEMPLATE CONTAINS

```
Template Categories (27 total):

1. NEUTRAL BASELINE (1)
   - neutral.png → Starting point for all blends

2. SMILE VARIATIONS (3)
   - smile_slight.png   → Subtle smile
   - smile_medium.png   → Normal smile
   - smile_wide.png     → Big smile

3. PHONEME MOUTH SHAPES (10) - For lip sync
   - mouth_a.png   → "ah" sound (father)
   - mouth_e.png   → "eh" sound (bed)
   - mouth_i.png   → "ee" sound (meet)
   - mouth_o.png   → "oh" sound (go)
   - mouth_u.png   → "oo" sound (boot)
   - mouth_m.png   → "m" sound (mouth closed)
   - mouth_f.png   → "f" sound (lip bite)
   - mouth_p.png   → "p" sound (pop)
   - mouth_th.png  → "th" sound (think)
   - mouth_l.png   → "l" sound (love)

4. EYE VARIATIONS (4)
   - eyes_open.png         → Fully open
   - eyes_half_closed.png  → Sleepy/relaxed
   - eyes_closed.png       → Closed
   - blink.png            → Mid-blink

5. HEAD POSES (5)
   - head_straight.png → Facing forward
   - head_left.png     → Turned left 15°
   - head_right.png    → Turned right 15°
   - head_up.png       → Looking up 10°
   - head_down.png     → Looking down 10°

6. COMBINED EXPRESSIONS (4)
   - talking_neutral.png → Speaking (neutral)
   - talking_happy.png   → Speaking (happy)
   - surprised.png       → Surprised expression
   - thinking.png        → Thoughtful expression
```

## TIMING

- **Template Generation Time**: 2-5 minutes (one-time process)
- **Template Loading Time**: <100ms (loads all 27 into RAM)
- **Single Template Retrieval**: <1ms (from RAM)
- **Template Blending**: <5ms (real-time capable)

## HOW TEMPLATES ARE USED IN REAL-TIME

```python
# During real-time inference (Step 5):

# 1. Audio comes in → extract phoneme "ah"
phoneme = detect_phoneme(audio_chunk)  # Returns 'mouth_a'

# 2. Get corresponding template (instant!)
template = cache.get_template(phoneme)

# 3. Optional: Blend with other expressions
if user_is_smiling:
    blended = cache.blend_templates({
        phoneme: 0.7,        # 70% phoneme
        'smile_medium': 0.3  # 30% smile
    })
else:
    blended = template

# 4. Stream to browser (lightweight!)
# Total time: <10ms per frame
```

## STORAGE PER CUSTOMER

```
After Steps 3 & 4, each customer has:

./models/customer1/
  ├── best_lora_model.pt           (~100 MB)  ← LoRA weights
  └── templates/
      ├── [27 template images]      (~2.8 MB)  ← Pre-rendered
      ├── templates_metadata.json   (~15 KB)
      └── template_index.json       (~2 KB)

Total per customer: ~103 MB
```

## NEXT STEPS

✅ Step 3 Complete: LoRA model trained  
✅ Step 4 Complete: Templates generated  
🔜 Step 5: Real-time inference with template blending

The templates are now ready to be cached in browser memory (IndexedDB) for ultra-fast real-time rendering! 🚀