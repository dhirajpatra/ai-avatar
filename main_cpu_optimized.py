from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image
import torch

model_id = "stabilityai/stable-video-diffusion-img2vid-xt"

pipe = StableVideoDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    variant="fp16",  # lighter weights
    low_cpu_mem_usage=True,
)

pipe = pipe.to("cpu")

# CRITICAL SPEEDUP: enable all memory/speed optimizations
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()
pipe.enable_attention_slicing("max")
pipe.enable_model_cpu_offload()  # sequential loading

# Load image
init_image = Image.open("base.png").convert("RGB").resize((512, 512))

# FAST SETTINGS (5-15 min expected)
out = pipe(
    init_image,
    num_frames=8,  # ↓ from 14
    num_inference_steps=15,  # ↓ from default ~25
    decode_chunk_size=2,  # ↓ smaller chunks
    motion_bucket_id=127,
    noise_aug_strength=0.1,
    generator=torch.Generator("cpu").manual_seed(42),  # reproducible
)

frames = out.frames[0]
export_to_video(frames, "output.mp4", fps=10)
print("Video saved!")
