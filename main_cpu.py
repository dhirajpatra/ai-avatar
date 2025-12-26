from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image
import torch

model_id = "stabilityai/stable-video-diffusion-img2vid-xt"

# 1. Load pipeline for CPU
pipe = StableVideoDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32,  # CPU
)
pipe = pipe.to("cpu")

# 2. Load base image
init_image = Image.open("base.png").convert("RGB")

# 3. Generate frames
out = pipe(
    init_image,
    num_frames=14,
    decode_chunk_size=4,
    motion_bucket_id=127,
    noise_aug_strength=0.1,
)

# out.frames is List[List[PIL.Image]] when batch_size > 0
all_frames = out.frames  # shape: [batch, num_frames]
frames = all_frames[0]  # take first (and only) batch

# 4. Save numbered PNGs
for i, frame in enumerate(frames):
    frame.save(f"frame_{i:03d}.png")

# 5. Export to video (uses simple ffmpeg-like writer under the hood)
# Use system ffmpeg
import subprocess

subprocess.run(
    [
        "ffmpeg",
        "-y",
        "-framerate",
        "10",
        "-i",
        "frame_%03d.png",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "output.mp4",
    ],
    check=True,
)
print("✅ Video saved via ffmpeg: output.mp4")
