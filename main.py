from diffusers import StableVideoDiffusionPipeline
import torch

pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)

pipe.enable_model_cpu_offload()
pipe.enable_vae_tiling()
pipe.enable_attention_slicing()

video_frames = pipe(
    "base.png",
    num_frames=80,
    num_inference_steps=28,
    motion_bucket_id=127,
    noise_aug_strength=0.02,
).frames

pipe.export_to_video(video_frames, "output.mp4", fps=8)
pipe.to("cuda")
print("Video saved as output.mp4")
