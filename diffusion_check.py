import torch, diffusers

print("Torch:", torch.__version__, "CUDA?", torch.cuda.is_available())
print("torch.compiler exists?", hasattr(torch, "compiler"))

from diffusers import StableVideoDiffusionPipeline

print("Pipeline imported OK")
