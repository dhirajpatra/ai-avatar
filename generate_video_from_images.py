from diffusers.utils import export_to_video
from PIL import Image
import glob
import os

def generate_video():
    # Find all frame files
    frame_files = sorted(glob.glob("frame_*.png"))

    if not frame_files:
        print("No frame_*.png files found.")
        return

    print(f"Found {len(frame_files)} frames: {frame_files}")

    # Load frames
    frames = [Image.open(f) for f in frame_files]

    # Export to video
    output_file = "test.mp4"
    # fps=10 is a reasonable default for a small number of frames
    export_to_video(frames, output_file, fps=10)
    print(f"✅ Video saved to {output_file}")

if __name__ == "__main__":
    generate_video()
