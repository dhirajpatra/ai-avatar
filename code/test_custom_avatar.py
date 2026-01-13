# Create: test_custom_avatar.py
from custom_avatar_inference import CustomAvatarInference
from custom_avatar_preprocessor import CustomAvatarPreprocessor
import numpy as np
import cv2
from pathlib import Path


def test_avatar_pipeline():
    """Test complete pipeline"""

    # 1. Test preprocessing
    print("Testing preprocessing...")
    preprocessor = CustomAvatarPreprocessor({})
    preprocessor.preprocess_avatar("test_video.mp4", "./test_avatar", is_video=True)
    assert Path("./test_avatar/reference.jpg").exists()

    # 2. Test inference
    print("Testing inference...")
    inference = CustomAvatarInference("path/to/model2.pth", "./test_avatar")

    # Generate test frame
    test_audio = np.random.randn(1600)
    frame = inference.generate_frame(test_audio)
    assert frame is not None

    # 3. Test quality
    print("Testing quality...")
    # Visual inspection needed here
    cv2.imwrite("test_output.jpg", frame)

    print("✅ All tests passed!")


if __name__ == "__main__":
    test_avatar_pipeline()
