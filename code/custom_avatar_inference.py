# Create: custom_avatar_inference.py

import torch
import numpy as np
from pathlib import Path


class CustomAvatarInference:
    """
    Modified inference pipeline for Model 2 with custom avatars
    """

    def __init__(self, model2_path, custom_avatar_dir):
        # Load Model 2
        self.model = self._load_model2(model2_path)

        # Load custom avatar data
        self.avatar_data = self._load_avatar_data(custom_avatar_dir)

        # Prepare avatar for inference
        self._prepare_avatar()

    def _load_model2(self, path):
        """Load your Model 2"""
        # Replace with your actual Model 2 loading code
        from your_model2_package import YourModel2

        model = YourModel2()
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        model.cuda()

        return model

    def _load_avatar_data(self, avatar_dir):
        """Load preprocessed avatar data"""
        avatar_path = Path(avatar_dir)

        data = {
            "reference_frame": cv2.imread(str(avatar_path / "reference.jpg")),
            "identity_features": np.load(str(avatar_path / "identity_features.npy")),
            "reference_encoding": np.load(str(avatar_path / "reference_encoding.npy")),
        }

        # Load motion basis if exists
        motion_basis_path = avatar_path / "motion_basis.npy"
        if motion_basis_path.exists():
            data["motion_basis"] = np.load(str(motion_basis_path))

        return data

    def _prepare_avatar(self):
        """
        Inject custom avatar into Model 2
        This is the KEY modification
        """

        # Convert to tensors
        self.reference_tensor = torch.from_numpy(
            self.avatar_data["reference_encoding"]
        ).cuda()

        self.identity_tensor = torch.from_numpy(
            self.avatar_data["identity_features"]
        ).cuda()

        # CRITICAL: Inject into model's reference system
        # This varies by model, but generally:

        if hasattr(self.model, "set_reference"):
            # If model has a set_reference method
            self.model.set_reference(self.reference_tensor)

        elif hasattr(self.model, "reference_encoder"):
            # If we need to encode on the fly
            with torch.no_grad():
                ref_img = self._preprocess_reference()
                self.model.reference_features = self.model.reference_encoder(ref_img)

        else:
            # Manual injection into model layers
            self._inject_reference_into_layers()

    def _inject_reference_into_layers(self):
        """
        Manually inject reference features into model layers
        This is model-specific - you'll need to identify which layers
        """

        # Example for MuseTalk-style architecture
        if hasattr(self.model, "audio_encoder"):
            # Inject identity into audio processing
            self.model.audio_encoder.identity_features = self.identity_tensor

        if hasattr(self.model, "decoder"):
            # Inject reference into decoder
            self.model.decoder.reference_features = self.reference_tensor

    def generate_frame(self, audio_chunk):
        """
        Generate avatar frame from audio
        This is your main inference method
        """

        # Preprocess audio
        audio_features = self._extract_audio_features(audio_chunk)

        # Generate frame with custom avatar
        with torch.no_grad():
            # Model 2 inference with injected avatar
            output = self.model(
                audio=audio_features,
                reference=self.reference_tensor,  # Your custom avatar!
                identity=self.identity_tensor,
            )

        # Post-process
        frame = self._postprocess_output(output)

        return frame

    def generate_video_from_audio(self, audio_path, output_path):
        """
        Generate full video from audio file
        """
        import librosa

        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)

        # Process in chunks
        chunk_size = 1600  # 0.1 seconds at 16kHz
        frames = []

        for i in range(0, len(audio), chunk_size):
            chunk = audio[i : i + chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)))

            frame = self.generate_frame(chunk)
            frames.append(frame)

        # Save video
        self._save_video(frames, output_path, fps=25)

    def _extract_audio_features(self, audio_chunk):
        """Extract features from audio chunk"""
        # Your audio feature extraction
        # (mel spectrogram, HuBERT features, etc.)
        pass

    def _postprocess_output(self, model_output):
        """Convert model output to displayable frame"""
        # Convert tensor to numpy
        frame = model_output.cpu().numpy()
        frame = (frame * 255).astype(np.uint8)
        return frame

    def _save_video(self, frames, output_path, fps=25):
        """Save frames as video"""
        import cv2

        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for frame in frames:
            out.write(frame)

        out.release()


# Usage
inference = CustomAvatarInference(
    model2_path="path/to/model2.pth", custom_avatar_dir="./custom_avatars/user123"
)

# Generate from audio
inference.generate_video_from_audio(
    audio_path="response_audio.wav", output_path="custom_avatar_output.mp4"
)


# Modify your existing inference server


class AvatarServer:
    def __init__(self):
        self.model2_path = "path/to/model2.pth"
        self.active_avatars = {}  # Cache loaded avatars

    async def handle_user_request(self, user_id, audio_input):
        """
        Your existing pipeline with custom avatar
        """

        # 1. Check if custom avatar exists
        avatar_dir = f"./custom_avatars/{user_id}"

        if not Path(avatar_dir).exists():
            # Use default avatar
            avatar_dir = "./default_avatar"

        # 2. Load avatar (cache it)
        if user_id not in self.active_avatars:
            self.active_avatars[user_id] = CustomAvatarInference(
                model2_path=self.model2_path, custom_avatar_dir=avatar_dir
            )

        avatar_inference = self.active_avatars[user_id]

        # 3. Your existing RAG/LLM processing
        text_response = await self.rag_llm.process(audio_input)

        # 4. TTS
        audio_response = await self.tts.synthesize(text_response)

        # 5. Generate avatar video with CUSTOM avatar
        video_frames = avatar_inference.generate_video_from_audio(audio_response)

        # 6. Stream to user
        return video_frames

    # Increase identity feature weight in model


def _inject_reference_into_layers(self):
    # Increase identity influence
    self.model.identity_weight = 1.5  # Default is usually 1.0


# Reduce frame sampling
def _extract_frames(self, path, is_video):
    # Sample every 10th frame instead of 5th
    if frame_count % 10 == 0:  # Changed from 5
        frames.append(frame)


# Use higher resolution reference
def _preprocess_image_for_model(self, image):
    resized = cv2.resize(image, (512, 512))  # Changed from 256
