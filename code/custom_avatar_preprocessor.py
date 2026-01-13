# Create: custom_avatar_preprocessor.py

import cv2
import torch
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image
import mediapipe as mp


class CustomAvatarPreprocessor:
    """
    Preprocess custom avatar for Model 2 compatibility
    Takes: Image or Video
    Outputs: Processed avatar data compatible with Model 2
    """

    def __init__(self, model2_config):
        self.config = model2_config

        # Face analysis
        self.face_app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

        # Mediapipe for landmarks
        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def preprocess_avatar(self, input_path, output_dir, is_video=True):
        """
        Main preprocessing pipeline

        Steps:
        1. Extract best frames/image
        2. Face detection and alignment
        3. Extract identity features
        4. Create reference templates
        5. Pre-compute avatar-specific embeddings
        6. Generate motion basis
        """

        print("Step 1: Extracting frames...")
        frames = self._extract_frames(input_path, is_video)

        print("Step 2: Selecting best reference frame...")
        reference_frame = self._select_best_frame(frames)

        print("Step 3: Face alignment...")
        aligned_face = self._align_face(reference_frame)

        print("Step 4: Extracting identity features...")
        identity_features = self._extract_identity(aligned_face)

        print("Step 5: Creating reference templates...")
        templates = self._create_templates(frames)

        print("Step 6: Pre-computing embeddings...")
        embeddings = self._precompute_embeddings(
            aligned_face, identity_features, templates
        )

        print("Step 7: Generating motion basis...")
        motion_basis = self._compute_motion_basis(frames)

        # Save everything
        self._save_processed_avatar(
            output_dir,
            {
                "reference_frame": aligned_face,
                "identity_features": identity_features,
                "templates": templates,
                "embeddings": embeddings,
                "motion_basis": motion_basis,
                "metadata": self._generate_metadata(input_path),
            },
        )

        print(f"✅ Avatar preprocessing complete! Saved to {output_dir}")
        return output_dir

    def _extract_frames(self, path, is_video):
        """Extract frames from video or process single image"""
        if not is_video:
            img = cv2.imread(path)
            return [img]

        cap = cv2.VideoCapture(path)
        frames = []

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Sample every 5th frame to save processing time
            if frame_count % 5 == 0:
                frames.append(frame)
            frame_count += 1

        cap.release()
        return frames

    def _select_best_frame(self, frames):
        """
        Select the best frame based on:
        - Face detection confidence
        - Face size
        - Image quality (sharpness, lighting)
        - Frontal pose
        """
        best_frame = None
        best_score = -1

        for frame in frames:
            # Detect face
            faces = self.face_app.get(frame)
            if len(faces) == 0:
                continue

            face = faces[0]

            # Calculate score
            score = self._calculate_frame_quality(frame, face)

            if score > best_score:
                best_score = score
                best_frame = frame

        return best_frame

    def _calculate_frame_quality(self, frame, face):
        """Score frame based on multiple factors"""
        score = 0

        # Face confidence
        score += face.det_score * 50

        # Face size (prefer larger faces)
        bbox = face.bbox
        face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        frame_area = frame.shape[0] * frame.shape[1]
        face_ratio = face_area / frame_area
        score += face_ratio * 30

        # Pose (prefer frontal)
        pose = face.pose
        if pose is not None:
            frontal_score = 1.0 - (abs(pose[0]) + abs(pose[1])) / 180.0
            score += frontal_score * 20

        return score

    def _align_face(self, frame):
        """Align face to standard position"""
        faces = self.face_app.get(frame)
        if len(faces) == 0:
            raise ValueError("No face detected in reference frame")

        face = faces[0]

        # Get alignment matrix
        aligned_face = self.face_app.align.get(frame, face)

        return aligned_face

    def _extract_identity(self, face_image):
        """
        Extract identity features using InsightFace
        These features represent WHO the person is
        """
        faces = self.face_app.get(face_image)
        if len(faces) == 0:
            raise ValueError("Cannot extract identity features")

        face = faces[0]

        # Extract embedding (512-dim vector)
        identity_embedding = face.embedding

        # Extract additional features
        identity_features = {
            "embedding": identity_embedding,
            "landmarks": face.landmark_2d_106,
            "age": face.age,
            "gender": face.gender,
            "bbox": face.bbox,
        }

        return identity_features

    def _create_templates(self, frames):
        """
        Create expression templates from video
        These will be used as references during inference
        """
        templates = {
            "neutral": None,
            "smile": None,
            "mouth_open": None,
            "expressions": [],
        }

        # Analyze all frames and categorize by expression
        for frame in frames:
            faces = self.face_app.get(frame)
            if len(faces) == 0:
                continue

            face = faces[0]

            # Detect expression type (simplified)
            # In production, use a proper expression classifier
            expression_type = self._classify_expression(face)

            if templates[expression_type] is None:
                templates[expression_type] = frame

            templates["expressions"].append(
                {
                    "frame": frame,
                    "type": expression_type,
                    "landmarks": face.landmark_2d_106,
                }
            )

        return templates

    def _classify_expression(self, face):
        """Classify facial expression (simplified)"""
        # In production, use a proper model
        # For now, use landmark distances as heuristic
        landmarks = face.landmark_2d_106

        # Mouth opening (distance between upper and lower lip)
        mouth_open = np.linalg.norm(landmarks[62] - landmarks[66])

        if mouth_open > 20:
            return "mouth_open"
        elif mouth_open > 10:
            return "smile"
        else:
            return "neutral"

    def _precompute_embeddings(self, reference_frame, identity_features, templates):
        """
        Pre-compute embeddings that Model 2 needs
        This is the KEY step for custom avatar support
        """

        embeddings = {}

        # 1. Reference image encoding
        # This tells Model 2 what the avatar looks like
        embeddings["reference_encoding"] = self._encode_reference_image(reference_frame)

        # 2. Identity conditioning
        # This ensures generated frames look like the same person
        embeddings["identity_conditioning"] = identity_features["embedding"]

        # 3. Expression basis
        # Pre-compute how this person's face moves
        embeddings["expression_basis"] = self._compute_expression_basis(
            templates["expressions"]
        )

        return embeddings

    def _encode_reference_image(self, image):
        """
        Encode reference image through Model 2's encoder
        This is what makes the avatar "custom"
        """

        # Load Model 2's reference encoder
        from your_model2_package import ReferenceEncoder

        encoder = ReferenceEncoder()
        encoder.load_state_dict(torch.load("path/to/model2/reference_encoder.pth"))
        encoder.eval()

        # Preprocess image
        img_tensor = self._preprocess_image_for_model(image)

        # Encode
        with torch.no_grad():
            encoding = encoder(img_tensor)

        return encoding.cpu().numpy()

    def _compute_motion_basis(self, frames):
        """
        Analyze how this person's face moves
        Creates a motion basis specific to this avatar
        """

        motion_vectors = []

        prev_landmarks = None
        for frame in frames:
            faces = self.face_app.get(frame)
            if len(faces) == 0:
                continue

            landmarks = faces[0].landmark_2d_106

            if prev_landmarks is not None:
                # Compute motion vector
                motion = landmarks - prev_landmarks
                motion_vectors.append(motion)

            prev_landmarks = landmarks

        if len(motion_vectors) == 0:
            return None

        # Compute PCA of motion vectors
        # This gives us the principal motion patterns
        motion_matrix = np.array(motion_vectors)

        # Simple PCA
        mean_motion = np.mean(motion_matrix, axis=0)
        centered = motion_matrix - mean_motion
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov)

        # Take top 10 components
        top_components = eigenvectors[:, :10]

        return {
            "mean": mean_motion,
            "components": top_components,
            "explained_variance": eigenvalues[:10],
        }

    def _save_processed_avatar(self, output_dir, data):
        """Save all processed data"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save reference frame
        cv2.imwrite(str(output_path / "reference.jpg"), data["reference_frame"])

        # Save features as numpy files
        np.save(
            str(output_path / "identity_features.npy"),
            data["identity_features"]["embedding"],
        )

        np.save(
            str(output_path / "reference_encoding.npy"),
            data["embeddings"]["reference_encoding"],
        )

        if data["motion_basis"] is not None:
            np.save(str(output_path / "motion_basis.npy"), data["motion_basis"])

        # Save metadata
        import json

        with open(output_path / "metadata.json", "w") as f:
            json.dump(data["metadata"], f, indent=2)

        print(f"Saved avatar data to {output_path}")

    def _generate_metadata(self, input_path):
        """Generate metadata about the avatar"""
        return {
            "source": input_path,
            "processed_at": str(Path(input_path).stat().st_mtime),
            "version": "1.0",
        }

    def _preprocess_image_for_model(self, image):
        """Convert image to model input format"""
        # Resize to model's expected size
        resized = cv2.resize(image, (256, 256))

        # Convert to tensor
        tensor = torch.from_numpy(resized).float()
        tensor = tensor.permute(2, 0, 1) / 255.0
        tensor = tensor.unsqueeze(0)

        return tensor


# Usage
if __name__ == "__main__":
    preprocessor = CustomAvatarPreprocessor(model2_config={})

    # Process video
    preprocessor.preprocess_avatar(
        input_path="user_video.mp4",
        output_dir="./custom_avatars/user123",
        is_video=True,
    )

    # Or process image
    preprocessor.preprocess_avatar(
        input_path="user_photo.jpg",
        output_dir="./custom_avatars/user456",
        is_video=False,
    )
