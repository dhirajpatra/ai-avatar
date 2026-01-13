# Create: avatar_processing_worker.py

import redis
import json
from rq import Queue, Worker
from custom_avatar_preprocessor import CustomAvatarPreprocessor

# Set up Redis queue
redis_conn = redis.Redis(host="localhost", port=6379)
queue = Queue("avatar_processing", connection=redis_conn)


def process_avatar_job(user_id, video_path, is_video=True):
    """
    Background job for avatar processing
    This runs in a separate worker process
    """
    try:
        print(f"Processing avatar for user {user_id}")

        # Initialize preprocessor
        preprocessor = CustomAvatarPreprocessor(model2_config={})

        # Process avatar
        output_dir = f"./custom_avatars/{user_id}"
        preprocessor.preprocess_avatar(
            input_path=video_path, output_dir=output_dir, is_video=is_video
        )

        # Mark as complete in database
        mark_avatar_ready(user_id)

        # Send notification to user
        notify_user(user_id, "Your avatar is ready!")

        print(f"✅ Avatar processing complete for user {user_id}")

        return {"status": "success", "user_id": user_id}

    except Exception as e:
        print(f"❌ Error processing avatar: {e}")
        mark_avatar_failed(user_id, str(e))
        return {"status": "error", "error": str(e)}


def mark_avatar_ready(user_id):
    """Update database that avatar is ready"""
    # Your database update logic
    pass


def notify_user(user_id, message):
    """Send notification to user"""
    # Your notification logic (email, websocket, etc.)
    pass


def mark_avatar_failed(user_id, error):
    """Mark avatar processing as failed"""
    # Your error handling logic
    pass


# API endpoint to queue processing
from fastapi import FastAPI, UploadFile, File
import shutil

app = FastAPI()


@app.post("/upload-avatar")
async def upload_avatar(user_id: str, file: UploadFile = File(...)):
    # Save uploaded file
    file_path = f"./uploads/{user_id}_{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Queue processing job
    job = queue.enqueue(
        process_avatar_job,
        user_id=user_id,
        video_path=file_path,
        is_video=file.filename.endswith((".mp4", ".avi", ".mov")),
        job_timeout="20h",  # 20 hour timeout
    )

    return {
        "message": "Avatar processing started",
        "job_id": job.id,
        "estimated_time": "30-120 minutes",
    }


@app.get("/avatar-status/{user_id}")
async def check_avatar_status(user_id: str):
    """Check if avatar is ready"""
    avatar_path = Path(f"./custom_avatars/{user_id}")

    if avatar_path.exists():
        return {"status": "ready", "user_id": user_id}
    else:
        # Check job status
        return {"status": "processing", "user_id": user_id}


# Run worker
# python -m rq worker avatar_processing
