# backend_motion_stream.py
import asyncio
import websockets
import json
import numpy as np


async def stream_motion_parameters(websocket):
    """Stream motion parameters to browser"""
    frame_num = 0

    while True:
        # Get motion params from your LoRA model inference
        motion_params = {
            "mouthOpenness": float(model_output["mouth"]),
            "smileIntensity": float(model_output["smile"]),
            "eyeOpenness": float(model_output["eyes"]),
            "headPitch": float(model_output["head_pitch"]),
            "headYaw": float(model_output["head_yaw"]),
            "headRoll": float(model_output["head_roll"]),
            "currentPhoneme": model_output["phoneme"],  # 'a', 'e', 'i', etc.
            "expressionWeights": {"neutral": 0.7, "smile_medium": 0.3},
            "timestamp": int(time.time() * 1000),
            "frameNumber": frame_num,
        }

        # Send as JSON (200 bytes compressed)
        await websocket.send(json.dumps(motion_params))

        frame_num += 1
        await asyncio.sleep(1 / 30)  # 30 FPS


async def main():
    async with websockets.serve(stream_motion_parameters, "0.0.0.0", 8080):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    asyncio.run(main())
