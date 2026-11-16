
import os
from pathlib import Path
from sympy import fps
import torch
import torchvision
import av
import numpy as np

from benchmarl.experiment import Experiment

# --------------------------------------------------
# 1. Checkpoint location
# --------------------------------------------------

checkpoint_path = (
    r"mappo_balance_mlp__b02aafcc_26_11_16-17_23_28\checkpoints\checkpoint_300000.pt"
)

# --------------------------------------------------
# 2. Replace torchvision video writer with PyAV
# --------------------------------------------------

def write_video_with_pyav(
    filename,
    video_array,
    fps=30,
    video_codec="libx264",
    **kwargs
):
    # Convert tensor to NumPy array
    if isinstance(video_array, torch.Tensor):
        video_array = video_array.detach().cpu().numpy()

    video_array = np.asarray(video_array)

    # Expected format: [frames, height, width, channels]
    video_array = video_array.astype(np.uint8)

    frames, height, width, channels = video_array.shape

    # Open output MP4 file
    container = av.open(str(filename), mode="w")

    # Create video stream
    stream = container.add_stream(video_codec, rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"

    try:
        for frame_array in video_array:

            frame = av.VideoFrame.from_ndarray(
                frame_array,
                format="rgb24"
            )

            for packet in stream.encode(frame):
                container.mux(packet)

        # Flush remaining encoded frames
        for packet in stream.encode():
            container.mux(packet)

    finally:
        container.close()

    print(f"Video saved to: {filename}")


# Replace the missing function
torchvision.io.write_video = write_video_with_pyav

# --------------------------------------------------
# 3. Reload the trained experiment
# --------------------------------------------------
checkpoint = Path(checkpoint_path)
experiment_folder = checkpoint.parent.parent
config_file = experiment_folder / "config.pkl"
print("Checkpoint path:", checkpoint)
print("Checkpoint exists:", checkpoint.exists())
print("Experiment folder:", experiment_folder)
print("Config path:", config_file)
print("Config exists:", config_file.exists())

experiment = Experiment.reload_from_file(
    checkpoint_path,
    experiment_patch={
        "render": True,
        "evaluation_episodes": 1,
        "evaluation": True
    }
)

# --------------------------------------------------
# 4. Run evaluation and render the episode
# --------------------------------------------------

try:
    print("Starting evaluation...")
    print("Rendering the trained Balance agents...")
    print("Maximum evaluation steps:", experiment.max_steps)
    experiment.evaluate()

    print("Evaluation and video recording completed!")

finally:
    experiment.close()
