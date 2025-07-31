from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch
import numpy as np
from simpler_env import make

# === Configuration ===
env_name = "google_robot_pick_horizontal_coke_can"
ckpt_path = "openvla/openvla-7b"  # Replace with your fine-tuned model path if needed
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# === Load Processor and Model ===
processor = AutoProcessor.from_pretrained(ckpt_path, trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    ckpt_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to(device)

# === Environment Setup ===
env = make(env_name)
obs, _ = env.reset()

# === Prompt ===
prompt = "In: What action should the robot take to pick the can?\nOut:"

# === Inference Loop ===
done = False
step = 0
while not done:
    # Extract RGB image (adjust key if needed)
    image_array = obs["image"]  # obs is an OrderedDict with 'image' and maybe others


    image_pil = Image.fromarray(image_array)

    # Tokenize inputs
    inputs = processor(prompt, image_pil).to(device, dtype=torch.bfloat16)

    # Inference
    with torch.no_grad():
        action = model.predict_action(
            **inputs,
            unnorm_key="bridge_orig",  # Can be arbitrary for SimplerEnv if not normalized
            do_sample=False
        )

    # Step the environment
    obs, reward, done, info = env.step(np.array(action, dtype=np.float32))
    step += 1
    print(f"[Step {step}] Reward: {reward}, Done: {done}")

env.close()
