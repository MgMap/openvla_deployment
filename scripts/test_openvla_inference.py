import sys
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch

image_path = "image.png"
prompt = "In: What action should the robot take to pick up the sausage?\nOut:"

try:
    image = Image.open(image_path).convert("RGB")
except FileNotFoundError:
    print(f"Image file '{image_path}' not found.")
    sys.exit(1)

processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")

inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
action = vla.predict_action(**inputs, unnorm_key="fractal20220817_data", do_sample=False)

print("Predicted action:", action)
