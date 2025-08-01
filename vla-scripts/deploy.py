"""
deploy.py

Provide a lightweight server/client implementation for deploying OpenVLA models (through the HF AutoClass API) over a
REST API. This script implements *just* the server, with specific dependencies and instructions below.

Note that for the *client*, usage just requires numpy/json-numpy, and requests; example usage below!

Dependencies:
    => Server (runs OpenVLA model on GPU): `pip install uvicorn fastapi json-numpy`
    => Client: `pip install requests json-numpy`

Client (Standalone) Usage (assuming a server running on 0.0.0.0:8000):

```
import requests
import json_numpy
json_numpy.patch()
import numpy as np

action = requests.post(
    "http://0.0.0.0:8000/act",
    json={"image": np.zeros((256, 256, 3), dtype=np.uint8), "instruction": "do something"}
).json()

Note that if your server is not accessible on the open web, you can use ngrok, or forward ports to your client via ssh:
    => `ssh -L 8000:localhost:8000 ssh USER@<SERVER_IP>`
"""

import os.path
import json_numpy

json_numpy.patch()
import json
import logging
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import draccus
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

# === Utilities ===
SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)

# Add the UCSD dataset statistics
UCSD_NORM_STATS = {
    "ucsd_pick_and_place_dataset_converted_externally_to_rlds": {
        "action": {
            "mean": [0.1469975858926773, -0.12457404285669327, 0.05390936881303787, 0.0, 0.0, 0.0, -0.07569970935583115],
            "std": [0.4848927855491638, 0.464330792427063, 0.5408411622047424, 0.0, 0.0, 0.0, 0.892867386341095],
            "max": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "min": [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            "q01": [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            "q99": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "mask": [True, True, True, True, True, True, False]
        },
        "proprio": {
            "mean": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "std": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "max": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "min": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "q01": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "q99": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        },
        "num_transitions": 67750,
        "num_trajectories": 1355
    }
}

def get_openvla_prompt(instruction: str, openvla_path: Union[str, Path]) -> str:
    if "v01" in openvla_path:
        return f"{SYSTEM_PROMPT} USER: What action should the robot take to {instruction.lower()}? ASSISTANT:"
    else:
        return f"In: What action should the robot take to {instruction.lower()}?\nOut:"

# === Server Interface ===
class OpenVLAServer:
    def __init__(self, openvla_path: Union[str, Path], attn_implementation: Optional[str] = "flash_attention_2", device: Optional[str] = None) -> Path:
        """
        A simple server for OpenVLA models; exposes `/act` to predict an action for a given image + instruction.
            => Takes in {"image": np.ndarray, "instruction": str, "unnorm_key": Optional[str]}
            => Returns  {"action": np.ndarray}
        """
        self.openvla_path, self.attn_implementation = openvla_path, attn_implementation
        
        # Set device - allow custom device specification
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

        # Load VLA Model using HF AutoClasses
        self.processor = AutoProcessor.from_pretrained(self.openvla_path, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            self.openvla_path,
            attn_implementation=attn_implementation,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)

        # [Hacky] Load Dataset Statistics from Disk (if passing a path to a fine-tuned model)
        if os.path.isdir(self.openvla_path):
            stats_file = Path(self.openvla_path) / "dataset_statistics.json"
            if stats_file.exists():
                with open(stats_file, "r") as f:
                    existing_stats = json.load(f)
                # Merge existing stats with UCSD stats
                existing_stats.update(UCSD_NORM_STATS)
                self.vla.norm_stats = existing_stats
            else:
                self.vla.norm_stats = UCSD_NORM_STATS
        else:
            # For HuggingFace Hub models, add the UCSD stats to existing norm_stats
            if hasattr(self.vla, 'norm_stats') and self.vla.norm_stats:
                self.vla.norm_stats.update(UCSD_NORM_STATS)
            else:
                self.vla.norm_stats = UCSD_NORM_STATS

    def predict_action(self, payload: Dict[str, Any]) -> str:
        try:
            if double_encode := "encoded" in payload:
                # Support cases where `json_numpy` is hard to install, and numpy arrays are "double-encoded" as strings
                assert len(payload.keys()) == 1, "Only uses encoded payload!"
                payload = json.loads(payload["encoded"])

            # Parse payload components
            image, instruction = payload["image"], payload["instruction"]
            unnorm_key = payload.get("unnorm_key", None)

            # Run VLA Inference
            prompt = get_openvla_prompt(instruction, self.openvla_path)
            inputs = self.processor(prompt, Image.fromarray(image).convert("RGB")).to(self.device, dtype=torch.bfloat16)
            action = self.vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
            if double_encode:
                return JSONResponse(json_numpy.dumps(action))
            else:
                return JSONResponse(action)
        except:  # noqa: E722
            logging.error(traceback.format_exc())
            logging.warning(
                "Your request threw an error; make sure your request complies with the expected format:\n"
                "{'image': np.ndarray, 'instruction': str}\n"
                "You can optionally an `unnorm_key: str` to specific the dataset statistics you want to use for "
                "de-normalizing the output actions."
            )
            return "error"

    def run(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.app = FastAPI()
        self.app.post("/act")(self.predict_action)
        uvicorn.run(self.app, host=host, port=port)


@dataclass
class DeployConfig:
    # fmt: off
    openvla_path: Union[str, Path] = "openvla/openvla-7b"               # HF Hub Path (or path to local run directory)

    # Server Configuration
    host: str = "0.0.0.0"                                               # Host IP Address
    port: int = 8000                                                    # Host Port
    device: Optional[str] = None                                        # CUDA device (e.g., "cuda:1")

    # fmt: on


@draccus.wrap()
def deploy(cfg: DeployConfig) -> None:
    server = OpenVLAServer(cfg.openvla_path, device=cfg.device)
    server.run(cfg.host, port=cfg.port)


if __name__ == "__main__":
    deploy()
