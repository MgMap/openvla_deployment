"""
run_single_libero_task.py

Runs a single LIBERO task using the OpenVLA base model.

Usage:
    python experiments/robot/libero/runsingletask.py \
        --task_suite_name libero_spatial \
        --task_id 0 \
        --pretrained_checkpoint <CHECKPOINT_PATH>
"""

import os
import sys
sys.path.append('/home/mpaing/Min_Project/openvla/LIBERO')
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Union

from libero.libero import benchmark
from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.robot_utils import (
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)

@dataclass
class SingleTaskConfig:
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path
    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization
    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    task_suite_name: str = "libero_spatial"          # Task suite name
    task_id: int = 0                                 # Task ID to run
    seed: int = 7                                    # Random seed for reproducibility

def run_single_task(cfg: SingleTaskConfig):
    # Set random seed
    set_seed_everywhere(cfg.seed)

    # Load model
    model = get_model(cfg)
    cfg.unnorm_key = cfg.task_suite_name
    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    task = task_suite.get_task(cfg.task_id)
    task_description = task.language
    initial_states = task_suite.get_task_init_states(cfg.task_id)

    # Initialize LIBERO environment
    env, _ = get_libero_env(task, cfg.model_family, resolution=256)

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    # Run a single episode
    env.reset()
    obs = env.set_init_state(initial_states[0])
    replay_images = []
    max_steps = 220 if cfg.task_suite_name == "libero_spatial" else 300  # Adjust based on task suite
    done = False  # Default value
    for t in range(max_steps):
        try:
            # Get preprocessed image
            img = get_libero_image(obs, resize_size)

            # Save preprocessed image for replay video
            replay_images.append(img)

            # Prepare observations dict
            observation = {
                "full_image": img,
                "state": np.concatenate(
                    (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                ),
            }

            # Query model to get action
            action = get_action(
                cfg,
                model,
                observation,
                task_description,
            )

            # Normalize gripper action [0,1] -> [-1,+1]
            action = normalize_gripper_action(action, binarize=True)

            # Flip gripper action for OpenVLA
            action = invert_gripper_action(action)

            # Execute action in environment
            obs, reward, done, info = env.step(action.tolist())
            if done:
                print("Task completed successfully!")
                break
        except Exception as e:
            print(f"Error during task execution: {e}")
            break

    # Save replay video
    save_rollout_video(replay_images, 1, success=done, task_description=task_description)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run a single LIBERO task.")
    parser.add_argument("--task_suite_name", type=str, required=True, help="Task suite name (e.g., libero_spatial)")
    parser.add_argument("--task_id", type=int, required=True, help="Task ID to run")
    parser.add_argument("--pretrained_checkpoint", type=str, required=True, help="Path to pretrained OpenVLA checkpoint")
    args = parser.parse_args()

    cfg = SingleTaskConfig(
        model_family="openvla",
        pretrained_checkpoint=args.pretrained_checkpoint,
        task_suite_name=args.task_suite_name,
        task_id=args.task_id,
    )

    run_single_task(cfg)