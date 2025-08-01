# runtask1.py

import os
import sys
sys.path.append('/home/mpaing/Min_Project/openvla/LIBERO')
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import tqdm
import draccus
from libero.libero import benchmark

from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    get_model,
    get_image_resize_size,
    set_seed_everywhere,
    get_action,
    invert_gripper_action,
    normalize_gripper_action,
)
from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_image,
    get_libero_dummy_action,
    quat2axisangle,
    save_rollout_video,
)

@dataclass
class RunOneConfig:
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = ""
    task_suite_name: str = "libero_spatial"
    task_id: int = 0
    center_crop: bool = True
    seed: int = 7
    local_log_dir: str = "./experiments/logs"
    load_in_8bit: bool = False
    load_in_4bit: bool = False

@draccus.wrap()
def run_one(cfg: RunOneConfig) -> None:
    assert cfg.pretrained_checkpoint, "Must specify pretrained OpenVLA checkpoint"
    set_seed_everywhere(cfg.seed)

    # Load model & processor
    model = get_model(cfg)
    processor = get_processor(cfg) if cfg.model_family == "openvla" else None
    cfg.unnorm_key = cfg.task_suite_name
    if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
        cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
    assert cfg.unnorm_key in model.norm_stats

    # Load task and environment
    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    task = task_suite.get_task(cfg.task_id)
    init_states = task_suite.get_task_init_states(cfg.task_id)
    env, task_description = get_libero_env(task, cfg.model_family, resolution=256)
    resize_size = get_image_resize_size(cfg)

    print(f"\n--- Running Task: {task_description} ---\n")
    env.reset()
    obs = env.set_init_state(init_states[0])

    t = 0
    max_steps = 250
    num_steps_wait = 10
    replay_images = []

    while t < max_steps:
        if t < num_steps_wait:
            obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            t += 1
            continue

        # Process image
        img = get_libero_image(obs, resize_size)
        replay_images.append(img)

        observation = {
            "full_image": img,
            "state": np.concatenate([
                obs["robot0_eef_pos"],
                quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"]
            ])
        }

        action = get_action(cfg, model, observation, task_description, processor=processor)
        action = normalize_gripper_action(action, binarize=True)
        if cfg.model_family == "openvla":
            action = invert_gripper_action(action)

        obs, reward, done, _ = env.step(action.tolist())
        t += 1
        if done:
            print("Task completed successfully!")
            break

    save_rollout_video(
        rollout_images=replay_images,
        idx=cfg.task_id,
        success=done,
        task_description=task_description,
        log_file=None
    )


    env.close()


if __name__ == "__main__":
    run_one()
