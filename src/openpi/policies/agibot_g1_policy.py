"""Input/output transforms for the AgiBot G1 (GenieSim) dataset.

The G1 LeRobot dataset stores a 190-dim ``observation.state`` and a 36-dim
``action``. We follow the layout used by GenieSim's published pi0.5
fine-tune checkpoint (``checkpoints/organize_items/29999/norm_stats.json``
on modelscope) so norm stats and slot semantics stay consistent:

  dim_0 : dim_13  = bimanual joint positions (7 left + 7 right)
  dim_14, dim_15  = left/right gripper (effector) positions
  dim_16: dim_31  = zero pad

State and action use the same layout. Both are zero-padded from 16 -> 32
by ``PadStatesAndActions`` downstream.
"""

import dataclasses
import json
import os
import pathlib
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


# State indices (into the 190-dim observation.state vector).
# Layout: [bimanual joints (14), grippers (2)] = 16 dims.
DEFAULT_STATE_INDICES: tuple[int, ...] = (
    # joint.position (14 arm joints, 7 left + 7 right) -> state[54:68]
    *range(54, 68),
    # left_effector.position -> state[0], right_effector.position -> state[1]
    0,
    1,
)

# Action indices (into the 36-dim action vector).
# Same layout as state.
DEFAULT_ACTION_INDICES: tuple[int, ...] = (
    # joint.position (14) -> action[16:30]
    *range(16, 30),
    # left_effector.position -> action[0], right_effector.position -> action[1]
    0,
    1,
)


def make_agibot_g1_example() -> dict:
    """Random input example for the AgiBot G1 policy (inference shape)."""
    return {
        "observation/state": np.random.rand(len(DEFAULT_STATE_INDICES)).astype(np.float32),
        "observation/image/top_head": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/image/hand_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/image/hand_right": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "place the object into the box",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class AgibotG1Inputs(transforms.DataTransformFn):
    """Maps the dataset/inference input dict to the model-ready dict."""

    model_type: _model.ModelType
    # Override to change which dims of the raw state vector are fed to the model.
    state_indices: ClassVar[tuple[int, ...]] = DEFAULT_STATE_INDICES

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape[-1] == len(self.state_indices):
            selected_state = state
        else:
            selected_state = state[..., list(self.state_indices)]

        base_image = _parse_image(data["observation/image/top_head"])
        left_image = _parse_image(data["observation/image/hand_left"])
        right_image = _parse_image(data["observation/image/hand_right"])

        inputs: dict = {
            "state": selected_state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_image,
                "right_wrist_0_rgb": right_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class AgibotG1Outputs(transforms.DataTransformFn):
    """Slices the model's padded action output back to the dataset action size."""

    num_action_dims: int = len(DEFAULT_ACTION_INDICES)

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.num_action_dims])}


def _resolve_lerobot_dataset_root(repo_id: str) -> pathlib.Path:
    """Mirror lerobot's HF_LEROBOT_HOME / repo_id resolution."""
    if env := os.environ.get("HF_LEROBOT_HOME"):
        base = pathlib.Path(env).expanduser()
    else:
        hf_home = pathlib.Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
        base = hf_home / "lerobot"
    return base / repo_id


def load_episode_subtasks(
    repo_id: str, dataset_root: str | pathlib.Path | None = None
) -> dict[int, list[tuple[int, int, str]]]:
    """Read ``meta/episodes.jsonl`` and return ``{episode_index: [(start, end, text), ...]}``.

    Sub-task frame ranges are inclusive on both ends per the dataset's convention.
    """
    root = pathlib.Path(dataset_root) if dataset_root is not None else _resolve_lerobot_dataset_root(repo_id)
    episodes_path = root / "meta" / "episodes.jsonl"

    result: dict[int, list[tuple[int, int, str]]] = {}
    with episodes_path.open() as f:
        for line in f:
            ep = json.loads(line)
            subtasks = ep.get("sub_tasks", [])
            result[int(ep["episode_index"])] = [
                (int(st["start"]), int(st["end"]), str(st["text"])) for st in subtasks
            ]
    return result


@dataclasses.dataclass(frozen=True)
class AgibotG1SubTaskPrompt(transforms.DataTransformFn):
    """Inject sub-task-level prompt from (episode_index, frame_index).

    Looks up the sub_task whose frame range contains the current ``frame_index``
    and sets ``data["prompt"]`` to its text. If no sub_task matches the frame
    (e.g. uncovered tail frames), falls back to the closest sub_task by start
    frame, or ``fallback_prompt`` if the episode has no sub_tasks at all.
    """

    # {episode_index: [(start_frame, end_frame, text), ...]}.
    episode_subtasks: dict[int, list[tuple[int, int, str]]]
    fallback_prompt: str = "place the object into the box"

    def __call__(self, data: dict) -> dict:
        # At inference, prompt is supplied directly and episode_index/frame_index are
        # absent. Only inject from sub_task table when those keys are present
        # (training/eval against the raw LeRobot dataset).
        if "episode_index" not in data or "frame_index" not in data:
            if "prompt" not in data:
                data["prompt"] = self.fallback_prompt
            return data

        ep_idx = int(np.asarray(data["episode_index"]).item())
        frame_idx = int(np.asarray(data["frame_index"]).item())
        subtasks = self.episode_subtasks.get(ep_idx, ())

        prompt = self.fallback_prompt
        for start, end, text in subtasks:
            if start <= frame_idx <= end:
                prompt = text
                break
        else:
            # No exact range hit: use the latest sub_task whose start <= frame_idx,
            # else the very first one.
            if subtasks:
                preceding = [st for st in subtasks if st[0] <= frame_idx]
                prompt = (preceding[-1] if preceding else subtasks[0])[2]

        data["prompt"] = prompt
        return data


@dataclasses.dataclass(frozen=True)
class SelectActionIndices(transforms.DataTransformFn):
    """Selects a subset of action dims from the raw dataset action vector.

    Applied during training (data has full ``actions``); a no-op at inference
    time where ``actions`` is absent.
    """

    action_indices: tuple[int, ...] = DEFAULT_ACTION_INDICES

    def __call__(self, data: dict) -> dict:
        if "actions" in data:
            actions = np.asarray(data["actions"])
            if actions.shape[-1] != len(self.action_indices):
                actions = actions[..., list(self.action_indices)]
            data["actions"] = actions
        return data
