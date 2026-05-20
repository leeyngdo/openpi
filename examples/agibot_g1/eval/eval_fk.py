"""FK-based open-loop evaluation for pi05_agibot_g1.

Ported from krafton-gr00t-n1.6/eval_groot17/eval_checkpoints.py (commit c2725b9).

For a set of episodes, sample ``chunks_per_episode`` starting frames each.
For each start frame:
  - run ``policy.infer(obs)`` -> predicted action chunk in physical units
    (16 dims: 14 bimanual joints + 2 effectors)
  - read ground-truth action chunk from the parquet
  - compute three metrics:
      joint_l1_rad : mean L1 error on 14 absolute joint angles (radians)
      gripper_mse  : mean squared error on 2 effector commands
      ee_l2_m      : L2 distance (meters) between predicted and GT wrist
                     positions, computed via forward kinematics on the
                     ``agibot_g1_omnipicker.urdf`` chain.

Smoke usage (~30 inferences, single GPU, few minutes):
    OPENPI_DATA_HOME=/mnt/robot/youngdo/openpi-cache \\
    HF_HOME=/mnt/robot/youngdo/hf-cache \\
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \\
    .venv/bin/python examples/agibot_g1/eval/eval_fk.py \\
      --checkpoint_dir /mnt/robot/youngdo/openpi-checkpoints/pi05_agibot_g1/g1_place_v1/29999 \\
      --num_episodes 5 --chunks_per_episode 3
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import pytorch_kinematics as pk
import torch

from openpi.policies import agibot_g1_policy, policy_config
from openpi.training import config as _config

HERE = pathlib.Path(__file__).parent.resolve()
DEFAULT_URDF = HERE / "agibot_g1_omnipicker.urdf"
DEFAULT_DATASET = pathlib.Path("/mnt/robot/GenieSim-datasets/dataset/place_object_into_box_color/g1")
ACTION_HORIZON = 16  # must match Pi0Config.action_horizon

ACTION_IDX = list(agibot_g1_policy.DEFAULT_ACTION_INDICES)
STATE_IDX = list(agibot_g1_policy.DEFAULT_STATE_INDICES)


# ---------------------------------------------------------------------------
# Forward Kinematics utility (verbatim port of StandaloneAgibotFK from
# krafton-gr00t-n1.6/eval_groot17/eval_checkpoints.py)
# ---------------------------------------------------------------------------
class StandaloneAgibotFK:
    """Compute end-effector position via FK on absolute joint angles (radians).

    Body joints (idx01, idx02) are not in the action space and are fixed at 0.
    """

    EXPECTED_LEFT = ["idx01_body_joint1", "idx02_body_joint2"] + [
        f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)
    ]
    EXPECTED_RIGHT = ["idx01_body_joint1", "idx02_body_joint2"] + [
        f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)
    ]

    def __init__(self, urdf_path: pathlib.Path, device: str = "cpu") -> None:
        with open(urdf_path) as f:
            urdf_str = f.read()
        self.left_chain = pk.build_serial_chain_from_urdf(urdf_str, "gripper_l_center_link").to(device=device)
        self.right_chain = pk.build_serial_chain_from_urdf(urdf_str, "gripper_r_center_link").to(device=device)
        self.device = device
        assert self.left_chain.get_joint_parameter_names() == self.EXPECTED_LEFT, (
            f"left chain order mismatch: {self.left_chain.get_joint_parameter_names()}"
        )
        assert self.right_chain.get_joint_parameter_names() == self.EXPECTED_RIGHT, (
            f"right chain order mismatch: {self.right_chain.get_joint_parameter_names()}"
        )

    @torch.no_grad()
    def positions(self, joint_abs_14: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 14) absolute joint angles -> (left_xyz (N,3), right_xyz (N,3))."""
        joint_abs_14 = torch.as_tensor(joint_abs_14, dtype=torch.float32, device=self.device)
        N = joint_abs_14.shape[0]
        body = torch.zeros(N, 2, device=self.device, dtype=torch.float32)
        left_in = torch.cat([body, joint_abs_14[:, :7]], dim=-1)
        right_in = torch.cat([body, joint_abs_14[:, 7:14]], dim=-1)
        left_pos = self.left_chain.forward_kinematics(left_in).get_matrix()[:, :3, 3]
        right_pos = self.right_chain.forward_kinematics(right_in).get_matrix()[:, :3, 3]
        return left_pos, right_pos


# ---------------------------------------------------------------------------
# Dataset reading helpers
# ---------------------------------------------------------------------------
@dataclass
class FrameWindow:
    episode_index: int
    start_frame: int
    state_full: np.ndarray            # (190,) raw state at start_frame
    image_top_head: np.ndarray        # (H, W, 3) uint8 at start_frame
    image_hand_left: np.ndarray
    image_hand_right: np.ndarray
    action_gt_full: np.ndarray        # (ACTION_HORIZON, 36) raw action chunk


def _load_video_frame(path: pathlib.Path, frame_idx: int) -> np.ndarray:
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(str(path))
    return decoder[frame_idx].cpu().numpy().transpose(1, 2, 0)


def load_window(dataset_root: pathlib.Path, ep_idx: int, start_frame: int) -> FrameWindow | None:
    chunk = ep_idx // 1000
    parquet = dataset_root / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
    if not parquet.exists():
        return None
    tbl = pq.read_table(parquet).to_pydict()
    n = len(tbl["action"])
    end_frame = start_frame + ACTION_HORIZON
    if end_frame > n:
        return None  # not enough future actions; skip

    state_full = np.asarray(tbl["observation.state"][start_frame], dtype=np.float32)
    action_gt_full = np.stack(
        [np.asarray(tbl["action"][start_frame + t], dtype=np.float32) for t in range(ACTION_HORIZON)]
    )

    def vid(name: str) -> np.ndarray:
        path = dataset_root / f"videos/chunk-{chunk:03d}/observation.images.{name}/episode_{ep_idx:06d}.mp4"
        return _load_video_frame(path, start_frame)

    return FrameWindow(
        episode_index=ep_idx,
        start_frame=start_frame,
        state_full=state_full,
        image_top_head=vid("top_head"),
        image_hand_left=vid("hand_left"),
        image_hand_right=vid("hand_right"),
        action_gt_full=action_gt_full,
    )


# ---------------------------------------------------------------------------
# Per-window evaluation
# ---------------------------------------------------------------------------
def evaluate_window(policy, window: FrameWindow, fk: StandaloneAgibotFK) -> dict:
    example = {
        "observation/state": window.state_full[STATE_IDX],
        "observation/image/top_head": window.image_top_head,
        "observation/image/hand_left": window.image_hand_left,
        "observation/image/hand_right": window.image_hand_right,
        # Letting AgibotG1SubTaskPrompt pick the right sub_task text by frame.
        "episode_index": np.int32(window.episode_index),
        "frame_index": np.int32(window.start_frame),
    }
    pred = np.asarray(policy.infer(example)["actions"], dtype=np.float32)  # (16, 16)
    gt = window.action_gt_full[:, ACTION_IDX].astype(np.float32)            # (16, 16)

    pred_joint, pred_grip = pred[:, :14], pred[:, 14:16]
    gt_joint, gt_grip = gt[:, :14], gt[:, 14:16]

    joint_l1 = float(np.mean(np.abs(pred_joint - gt_joint)))
    gripper_mse = float(np.mean((pred_grip - gt_grip) ** 2))

    pred_l, pred_r = fk.positions(pred_joint)
    gt_l, gt_r = fk.positions(gt_joint)
    ee_l2_left = float(torch.norm(pred_l - gt_l, dim=-1).mean().item())
    ee_l2_right = float(torch.norm(pred_r - gt_r, dim=-1).mean().item())

    return {
        "joint_l1_rad": joint_l1,
        "gripper_mse": gripper_mse,
        "ee_l2_left_m": ee_l2_left,
        "ee_l2_right_m": ee_l2_right,
        "ee_l2_mean_m": (ee_l2_left + ee_l2_right) / 2.0,
    }


def evaluate_episode(
    policy,
    fk: StandaloneAgibotFK,
    dataset_root: pathlib.Path,
    ep_idx: int,
    chunks_per_episode: int,
) -> dict | None:
    chunk = ep_idx // 1000
    parquet = dataset_root / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
    if not parquet.exists():
        return None
    n_frames = pq.read_metadata(parquet).num_rows
    max_start = n_frames - ACTION_HORIZON
    if max_start <= 0:
        return None

    if chunks_per_episode == 1:
        starts = [0]
    else:
        starts = np.linspace(0, max_start, chunks_per_episode, dtype=int).tolist()

    metrics_list = []
    for start in starts:
        w = load_window(dataset_root, ep_idx, int(start))
        if w is None:
            continue
        try:
            m = evaluate_window(policy, w, fk)
        except Exception as exc:  # noqa: BLE001
            print(f"  ep {ep_idx} start {start}: infer failed: {exc}")
            continue
        metrics_list.append(m)

    if not metrics_list:
        return None
    keys = metrics_list[0].keys()
    agg = {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}
    agg["n_chunks"] = len(metrics_list)
    return agg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config_name", default="pi05_agibot_g1")
    p.add_argument("--checkpoint_dir", type=pathlib.Path, required=True)
    p.add_argument("--dataset", type=pathlib.Path, default=DEFAULT_DATASET)
    p.add_argument("--urdf", type=pathlib.Path, default=DEFAULT_URDF)
    p.add_argument(
        "--episode_ids",
        type=str,
        default=None,
        help="Comma-separated episode_ids; overrides --num_episodes.",
    )
    p.add_argument("--num_episodes", type=int, default=5)
    p.add_argument("--episode_start", type=int, default=0, help="First episode id when --episode_ids unset")
    p.add_argument("--chunks_per_episode", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=pathlib.Path, default=None)
    args = p.parse_args()

    # --- Load policy ---
    print(f"loading config: {args.config_name}")
    config = _config.get_config(args.config_name)
    print(f"loading checkpoint: {args.checkpoint_dir}")
    t0 = time.time()
    policy = policy_config.create_trained_policy(config, args.checkpoint_dir)
    print(f"policy loaded in {time.time() - t0:.1f}s")

    # --- Build FK ---
    fk = StandaloneAgibotFK(args.urdf, device=args.device)
    print(f"FK loaded ({args.device})")

    # --- Episode list ---
    if args.episode_ids:
        ep_ids = [int(x) for x in args.episode_ids.split(",")]
    else:
        ep_ids = list(range(args.episode_start, args.episode_start + args.num_episodes))
    print(f"evaluating {len(ep_ids)} episodes: {ep_ids[:10]}{'...' if len(ep_ids) > 10 else ''}")

    rows = []
    agg = {"joint_l1_rad": [], "gripper_mse": [], "ee_l2_left_m": [], "ee_l2_right_m": [], "ee_l2_mean_m": []}
    t_eval = time.time()
    for i, ep in enumerate(ep_ids):
        m = evaluate_episode(policy, fk, args.dataset, ep, args.chunks_per_episode)
        if m is None:
            print(f"[{i+1}/{len(ep_ids)}] ep {ep}: skipped")
            continue
        for k in agg:
            agg[k].append(m[k])
        rows.append({"episode_id": ep, **m})
        print(
            f"[{i+1}/{len(ep_ids)}] ep {ep}: "
            f"joint_l1={m['joint_l1_rad']:.4f}rad  "
            f"ee_l2={m['ee_l2_mean_m']*100:.2f}cm  "
            f"grip_mse={m['gripper_mse']:.4e}  "
            f"({m['n_chunks']} chunks)"
        )

    elapsed = time.time() - t_eval
    if not rows:
        print("no episodes evaluated.")
        return

    summary = {k: float(np.mean(v)) for k, v in agg.items()}
    summary["n_episodes"] = len(rows)
    summary["elapsed_s"] = elapsed
    print("\n=== summary ===")
    print(f"  n_episodes:     {summary['n_episodes']}")
    print(f"  joint_l1_rad:   {summary['joint_l1_rad']:.4f}  ({np.degrees(summary['joint_l1_rad']):.2f}deg)")
    print(f"  ee_l2_left_m:   {summary['ee_l2_left_m']*100:.2f} cm")
    print(f"  ee_l2_right_m:  {summary['ee_l2_right_m']*100:.2f} cm")
    print(f"  ee_l2_mean_m:   {summary['ee_l2_mean_m']*100:.2f} cm")
    print(f"  gripper_mse:    {summary['gripper_mse']:.4e}")
    print(f"  elapsed:        {elapsed:.1f}s")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "per_episode": rows}, indent=2))
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
