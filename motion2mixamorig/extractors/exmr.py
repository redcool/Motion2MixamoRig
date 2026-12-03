"""ExMR extractor: SMPL-X body + FootMR contact + HandMR fingers from one video.

ExMR (https://github.com/twehrbein/ExMR) is the backend the Windows app RGB MoCap
recommends. It runs an initial temporal estimator (GVHMR-family), then refines feet
(FootMR) and hands (HandMR) from local crops, and writes <out>/results.npz.

Why this module exists: the shared skeleton contract is 24 SMPL joints, Y-up metres,
one world frame, plus optional MANO finger rotations. ExMR already produces all of
that in a compatible convention, so a new backend is a mapping, not a rewrite.

Upstream is Linux-only (WSL2 on Windows) and its SAM 3D Body weights are gated, so
this module installs nothing: point it at a checkout you prepared yourself.

Environment:
    M2MR_EXMR_REPO      ExMR checkout (contains tools/demo.py)
    M2MR_EXMR_PYTHON    interpreter that can import exmr (WSL path on Windows)
    M2MR_EXMR_MODE      fast | balanced | accurate        (default balanced)
    M2MR_EXMR_STATIC    1 for a static camera (adds -s)     (default 1)
    M2MR_EXMR_SNAP      1 to snap the lowest vertex to the ground per 0.5 s
    M2MR_EXMR_COMMAND   full command override; {video} and {output_dir} are replaced
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import paths
from .base import CheckResult, SMPL_JOINT_NAMES, write_skeleton_npz

EXMR_REPO_ENV = "M2MR_EXMR_REPO"
EXMR_PYTHON_ENV = "M2MR_EXMR_PYTHON"
EXMR_MODE_ENV = "M2MR_EXMR_MODE"
EXMR_STATIC_ENV = "M2MR_EXMR_STATIC"
EXMR_SNAP_ENV = "M2MR_EXMR_SNAP"
EXMR_COMMAND_ENV = "M2MR_EXMR_COMMAND"

# SMPL-X joint order (smplx package). The first 22 match SMPL 24; SMPL-X replaces
# joints 22/23 (the hands) with jaw and eyes, so hand positions are rebuilt from the
# first knuckle of each finger further down the list.
SMPLX_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "jaw", "left_eye_smplhf", "right_eye_smplhf",
)

# First knuckle of each finger, in SMPL-X hand order: index, middle, pinky, ring, thumb.
LEFT_KNUCKLES = (25, 28, 31, 34)
RIGHT_KNUCKLES = (40, 43, 46, 49)

HAND_POSE_CONVENTION = (
    "MANO parent-relative rotation matrices relative to the flat template "
    "(ExMR predicts full axis-angle wrist-local finger poses, no PCA); "
    "index 0 = left hand, index 1 = right hand."
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Logits -> probabilities, without overflow on large inputs."""
    x = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def axis_angle_to_matrix(vectors: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 3, 3) rotation matrices (Rodrigues)."""
    v = np.asarray(vectors, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(theta < 1e-8, 1.0, theta)
    sin_term = np.where(theta < 1e-8, 1.0, np.sin(safe) / safe)
    cos_term = np.where(theta < 1e-8, 0.5, (1.0 - np.cos(safe)) / (safe * safe))
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    skew = np.zeros(v.shape[:-1] + (3, 3), dtype=np.float64)
    skew[..., 0, 1], skew[..., 0, 2] = -z, y
    skew[..., 1, 0], skew[..., 1, 2] = z, -x
    skew[..., 2, 0], skew[..., 2, 1] = -y, x
    identity = np.broadcast_to(np.eye(3), skew.shape).copy()
    return identity + sin_term[..., None] * skew + cos_term[..., None] * (skew @ skew)


def _name_to_index(names) -> dict | None:
    """Map joint names to indices; None when the file carries no names."""
    if names is None:
        return None
    return {str(name): index for index, name in enumerate(list(names))}


def _joint(joints: np.ndarray, lookup, name: str, fallback: int) -> np.ndarray:
    """Look a joint up by name when possible, else by its documented index."""
    index = lookup.get(name, fallback) if lookup is not None else fallback
    return joints[:, index, :]


def convert_results(data: dict) -> dict:
    """ExMR results.npz contents -> the shared skeleton arrays.

    Pure function: no files, no torch, no ExMR import. Tests feed it a synthetic
    dict so the joint mapping can be verified before any weights are downloaded.
    """
    if "joints_global" not in data:
        raise ValueError("results.npz has no joints_global; ExMR < 0.1.4 needs compute_joints")
    joints = np.asarray(data["joints_global"], dtype=np.float64)
    if joints.ndim != 3 or joints.shape[-1] != 3:
        raise ValueError(f"joints_global must be (frames, joints, 3), got {joints.shape}")

    lookup = _name_to_index(data.get("joint_names"))
    mapped = []
    for fallback, name in enumerate(SMPL_JOINT_NAMES):
        if name in ("left_hand", "right_hand"):
            knuckles = LEFT_KNUCKLES if name == "left_hand" else RIGHT_KNUCKLES
            sides = "left" if name == "left_hand" else "right"
            finger_names = (f"{sides}_index1", f"{sides}_middle1", f"{sides}_pinky1", f"{sides}_ring1")
            if lookup is not None and all(f in lookup for f in finger_names):
                points = [joints[:, lookup[f], :] for f in finger_names]
            else:
                points = [joints[:, index, :] for index in knuckles]
            # SMPL's hand joint sits at the knuckle line, not at the wrist.
            mapped.append(np.mean(points, axis=0))
            continue
        mapped.append(_joint(joints, lookup, name, fallback))
    joints_3d = np.stack(mapped, axis=1)

    root_translation = None
    if "smplx_global_transl" in data:
        root_translation = np.asarray(data["smplx_global_transl"], dtype=np.float64)

    result = {"joints_3d": joints_3d, "foot_contact": _foot_contact(data),
              "root_translation": root_translation}
    if "left_hand_pose" in data and "right_hand_pose" in data:
        left = axis_angle_to_matrix(np.asarray(data["left_hand_pose"], dtype=np.float64)
                                    .reshape(-1, 15, 3))
        right = axis_angle_to_matrix(np.asarray(data["right_hand_pose"], dtype=np.float64)
                                     .reshape(-1, 15, 3))
        result["hand_pose"] = np.stack([left, right], axis=1)
        result["hand_valid"] = np.ones(result["hand_pose"].shape[:2], dtype=bool)
    return result


def _foot_contact(data: dict):
    """(frames, 4) static probabilities in [left ankle, left foot, right ankle, right foot].

    ExMR reports per-foot ground contact plus six static logits (both ankles, both
    feet, both wrists). Prefer the logits: those four channels carry exactly the
    names the downstream foot lock reads.
    """
    if "static_conf_logits" in data:
        logits = np.asarray(data["static_conf_logits"], dtype=np.float64)
        if logits.shape[1] >= 4:
            return _sigmoid(logits[:, :4])
    if "foot_contact" in data:
        contact = np.asarray(data["foot_contact"], dtype=np.float64)
        if contact.ndim == 2 and contact.shape[1] == 2:
            return np.stack([contact[:, 0], contact[:, 0], contact[:, 1], contact[:, 1]], axis=1)
    return None


def _wsl_path(path: Path) -> str:
    """Windows path -> WSL path when the interpreter is a POSIX path."""
    text = str(path)
    if os.name != "nt" or text[1:3] != ":\\":
        return text
    drive = text[0].lower()
    rest = text[3:].replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def _exmr_paths():
    """(repo, interpreter) when both are configured and usable."""
    repo_value = os.environ.get(EXMR_REPO_ENV, "").strip()
    python_value = os.environ.get(EXMR_PYTHON_ENV, "").strip()
    if not repo_value or not python_value:
        return None
    repo = Path(repo_value).expanduser()
    if not (repo / "tools" / "demo.py").is_file():
        return None
    return repo, python_value


class ExmrExtractor:
    """Second backend: an ExMR checkout driven as a subprocess, mapped to our contract."""

    name = "exmr"
    hand_model = "exmr-handmr"
    weights_note = (
        "ExMR checkout + SAM 3D Body weights (gated, request access first) "
        "plus Sapiens2 and a person detector; see its docs/INSTALL.md"
    )

    def check(self, detect_hands: bool = False):
        results = [
            CheckResult(
                label="ExMR checkout        M2MR_EXMR_REPO",
                ok=_exmr_paths() is not None,
                hint="set M2MR_EXMR_REPO to a clone that contains tools/demo.py",
            ),
        ]
        repo_value = os.environ.get(EXMR_REPO_ENV, "").strip()
        if repo_value and _exmr_paths() is None:
            results.append(CheckResult(
                label="ExMR tools/demo.py", ok=False,
                hint=f"{repo_value} does not look like an ExMR checkout", invalid=True,
            ))
        results.append(CheckResult(
            label="SMPL-X body model ", ok=paths.SMPLX_NEUTRAL.is_file(),
            hint=str(paths.SMPLX_NEUTRAL),
        ))
        if detect_hands:
            results.append(CheckResult(
                label="MANO hand template",
                ok=paths.MANO_RIGHT_PKL.is_file() or paths.MANO_RIGHT_NPZ.is_file(),
                hint="needed to turn ExMR finger rotations into Mixamo bones",
            ))
        results.append(CheckResult(
            label="SAM 3D Body weights", ok=False,
            hint="upstream needs gated weights: request access on Hugging Face, then "
                 "follow the ExMR install guide; this line stays red until you do",
        ))
        return results

    def extract(self, source: Path, output_npz: Path, *, work_dir: Path,
                device: str = "cpu", verbose: bool = True,
                detect_hands: bool = False) -> Path:
        ready = _exmr_paths()
        if ready is None:
            raise RuntimeError(
                "ExMR is not configured: set M2MR_EXMR_REPO to an ExMR checkout and "
                "M2MR_EXMR_PYTHON to its interpreter (a WSL path on Windows)"
            )
        repo, interpreter = ready
        run_dir = Path(work_dir) / "exmr"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = self._command(repo, interpreter, source, run_dir)
        if verbose:
            print("  exmr           " + " ".join(str(part) for part in command))
        started = time.time()
        completed = subprocess.run(command, cwd=str(repo))
        if completed.returncode != 0:
            raise RuntimeError(f"ExMR exited with {completed.returncode}")
        results_npz = run_dir / "results.npz"
        if not results_npz.is_file():
            raise RuntimeError(f"ExMR finished but wrote no {results_npz}")
        with np.load(results_npz, allow_pickle=True) as payload:
            data = {key: payload[key] for key in payload.files}
        converted = convert_results(data)
        fps = float(data.get("fps", 30.0))
        extras: dict = {}
        if "hand_pose" in converted and detect_hands:
            extras["hand_pose"] = converted["hand_pose"]
            extras["hand_valid"] = converted["hand_valid"]
            extras["hand_pose_convention"] = np.array(HAND_POSE_CONVENTION)
            extras["hands"] = np.array("exmr")
            if paths.MANO_RIGHT_NPZ.is_file():
                with np.load(paths.MANO_RIGHT_NPZ) as mano:
                    extras["hand_template_joints"] = np.asarray(mano["J"], dtype=np.float32)
        write_skeleton_npz(
            output_npz,
            extractor=self.name,
            joints_3d=converted["joints_3d"],
            fps=fps,
            root_translation=converted.get("root_translation"),
            foot_contact=converted.get("foot_contact"),
            **extras,
        )
        if verbose:
            elapsed = time.time() - started
            print(f"  exmr done      {converted['joints_3d'].shape[0]} frames, {elapsed:.0f}s")
        return output_npz

    def _command(self, repo: Path, interpreter: str, source: Path,
                 run_dir: Path) -> list:
        """Build the demo.py call; an explicit command template wins."""
        override = os.environ.get(EXMR_COMMAND_ENV, "").strip()
        if override:
            filled = override.replace("{video}", _wsl_path(source)) \
                             .replace("{output_dir}", _wsl_path(run_dir))
            return filled.split()
        head: list = []
        if os.name == "nt" and interpreter.startswith("/"):
            head = ["wsl", "-e"]
        command = head + [interpreter, str(repo / "tools" / "demo.py"),
                          "--video", _wsl_path(source),
                          "--output_dir", _wsl_path(run_dir),
                          "--mode", os.environ.get(EXMR_MODE_ENV, "balanced")]
        if os.environ.get(EXMR_STATIC_ENV, "1") != "0":
            command.append("-s")
        if os.environ.get(EXMR_SNAP_ENV, "0") == "1":
            command.append("--snap_to_ground")
        return command


def convert_file(results_npz):
    """Convenience wrapper for scripts: read an ExMR results.npz and convert it."""
    with np.load(Path(results_npz), allow_pickle=True) as payload:
        return convert_results({key: payload[key] for key in payload.files})
