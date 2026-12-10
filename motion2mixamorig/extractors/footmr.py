"""FootMR extractor: GVHMR-family body motion with FootMR foot refinement.

FootMR (https://github.com/twehrbein/FootMR) is the 3DV 2026 foot module that ExMR
extends; it is also the reason we can stay independent of Meta's gated SAM 3D Body
weights. Everything it needs is public: GVHMR checkpoints, its own checkpoint from
the authors' server, YOLO, and optionally Sapiens.

The demo writes `<out>/.../hmr4d_results.pt` (hmr4d / GVHMR lineage). We read that
file here, turn `smpl_params_global` into the shared 24-joint contract with the
GVHMR helper, and derive foot contact when the model does not store it.

Environment:
    M2MR_FOOTMR_REPO     FootMR checkout (contains tools/demo.py)
    M2MR_FOOTMR_PYTHON   interpreter that can import its hmr4d (WSL path on Windows)
    M2MR_FOOTMR_STATIC   1 for a static camera (adds -s)          (default 1)
    M2MR_FOOTMR_SAPIENS  1 to use Sapiens 2D poses instead of ViTPose
    M2MR_FOOTMR_F_MM     full-frame focal length in mm, when known
    M2MR_FOOTMR_POSTPROC 0 to skip global post-processing (keeps fine motion)
    M2MR_FOOTMR_COMMAND  full command override; {video} and {output_root} replaced
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import paths
from .base import CheckResult, SMPL_JOINT_NAMES, write_skeleton_npz

FOOTMR_REPO_ENV = "M2MR_FOOTMR_REPO"
FOOTMR_PYTHON_ENV = "M2MR_FOOTMR_PYTHON"
FOOTMR_STATIC_ENV = "M2MR_FOOTMR_STATIC"
FOOTMR_SAPIENS_ENV = "M2MR_FOOTMR_SAPIENS"
FOOTMR_F_MM_ENV = "M2MR_FOOTMR_F_MM"
FOOTMR_POSTPROC_ENV = "M2MR_FOOTMR_POSTPROC"
FOOTMR_COMMAND_ENV = "M2MR_FOOTMR_COMMAND"
FOOTMR_RUNNER_ENV = "M2MR_FOOTMR_RUNNER"

# The SMPL-X parameters the GVHMR helper accepts; anything else in the file is ignored.
SMPLX_PARAM_KEYS = (
    "global_orient", "body_pose", "betas", "transl",
    "left_hand_pose", "right_hand_pose", "jaw_pose",
    "leye_pose", "reye_pose", "expression",
)

# Contact keys seen in hmr4d-family predictions, most specific first.
# Keys seen in hmr4d-family predictions (flattened as group/inner), most specific first.
# FootMR stores the six static logits under net_outputs; the flat top-level names cover
# other hmr4d variants and future renames.
CONTACT_KEYS = (
    "net_outputs/static_conf_logits",
    "static_conf_logits",
    "foot_contact",
    "pred_contact",
    "contact",
    "contacts",
)


def _to_numpy(value):
    """Torch tensor / list / ndarray -> float64 ndarray."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def flatten_prediction(payload) -> dict:
    """Flatten a hmr4d prediction dict to numeric arrays under group/key names.

    Torch objects are converted here; nested dicts are flattened with a `/` so
    `smpl_params_global/transl` stays distinguishable from the in-camera copy.
    """
    flat: dict = {}
    if not isinstance(payload, dict):
        return flat
    for key, value in payload.items():
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                try:
                    flat[f"{key}/{inner_key}"] = _to_numpy(inner_value)
                except (TypeError, ValueError):
                    continue
        elif isinstance(value, (int, float)):
            flat[key] = np.asarray(float(value))
    return flat


def load_prediction(path) -> dict:
    """Read hmr4d_results.pt into the flattened numeric dict used below."""
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return flatten_prediction(payload)


def params_from_prediction(flat: dict, group: str = "smpl_params_global") -> dict:
    """Pick the SMPL-X parameters out of the flattened prediction, as torch tensors."""
    import torch

    prefix = group + "/"
    picked = {key: flat[prefix + key] for key in SMPLX_PARAM_KEYS
              if (prefix + key) in flat}
    if "global_orient" not in picked:
        raise ValueError(f"prediction has no {prefix}global_orient")
    return {key: torch.from_numpy(np.asarray(value, dtype=np.float32))
            for key, value in picked.items()}


def derive_foot_contact(joints_3d: np.ndarray, fps: float, *,
                        speed_threshold: float = 0.05,
                        speed_width: float = 0.03) -> np.ndarray:
    """Fallback contact when the model stores none: static = slow in world space.

    Returns (frames, 4) = [left ankle, left foot, right ankle, right foot], the
    four channels the foot lock reads. A foot moving slower than
    `speed_threshold` metres per second counts as planted; `speed_width` softens
    the transition so the lock fades instead of switching.
    """
    joints = np.asarray(joints_3d, dtype=np.float64)
    count = len(joints)
    contact = np.zeros((count, 4), dtype=np.float64)
    if count < 2 or fps <= 0:
        return contact
    channels = ((7, 0), (10, 1), (8, 2), (11, 3))   # joint index, output channel
    for joint_index, channel in channels:
        track = joints[:, joint_index, :]
        speed = np.linalg.norm(np.gradient(track, axis=0), axis=1) * float(fps)
        contact[:, channel] = 1.0 / (1.0 + np.exp((speed - speed_threshold) / max(1e-6, speed_width)))
    return contact


def normalize_contact(values, frames: int):
    """Map whatever contact the model stored onto (frames, 4); None when unusable."""
    array = np.squeeze(_to_numpy(values))   # (1, frames, 6) -> (frames, 6)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or len(array) != frames:
        return None
    if array.shape[1] >= 6:
        return 1.0 / (1.0 + np.exp(-np.clip(array[:, :4], -60.0, 60.0)))
    if array.shape[1] == 4:
        return array
    if array.shape[1] == 2:
        return np.stack([array[:, 0], array[:, 0], array[:, 1], array[:, 1]], axis=1)
    return None


def convert_results(flat: dict, joints_3d: np.ndarray, fps: float) -> dict:
    """Join the joints with the best available contact; pure, so tests can drive it."""
    joints = np.asarray(joints_3d, dtype=np.float64)
    contact = None
    for key in CONTACT_KEYS:
        for candidate in (key, f"smpl_params_global/{key}"):
            if candidate in flat:
                contact = normalize_contact(flat[candidate], len(joints))
                if contact is not None:
                    break
        if contact is not None:
            break
    if contact is None:
        contact = derive_foot_contact(joints, fps)
    root_translation = flat.get("smpl_params_global/transl")
    if root_translation is not None:
        root_translation = np.asarray(root_translation, dtype=np.float64)
    return {"joints_3d": joints, "foot_contact": contact,
            "root_translation": root_translation}


def _wsl_path(path: Path) -> str:
    """Windows path -> WSL path; an already-POSIX path just needs slashes."""
    text = str(path)
    normalized = text.replace("\\", "/")
    if normalized.startswith("/"):      # already POSIX, or a POSIX path rendered as Windows
        return normalized
    if os.name != "nt" or text[1:3] != ":\\":
        return text
    drive = text[0].lower()
    rest = text[3:].replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def _path_exists(path, want: str = "-f") -> bool:
    """File/dir exists, asking WSL when the path lives on the other side."""
    local = Path(str(path))
    if want == "-d":
        if local.is_dir():
            return True
    elif local.is_file():
        return True
    # Path(...) on Windows renders POSIX paths with backslashes; WSL needs slashes.
    text = str(path).replace("\\", "/")
    if os.name == "nt" and text.startswith("/"):
        try:
            completed = subprocess.run(["wsl", "-e", "test", want, text],
                                       capture_output=True, timeout=30)
            return completed.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    return False


def _footmr_paths():
    """(repo, interpreter) when both are configured and usable."""
    repo_value = os.environ.get(FOOTMR_REPO_ENV, "").strip()
    python_value = os.environ.get(FOOTMR_PYTHON_ENV, "").strip()
    if not repo_value or not python_value:
        return None
    repo = Path(repo_value).expanduser()
    if _path_exists(repo / "tools" / "demo.py"):
        return repo, python_value
    # A bare POSIX path is a WSL checkout: Windows cannot stat it, so trust the
    # operator and let the subprocess fail loudly if the path is wrong.
    if os.name == "nt" and repo_value.startswith("/") and python_value.startswith("/"):
        return repo, python_value
    return None


def prepare_hands_cache(target: Path, footmr_cache: Path) -> Path:
    """Lay out the files the HaMeR pass expects, from a FootMR cache directory.

    HaMeR wants `<dir>/0_input_video.mp4`, `<dir>/vitpose.pt` and
    `<dir>/preprocess/bbx.pt`; FootMR keeps the 2D pose under `preprocess/`.
    Copies are used instead of links so the layout works on Windows too.
    """
    import shutil

    target.mkdir(parents=True, exist_ok=True)
    (target / "preprocess").mkdir(parents=True, exist_ok=True)
    pairs = (
        (footmr_cache / "0_input_video.mp4", target / "0_input_video.mp4"),
        (footmr_cache / "preprocess" / "vitpose.pt", target / "vitpose.pt"),
        (footmr_cache / "preprocess" / "bbx.pt", target / "preprocess" / "bbx.pt"),
    )
    for source, destination in pairs:
        if source.is_file() and not destination.is_file():
            shutil.copy2(source, destination)
    return target


class FootmrExtractor:
    """Second backend without gated weights: FootMR checkout as a subprocess."""

    name = "footmr"
    hand_model = "hamer"          # fingers still come from our HaMeR pass
    weights_note = (
        "FootMR checkout + its checkpoint (authors' server), GVHMR checkpoints, "
        "YOLO; optional Sapiens. No gated Meta weights."
    )

    def check(self, detect_hands: bool = False):
        repo_value = os.environ.get(FOOTMR_REPO_ENV, "").strip()
        results = [
            CheckResult(
                label="FootMR checkout      M2MR_FOOTMR_REPO",
                ok=_footmr_paths() is not None,
                hint="set M2MR_FOOTMR_REPO to a clone that contains tools/demo.py",
            ),
            CheckResult(
                label="SMPL-X body model ", ok=paths.SMPLX_NEUTRAL.is_file(),
                hint=str(paths.SMPLX_NEUTRAL),
            ),
        ]
        if repo_value and _footmr_paths() is None:
            results.append(CheckResult(
                label="FootMR tools/demo.py", ok=False,
                hint=f"{repo_value} does not look like a FootMR checkout", invalid=True,
            ))
        ready = _footmr_paths()
        checkpoints = (ready[0] / "inputs" / "checkpoints") if ready else None
        results.append(CheckResult(
            label="FootMR checkpoints",
            ok=bool(checkpoints and _path_exists(checkpoints, "-d")),
            hint=("see its docs/INSTALL.md: footmr_checkpoint.ckpt from the authors' "
                  "server, plus GVHMR checkpoints, yolo11*/v8*, and pytorch3d in the env"),
        ))
        if detect_hands:
            from .hamer import hand_requirements

            results.extend(hand_requirements())
        return results

    def extract(self, source: Path, output_npz: Path, *, work_dir: Path,
                device: str = "cpu", verbose: bool = True,
                detect_hands: bool = False) -> Path:
        ready = _footmr_paths()
        if ready is None:
            raise RuntimeError(
                "FootMR is not configured: set M2MR_FOOTMR_REPO to a FootMR checkout "
                "and M2MR_FOOTMR_PYTHON to its interpreter (a WSL path on Windows)"
            )
        repo, interpreter = ready
        run_root = Path(work_dir) / "footmr"
        run_root.mkdir(parents=True, exist_ok=True)
        hands_cache_request = Path(work_dir) / "footmr_hands" if detect_hands else None
        command = self._command(repo, interpreter, source, run_root,
                                hands_cache=hands_cache_request)
        if verbose:
            print("  footmr         " + " ".join(str(part) for part in command))
        started = time.time()
        # With `wsl -e` the Windows side cannot chdir into the checkout; the runner
        # chdirs into it once it starts.
        run_cwd = None if (os.name == "nt" and interpreter.startswith("/")) else str(repo)
        completed = subprocess.run(command, cwd=run_cwd)
        if completed.returncode != 0:
            raise RuntimeError(f"FootMR exited with {completed.returncode}")
        candidates = sorted(run_root.rglob("hmr4d_results.pt"))
        if not candidates:
            raise RuntimeError(f"FootMR finished but wrote no hmr4d_results.pt under {run_root}")
        results_pt = candidates[-1]
        flat = load_prediction(results_pt)
        params = params_from_prediction(flat)
        # GVHMR's joint helper reads its body-model root from the environment; the
        # normal pipeline sets that up, a direct extract() call has to do it here.
        paths.export_gvhmr_env()
        from .gvhmr import joints_world_from_smplx

        joints = joints_world_from_smplx(params, device="cpu")
        fps = float(flat.get("fps", 30.0))
        converted = convert_results(flat, joints, fps)
        extras: dict = {}
        camera = flat.get("K_fullimg")
        if camera is not None and np.asarray(camera).shape[-2:] == (3, 3):
            extras["camera"] = np.asarray(camera, dtype=np.float32)
        extras["video"] = np.array(str(source))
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
            print(f"  footmr done    {converted['joints_3d'].shape[0]} frames, {elapsed:.0f}s")
        if detect_hands and os.environ.get("M2MR_FOOTMR_HANDS", "0") == "1":
            # FootMR deletes its preprocessing cache once the model has run, so the
            # 2D pose/boxes HaMeR wants may be gone. Hands stay optional here: the
            # body+feet result is still useful, and GVHMR remains the backend that
            # produces fingers.
            hands_cache = Path(work_dir) / "footmr_hands"
            ready = all((hands_cache / name).is_file() for name in (
                "0_input_video.mp4", "vitpose.pt", "preprocess/bbx.pt"))
            if not ready and verbose:
                print("  footmr         no hand cache; fingers skipped (use --set-extractor gvhmr for hands)")
            else:
                from .hamer import detect_and_append

                detect_and_append(
                    hands_cache, output_npz, len(converted["joints_3d"]),
                    device=device, verbose=verbose,
                )
        elif detect_hands and verbose:
            print("  footmr         fingers skipped: this backend is body+feet; "
                  "use --set-extractor gvhmr when you need HaMeR hands")
        return output_npz

    def _command(self, repo: Path, interpreter: str, source: Path,
                 run_root: Path, hands_cache=None) -> list:
        """Build the demo.py call; an explicit command template wins."""
        override = os.environ.get(FOOTMR_COMMAND_ENV, "").strip()
        if override:
            filled = override.replace("{video}", _wsl_path(source)) \
                             .replace("{output_root}", _wsl_path(run_root))
            return filled.split()
        head: list = []
        if os.name == "nt" and interpreter.startswith("/"):
            head = ["wsl", "-e"]

        # A runner script skips the preview render, which needs SMPL (a separate
        # registration from SMPL-X) and several minutes we do not need. Without
        # one, fall back to the upstream demo so the call still works.
        runner = os.environ.get(FOOTMR_RUNNER_ENV, "").strip()
        if runner:
            command = head + [interpreter, runner,
                              "--repo", _wsl_path(repo),
                              "--video", _wsl_path(source),
                              "--output-root", _wsl_path(run_root),
                              "--static-camera",
                              "--no-postproc"]
            if os.environ.get(FOOTMR_STATIC_ENV, "1") == "0":
                command.remove("--static-camera")
            if os.environ.get(FOOTMR_POSTPROC_ENV, "1") != "0":
                command.remove("--no-postproc")
            if os.environ.get(FOOTMR_SAPIENS_ENV, "0") == "1":
                command.append("--use-sapiens")
            if hands_cache is not None:
                command += ["--hands-cache", _wsl_path(hands_cache)]
            focal = os.environ.get(FOOTMR_F_MM_ENV, "").strip()
            if focal:
                command += ["--focal-mm", focal]
            return command

        command = head + [interpreter, str(repo / "tools" / "demo.py"),
                          "--video", _wsl_path(source),
                          "--output_root", _wsl_path(run_root)]
        if os.environ.get(FOOTMR_STATIC_ENV, "1") != "0":
            command.append("-s")
        if os.environ.get(FOOTMR_SAPIENS_ENV, "0") == "1":
            command.append("--use_sapiens")
        if os.environ.get(FOOTMR_POSTPROC_ENV, "1") == "0":
            command.append("--no_postproc")
        focal = os.environ.get(FOOTMR_F_MM_ENV, "").strip()
        if focal:
            command += ["--f_mm", focal]
        return command


def convert_file(results_pt, fps: float = 30.0) -> dict:
    """Convenience wrapper for scripts: read hmr4d_results.pt and convert it."""
    flat = load_prediction(results_pt)
    params = params_from_prediction(flat)
    from .gvhmr import joints_world_from_smplx

    return convert_results(flat, joints_world_from_smplx(params, device="cpu"), fps)
