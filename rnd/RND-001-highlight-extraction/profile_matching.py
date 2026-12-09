"""Fit geometric ghost profiles to linear RGB reference layers using NumPy."""

import json
import operator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from distortion import prepare_image
from flare import Ghost, _vector, prepare_ghosts, render_ghosts_cpu


@dataclass(frozen=True)
class CalibrationFrame:
    rgb: np.ndarray
    source_xy: tuple[float, float]
    source_rgb: tuple[float, float, float]
    optical_center_xy: tuple[float, float] | None = None


@dataclass(frozen=True)
class GhostProfile:
    shape: tuple[int, int]
    ghosts: tuple[Ghost, ...]
    color_space: str = "ACEScg"


def save_profile(path, profile):
    _validate_profile(profile)
    document = dict(version=1, model="geometric_ghosts", **asdict(profile))
    Path(path).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_profile(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(document) != {"version", "model", "shape", "ghosts", "color_space"}:
        raise ValueError("Unexpected ghost profile fields")
    if document["version"] != 1 or document["model"] != "geometric_ghosts":
        raise ValueError("Unsupported ghost profile model or version")
    ghosts = tuple(Ghost(**dict(item, tint=tuple(item["tint"]))) for item in document["ghosts"])
    profile = GhostProfile(tuple(document["shape"]), ghosts, document["color_space"])
    _validate_profile(profile)
    return profile


def _validate_profile(profile):
    if profile.color_space not in ("ACEScg", "Rec.709"):
        raise ValueError("Expected a supported linear RGB color space")
    if not profile.ghosts:
        raise ValueError("Expected at least one ghost")
    prepare_ghosts(profile.shape, (0, 0), (1, 1, 1), profile.ghosts, None)


def _prepare_frames(frames):
    prepared = []
    for frame in frames:
        rgb = prepare_image(frame.rgb)
        if not np.isfinite(rgb).all():
            raise ValueError("Calibration layers must contain finite values")
        source = _vector(frame.source_xy, 2, "Source position")
        color = _vector(frame.source_rgb, 3, "Source RGB")
        center = (_vector(frame.optical_center_xy, 2, "Optical center")
                  if frame.optical_center_xy is not None
                  else np.array([(rgb.shape[1] - 1) / 2, (rgb.shape[0] - 1) / 2]))
        prepared.append(CalibrationFrame(rgb, tuple(source), tuple(color), tuple(center)))
    if not prepared or len({frame.rgb.shape for frame in prepared}) != 1:
        raise ValueError("Expected calibration layers with one common RGB frame size")
    if not any(np.linalg.norm(np.subtract(f.source_xy, f.optical_center_xy)) > 1e-6 for f in prepared):
        raise ValueError("A source must be off the optical center to fit ghost positions")
    if np.any(np.max(np.abs([f.source_rgb for f in prepared]), axis=0) == 0):
        raise ValueError("Each source RGB channel must be nonzero in at least one reference")
    if not any(np.any(frame.rgb != 0) for frame in prepared):
        raise ValueError("Expected a nonzero reference layer")
    return prepared


def _nonnegative_gains(design, target):
    gram = design.T @ design
    rhs = design.T @ target
    gains = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(128):
        previous = gains.copy()
        for index in range(len(gains)):
            diagonal = gram[index, index]
            if diagonal > 0:
                gains[index] = max(0, gains[index] + (rhs[index] - gram[index] @ gains) / diagonal)
        if np.max(np.abs(gains - previous)) <= 1e-10 * max(1.0, float(np.max(gains))):
            break
    return gains


def fit_ghost_profile(frames, initial_ghosts, *, factor_bounds=(-2.0, 2.0),
                      radius_bounds=(0.5, 64.0), max_sweeps=160, color_space="ACEScg"):
    """Fit bounded geometry and nonnegative per-channel gains from isolated ghost layers."""
    frames = _prepare_frames(frames)
    initial = tuple(initial_ghosts)
    shape = frames[0].rgb.shape[:2]
    _validate_profile(GhostProfile(shape, initial, color_space))
    lower = np.array([factor_bounds[0], radius_bounds[0]], dtype=np.float64)
    upper = np.array([factor_bounds[1], radius_bounds[1]], dtype=np.float64)
    if (not np.isfinite([lower, upper]).all() or np.any(lower >= upper) or lower[1] <= 0):
        raise ValueError("Expected finite increasing geometry bounds and a positive minimum radius")
    max_sweeps = operator.index(max_sweeps)
    if max_sweeps <= 0:
        raise ValueError("Expected a positive sweep limit")
    geometry = np.array([(g.position_factor, g.radius_px) for g in initial], dtype=np.float64)
    if np.any(geometry < lower) or np.any(geometry > upper):
        raise ValueError("Initial geometry must lie inside the search bounds")
    target = np.concatenate([frame.rgb.reshape(-1, 3) for frame in frames]).astype(np.float64)
    colors = np.concatenate([np.broadcast_to(frame.source_rgb, (frame.rgb.size // 3, 3))
                             for frame in frames])
    evaluations = 0

    def evaluate(candidate):
        nonlocal evaluations
        evaluations += 1
        columns = []
        for factor, radius in candidate:
            basis = [render_ghosts_cpu(shape, frame.source_xy, (1, 1, 1),
                                      [Ghost(factor, radius)], optical_center_xy=frame.optical_center_xy)
                     [..., 0].ravel() for frame in frames]
            columns.append(np.concatenate(basis))
        basis = np.stack(columns, axis=1).astype(np.float64)
        if np.any(np.sum(basis * basis, axis=0) == 0):
            return float("inf"), None, None
        gains = np.empty((len(initial), 3), dtype=np.float64)
        predicted = np.empty_like(target)
        ranks = []
        for channel in range(3):
            design = basis * colors[:, channel, None]
            gains[:, channel] = _nonnegative_gains(design, target[:, channel])
            predicted[:, channel] = design @ gains[:, channel]
            ranks.append(int(np.linalg.matrix_rank(design)))
        return float(np.mean((predicted - target) ** 2)), gains, ranks

    initial_error, _, _ = evaluate(geometry)
    if not np.isfinite(initial_error):
        raise ValueError("Every initial ghost must have visible support in a reference")
    error, gains, ranks = evaluate(geometry)
    steps = (upper - lower) / 16
    tolerance = np.array([1e-5, 1e-3])
    converged = False
    for sweep in range(max_sweeps):
        improved = False
        for ghost in range(len(initial)):
            for parameter in range(2):
                for sign in (-1, 1):
                    candidate = geometry.copy()
                    candidate[ghost, parameter] = np.clip(
                        candidate[ghost, parameter] + sign * steps[parameter], lower[parameter], upper[parameter],
                    )
                    candidate_error, candidate_gains, candidate_ranks = evaluate(candidate)
                    if candidate_error < error:
                        geometry, error, gains, ranks = candidate, candidate_error, candidate_gains, candidate_ranks
                        improved = True
        if not improved:
            steps *= 0.5
        if np.all(steps <= tolerance):
            converged = True
            break
    ghosts = []
    for (factor, radius), gain in zip(geometry, gains):
        intensity = float(np.mean(gain))
        tint = tuple(gain / intensity) if intensity > 0 else (1.0, 1.0, 1.0)
        ghosts.append(Ghost(float(factor), float(radius), tint, intensity))
    profile = GhostProfile(shape, tuple(ghosts), color_space)
    _validate_profile(profile)
    target_rms = float(np.sqrt(np.mean(target * target)))
    metrics = {
        "rmse": float(np.sqrt(error)),
        "relative_rmse": float(np.sqrt(error) / target_rms),
        "initial_relative_rmse": float(np.sqrt(initial_error) / target_rms),
        "converged": converged,
        "sweeps": sweep + 1,
        "evaluations": evaluations,
        "geometry_step": steps.tolist(),
        "gain_design_rank_rgb": ranks,
        "ghost_count": len(initial),
        "reference_count": len(frames),
        "parameters_at_bound": bool(np.any(np.isclose(geometry, lower, atol=1e-5, rtol=0))
                                    or np.any(np.isclose(geometry, upper, atol=1e-5, rtol=0))),
    }
    return profile, metrics
