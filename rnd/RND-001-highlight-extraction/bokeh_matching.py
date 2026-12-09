"""Fit fixed-radius cat-eye bokeh from paired linear RGB input and output layers."""

import json
import operator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from aperture import aperture_settings, field_grid_size, render_bokeh_cpu
from distortion import prepare_image
from highlights import prepare


@dataclass(frozen=True)
class BokehCalibrationFrame:
    rgb: np.ndarray
    reference: np.ndarray


@dataclass(frozen=True)
class BokehProfile:
    shape: tuple[int, int]
    radius: float
    cat_eye: float
    gain: float = 1.0
    blades: int = 0
    rotation: float = 0.0
    roundness: float = 0.0
    low: float = 1.0
    high: float = 2.0
    color_space: str = "ACEScg"

    def render_settings(self):
        settings = asdict(self)
        del settings["shape"]
        return settings


def _validate_profile(profile):
    height, width = map(operator.index, profile.shape)
    if height <= 0 or width <= 0:
        raise ValueError("Expected positive calibration dimensions")
    aperture_settings(profile.radius, profile.blades, profile.rotation, profile.roundness)
    field_grid_size(profile.cat_eye)
    prepare(np.zeros((1, 1, 3), dtype=np.float32), profile.low, profile.high, profile.gain, profile.color_space)


def save_bokeh_profile(path, profile):
    _validate_profile(profile)
    document = dict(version=1, model="fixed_radius_bokeh", **asdict(profile))
    Path(path).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_bokeh_profile(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("version") != 1 or document.get("model") != "fixed_radius_bokeh":
        raise ValueError("Unsupported bokeh profile model or version")
    expected = {"version", "model", *BokehProfile.__dataclass_fields__}
    if set(document) != expected:
        raise ValueError("Unexpected bokeh profile fields")
    del document["version"], document["model"]
    document["shape"] = tuple(document["shape"])
    profile = BokehProfile(**document)
    _validate_profile(profile)
    return profile


def fit_bokeh_profile(frames, initial_profile, *, radius_bounds=(0, 16),
                      cat_eye_bounds=(0, 1), refinements=5):
    """Search geometry on a coarse-to-fine grid and solve one nonnegative global gain."""
    _validate_profile(initial_profile)
    pairs = []
    for frame in frames:
        rgb, reference = prepare_image(frame.rgb), prepare_image(frame.reference)
        if rgb.shape != reference.shape or rgb.shape[:2] != tuple(initial_profile.shape):
            raise ValueError("All input and reference layers must match the profile dimensions")
        if not np.isfinite(rgb).all() or not np.isfinite(reference).all():
            raise ValueError("Expected finite calibration layers")
        pairs.append((rgb, reference))
    if not pairs:
        raise ValueError("Expected at least one paired calibration layer")
    bounds = np.asarray((radius_bounds, cat_eye_bounds), dtype=np.float64)
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])
            or bounds[0, 0] < 0 or bounds[0, 1] > 16 or bounds[1, 0] < 0 or bounds[1, 1] > 1):
        raise ValueError("Expected increasing bounds within radius 0–16 and cat-eye 0–1")
    refinements = operator.index(refinements)
    if refinements < 0:
        raise ValueError("Expected a nonnegative refinement count")
    target = np.concatenate([reference.ravel() for _, reference in pairs]).astype(np.float64)
    target_power = float(target @ target)
    if target_power == 0:
        raise ValueError("Expected nonzero reference energy")
    evaluations = 0
    cache = {}

    def evaluate(radius, cat_eye):
        nonlocal evaluations
        key = (float(radius), float(cat_eye))
        if key in cache:
            return cache[key]
        profile = replace(initial_profile, radius=key[0], cat_eye=key[1], gain=1.0)
        predicted = np.concatenate([render_bokeh_cpu(rgb, **profile.render_settings()).ravel()
                                    for rgb, _ in pairs]).astype(np.float64)
        power = float(predicted @ predicted)
        gain = max(0.0, float(predicted @ target) / power) if power > 0 else 0.0
        residual = predicted * gain - target
        result = (float(residual @ residual), gain)
        cache[key] = result
        evaluations += 1
        return result

    error, gain = evaluate(initial_profile.radius, initial_profile.cat_eye)
    if gain <= 0:
        raise ValueError("Initial model must produce a positive response correlated with the reference")
    initial_error = error
    best = np.array([initial_profile.radius, initial_profile.cat_eye])
    if np.any(best < bounds[:, 0]) or np.any(best > bounds[:, 1]):
        raise ValueError("Initial radius and cat-eye must lie inside the search bounds")
    region = bounds.copy()
    for level in range(refinements + 1):
        samples = 9 if level == 0 else 5
        axes = [np.linspace(*interval, samples) for interval in region]
        step = (region[:, 1] - region[:, 0]) / (samples - 1)
        for radius in axes[0]:
            for cat_eye in axes[1]:
                candidate_error, candidate_gain = evaluate(radius, cat_eye)
                if candidate_error < error:
                    best, error, gain = np.array([radius, cat_eye]), candidate_error, candidate_gain
        region = np.stack((np.maximum(bounds[:, 0], best - step),
                           np.minimum(bounds[:, 1], best + step)), axis=1)
    fitted = replace(initial_profile, radius=float(best[0]), cat_eye=float(best[1]), gain=gain)
    _validate_profile(fitted)
    # Equal endpoint scores alone do not prove identifiability. Report actual frame variation.
    endpoints = []
    for cat_eye in bounds[1]:
        settings = replace(fitted, cat_eye=float(cat_eye), gain=1.0).render_settings()
        endpoints.append(np.concatenate([render_bokeh_cpu(rgb, **settings).ravel() for rgb, _ in pairs]))
    sensitivity = float(np.linalg.norm(endpoints[1] - endpoints[0])
                        / max(float(np.linalg.norm(endpoints[0])), np.finfo(np.float32).tiny))
    metrics = {
        "rmse": float(np.sqrt(error / target.size)),
        "relative_rmse": float(np.sqrt(error / target_power)),
        "initial_relative_rmse": float(np.sqrt(initial_error / target_power)),
        "evaluations": evaluations,
        "refinements": refinements,
        "final_grid_step": step.tolist(),
        "cat_eye_endpoint_relative_change": sensitivity,
        "parameters_at_bound": bool(np.any(np.isclose(best, bounds[:, 0], atol=1e-6, rtol=0))
                                    or np.any(np.isclose(best, bounds[:, 1], atol=1e-6, rtol=0))),
        "reference_count": len(pairs),
    }
    return fitted, metrics
