import numpy as np

from .calibration import assign_modes
from .data import LABEL_COLUMN
from .metrics import sigmoid

DISTANCE_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 70.0)
TIME_GRID = (0.0, 1.0, 3.0, 6.0, 12.0, 24.0, 36.0, 48.0, 72.0, 96.0, 120.0)
JOINT_DISTANCES = (0.05, 1.0, 5.0, 20.0, 50.0)
JOINT_TIMES = (1.0, 12.0, 48.0, 120.0)
BASE_DISTANCE_KM = 0.05
BASE_TIME_HOURS = 1.0
TOLERANCE = 1e-9
MAX_STEP_DROP_SHARE = 0.5
COLLAPSE_RATIO = 0.05


def select_templates(table, raw, maximum=40):
    labels = table[LABEL_COLUMN].to_numpy()
    normal = ~raw.is_direct_claim
    base = normal & (labels == 1) & (raw.lost_image_count > 0) & raw.has_description
    strong = base & (raw.image_similarity_max >= 0.75) & (raw.image_similarity_max <= 0.95)
    index = np.flatnonzero(strong)
    if len(index) < 5:
        index = np.flatnonzero(base)
    if len(index) == 0:
        raise ValueError("no positive pairs with images are available for behaviour templates")
    if len(index) > maximum:
        positions = (np.arange(maximum) * (len(index) / maximum)).astype(int)
        index = index[positions]
    return raw.take(index)


def make_predictor(model, builder, calibrators):
    def predict(raw):
        scalars, categories = builder.transform(raw)
        logits = model.predict_logits(scalars, categories)
        if calibrators is None:
            return sigmoid(logits)
        modes = assign_modes(raw.is_direct_claim, raw.lost_image_count > 0)
        return calibrators.calibrate(logits, modes)

    return predict


def _with_values(templates, **values):
    moved = templates.copy()
    count = len(moved)
    for name, value in values.items():
        current = getattr(moved, name)
        setattr(moved, name, np.full(count, value, dtype=current.dtype))
    return moved


def _sweep(predict, templates, field, grid, fixed):
    curves = np.zeros((len(grid), len(templates)))
    for position, value in enumerate(grid):
        values = dict(fixed)
        values[field] = value
        curves[position] = predict(_with_values(templates, **values))
    return curves


def _summarize_sweep(grid, curves):
    mean_curve = curves.mean(axis=1)
    differences = np.diff(curves, axis=0)
    monotone_share = float(np.mean(np.all(differences <= TOLERANCE, axis=0)))
    start = max(float(mean_curve[0]), 1e-9)
    drops = (mean_curve[:-1] - mean_curve[1:]) / start
    max_drop = float(drops.max()) if len(drops) else 0.0
    return {
        "grid": [float(value) for value in grid],
        "mean": [float(value) for value in mean_curve],
        "min": [float(value) for value in curves.min(axis=1)],
        "max": [float(value) for value in curves.max(axis=1)],
        "monotone_template_share": monotone_share,
        "max_relative_step_drop": max_drop,
    }


def run_behavior_tests(predict, templates):
    count = len(templates)
    distance_curves = _sweep(
        predict, templates, "distance_km", DISTANCE_GRID, {"time_difference_hours": BASE_TIME_HOURS}
    )
    time_curves = _sweep(
        predict, templates, "time_difference_hours", TIME_GRID, {"distance_km": BASE_DISTANCE_KM}
    )
    distance_summary = _summarize_sweep(DISTANCE_GRID, distance_curves)
    time_summary = _summarize_sweep(TIME_GRID, time_curves)
    joint = []
    for distance in JOINT_DISTANCES:
        row = []
        for hours in JOINT_TIMES:
            moved = _with_values(templates, distance_km=distance, time_difference_hours=hours)
            row.append(float(predict(moved).mean()))
        joint.append(row)
    base_value = joint[0][0]
    far_only = float(predict(_with_values(templates, distance_km=JOINT_DISTANCES[-1], time_difference_hours=JOINT_TIMES[0])).mean())
    late_only = float(predict(_with_values(templates, distance_km=JOINT_DISTANCES[0], time_difference_hours=JOINT_TIMES[-1])).mean())
    both = joint[-1][-1]
    joint_summary = {
        "distances_km": list(JOINT_DISTANCES),
        "times_hours": list(JOINT_TIMES),
        "mean_probability": joint,
        "base": base_value,
        "far_only": far_only,
        "late_only": late_only,
        "far_and_late": both,
        "joint_drop": base_value - both,
        "sum_of_individual_drops": (base_value - far_only) + (base_value - late_only),
    }
    base_distance = {"distance_km": BASE_DISTANCE_KM, "time_difference_hours": BASE_TIME_HOURS}
    full = predict(_with_values(templates, **base_distance))
    no_image = predict(_with_values(templates, lost_image_count=0, image_similarity_max=0.0, **base_distance))
    degraded_template = _with_values(templates, **base_distance)
    degraded_template.description_similarity = np.clip(degraded_template.description_similarity - 0.15, 0.0, 1.0)
    degraded = predict(degraded_template)
    both_template = _with_values(templates, lost_image_count=0, image_similarity_max=0.0, **base_distance)
    both_template.description_similarity = np.clip(both_template.description_similarity - 0.15, 0.0, 1.0)
    neither = predict(both_template)
    direct_template = _with_values(templates, is_direct_claim=True, has_description=False, description_similarity=0.0, **base_distance)
    direct_full = predict(direct_template)
    direct_no_image = predict(
        _with_values(templates, is_direct_claim=True, has_description=False, description_similarity=0.0,
                     lost_image_count=0, image_similarity_max=0.0, **base_distance)
    )
    evidence = {
        "full_evidence": float(full.mean()),
        "image_removed": float(no_image.mean()),
        "description_degraded": float(degraded.mean()),
        "image_removed_and_description_degraded": float(neither.mean()),
        "direct_claim_with_image": float(direct_full.mean()),
        "direct_claim_without_image": float(direct_no_image.mean()),
        "image_removed_ratio": float(no_image.mean() / max(full.mean(), 1e-9)),
        "description_degraded_ratio": float(degraded.mean() / max(full.mean(), 1e-9)),
        "removal_never_raises_share": float(np.mean((no_image <= full + TOLERANCE) & (degraded <= full + TOLERANCE))),
    }
    checks = [
        {
            "name": "distance_sweep_non_increasing",
            "passed": distance_summary["monotone_template_share"] == 1.0,
            "detail": "share of templates=%.3f" % distance_summary["monotone_template_share"],
            "informational": False,
        },
        {
            "name": "time_sweep_non_increasing",
            "passed": time_summary["monotone_template_share"] == 1.0,
            "detail": "share of templates=%.3f" % time_summary["monotone_template_share"],
            "informational": False,
        },
        {
            "name": "distance_sweep_without_sudden_drop",
            "passed": distance_summary["max_relative_step_drop"] <= MAX_STEP_DROP_SHARE,
            "detail": "largest single-step drop=%.3f of starting value" % distance_summary["max_relative_step_drop"],
            "informational": False,
        },
        {
            "name": "time_sweep_without_sudden_drop",
            "passed": time_summary["max_relative_step_drop"] <= MAX_STEP_DROP_SHARE,
            "detail": "largest single-step drop=%.3f of starting value" % time_summary["max_relative_step_drop"],
            "informational": False,
        },
        {
            "name": "evidence_removal_does_not_raise_probability",
            "passed": evidence["removal_never_raises_share"] == 1.0,
            "detail": "share of templates=%.3f" % evidence["removal_never_raises_share"],
            "informational": False,
        },
        {
            "name": "single_evidence_loss_does_not_collapse_probability",
            "passed": evidence["image_removed_ratio"] >= COLLAPSE_RATIO and evidence["description_degraded_ratio"] >= COLLAPSE_RATIO,
            "detail": "image_removed_ratio=%.3f description_degraded_ratio=%.3f"
            % (evidence["image_removed_ratio"], evidence["description_degraded_ratio"]),
            "informational": False,
        },
        {
            "name": "joint_far_and_late_drop_exceeds_sum_of_individual_drops",
            "passed": joint_summary["joint_drop"] + TOLERANCE >= joint_summary["sum_of_individual_drops"],
            "detail": "joint=%.4f sum_individual=%.4f" % (joint_summary["joint_drop"], joint_summary["sum_of_individual_drops"]),
            "informational": True,
        },
    ]
    return {
        "templates": int(count),
        "distance_sweep": distance_summary,
        "time_sweep": time_summary,
        "joint": joint_summary,
        "evidence": evidence,
        "checks": checks,
        "required_checks_passed": all(item["passed"] for item in checks if not item["informational"]),
    }
