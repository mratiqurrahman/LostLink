import numpy as np

from mira_net.calibration import (
    IsotonicCalibrator,
    ModeCalibrators,
    PlattCalibrator,
    assign_modes,
    compute_thresholds,
)
from mira_net.metrics import sigmoid


def test_platt_recovers_known_mapping():
    rng = np.random.default_rng(0)
    logits = rng.normal(0.0, 2.0, size=20000)
    labels = (rng.random(20000) < sigmoid(2.0 * logits - 1.0)).astype(float)
    fitted = PlattCalibrator().fit(logits, labels)
    assert abs(fitted.scale - 2.0) < 0.15 and abs(fitted.shift + 1.0) < 0.15
    probabilities = fitted.predict(np.linspace(-5, 5, 50))
    assert np.all(np.diff(probabilities) >= 0)


def test_isotonic_is_monotone_and_bounded():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=500)
    labels = (rng.random(500) < sigmoid(logits)).astype(float)
    fitted = IsotonicCalibrator().fit(logits, labels)
    probabilities = fitted.predict(np.linspace(-6, 6, 200))
    assert np.all(np.diff(probabilities) >= -1e-12)
    assert probabilities.min() > 0.0 and probabilities.max() < 1.0


def build_logits(rng, informative_modes):
    count = 4000
    modes = rng.choice(["image", "no_image", "direct_claim"], size=count)
    labels = (rng.random(count) < 0.1).astype(float)
    logits = np.where(labels == 1, rng.normal(1.0, 1.0, count), rng.normal(-1.5, 1.0, count))
    for mode in ("image", "no_image", "direct_claim"):
        if mode not in informative_modes:
            selected = modes == mode
            logits[selected] = np.where(labels[selected] == 1, rng.normal(-1.0, 1.0, selected.sum()), rng.normal(0.0, 1.0, selected.sum()))
    return logits, labels, modes


def test_mode_calibrators_use_separate_fits_for_informative_modes():
    rng = np.random.default_rng(2)
    logits, labels, modes = build_logits(rng, ("image", "no_image", "direct_claim"))
    calibrators = ModeCalibrators.fit(logits, labels, modes)
    assert all(info["kind"].startswith("platt") or info["kind"] == "isotonic" for info in calibrators.info.values())
    assert not calibrators.warnings()
    probabilities = calibrators.calibrate(logits, modes)
    assert probabilities.min() > 0 and probabilities.max() < 1


def test_uninformative_mode_falls_back_to_global_calibrator():
    rng = np.random.default_rng(3)
    logits, labels, modes = build_logits(rng, ("image", "direct_claim"))
    calibrators = ModeCalibrators.fit(logits, labels, modes)
    assert calibrators.info["no_image"]["kind"] == "platt_global_fallback"
    assert calibrators.info["image"]["kind"] != "platt_global_fallback"
    assert len(calibrators.warnings()) == 1
    selected = modes == "no_image"
    spread = calibrators.calibrate(logits, modes)[selected]
    assert spread.max() - spread.min() > 0.1


def test_small_mode_uses_global_calibrator():
    rng = np.random.default_rng(4)
    logits, labels, modes = build_logits(rng, ("image", "no_image", "direct_claim"))
    keep = (modes != "direct_claim") | (np.arange(len(modes)) % 200 == 0)
    calibrators = ModeCalibrators.fit(logits[keep], labels[keep], modes[keep], min_positives=20)
    assert calibrators.info["direct_claim"]["kind"] == "platt_global_fallback"


def test_calibrator_serialization_roundtrip():
    rng = np.random.default_rng(5)
    logits, labels, modes = build_logits(rng, ("image", "no_image", "direct_claim"))
    calibrators = ModeCalibrators.fit(logits, labels, modes)
    restored = ModeCalibrators.from_dict(calibrators.to_dict())
    assert np.allclose(calibrators.calibrate(logits, modes), restored.calibrate(logits, modes))


def test_unknown_mode_is_rejected():
    rng = np.random.default_rng(6)
    logits, labels, modes = build_logits(rng, ("image", "no_image", "direct_claim"))
    calibrators = ModeCalibrators.fit(logits, labels, modes)
    try:
        calibrators.calibrate(logits[:3], np.array(["image", "other", "image"]))
    except ValueError:
        return
    raise AssertionError("an unknown calibration mode must raise")


def test_thresholds_meet_their_targets():
    rng = np.random.default_rng(7)
    count = 6000
    modes = rng.choice(["image", "no_image", "direct_claim"], size=count)
    labels = (rng.random(count) < 0.12).astype(float)
    probabilities = np.clip(np.where(labels == 1, rng.beta(5, 2, count), rng.beta(1.2, 8, count)), 1e-6, 1 - 1e-6)
    thresholds = compute_thresholds(probabilities, labels, modes)
    direct = modes == "direct_claim"
    positives = probabilities[direct & (labels == 1)]
    assert np.mean(positives >= thresholds["tau_low"]) >= 0.97
    assert thresholds["tau_high"] is not None
    selected = direct & (probabilities >= thresholds["tau_high"])
    assert labels[selected].mean() >= 0.99 and selected.sum() >= 5
    for mode in ("image", "no_image"):
        pool = probabilities[(modes == mode) & (labels == 1)]
        assert np.mean(pool >= thresholds["show_floor_" + mode]) >= 0.98


def test_assign_modes():
    result = assign_modes([True, False, False], [True, True, False])
    assert list(result) == ["direct_claim", "image", "no_image"]
