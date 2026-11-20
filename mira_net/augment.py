import numpy as np


def _jitter_similarity(values, present, sigma, scale_jitter, rng):
    count = len(values)
    factor = 1.0 + rng.uniform(-scale_jitter, scale_jitter, size=count)
    noisy = values * factor + rng.normal(0.0, sigma, size=count)
    return np.where(present, np.clip(noisy, 0.0, 1.0), 0.0)


def augment_raw(raw, config, rng):
    if not config.enabled:
        return raw
    out = raw.copy()
    count = len(out)
    if config.image_drop_prob > 0.0:
        drop = (rng.random(count) < config.image_drop_prob) & (out.lost_image_count > 0)
        out.lost_image_count = np.where(drop, 0, out.lost_image_count)
        out.image_similarity_max = np.where(drop, 0.0, out.image_similarity_max)
    has_image = out.lost_image_count > 0
    out.image_similarity_max = _jitter_similarity(
        out.image_similarity_max, has_image, config.image_similarity_sigma, config.similarity_scale_jitter, rng
    )
    out.description_similarity = _jitter_similarity(
        out.description_similarity, out.has_description, config.text_similarity_sigma, config.similarity_scale_jitter, rng
    )
    out.item_name_similarity = _jitter_similarity(
        out.item_name_similarity, out.has_item_name, config.text_similarity_sigma, config.similarity_scale_jitter, rng
    )
    sigma = config.distance_floor_sigma_km + config.distance_relative_sigma * out.distance_km
    out.distance_km = np.abs(out.distance_km + rng.normal(0.0, 1.0, size=count) * sigma)
    apply = rng.random(count) < config.time_noise_prob
    noise = np.clip(
        rng.normal(0.0, config.time_noise_sigma_hours, size=count),
        -config.time_noise_max_hours,
        config.time_noise_max_hours,
    )
    out.time_difference_hours = out.time_difference_hours + np.where(apply, noise, 0.0)
    return out
