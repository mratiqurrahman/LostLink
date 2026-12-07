from __future__ import annotations
import torch
from torch import nn

FEATURE_COLUMNS = [
    'item_name_comparison_available',
    'item_name_similarity_e5_cosine',
    'text_similarity_e5_cosine',
    'location_distance_km',
    'location_available',
    'time_difference_hours',
    'time_available',
    'image_modality_available',
    'image_global_similarity',
    'image_local_similarity',
    'image_local_match_coverage',
    'image_visible_conflict_score',
    'image_quality_score',
    'image_view_availability',
]


def prepare_feature_matrix(frame, experiment='E2', include_view_availability=False):
    """Create the exact 14-column model matrix. IDs/labels/pair_type never enter this function."""
    import numpy as np
    x = np.zeros((len(frame), len(FEATURE_COLUMNS)), dtype=np.float32)
    for j, col in enumerate(FEATURE_COLUMNS):
        vals = frame[col]
        x[:, j] = np.asarray(vals.fillna(0), dtype=np.float32)
    # Non-negative raw distances are log-scaled; availability masks remain unchanged.
    x[:, 3] = np.log1p(np.clip(x[:, 3], 0, None))
    x[:, 5] = np.log1p(np.clip(x[:, 5], 0, None))
    exp = experiment.upper()
    if exp == 'E0':
        x[:, 9:14] = 0.0  # Global-only image baseline
    elif exp == 'E1':
        x[:, 10:14] = 0.0  # Global + Local
    elif exp == 'E2':
        if not include_view_availability:
            x[:, 13] = 0.0  # view availability is a separate ablation
    else:
        raise ValueError('experiment must be E0, E1, or E2')
    # Missing image rows must not carry image evidence, even if a malformed CSV is supplied.
    no_image = x[:, 7] < 0.5
    x[no_image, 8:14] = 0.0
    # Item-name score is unavailable where the explicit mask is 0.
    x[x[:, 0] < 0.5, 1] = 0.0
    x[x[:, 4] < 0.5, 3] = 0.0
    x[x[:, 6] < 0.5, 5] = 0.0
    return x


class MIRANetV2(nn.Module):
    """Gated multimodal pair ranker with explicit modality masks."""
    def __init__(self, dropout: float = 0.15):
        super().__init__()
        dim = 24
        self.text_encoder = nn.Sequential(
            nn.Linear(3, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, dim), nn.GELU()
        )
        self.location_encoder = nn.Sequential(
            nn.Linear(2, 24), nn.GELU(), nn.Dropout(dropout), nn.Linear(24, dim), nn.GELU()
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(2, 24), nn.GELU(), nn.Dropout(dropout), nn.Linear(24, dim), nn.GELU()
        )
        self.image_encoder = nn.Sequential(
            nn.Linear(7, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, dim), nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.Linear(dim * 4 + 4, 32), nn.GELU(), nn.Linear(32, 4)
        )
        self.fusion = nn.Sequential(
            nn.Linear(dim * 5 + 4, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        masks = torch.stack([
            torch.ones_like(x[:, 0]), x[:, 4].clamp(0, 1), x[:, 6].clamp(0, 1), x[:, 7].clamp(0, 1)
        ], dim=1)
        text = self.text_encoder(x[:, 0:3]) * masks[:, 0:1]
        location = self.location_encoder(x[:, 3:5]) * masks[:, 1:2]
        time = self.time_encoder(x[:, 5:7]) * masks[:, 2:3]
        image = self.image_encoder(x[:, 7:14]) * masks[:, 3:4]
        branches = torch.stack([text, location, time, image], dim=1)
        gate_input = torch.cat([branches.flatten(1), masks], dim=1)
        # Independent sigmoid gates are intentionally NOT softmax-normalized.
        # If a modality is missing, its contribution is removed rather than
        # redistributing its normalized weight to the remaining modalities.
        gate_values = torch.sigmoid(self.gate(gate_input)) * masks
        gated_branches = branches * gate_values.unsqueeze(-1)
        gated = torch.sum(gated_branches, dim=1)
        # Every branch representation reaching the fusion head is gated.
        # This prevents raw modality embeddings from bypassing a low gate.
        fused = torch.cat([gated, gated_branches.flatten(1), masks], dim=1)
        return self.fusion(fused).squeeze(-1)
