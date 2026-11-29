"""
Utility functions for WildMatch project.
Includes JSON serialization and entropy-based dynamic multimodal fusion.
"""

import json
import numpy as np
from typing import Dict, Any, Tuple, Optional


def load_json(json_file_path: str) -> Dict[str, Any]:
    """
    Load JSON file from disk.

    Args:
        json_file_path: Path to JSON file

    Returns:
        Dictionary with JSON contents
    """
    print(f"Loading JSON file from {json_file_path}")
    with open(json_file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], output_path: str) -> None:
    """
    Save dictionary to JSON file.

    Args:
        data: Dictionary to save
        output_path: Path where to save the JSON file
    """
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved to {output_path}")


def compute_distribution_entropy(
    scores: Dict[str, float],
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    """
    Compute Shannon entropy, normalized entropy, and certainty for a score distribution.

    Mathematical Definition:
    Given scores s_1, ..., s_K over K classes (K >= 2):
    1. Convert scores to a valid probability distribution using numerically stable softmax:
       z_i = (s_i - max(s)) / T
       p_i = exp(z_i) / (sum_j exp(z_j) + eps)
    2. Shannon Entropy:
       H = - sum_i p_i * ln(p_i + eps)
    3. Maximum possible entropy for K classes:
       H_max = ln(K)
    4. Normalized Entropy in [0, 1]:
       H_norm = clip(H / max(H_max, eps), 0.0, 1.0)
    5. Certainty in [0, 1]:
       C = 1.0 - H_norm
       - C -> 1.0 when distribution is peaked (low entropy / high certainty)
       - C -> 0.0 when distribution is uniform (high entropy / low certainty)

    Args:
        scores: Dictionary mapping class names to numerical scores
        temperature: Softmax temperature parameter (default: 1.0)
        eps: Small epsilon for numerical stability

    Returns:
        Tuple of (raw_entropy, normalized_entropy, certainty)
    """
    if not scores:
        return 0.0, 0.0, 0.0

    K = len(scores)
    if K <= 1:
        return 0.0, 0.0, 1.0

    values = np.array(list(scores.values()), dtype=np.float64)
    # Check for NaNs or Infs
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    # Shift by max for numerical stability (avoids exp overflow)
    shift_vals = (values - np.max(values)) / max(temperature, eps)
    exp_vals = np.exp(shift_vals)
    probs = exp_vals / (np.sum(exp_vals) + eps)

    # Compute Shannon entropy
    entropy = float(-np.sum(probs * np.log(probs + eps)))
    max_entropy = float(np.log(K))
    norm_entropy = float(np.clip(entropy / max(max_entropy, eps), 0.0, 1.0))
    certainty = float(np.clip(1.0 - norm_entropy, 0.0, 1.0))

    return entropy, norm_entropy, certainty


def compute_dynamic_alpha(
    visual_scores: Dict[str, float],
    textual_scores: Dict[str, float],
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute dynamic visual fusion weight (alpha) based on relative entropy / certainty.

    Mathematical Formulation:
    Let C_v = 1 - H_norm(visual) be the visual certainty.
    Let C_t = 1 - H_norm(textual) be the textual certainty.

    The dynamic weight alpha for visual scores is:
       alpha = C_v / (C_v + C_t)

    Properties:
    - If H_v < H_t (visual is more peaked / certain): C_v > C_t => alpha > 0.5 (favors visual)
    - If H_t < H_v (textual is more peaked / certain): C_t > C_v => alpha < 0.5 (favors textual)
    - If H_v == H_t: C_v == C_t => alpha == 0.5 (balanced)
    - If both are uniform (C_v = C_t = 0): fallback to alpha == 0.5 (balanced)

    Args:
        visual_scores: Dictionary of visual modality scores
        textual_scores: Dictionary of textual modality scores
        temperature: Temperature for softmax probability conversion
        eps: Epsilon for stability

    Returns:
        Tuple of (alpha, diagnostics_dict)
    """
    all_keys = sorted(list(set(visual_scores.keys()) | set(textual_scores.keys())))
    v_aligned = {k: visual_scores.get(k, 0.0) for k in all_keys}
    t_aligned = {k: textual_scores.get(k, 0.0) for k in all_keys}

    h_v, norm_h_v, c_v = compute_distribution_entropy(v_aligned, temperature, eps)
    h_t, norm_h_t, c_t = compute_distribution_entropy(t_aligned, temperature, eps)

    denom = c_v + c_t
    if denom < 1e-8:
        # Both distributions are uniform or degenerate -> balanced
        alpha = 0.5
    else:
        alpha = float(np.clip(c_v / denom, 0.0, 1.0))

    diagnostics = {
        "h_visual": h_v,
        "norm_h_visual": norm_h_v,
        "certainty_visual": c_v,
        "h_textual": h_t,
        "norm_h_textual": norm_h_t,
        "certainty_textual": c_t,
        "alpha": alpha,
    }
    return alpha, diagnostics
