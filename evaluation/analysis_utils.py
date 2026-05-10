"""
evaluation/analysis_utils.py
------------------------------
Higher-level analysis helpers that aggregate and format evaluation results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils.logging_utils import get_logger

logger = get_logger(__name__)

# ── Crop-level grouping ───────────────────────────────────────────────────────
# Maps each PlantVillage class name to its crop (plant species).
# Used by compute_per_crop_summary to aggregate per-class F1 → per-crop F1.
CLASS_TO_CROP: dict[str, str] = {
    "Apple___Apple_scab":                                     "Apple",
    "Apple___Black_rot":                                      "Apple",
    "Apple___Cedar_apple_rust":                               "Apple",
    "Apple___healthy":                                        "Apple",
    "Blueberry___healthy":                                    "Blueberry",
    "Cherry_(including_sour)___Powdery_mildew":               "Cherry",
    "Cherry_(including_sour)___healthy":                      "Cherry",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":     "Corn",
    "Corn_(maize)___Common_rust_":                            "Corn",
    "Corn_(maize)___Northern_Leaf_Blight":                    "Corn",
    "Corn_(maize)___healthy":                                 "Corn",
    "Grape___Black_rot":                                      "Grape",
    "Grape___Esca_(Black_Measles)":                           "Grape",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)":             "Grape",
    "Grape___healthy":                                        "Grape",
    "Peach___Bacterial_spot":                                 "Peach",
    "Peach___healthy":                                        "Peach",
    "Pepper,_bell___Bacterial_spot":                          "Pepper",
    "Pepper,_bell___healthy":                                 "Pepper",
    "Potato___Early_blight":                                  "Potato",
    "Potato___Late_blight":                                   "Potato",
    "Potato___healthy":                                       "Potato",
    "Raspberry___healthy":                                    "Raspberry",
    "Soybean___healthy":                                      "Soybean",
    "Squash___Powdery_mildew":                                "Squash",
    "Strawberry___Leaf_scorch":                               "Strawberry",
    "Strawberry___healthy":                                   "Strawberry",
    "Tomato___Bacterial_spot":                                "Tomato",
    "Tomato___Early_blight":                                  "Tomato",
    "Tomato___Late_blight":                                   "Tomato",
    "Tomato___Leaf_Mold":                                     "Tomato",
    "Tomato___Septoria_leaf_spot":                            "Tomato",
    "Tomato___Spider_mites Two-spotted_spider_mite":          "Tomato",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":                 "Tomato",
    "Tomato___Tomato_mosaic_virus":                           "Tomato",
    "Tomato___healthy":                                       "Tomato",
}


def compute_per_crop_summary(
    per_class_f1: dict[str, float],
    class_to_crop: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Aggregate per-class F1 scores to per-crop level.

    For each crop, returns the mean, min, and max F1 across its classes,
    plus the list of classes for that crop.

    Args:
        per_class_f1:  Dict mapping class_name → F1 score.
        class_to_crop: Mapping from class name to crop name.
                       Defaults to the module-level CLASS_TO_CROP.

    Returns:
        Dict mapping crop_name → {
            "mean_f1": float,
            "min_f1":  float,
            "max_f1":  float,
            "classes": list[str],
            "f1_scores": list[float],
        }
    """
    if class_to_crop is None:
        class_to_crop = CLASS_TO_CROP

    crop_scores: dict[str, list[float]] = {}
    crop_classes: dict[str, list[str]] = {}

    for cls, f1 in per_class_f1.items():
        crop = class_to_crop.get(cls, "Unknown")
        crop_scores.setdefault(crop, []).append(f1)
        crop_classes.setdefault(crop, []).append(cls)

    summary: dict[str, dict] = {}
    for crop, scores in crop_scores.items():
        summary[crop] = {
            "mean_f1":  round(float(sum(scores) / len(scores)), 6),
            "min_f1":   round(float(min(scores)), 6),
            "max_f1":   round(float(max(scores)), 6),
            "classes":  crop_classes[crop],
            "f1_scores": [round(s, 6) for s in scores],
        }

    # Sort by mean_f1 descending
    return dict(sorted(summary.items(), key=lambda x: x[1]["mean_f1"], reverse=True))


def format_results_table(results: list[dict]) -> pd.DataFrame:
    """Format a list of experiment result dicts into a summary DataFrame.

    Expected keys in each result dict:
        method              (str)  — experiment/method name
        source_accuracy     (float)
        source_macro_f1     (float)
        target_accuracy     (float)
        target_macro_f1     (float)
        domain_gap_accuracy (float)
        domain_gap_f1       (float)
        model_size_mb       (float, optional)
        comm_per_round_mb   (float, optional)
        total_rounds        (int, optional)
        total_comm_mb       (float, optional)

    Args:
        results: List of dicts, one per method.

    Returns:
        DataFrame with columns ordered for display.
    """
    rows: list[dict] = []
    for r in results:
        row: dict = {
            "Method":              r.get("method", ""),
            "Source Acc":          _fmt_pct(r.get("source_accuracy")),
            "Source Macro-F1":     _fmt_pct(r.get("source_macro_f1")),
            "Target Acc":          _fmt_pct(r.get("target_accuracy")),
            "Target Macro-F1":     _fmt_pct(r.get("target_macro_f1")),
            "Δ Accuracy":          _fmt_pct(r.get("domain_gap_accuracy")),
            "Δ F1":                _fmt_pct(r.get("domain_gap_f1")),
        }
        if r.get("model_size_mb") is not None:
            row["Model Size (MB)"] = round(r["model_size_mb"], 2)
        if r.get("comm_per_round_mb") is not None:
            row["Comm/Round (MB)"] = round(r["comm_per_round_mb"], 2)
        if r.get("total_rounds") is not None:
            row["Rounds"] = r["total_rounds"]
        if r.get("total_comm_mb") is not None:
            row["Total Comm (MB)"] = round(r["total_comm_mb"], 2)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_domain_gap_analysis(results: list[dict]) -> dict:
    """Summarise domain gap across all methods.

    Args:
        results: List of dicts with at least 'method', 'source_macro_f1',
                 'target_macro_f1', 'domain_gap_f1' keys.

    Returns:
        Dict with:
            best_target_f1_method   (str)
            worst_target_f1_method  (str)
            smallest_gap_method     (str)
            largest_gap_method      (str)
            mean_source_f1          (float)
            mean_target_f1          (float)
            mean_gap_f1             (float)
            per_method              (list of dicts)
    """
    if not results:
        return {}

    per_method = []
    for r in results:
        per_method.append({
            "method":          r.get("method", ""),
            "source_macro_f1": r.get("source_macro_f1", 0.0),
            "target_macro_f1": r.get("target_macro_f1", 0.0),
            "domain_gap_f1":   r.get("domain_gap_f1", 0.0),
        })

    target_f1s = [m["target_macro_f1"] for m in per_method]
    gap_f1s    = [m["domain_gap_f1"]   for m in per_method]

    best_target_idx   = int(max(range(len(target_f1s)), key=lambda i: target_f1s[i]))
    worst_target_idx  = int(min(range(len(target_f1s)), key=lambda i: target_f1s[i]))
    smallest_gap_idx  = int(min(range(len(gap_f1s)),    key=lambda i: gap_f1s[i]))
    largest_gap_idx   = int(max(range(len(gap_f1s)),    key=lambda i: gap_f1s[i]))

    return {
        "best_target_f1_method":  per_method[best_target_idx]["method"],
        "best_target_f1":         round(target_f1s[best_target_idx], 6),
        "worst_target_f1_method": per_method[worst_target_idx]["method"],
        "worst_target_f1":        round(target_f1s[worst_target_idx], 6),
        "smallest_gap_method":    per_method[smallest_gap_idx]["method"],
        "smallest_gap_f1":        round(gap_f1s[smallest_gap_idx], 6),
        "largest_gap_method":     per_method[largest_gap_idx]["method"],
        "largest_gap_f1":         round(gap_f1s[largest_gap_idx], 6),
        "mean_source_f1":         round(float(sum(m["source_macro_f1"] for m in per_method) / len(per_method)), 6),
        "mean_target_f1":         round(float(sum(target_f1s) / len(target_f1s)), 6),
        "mean_gap_f1":            round(float(sum(gap_f1s) / len(gap_f1s)), 6),
        "per_method":             per_method,
    }


# ── Private helpers ───────────────────────────────────────────────────────────

def _fmt_pct(value: float | None) -> str:
    """Format a [0,1] float as a percentage string, or '-' if None."""
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"
