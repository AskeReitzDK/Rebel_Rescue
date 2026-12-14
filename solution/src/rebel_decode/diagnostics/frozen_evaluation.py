"""Frozen nearby-NEA holdout evaluation selected from development experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..predictors import CotLocNearbyNea
from ..readers import parse_public_data, parse_truth_data
from ..scoring import score_predictions
from .nea_smoother import fit_star_id_proximity
from .paths import find_data_dir
from .score_analysis import compare_prediction_rows
from .validation import _position_diagnostics


DEVELOPMENT_WORLDS = tuple(f"{number:04d}" for number in range(1, 8))
EVALUATION_WORLDS = ("0008", "0009", "0010")
FROZEN_MAX_TIME = 1000
FROZEN_UNCERTAINTY = 0.5


def evaluate_frozen_worlds(data_dir: str | Path) -> pd.DataFrame:
    """Score the fixed model after fitting only development star catalogs.

    All evaluation-world predictions are constructed from their complete
    public message histories before any evaluation-world truth is read.
    """
    data_dir = Path(data_dir)
    catalogs = [
        parse_truth_data(data_dir / f"{world}_truth.txt").stars
        for world in DEVELOPMENT_WORLDS
    ]
    prior = fit_star_id_proximity(catalogs, max_id_gap=20, near_distance=50.0)
    predictor = CotLocNearbyNea(
        prior, max_time_gap=3, nea_fraction=0.25, loc_method="cot_group_carry_forward"
    )
    predictions_by_world = {}
    for world in EVALUATION_WORLDS:
        public = parse_public_data(data_dir / f"{world}_public.txt")
        predictions = predictor.predict(public, max_time=FROZEN_MAX_TIME)
        if predictions.duplicated(["t", "name"]).any():
            raise ValueError(f"Duplicate prediction rows for world {world}")
        predictions_by_world[world] = predictions.assign(uncertainty=FROZEN_UNCERTAINTY)

    rows = []
    for world in EVALUATION_WORLDS:
        truth = parse_truth_data(data_dir / f"{world}_truth.txt")
        predictions = predictions_by_world[world]
        result = score_predictions(truth, predictions)
        diagnostics = _position_diagnostics(truth, predictions)
        attributed = compare_prediction_rows(truth, predictions, predictions, FROZEN_UNCERTAINTY)
        errors = attributed["error_baseline"].to_numpy(dtype=float)
        expected = len(truth.rebels) * FROZEN_MAX_TIME
        rows.append({
            "world": world,
            "score": result.overall_score,
            "predictions": result.prediction_count,
            "truth_rebels": result.rebel_count,
            "coverage": result.prediction_count / expected if expected else 0.0,
            "mean_position_error": diagnostics["mean_position_error"],
            "median_position_error": float(np.median(errors)) if len(errors) else np.nan,
            "p95_position_error": float(np.quantile(errors, 0.95)) if len(errors) else np.nan,
            "rmse_position_error": diagnostics["rmse_position_error"],
            "radial_68_coverage": diagnostics["coverage_68_3d"],
            "radial_95_coverage": diagnostics["coverage_95_3d"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    results = evaluate_frozen_worlds(find_data_dir())
    print("Frozen nearby-NEA + carry-forward; uncertainty=0.5")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nEqual-weighted world means:")
    print(results.drop(columns="world").mean().to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()