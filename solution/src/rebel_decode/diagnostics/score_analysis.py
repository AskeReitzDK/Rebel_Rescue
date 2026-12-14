"""Development-only diagnostics for assignment score and position error."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..models import TruthInfo


def compare_prediction_rows(
    truth: TruthInfo,
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    uncertainty: float = 0.5,
) -> pd.DataFrame:
    """Attribute score and error differences to matching rebel-time rows.

    Truth is used only for evaluation. Missing predictions contribute zero
    score. Per-row score deltas are divided by the number of truth rebels, so
    they sum to the difference between the two assignment scores.
    """
    if not np.isfinite(uncertainty) or uncertainty <= 0:
        raise ValueError("uncertainty must be positive and finite")
    columns = ["t", "name", "x", "y", "z"]
    for predictions in (baseline, candidate):
        try:
            times = predictions["t"].to_numpy(dtype=float)
            coordinates = predictions[["x", "y", "z"]].to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("Prediction times and coordinates must be numeric") from error
        if (not np.isfinite(times).all() or not np.equal(times, np.floor(times)).all()
                or not np.isfinite(coordinates).all()):
            raise ValueError("Prediction times and coordinates must be finite, with integer times")
    compared = baseline[columns].merge(
        candidate[columns], on=["t", "name"], how="outer",
        suffixes=("_baseline", "_candidate"), validate="one_to_one",
        indicator=True,
    )
    compared["ship_id"] = compared["name"].map(truth.rebels)
    if compared["ship_id"].isna().any():
        raise ValueError("A prediction references an unknown rebel")
    moves = truth.moves.rename(columns={"id": "ship_id"})[
        ["ship_id", "t", "x", "y", "z"]
    ].rename(columns={axis: f"{axis}_truth" for axis in ("x", "y", "z")})
    compared = compared.merge(moves, on=["ship_id", "t"], how="left", validate="many_to_one")
    if compared[["x_truth", "y_truth", "z_truth"]].isna().any().any():
        raise ValueError("A prediction has no corresponding truth position")
    actual = compared[["x_truth", "y_truth", "z_truth"]].to_numpy(dtype=float)
    scale = 1000 / ((2 * np.pi) ** 1.5 * uncertainty ** 3)
    for model in ("baseline", "candidate"):
        estimates = compared[[f"{axis}_{model}" for axis in ("x", "y", "z")]].to_numpy(dtype=float)
        valid = np.isfinite(estimates).all(axis=1)
        errors = np.linalg.norm(estimates - actual, axis=1)
        compared[f"error_{model}"] = errors
        compared[f"score_{model}"] = np.where(
            valid, scale * np.exp(-np.square(errors) / (2 * uncertainty ** 2)), 0.0
        )
    rebel_count = len(truth.rebels)
    compared["score_delta"] = (
        (compared["score_candidate"] - compared["score_baseline"]) / rebel_count
        if rebel_count else 0.0
    )
    paired = compared["_merge"] == "both"
    compared["changed"] = ~paired | (
        np.linalg.norm(
            compared[["x_candidate", "y_candidate", "z_candidate"]].to_numpy(dtype=float)
            - compared[["x_baseline", "y_baseline", "z_baseline"]].to_numpy(dtype=float),
            axis=1,
        ) > 1e-9
    )
    return compared


def summarize_score_comparison(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Summarize score gains and paired error changes without treating passengers as independent."""
    changed = rows.loc[rows["changed"]].copy()
    paired = changed.loc[changed["_merge"] == "both"]
    events = changed.groupby(["ship_id", "t"], as_index=False).agg(
        score_delta=("score_delta", "sum"),
        changed_passengers=("name", "size"),
        baseline_error=("error_baseline", "mean"),
        candidate_error=("error_candidate", "mean"),
    ).sort_values("score_delta", ascending=False, ignore_index=True)
    paired_events = paired.groupby(["ship_id", "t"], as_index=False).agg(
        baseline_error=("error_baseline", "mean"),
        candidate_error=("error_candidate", "mean"),
    )
    positive = events.loc[events["score_delta"] > 0, "score_delta"]
    summary = {
        "score_delta": float(rows["score_delta"].sum()),
        "changed_rows": len(changed),
        "changed_ship_times": len(events),
        "paired_changed_rows": len(paired),
        "paired_error_improved": int((paired["error_candidate"] < paired["error_baseline"] - 1e-9).sum()),
        "paired_error_worsened": int((paired["error_candidate"] > paired["error_baseline"] + 1e-9).sum()),
        "paired_ship_times": len(paired_events),
        "paired_ship_time_improved": int((paired_events["candidate_error"] < paired_events["baseline_error"] - 1e-9).sum()),
        "paired_ship_time_worsened": int((paired_events["candidate_error"] > paired_events["baseline_error"] + 1e-9).sum()),
        "new_rows": int((changed["_merge"] == "right_only").sum()),
        "removed_rows": int((changed["_merge"] == "left_only").sum()),
        "positive_ship_times": len(positive),
        "positive_score_total": float(positive.sum()),
        "top_1_positive_score": float(positive.head(1).sum()),
        "top_5_positive_score": float(positive.head(5).sum()),
        "top_10_positive_score": float(positive.head(10).sum()),
    }
    return summary, events


def summarize_anchor_provenance(regions: pd.DataFrame, truth: TruthInfo) -> pd.DataFrame:
    """Count source (component, time, star) and (component, LOC time) keys."""
    columns = [
        "ship_id", "t", "anchor_rows", "same_component_anchor_rows",
        "source_components", "distinct_source_nea", "distinct_source_loc",
        "min_source_nea_time", "max_source_nea_time",
    ]
    if regions.empty:
        return pd.DataFrame(columns=columns)
    sources = regions.copy()
    sources["ship_id"] = sources["messenger"].map(truth.rebels)
    sources["same_component"] = sources["component_id"] == sources["anchor_component_id"]
    sources["nea_source"] = list(zip(
        sources["anchor_component_id"], sources["anchor_t"], sources["anchor_star"]
    ))
    sources["loc_source"] = list(zip(sources["anchor_component_id"], sources["loc_t"]))
    return sources.groupby(["ship_id", "t"], as_index=False).agg(
        anchor_rows=("weight", "size"),
        same_component_anchor_rows=("same_component", "sum"),
        source_components=("anchor_component_id", "nunique"),
        distinct_source_nea=("nea_source", "nunique"),
        distinct_source_loc=("loc_source", "nunique"),
        min_source_nea_time=("anchor_t", "min"),
        max_source_nea_time=("anchor_t", "max"),
    )[columns]


def analyze_development_world(data_dir, world: str, uncertainty: float = 0.5):
    """Compare LOC/COT and nearby-NEA predictions in one development world."""
    from pathlib import Path

    from ..predictors import CotLocInterpolation, CotLocNearbyNea
    from ..readers import parse_public_data, parse_truth_data
    from ..scoring import score_predictions
    from .nea_smoother import DEVELOPMENT_WORLDS, fit_star_id_proximity, predict_nearby_nea_regions

    if world not in DEVELOPMENT_WORLDS:
        raise ValueError("Only development worlds 0001-0007 may be analyzed")
    data_dir = Path(data_dir)
    prior = fit_star_id_proximity([
        parse_truth_data(data_dir / f"{training_world}_truth.txt").stars
        for training_world in DEVELOPMENT_WORLDS if training_world != world
    ])
    public = parse_public_data(data_dir / f"{world}_public.txt")
    baseline = CotLocInterpolation().predict(public)
    candidate = CotLocNearbyNea(prior).predict(public)
    truth = parse_truth_data(data_dir / f"{world}_truth.txt")
    rows = compare_prediction_rows(truth, baseline, candidate, uncertainty)
    summary, events = summarize_score_comparison(rows)
    regions = predict_nearby_nea_regions(public, prior)
    provenance = summarize_anchor_provenance(regions, truth)
    events = events.merge(provenance, on=["ship_id", "t"], how="left", validate="one_to_one")
    summary["baseline_score"] = score_predictions(truth, baseline.assign(uncertainty=uncertainty)).overall_score
    summary["candidate_score"] = score_predictions(truth, candidate.assign(uncertainty=uncertainty)).overall_score
    return summary, events


def _row_rewards(errors: np.ndarray, uncertainty: float) -> np.ndarray:
    return (
        1000 * np.exp(-np.square(errors) / (2 * uncertainty ** 2))
        / ((2 * np.pi) ** 1.5 * uncertainty ** 3)
    )


def choose_training_uncertainties(training_worlds, uncertainty_grid):
    """Select score-optimal and 68%-radial uncertainty from training errors."""
    training = [(np.asarray(errors, dtype=float), rebel_count)
                for errors, rebel_count in training_worlds]
    grid = tuple(float(value) for value in uncertainty_grid)
    if not training or not grid or any(not np.isfinite(value) or value <= 0 for value in grid):
        raise ValueError("Training worlds and a positive finite uncertainty grid are required")
    if any(rebel_count <= 0 or not np.isfinite(errors).all() for errors, rebel_count in training):
        raise ValueError("Training errors must be finite and rebel counts positive")
    nonempty = [errors for errors, _ in training if len(errors)]
    if not nonempty:
        raise ValueError("At least one training prediction is required")
    scores = [
        np.mean([_row_rewards(errors, sigma).sum() / rebel_count
                 for errors, rebel_count in training])
        for sigma in grid
    ]
    best = min(zip(grid, scores), key=lambda item: (-item[1], item[0]))[0]
    radius = np.sqrt(chi2.ppf(0.68, df=3))
    calibrated = max(float(np.quantile(np.concatenate(nonempty), 0.68) / radius), 1e-6)
    return {"fixed_0.5": 0.5, "score_tuned": best, "radial_68": calibrated}


def compare_development_smoothers(
    data_dir, worlds=None, max_time: int = 1000,
    uncertainty_grid=(0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500),
) -> pd.DataFrame:
    """Compare LOC smoothers and nearby NEA in leave-one-world-out folds.

    Nearby NEA uses uncertainty fitted on other-world LOC interpolation errors,
    not a separately tuned NEA uncertainty. Its ID prior is also fitted without
    the target world. Calibration is assessed separately for each model.
    """
    from pathlib import Path

    from ..predictors import CotLocNearbyNea
    from ..readers import parse_public_data, parse_truth_data
    from .nea_smoother import fit_star_id_proximity
    from .validation import DEFAULT_DEVELOPMENT_WORLDS, make_loc_predictions

    worlds = tuple(DEFAULT_DEVELOPMENT_WORLDS if worlds is None else worlds)
    if len(worlds) < 2 or len(set(worlds)) != len(worlds):
        raise ValueError("At least two unique development worlds are required")
    if not set(worlds).issubset(DEFAULT_DEVELOPMENT_WORLDS):
        raise ValueError("Only development worlds 0001-0007 may be used")
    if max_time < 1:
        raise ValueError("max_time must be at least one")
    data_dir = Path(data_dir)
    methods = {
        "carry_forward": "cot_group_carry_forward",
        "interpolation": "cot_group_linear_interpolation",
        "nearest": "cot_group_nearest",
    }
    records = {}
    truth_worlds = {
        world: parse_truth_data(data_dir / f"{world}_truth.txt") for world in worlds
    }
    for world in worlds:
        public = parse_public_data(data_dir / f"{world}_public.txt")
        truth = truth_worlds[world]
        for name, method in methods.items():
            predictions = make_loc_predictions(public, method, max_time=max_time)
            attributed = compare_prediction_rows(truth, predictions, predictions)
            errors = attributed["error_baseline"].to_numpy(dtype=float)
            records[(world, name)] = (errors, len(truth.rebels), len(predictions))
        prior = fit_star_id_proximity([
            truth_worlds[other].stars for other in worlds if other != world
        ])
        predictions = CotLocNearbyNea(prior).predict(public, max_time=max_time)
        attributed = compare_prediction_rows(truth, predictions, predictions)
        records[(world, "nearby_nea")] = (
            attributed["error_baseline"].to_numpy(dtype=float), len(truth.rebels), len(predictions)
        )

    rows = []
    radius = np.sqrt(chi2.ppf(0.68, df=3))
    radius_95 = np.sqrt(chi2.ppf(0.95, df=3))
    for world in worlds:
        for name in (*methods, "nearby_nea"):
            uncertainty_source = "interpolation" if name == "nearby_nea" else name
            training = [records[(other, uncertainty_source)][:2] for other in worlds if other != world]
            settings = choose_training_uncertainties(training, uncertainty_grid)
            errors, rebel_count, prediction_count = records[(world, name)]
            for setting, uncertainty in settings.items():
                rows.append({
                    "world": world, "smoother": name, "uncertainty_method": setting,
                    "uncertainty_source": uncertainty_source,
                    "uncertainty": uncertainty,
                    "score": float(_row_rewards(errors, uncertainty).sum() / rebel_count),
                    "coverage": prediction_count / (rebel_count * max_time),
                    "mean_position_error": float(errors.mean()) if len(errors) else np.nan,
                    "median_position_error": float(np.median(errors)) if len(errors) else np.nan,
                    "p95_position_error": float(np.quantile(errors, 0.95)) if len(errors) else np.nan,
                    "rmse_position_error": float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else np.nan,
                    "radial_68_coverage": float(np.mean(errors <= uncertainty * radius)) if len(errors) else np.nan,
                    "radial_95_coverage": float(np.mean(errors <= uncertainty * radius_95)) if len(errors) else np.nan,
                    "predictions": prediction_count,
                })
    return pd.DataFrame(rows)


def main() -> None:
    from .paths import find_data_dir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", action="append", default=[], help="Development world ID (0001-0007)")
    parser.add_argument("--uncertainty", type=float, default=0.5)
    parser.add_argument("--smoothers", action="store_true", help="Compare smoothers and uncertainty on all seven development worlds")
    args = parser.parse_args()
    if not args.world and not args.smoothers:
        parser.error("provide --world or --smoothers")
    for world in args.world:
        summary, events = analyze_development_world(find_data_dir(), world, args.uncertainty)
        print(f"\nWorld {world}, uncertainty={args.uncertainty:g}")
        for key, value in summary.items():
            print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")
        print("  Largest ship-time score changes:")
        print(events.head(10).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print("  Largest ship-time score decreases:")
        print(events.sort_values("score_delta").head(5).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.smoothers:
        scores = compare_development_smoothers(find_data_dir())
        print("\nSmoother and uncertainty comparison (leave-one-world-out training):")
        print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print("\nMean across development worlds:")
        print(scores.groupby(["smoother", "uncertainty_method"], as_index=False).agg(
            mean_score=("score", "mean"), score_std=("score", "std"),
            mean_coverage=("coverage", "mean"), mean_error=("mean_position_error", "mean"),
            mean_median_error=("median_position_error", "mean"),
            mean_p95_error=("p95_position_error", "mean"),
            mean_68_coverage=("radial_68_coverage", "mean"),
            min_68_coverage=("radial_68_coverage", "min"), max_68_coverage=("radial_68_coverage", "max"),
            mean_95_coverage=("radial_95_coverage", "mean"),
            min_uncertainty=("uncertainty", "min"), max_uncertainty=("uncertainty", "max"),
        ).to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()