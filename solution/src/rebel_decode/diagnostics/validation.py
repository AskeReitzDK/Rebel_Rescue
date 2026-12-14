"""Whole-world validation for simple LOC-based prediction baselines."""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..readers import parse_public_data, parse_truth_data
from ..scoring import score_predictions


DEFAULT_DEVELOPMENT_WORLDS = tuple(f"{index:04d}" for index in range(1, 8))
DEFAULT_HELD_OUT_WORLDS = tuple(f"{index:04d}" for index in range(8, 11))
DEFAULT_UNCERTAINTIES = (
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    12.5,
    15.0,
    20.0,
    30.0,
    50.0,
)
BASELINE_NAMES = (
    "loc_carry_forward",
    "loc_linear_interpolation",
    "cot_group_carry_forward",
    "cot_group_linear_interpolation",
)
EXPERIMENTAL_LOC_NAMES = ("cot_group_nearest",)
_METHOD_ALIASES = {
    "carry_forward": "loc_carry_forward",
    "linear_interpolation": "loc_linear_interpolation",
}
ANSWER_COLUMNS = ["t", "name", "x", "y", "z", "uncertainty"]


def _cot_components(public_info) -> list[list[str]]:
    """Return connected passenger groups implied by public COT messages."""
    parent: dict[str, str] = {}

    def find(rebel_name: str) -> str:
        parent.setdefault(rebel_name, rebel_name)
        if parent[rebel_name] != rebel_name:
            parent[rebel_name] = find(parent[rebel_name])
        return parent[rebel_name]

    def union(first: str, second: str) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for rebel_name in public_info.get_flavour_dict():
        find(rebel_name)
    for message in public_info.get_cot().itertuples(index=False):
        union(str(message.messenger), str(message.cotraveller))

    components: dict[str, list[str]] = {}
    for rebel_name in parent:
        components.setdefault(find(rebel_name), []).append(rebel_name)
    return [sorted(members) for members in components.values()]


def make_loc_predictions(
    public_info,
    method: str,
    max_time: int = 1000,
) -> pd.DataFrame:
    """Build LOC-only predictions for rebels with at least one LOC report.

    Individual-LOC baselines use each sender's reports. COT-group baselines
    pool same-time LOC reports from COT-connected passengers and transfer the
    resulting ship position to each member. ``linear_interpolation`` is an
    offline LOC-only smoother: it uses the complete public timeline, including
    later reports, and extends the nearest report at timeline edges. None of
    these methods reads truth positions. ``cot_group_nearest`` instead uses
    the nearest report in time, choosing the later report on a tie.
    """
    method = _METHOD_ALIASES.get(method, method)
    if method not in BASELINE_NAMES + EXPERIMENTAL_LOC_NAMES:
        raise ValueError(f"Unknown LOC baseline {method!r}; choose from {BASELINE_NAMES + EXPERIMENTAL_LOC_NAMES}")
    if max_time < 1:
        raise ValueError("max_time must be at least one")

    loc_messages = public_info.get_loc()
    if loc_messages.empty:
        return pd.DataFrame(columns=ANSWER_COLUMNS)

    prediction_times = pd.Index(range(1, max_time + 1), name="t")
    if method.startswith("cot_group_"):
        rebel_groups = _cot_components(public_info)
    else:
        rebel_groups = [[name] for name in sorted(loc_messages["messenger"].unique())]
    interpolation = method.endswith("linear_interpolation")

    predictions = []
    for rebel_group in rebel_groups:
        reports = loc_messages.loc[loc_messages["messenger"].isin(rebel_group)]
        if reports.empty:
            continue
        observations = reports.groupby("t")[["x", "y", "z"]].mean().sort_index()
        if method == "cot_group_nearest":
            estimates = observations.reindex(prediction_times, method="nearest")
        elif interpolation:
            estimates = observations.reindex(prediction_times)
            estimates = estimates.interpolate(
                method="index",
                limit_direction="both",
            )
        else:
            estimates = observations.reindex(prediction_times).ffill()
        estimates = estimates.dropna(subset=["x", "y", "z"]).reset_index()
        for rebel_name in rebel_group:
            rebel_estimates = estimates.copy()
            rebel_estimates["name"] = rebel_name
            predictions.append(rebel_estimates[ANSWER_COLUMNS[:-1]])

    if not predictions:
        return pd.DataFrame(columns=ANSWER_COLUMNS)
    result = pd.concat(predictions, ignore_index=True)
    result["uncertainty"] = np.nan
    return result[ANSWER_COLUMNS]


def _position_diagnostics(truth_info, predictions: pd.DataFrame) -> dict[str, float]:
    """Measure position error and isotropic-Gaussian radial calibration."""
    if predictions.empty:
        return {
            "mean_position_error": np.nan,
            "rmse_position_error": np.nan,
            "mean_squared_standardized_error": np.nan,
            "coverage_68_3d": np.nan,
            "coverage_95_3d": np.nan,
        }

    predicted = predictions.copy()
    predicted["ship_id"] = predicted["name"].map(truth_info.rebels)
    actual = truth_info.moves.rename(columns={"id": "ship_id"})[
        ["t", "ship_id", "x", "y", "z"]
    ]
    joined = predicted.merge(
        actual,
        on=["t", "ship_id"],
        how="left",
        suffixes=("_predicted", "_actual"),
        validate="many_to_one",
    )
    if joined[["x_actual", "y_actual", "z_actual"]].isna().any().any():
        raise ValueError("A prediction has no corresponding truth position")

    predicted_positions = joined[["x_predicted", "y_predicted", "z_predicted"]].to_numpy()
    actual_positions = joined[["x_actual", "y_actual", "z_actual"]].to_numpy()
    distances = np.linalg.norm(predicted_positions - actual_positions, axis=1)
    standardized_squared_errors = np.square(distances / joined["uncertainty"].to_numpy())
    return {
        "mean_position_error": float(distances.mean()),
        "rmse_position_error": float(np.sqrt(np.square(distances).mean())),
        "mean_squared_standardized_error": float(standardized_squared_errors.mean()),
        "coverage_68_3d": float(
            np.mean(standardized_squared_errors <= chi2.ppf(0.68, df=3))
        ),
        "coverage_95_3d": float(
            np.mean(standardized_squared_errors <= chi2.ppf(0.95, df=3))
        ),
    }


def _evaluate_world(data_dir: Path, world_id: str, uncertainties: Sequence[float]):
    """Score each public-LOC baseline at each uncertainty for one world."""
    public_info = parse_public_data(data_dir / f"{world_id}_public.txt")
    truth_info = parse_truth_data(data_dir / f"{world_id}_truth.txt")
    expected_rows = len(truth_info.rebels) * 1000
    rows = []

    for baseline in BASELINE_NAMES:
        base_predictions = make_loc_predictions(public_info, baseline)
        for uncertainty in uncertainties:
            predictions = base_predictions.copy()
            predictions["uncertainty"] = float(uncertainty)
            result = score_predictions(truth_info, predictions)
            prediction_count = result.prediction_count
            row = {
                "world": world_id,
                "baseline": baseline,
                "uncertainty": float(uncertainty),
                "score": result.overall_score,
                "score_per_prediction": (
                    result.overall_score * result.rebel_count / prediction_count
                    if prediction_count
                    else 0.0
                ),
                "predictions": prediction_count,
                "expected_rows": expected_rows,
                "coverage": prediction_count / expected_rows if expected_rows else 0.0,
                "predicted_rebels": len(result.scores_by_rebel),
                "truth_rebels": result.rebel_count,
            }
            row.update(_position_diagnostics(truth_info, predictions))
            rows.append(row)
    return rows


def run_loc_baseline_validation(
    data_dir: str | Path,
    development_worlds: Sequence[str] = DEFAULT_DEVELOPMENT_WORLDS,
    held_out_worlds: Sequence[str] = (),
    uncertainty_grid: Sequence[float] = DEFAULT_UNCERTAINTIES,
) -> dict[str, pd.DataFrame]:
    """Tune LOC baselines on development worlds, with optional frozen testing.

    No row-level split is used. Each baseline sees only public LOC reports for
    its own world; truth is used only by the independent scorer. The selected
    uncertainty for each baseline is chosen from mean development-world score.
    Held-out worlds are not read unless explicitly supplied; leave them empty
    while developing or selecting a model.
    """
    development_worlds = tuple(development_worlds)
    held_out_worlds = tuple(held_out_worlds)
    uncertainties = tuple(float(value) for value in uncertainty_grid)
    if not development_worlds:
        raise ValueError("Provide at least one development world")
    if len(set(development_worlds)) != len(development_worlds):
        raise ValueError("Development world IDs must be unique")
    if len(set(held_out_worlds)) != len(held_out_worlds):
        raise ValueError("Held-out world IDs must be unique")
    overlap = set(development_worlds).intersection(held_out_worlds)
    if overlap:
        raise ValueError(f"Development and held-out worlds overlap: {sorted(overlap)}")
    if not uncertainties or any(not np.isfinite(value) or value <= 0 for value in uncertainties):
        raise ValueError("uncertainty_grid must contain positive finite values")

    data_dir = Path(data_dir)
    development_rows = [
        row
        for world_id in development_worlds
        for row in _evaluate_world(data_dir, world_id, uncertainties)
    ]
    development_scores = pd.DataFrame(development_rows)
    development_summary = development_scores.groupby(
        ["baseline", "uncertainty"], as_index=False
    ).agg(
        mean_world_score=("score", "mean"),
        std_world_score=("score", "std"),
        mean_coverage=("coverage", "mean"),
        worlds=("world", "nunique"),
    )
    selected = (
        development_summary.sort_values(
            ["baseline", "mean_world_score", "uncertainty"],
            ascending=[True, False, True],
        )
        .groupby("baseline", as_index=False)
        .first()
        .rename(columns={"uncertainty": "selected_uncertainty"})
    )
    selected_uncertainty = dict(
        zip(selected["baseline"], selected["selected_uncertainty"])
    )

    held_out_rows = []
    for world_id in held_out_worlds:
        public_info = parse_public_data(data_dir / f"{world_id}_public.txt")
        truth_info = parse_truth_data(data_dir / f"{world_id}_truth.txt")
        expected_rows = len(truth_info.rebels) * 1000
        for baseline in BASELINE_NAMES:
            predictions = make_loc_predictions(public_info, baseline)
            predictions["uncertainty"] = selected_uncertainty[baseline]
            result = score_predictions(truth_info, predictions)
            prediction_count = result.prediction_count
            held_out_rows.append(
                {
                    "world": world_id,
                    "baseline": baseline,
                    "uncertainty": selected_uncertainty[baseline],
                    "score": result.overall_score,
                    "score_per_prediction": (
                        result.overall_score * result.rebel_count / prediction_count
                        if prediction_count
                        else 0.0
                    ),
                    "predictions": prediction_count,
                    "expected_rows": expected_rows,
                    "coverage": prediction_count / expected_rows if expected_rows else 0.0,
                    "predicted_rebels": len(result.scores_by_rebel),
                    "truth_rebels": result.rebel_count,
                }
            )

    return {
        "development_scores": development_scores,
        "development_summary": development_summary,
        "selected_uncertainty": selected,
        "held_out_scores": pd.DataFrame(held_out_rows, columns=development_scores.columns),
    }
