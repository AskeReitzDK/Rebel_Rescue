"""Answer-file helpers and the assignment's Gaussian scoring function."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

from .models import TruthInfo
from .parsing import parse_answer
from .readers import parse_truth_data


@dataclass(slots=True)
class GradeResult:
    """Overall and per-rebel scores returned by ``score_assignment``."""

    overall_score: float
    scores_by_rebel: dict[str, float]
    prediction_count: int
    rebel_count: int


def score_predictions(
    truth: TruthInfo,
    predictions: pd.DataFrame,
) -> GradeResult:
    """Score in-memory predictions using the assignment's 3D Gaussian rule.

    ``predictions`` must contain ``t``, ``name``, ``x``, ``y``, ``z``, and
    ``uncertainty`` columns. Its score matches ``score_assignment`` without
    requiring a temporary answer file.
    """
    required_columns = {"t", "name", "x", "y", "z", "uncertainty"}
    missing_columns = required_columns.difference(predictions.columns)
    if missing_columns:
        raise ValueError(f"Missing prediction columns: {sorted(missing_columns)}")

    selected = predictions[["t", "name", "x", "y", "z", "uncertainty"]]
    try:
        raw_times = pd.to_numeric(selected["t"], errors="raise").to_numpy(dtype=float)
        estimates = selected[["x", "y", "z"]].to_numpy(dtype=float)
        uncertainties = selected["uncertainty"].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Prediction times, coordinates, and uncertainty must be numeric") from error

    if not np.isfinite(raw_times).all() or not np.equal(raw_times, np.floor(raw_times)).all():
        raise ValueError("Prediction times must be finite integers")
    if not np.isfinite(estimates).all() or not np.isfinite(uncertainties).all():
        raise ValueError("Coordinates and uncertainty must be finite")
    if (uncertainties <= 0).any():
        raise ValueError("Uncertainty must be greater than zero")

    times = raw_times.astype(int)
    names = selected["name"].astype(str).to_numpy()
    ship_for_rebel = truth.rebels
    unknown_names = sorted(set(names).difference(ship_for_rebel))
    if unknown_names:
        raise ValueError(f"Unknown rebel names: {unknown_names}")

    ships = [ship_for_rebel[name] for name in names]
    positions = {
        (int(row.t), row.id): np.array([row.x, row.y, row.z], dtype=float)
        for row in truth.moves.itertuples(index=False)
    }
    actual_rows = []
    for row_number, (time_value, name, ship_id) in enumerate(
        zip(times, names, ships),
        start=1,
    ):
        actual = positions.get((int(time_value), ship_id))
        if actual is None:
            raise ValueError(
                f"Invalid prediction row {row_number}: no truth position "
                f"for {name!r} at time {time_value}"
            )
        actual_rows.append(actual)

    actual_positions = np.asarray(actual_rows, dtype=float).reshape((-1, 3))
    squared_errors = np.square(actual_positions - estimates).sum(axis=1)
    row_scores = (
        1000
        * np.exp(-squared_errors / (2 * np.square(uncertainties)))
        / (2 * np.pi) ** 1.5
        / np.power(uncertainties, 3)
    )
    scored_rows = pd.DataFrame({"name": names, "score": row_scores})
    scores = scored_rows.groupby("name")["score"].sum().to_dict()

    rebel_count = len(ship_for_rebel)
    overall_score = sum(scores.values()) / rebel_count if rebel_count else 0.0
    return GradeResult(
        overall_score=overall_score,
        scores_by_rebel=scores,
        prediction_count=len(predictions),
        rebel_count=rebel_count,
    )


def make_dummy_answer(path_truth: str | Path, path_out: str | Path) -> None:
    """Write a format example from truth data; never use for the hidden world."""
    truth = parse_truth_data(path_truth)
    with Path(path_out).open("w", encoding="utf-8") as answer_file:
        for movement in truth.moves.itertuples(index=False):
            for rebel_name in truth.ships[movement.id]:
                answer_file.write(
                    f"{movement.t} {rebel_name} {movement.x:.6f} "
                    f"{movement.y:.6f} {movement.z:.6f} 100.000000\n"
                )


def score_assignment(
    path_truth: str | Path,
    path_answer: str | Path,
) -> GradeResult:
    """Score answer rows against truth using the assignment's 3D Gaussian.

    The submitted uncertainty is used as the independent standard deviation
    on each coordinate. Scores are multiplied by 1000, summed, then divided
    by the number of rebels in the truth log, matching the supplied grader.
    """
    truth = parse_truth_data(path_truth)
    rows = []
    with Path(path_answer).open("r", encoding="utf-8") as answer_file:
        for line_number, line in enumerate(answer_file, start=1):
            if not line.strip():
                continue
            try:
                time, name, x, y, z, uncertainty = parse_answer(line)
                rows.append(
                    {
                        "t": time,
                        "name": name,
                        "x": x,
                        "y": y,
                        "z": z,
                        "uncertainty": uncertainty,
                    }
                )
            except ValueError as error:
                raise ValueError(f"{path_answer}:{line_number}: {error}") from error
    try:
        return score_predictions(truth, pd.DataFrame(rows))
    except ValueError as error:
        raise ValueError(f"{path_answer}: {error}") from error


def grade_assignment(
    path_truth: str | Path,
    path_answer: str | Path,
) -> GradeResult:
    """Print the familiar grader report and return its structured result."""
    result = score_assignment(path_truth, path_answer)
    print("SCORE BY INDIVIDUAL REBEL:")
    for rebel_name, score in sorted(result.scores_by_rebel.items()):
        print(f"{rebel_name}: {score:.6f}")
    print(f"OVERALL SCORE: {result.overall_score:.6f}")
    return result