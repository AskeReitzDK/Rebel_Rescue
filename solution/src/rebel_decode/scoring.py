"""Answer-file helpers and the assignment's Gaussian scoring function."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

from .parsing import parse_answer
from .readers import parse_truth_data


@dataclass(slots=True)
class GradeResult:
    """Overall and per-rebel scores returned by ``score_assignment``."""

    overall_score: float
    scores_by_rebel: dict[str, float]
    prediction_count: int
    rebel_count: int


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
    ship_for_rebel = truth.rebels
    positions = {
        (int(row.t), row.id): np.array([row.x, row.y, row.z], dtype=float)
        for row in truth.moves.itertuples(index=False)
    }
    covariance_identity = np.eye(3)
    scores: dict[str, float] = {}
    prediction_count = 0

    with Path(path_answer).open("r", encoding="utf-8") as answer_file:
        for line_number, line in enumerate(answer_file, start=1):
            if not line.strip():
                continue
            try:
                time, name, x, y, z, uncertainty = parse_answer(line)
                if name not in ship_for_rebel:
                    raise ValueError(f"Unknown rebel {name!r}")
                if not np.isfinite([x, y, z, uncertainty]).all() or uncertainty <= 0:
                    raise ValueError("Coordinates must be finite and uncertainty positive")
                actual = positions.get((time, ship_for_rebel[name]))
                if actual is None:
                    raise ValueError(f"No truth position for {name!r} at time {time}")
                covariance = covariance_identity * uncertainty**2
                row_score = 1000 * multivariate_normal.pdf(
                    actual,
                    mean=np.array([x, y, z], dtype=float),
                    cov=covariance,
                )
                scores[name] = scores.get(name, 0.0) + float(row_score)
                prediction_count += 1
            except ValueError as error:
                raise ValueError(f"{path_answer}:{line_number}: {error}") from error

    rebel_count = len(ship_for_rebel)
    overall_score = sum(scores.values()) / rebel_count if rebel_count else 0.0
    return GradeResult(
        overall_score=overall_score,
        scores_by_rebel=scores,
        prediction_count=prediction_count,
        rebel_count=rebel_count,
    )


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