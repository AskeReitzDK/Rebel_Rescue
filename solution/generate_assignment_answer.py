"""Generate the scored answer from assignment_public.txt only."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from rebel_decode.diagnostics.nea_smoother import fit_star_id_proximity
from rebel_decode.predictors import CotLocNearbyNea
from rebel_decode.readers import parse_public_data, parse_truth_data


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = WORKSPACE_ROOT / "RR" / "out"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "assignment_answer.txt"
DEVELOPMENT_WORLDS = tuple(f"{number:04d}" for number in range(1, 8))
MAX_TIME = 1000
MAX_STAR_ID_GAP = 20
NEAR_DISTANCE = 50.0
MAX_NEA_TIME_GAP = 3
NEA_BLEND_FRACTION = 0.25
UNCERTAINTY = 0.5


def build_predictions(data_dir: Path):
    """Predict assignment positions using public target data and training catalogs."""
    public = parse_public_data(data_dir / "assignment_public.txt")
    catalogs = [
        parse_truth_data(data_dir / f"{world}_truth.txt").stars
        for world in DEVELOPMENT_WORLDS
    ]
    id_proximity = fit_star_id_proximity(
        catalogs,
        max_id_gap=MAX_STAR_ID_GAP,
        near_distance=NEAR_DISTANCE,
    )
    predictor = CotLocNearbyNea(
        id_proximity=id_proximity,
        max_time_gap=MAX_NEA_TIME_GAP,
        nea_fraction=NEA_BLEND_FRACTION,
        loc_method="cot_group_carry_forward",
    )
    predictions = predictor.predict(public, max_time=MAX_TIME)
    predictions["uncertainty"] = UNCERTAINTY
    predictions = predictions.sort_values(["t", "name"], ignore_index=True)
    validate_predictions(predictions, set(public.get_flavour_dict()))
    return predictions


def validate_predictions(predictions, observed_names: set[str]) -> None:
    required = ["t", "name", "x", "y", "z", "uncertainty"]
    if list(predictions.columns) != required:
        raise ValueError(f"Expected columns {required}, got {list(predictions.columns)}")
    if predictions.empty:
        raise ValueError("The public-only model produced no predictions")
    if predictions.duplicated(["t", "name"]).any():
        raise ValueError("Predictions contain duplicate rebel-time rows")
    if not predictions["name"].isin(observed_names).all():
        raise ValueError("Predictions contain names absent from the public messages")
    if not predictions["t"].between(1, MAX_TIME).all():
        raise ValueError("Prediction times must be between 1 and 1000")

    values = predictions[["x", "y", "z", "uncertainty"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Predictions contain non-finite numeric values")
    coordinates = values[:, :3]
    if ((coordinates < 0) | (coordinates > 1000)).any():
        raise ValueError("Predicted coordinates fall outside the 1000-unit universe")
    if (values[:, 3] <= 0).any():
        raise ValueError("Uncertainty must be positive")


def format_predictions(predictions) -> str:
    """Serialize headerless whitespace-separated grading rows."""
    return "\n".join(
        f"{int(time)} {name} {x:.6f} {y:.6f} {z:.6f} {uncertainty:.6f}"
        for time, name, x, y, z, uncertainty in predictions.itertuples(
            index=False, name=None
        )
    ) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing answer file (default: refuse)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {args.output}; choose --output or pass --overwrite"
        )

    predictions = build_predictions(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="ascii",
        newline="\n",
        dir=args.output.parent,
        prefix=f".{args.output.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary.write(format_predictions(predictions))
        temporary_path = Path(temporary.name)
    temporary_path.replace(args.output)
    print(
        f"Wrote {len(predictions)} predictions for {predictions['name'].nunique()} "
        f"observed rebels to {args.output} (uncertainty={UNCERTAINTY})."
    )


if __name__ == "__main__":
    main()