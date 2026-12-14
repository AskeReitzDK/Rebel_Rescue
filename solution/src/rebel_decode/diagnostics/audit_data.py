"""Read-only summaries for the labeled and assignment datasets."""

from pathlib import Path

import numpy as np
import pandas as pd

from .. import parse_public_data, parse_truth_data


TRAINING_WORLDS = [f"{index:04d}" for index in range(1, 11)]


def _message_counts(public_info):
    """Return broadcast counts by flavour from parsed public data."""
    return {
        "COT": len(public_info.get_cot()),
        "NEA": len(public_info.get_nea()),
        "LOC": len(public_info.get_loc()),
    }


def _time_bounds(dataframes):
    """Return the minimum and maximum time across non-empty dataframes."""
    available_times = [frame["t"] for frame in dataframes if not frame.empty]
    if not available_times:
        return None, None
    times = pd.concat(available_times, ignore_index=True)
    return int(times.min()), int(times.max())


def _star_locations(truth_info):
    """Return a mapping from star ID to its 3D coordinates."""
    stars = truth_info.get_stars()
    return {
        row.id: np.array([row.x, row.y, row.z], dtype=float)
        for row in stars.itertuples(index=False)
    }


def _world_summary(world_id, public_info, truth_info):
    """Return one compact row of message and movement counts."""
    public_tables = [
        public_info.get_cot(),
        public_info.get_nea(),
        public_info.get_loc(),
    ]
    public_start, public_end = _time_bounds(public_tables)

    movements = truth_info.get_moves()
    movement_start, movement_end = _time_bounds([movements])
    ship_time_counts = movements.groupby("id")["t"].nunique()
    expected_time_count = movements["t"].nunique()
    complete_ships = int((ship_time_counts == expected_time_count).sum())
    message_counts = _message_counts(public_info)
    return {
        "world": world_id,
        "broadcasts": sum(message_counts.values()),
        "observed_rebels": len(public_info.get_flavour_dict()),
        "public_time": f"{public_start}-{public_end}",
        "COT": message_counts["COT"],
        "NEA": message_counts["NEA"],
        "LOC": message_counts["LOC"],
        "stars": len(truth_info.get_stars()),
        "ships": movements["id"].nunique(),
        "rebels": len(truth_info.get_rebels()),
        "movement_rows": len(movements),
        "movement_time": f"{movement_start}-{movement_end}",
        "complete_ships": complete_ships,
    }


def _loc_error_summary(world_id, public_info, truth_info):
    """Return LOC match coverage and 3D coordinate-error statistics."""
    truth_messages = truth_info.get_messages()
    truth_locs = truth_messages.loc[
        truth_messages["msg"] == "LOC", ["t", "name", "x", "y", "z"]
    ]
    public_locs = public_info.get_loc().rename(columns={"messenger": "name"})
    joined_locs = public_locs.merge(
        truth_locs,
        on=["t", "name"],
        how="left",
        suffixes=("_public", "_truth"),
        indicator=True,
    )
    matched_locs = joined_locs.loc[joined_locs["_merge"] == "both"]
    unmatched_count = len(joined_locs) - len(matched_locs)

    if matched_locs.empty:
        return {
            "world": world_id,
            "loc_reports": len(public_locs),
            "matched": 0,
            "unmatched": unmatched_count,
            "median_3d": np.nan,
            "mean_3d": np.nan,
            "p95_3d": np.nan,
        }

    errors = np.sqrt(
        np.square(matched_locs["x_public"] - matched_locs["x_truth"])
        + np.square(matched_locs["y_public"] - matched_locs["y_truth"])
        + np.square(matched_locs["z_public"] - matched_locs["z_truth"])
    )
    return {
        "world": world_id,
        "loc_reports": len(public_locs),
        "matched": len(matched_locs),
        "unmatched": unmatched_count,
        "median_3d": errors.median(),
        "mean_3d": errors.mean(),
        "p95_3d": errors.quantile(0.95),
    }


def _star_catalog_comparison(truth_by_world):
    """Return star-ID and coordinate comparison rows by world."""
    reference_world = TRAINING_WORLDS[0]
    reference_stars = _star_locations(truth_by_world[reference_world])
    rows = []

    for world_id in TRAINING_WORLDS:
        world_stars = _star_locations(truth_by_world[world_id])
        common_ids = reference_stars.keys() & world_stars.keys()
        matching_locations = sum(
            np.allclose(
                reference_stars[star_id],
                world_stars[star_id],
                rtol=0,
                atol=1e-6,
            )
            for star_id in common_ids
        )
        mismatched_locations = len(common_ids) - matching_locations
        rows.append(
            {
                "world": world_id,
                "stars": len(world_stars),
                "shared_ids": len(common_ids),
                "same_coordinates": matching_locations,
                "different_coordinates": mismatched_locations,
            }
        )
    return rows


def collect_audit(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Collect dataset summaries as display-ready DataFrames.

    Args:
        data_dir: Directory containing the ten labeled pairs and assignment
            public log. Input files are opened read-only.
    """
    data_dir = Path(data_dir)
    truth_by_world = {}
    world_rows = []
    loc_rows = []

    for world_id in TRAINING_WORLDS:
        public_path = data_dir / f"{world_id}_public.txt"
        truth_path = data_dir / f"{world_id}_truth.txt"
        public_info = parse_public_data(public_path)
        truth_info = parse_truth_data(truth_path)
        truth_by_world[world_id] = truth_info
        world_rows.append(_world_summary(world_id, public_info, truth_info))
        loc_rows.append(_loc_error_summary(world_id, public_info, truth_info))

    assignment_path = data_dir / "assignment_public.txt"
    assignment_info = parse_public_data(assignment_path)
    assignment_tables = [
        assignment_info.get_cot(),
        assignment_info.get_nea(),
        assignment_info.get_loc(),
    ]
    assignment_start, assignment_end = _time_bounds(assignment_tables)
    assignment_counts = _message_counts(assignment_info)
    assignment_summary = pd.DataFrame(
        [
            {
                "broadcasts": sum(assignment_counts.values()),
                "observed_rebels": len(assignment_info.get_flavour_dict()),
                "time_start": assignment_start,
                "time_end": assignment_end,
                **assignment_counts,
            }
        ]
    )

    return {
        "worlds": pd.DataFrame(world_rows),
        "loc_errors": pd.DataFrame(loc_rows),
        "star_catalog": pd.DataFrame(_star_catalog_comparison(truth_by_world)),
        "assignment": assignment_summary,
    }


def run_audit(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Compatibility name returning the display-ready audit tables."""
    return collect_audit(data_dir)
