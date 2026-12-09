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


def _print_world_audit(world_id, public_info, truth_info):
    """Print message, movement, rebel, and LOC quality summaries for a world."""
    public_tables = [
        public_info.get_cot(),
        public_info.get_nea(),
        public_info.get_loc(),
    ]
    public_start, public_end = _time_bounds(public_tables)

    movements = truth_info.get_moves()
    movement_start, movement_end = _time_bounds([movements])
    ship_time_counts = movements.groupby("id")["t"].nunique()
    if ship_time_counts.empty:
        movement_coverage = "no movement rows"
    else:
        movement_coverage = (
            f"{ship_time_counts.min()}-{ship_time_counts.max()} unique times per ship"
        )

    print(f"\nTraining world {world_id}")
    print(
        f"  public: {sum(_message_counts(public_info).values())} broadcasts, "
        f"{len(public_info.get_flavour_dict())} observed rebels, "
        f"times {public_start}-{public_end}"
    )
    print(f"  message counts: {_message_counts(public_info)}")
    print(
        f"  truth: {len(truth_info.get_stars())} stars, "
        f"{movements['id'].nunique()} ships, "
        f"{len(truth_info.get_rebels())} rebels"
    )
    print(
        f"  movement: {len(movements)} rows, times "
        f"{movement_start}-{movement_end}, {movement_coverage}"
    )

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
        print(
            f"  LOC comparison: {len(public_locs)} public LOC rows, "
            f"no matching truth LOC rows"
        )
        return

    errors = np.sqrt(
        np.square(matched_locs["x_public"] - matched_locs["x_truth"])
        + np.square(matched_locs["y_public"] - matched_locs["y_truth"])
        + np.square(matched_locs["z_public"] - matched_locs["z_truth"])
    )
    print(
        f"  LOC comparison: {len(matched_locs)}/{len(public_locs)} matched, "
        f"{unmatched_count} unmatched; 3D error median={errors.median():.3f}, "
        f"mean={errors.mean():.3f}, p95={errors.quantile(0.95):.3f}"
    )


def _print_star_catalog_comparison(truth_by_world):
    """Compare star IDs and coordinates against the first training world."""
    reference_world = TRAINING_WORLDS[0]
    reference_stars = _star_locations(truth_by_world[reference_world])
    print(f"\nStar catalog comparison (reference world {reference_world})")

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
        print(
            f"  {world_id}: {len(world_stars)} stars; "
            f"{len(common_ids)} IDs shared, {matching_locations} coordinates match, "
            f"{mismatched_locations} shared IDs differ"
        )


def run_audit(data_dir: str | Path) -> None:
    """Print dataset coverage, star-map, and LOC quality summaries.

    Args:
        data_dir: Directory containing the ten labeled pairs and assignment
            public log. Input files are opened read-only.
    """
    data_dir = Path(data_dir)
    truth_by_world = {}

    for world_id in TRAINING_WORLDS:
        public_path = data_dir / f"{world_id}_public.txt"
        truth_path = data_dir / f"{world_id}_truth.txt"
        public_info = parse_public_data(public_path)
        truth_info = parse_truth_data(truth_path)
        truth_by_world[world_id] = truth_info
        _print_world_audit(world_id, public_info, truth_info)

    _print_star_catalog_comparison(truth_by_world)

    assignment_path = data_dir / "assignment_public.txt"
    assignment_info = parse_public_data(assignment_path)
    assignment_tables = [
        assignment_info.get_cot(),
        assignment_info.get_nea(),
        assignment_info.get_loc(),
    ]
    assignment_start, assignment_end = _time_bounds(assignment_tables)
    assignment_counts = _message_counts(assignment_info)
    print("\nAssignment public stream")
    print(
        f"  {sum(assignment_counts.values())} broadcasts, "
        f"{len(assignment_info.get_flavour_dict())} observed rebels, "
        f"times {assignment_start}-{assignment_end}"
    )
    print(f"  message counts: {assignment_counts}")
