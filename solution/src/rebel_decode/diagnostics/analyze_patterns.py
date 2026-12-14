"""Read-only diagnostics for route predictability and message generation."""

from pathlib import Path

import numpy as np
import pandas as pd

from .. import parse_public_data, parse_truth_data, step_toward_destination


TRAINING_WORLDS = [f"{index:04d}" for index in range(1, 11)]
MESSAGE_TYPES = ("COT", "NEA", "LOC")
FORECAST_HORIZONS = (1, 5, 10)
TIME_EDGES = np.arange(0, 1001, 100)
TIME_LABELS = [f"{start + 1}-{start + 100}" for start in range(0, 1000, 100)]
COORDINATE_EDGES = (0, 250, 500, 750, 1000)
COORDINATE_LABELS = ("0-250", "250-500", "500-750", "750-1000")


def _load_world(data_dir, world_id):
    """Load one training world's public log and truth log."""
    public_info = parse_public_data(data_dir / f"{world_id}_public.txt")
    truth_info = parse_truth_data(data_dir / f"{world_id}_truth.txt")
    return public_info, truth_info


def _route_forecast_errors(movements, horizon):
    """Compare persistence and constant-velocity forecasts to true positions."""
    errors = {"persistence": [], "constant_velocity": []}

    for _, ship_moves in movements.groupby("id"):
        ship_moves = ship_moves.sort_values("t")
        times = ship_moves["t"].to_numpy(dtype=int)
        positions = ship_moves[["x", "y", "z"]].to_numpy(dtype=float)

        for target_index in range(2, len(ship_moves)):
            origin_index = target_index - horizon
            previous_index = origin_index - 1
            if previous_index < 0:
                continue
            if times[target_index] - times[origin_index] != horizon:
                continue
            if times[origin_index] - times[previous_index] != 1:
                continue

            actual_position = positions[target_index]
            origin_position = positions[origin_index]
            previous_position = positions[previous_index]

            persistence_position = origin_position
            velocity_position = origin_position + horizon * (
                origin_position - previous_position
            )
            errors["persistence"].append(
                np.linalg.norm(actual_position - persistence_position)
            )
            errors["constant_velocity"].append(
                np.linalg.norm(actual_position - velocity_position)
            )

    return {name: np.asarray(values) for name, values in errors.items()}


def _error_summary(values):
    """Return common summary statistics for an array of errors."""
    return {
        "count": len(values),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p95": float(np.quantile(values, 0.95)),
    }


def _movement_step_distances(movements):
    """Collect per-step distances for each ship's consecutive positions."""
    step_distances = []
    for _, ship_moves in movements.groupby("id"):
        ship_moves = ship_moves.sort_values("t")
        times = ship_moves["t"].to_numpy(dtype=int)
        positions = ship_moves[["x", "y", "z"]].to_numpy(dtype=float)
        consecutive = np.diff(times) == 1
        distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        step_distances.extend(distances[consecutive])
    return np.asarray(step_distances)


def _print_route_predictability(worlds):
    """Print forecast errors by horizon, pooled across worlds."""
    print("\nRoute predictability from true recent positions (optimistic diagnostic)")
    print("  Baselines: stay at current position vs. extrapolate last velocity")
    all_step_distances = np.concatenate(
        [
            _movement_step_distances(truth_info.get_moves())
            for _, truth_info in worlds.values()
        ]
    )
    stationary_fraction = np.mean(all_step_distances <= 1.0) * 100
    print(
        f"  Step distances: median={np.median(all_step_distances):.2f}, "
        f"p95={np.quantile(all_step_distances, 0.95):.2f}, "
        f"stationary (<=1 unit)={stationary_fraction:.1f}%"
    )

    for horizon in FORECAST_HORIZONS:
        world_errors = {
            baseline: [] for baseline in ("persistence", "constant_velocity")
        }
        world_medians = {
            baseline: [] for baseline in ("persistence", "constant_velocity")
        }

        for _, truth_info in worlds.values():
            forecast_errors = _route_forecast_errors(
                truth_info.get_moves(), horizon
            )
            for baseline, values in forecast_errors.items():
                if len(values):
                    world_errors[baseline].append(values)
                    world_medians[baseline].append(float(np.median(values)))

        summaries = {
            baseline: _error_summary(np.concatenate(values))
            for baseline, values in world_errors.items()
            if values
        }
        if len(summaries) != 2:
            print(f"  {horizon}-step horizon: insufficient movement data")
            continue

        persistence = summaries["persistence"]
        velocity = summaries["constant_velocity"]
        print(
            f"  {horizon}-step: persistence median/mean/p95="
            f"{persistence['median']:.2f}/{persistence['mean']:.2f}/"
            f"{persistence['p95']:.2f}; constant-velocity="
            f"{velocity['median']:.2f}/{velocity['mean']:.2f}/"
            f"{velocity['p95']:.2f}; "
            f"median error ratio (velocity/persistence)="
            f"{velocity['median'] / persistence['median']:.2f}"
        )
        for baseline in ("persistence", "constant_velocity"):
            medians = world_medians[baseline]
            print(
                f"    {baseline}: per-world median range "
                f"{min(medians):.2f}-{max(medians):.2f}"
            )


def _collect_loc_residuals(world_id, public_info, truth_info):
    """Join public LOC messages to truth and return signed coordinate errors."""
    public_locs = public_info.get_loc().rename(columns={"messenger": "name"})
    truth_messages = truth_info.get_messages()
    truth_locs = truth_messages.loc[
        truth_messages["msg"] == "LOC", ["t", "name", "x", "y", "z"]
    ]
    joined = public_locs.merge(
        truth_locs,
        on=["t", "name"],
        how="left",
        suffixes=("_public", "_truth"),
        indicator=True,
    )
    unmatched = int((joined["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"World {world_id} has {unmatched} public LOC rows without truth matches"
        )

    for axis in "xyz":
        joined[f"error_{axis}"] = (
            joined[f"{axis}_public"] - joined[f"{axis}_truth"]
        )
        joined[f"abs_error_{axis}"] = joined[f"error_{axis}"].abs()
    joined["error_3d"] = np.sqrt(
        sum(np.square(joined[f"error_{axis}"]) for axis in "xyz")
    )
    joined["world"] = world_id
    joined["time_bin"] = pd.cut(
        joined["t"],
        bins=TIME_EDGES,
        labels=TIME_LABELS,
        include_lowest=True,
    )
    joined["space_bin"] = (
        (joined["x_truth"] >= 500).astype(int).astype(str)
        + (joined["y_truth"] >= 500).astype(int).astype(str)
        + (joined["z_truth"] >= 500).astype(int).astype(str)
    )
    return joined


def _print_loc_error_analysis(residuals):
    """Summarize LOC residual distributions by axis, time, and space."""
    print("\nLOC residuals (public coordinate minus truth coordinate)")
    print(f"  Matched observations: {len(residuals)}")
    for axis in "xyz":
        signed = residuals[f"error_{axis}"]
        absolute = residuals[f"abs_error_{axis}"]
        print(
            f"  {axis}: bias={signed.mean():.3f}, sd={signed.std():.3f}, "
            f"MAE={absolute.mean():.3f}, abs-error p95="
            f"{absolute.quantile(0.95):.3f}"
        )

    for dimension, title in (
        ("time_bin", "time decile"),
        ("space_bin", "position octant (x/y/z below=0, above=1 at 500)"),
    ):
        per_world = residuals.groupby(
            ["world", dimension], observed=True
        ).agg(
            sample_count=("error_3d", "size"),
            mean_3d=("error_3d", "mean"),
            mean_abs_x=("abs_error_x", "mean"),
            mean_abs_y=("abs_error_y", "mean"),
            mean_abs_z=("abs_error_z", "mean"),
        )
        summary = per_world.groupby(level=1, observed=True).agg(
            samples=("sample_count", "sum"),
            mean_3d_across_worlds=("mean_3d", "mean"),
            min_world_mean_3d=("mean_3d", "min"),
            max_world_mean_3d=("mean_3d", "max"),
            mean_abs_x=("mean_abs_x", "mean"),
            mean_abs_y=("mean_abs_y", "mean"),
            mean_abs_z=("mean_abs_z", "mean"),
        )
        print(f"  By {title} (world-balanced means; 3D error and axis MAE):")
        for bin_label, row in summary.iterrows():
            print(
                f"    {bin_label}: n={int(row['samples'])}, "
                f"3D={row['mean_3d_across_worlds']:.2f} "
                f"(world means {row['min_world_mean_3d']:.2f}-"
                f"{row['max_world_mean_3d']:.2f}), "
                f"axis MAE=({row['mean_abs_x']:.2f}, "
                f"{row['mean_abs_y']:.2f}, {row['mean_abs_z']:.2f})"
            )


def _build_exposures(public_info, truth_info):
    """Create one truth-position exposure row per rebel and time."""
    movement_frames = []
    movements = truth_info.get_moves()
    for ship_id, passenger_names in truth_info.get_ships().items():
        ship_moves = movements.loc[
            movements["id"] == ship_id, ["t", "x", "y", "z"]
        ]
        for rebel_name in passenger_names:
            passenger_moves = ship_moves.copy()
            passenger_moves["name"] = rebel_name
            passenger_moves["ship_id"] = ship_id
            movement_frames.append(passenger_moves)

    exposures = pd.concat(movement_frames, ignore_index=True)
    exposures["flavour"] = exposures["name"].map(
        public_info.get_flavour_dict()
    )

    truth_messages = truth_info.get_messages()
    duplicate_events = truth_messages.duplicated(["t", "name"]).sum()
    if duplicate_events:
        raise ValueError(
            f"Found {duplicate_events} duplicate rebel/time truth messages"
        )
    event_columns = truth_messages[["t", "name", "msg"]]
    exposures = exposures.merge(
        event_columns,
        on=["t", "name"],
        how="left",
        validate="one_to_one",
    )
    exposures["time_bin"] = pd.cut(
        exposures["t"],
        bins=TIME_EDGES,
        labels=TIME_LABELS,
        include_lowest=True,
    )
    for axis in "xyz":
        exposures[f"{axis}_bin"] = pd.cut(
            exposures[axis],
            bins=COORDINATE_EDGES,
            labels=COORDINATE_LABELS,
            include_lowest=True,
        )
    return exposures


def _rate_range(exposures, dimension):
    """Return binned rate and exposure ranges for one message type."""
    grouped = exposures.groupby(dimension, observed=True)["emitted_type"].agg(
        rate="mean",
        exposures="size",
    )
    if grouped.empty:
        return None
    return (
        float(grouped["rate"].min() * 100),
        float(grouped["rate"].max() * 100),
        int(grouped["exposures"].min()),
        int(grouped["exposures"].max()),
    )


def _within_rebel_rate_range(exposures, dimension):
    """Return normalized rate range and profile for each dimension bin."""
    per_rebel_bin = exposures.groupby(
        ["name", dimension], observed=True
    )["emitted_type"].agg(rate="mean", opportunities="size")
    overall_rates = exposures.groupby("name")["emitted_type"].mean()
    rebel_names = per_rebel_bin.index.get_level_values("name")
    baseline_rates = overall_rates.reindex(rebel_names).to_numpy()
    nonzero_baselines = baseline_rates > 0
    relative_rates = per_rebel_bin.loc[nonzero_baselines, "rate"].to_numpy() / (
        baseline_rates[nonzero_baselines]
    )
    per_rebel_bin = per_rebel_bin.loc[nonzero_baselines].copy()
    per_rebel_bin["relative_rate"] = relative_rates
    bin_rates = per_rebel_bin.groupby(level=1, observed=True)[
        "relative_rate"
    ].agg(["mean", "size"])
    if bin_rates.empty:
        return None
    rate_range = float(bin_rates["mean"].min()), float(bin_rates["mean"].max())
    return rate_range, bin_rates


def collect_route_plot_data(worlds):
    """Return compact route forecast summaries and movement step distances."""
    forecast_rows = []
    step_distances = []

    for world_id, (_, truth_info) in worlds.items():
        movements = truth_info.get_moves()
        step_distances.extend(
            {
                "world": world_id,
                "distance": float(distance),
            }
            for distance in _movement_step_distances(movements)
        )
        for horizon in FORECAST_HORIZONS:
            errors_by_baseline = _route_forecast_errors(movements, horizon)
            for baseline, errors in errors_by_baseline.items():
                if len(errors):
                    forecast_rows.append(
                        {
                            "world": world_id,
                            "horizon": horizon,
                            "baseline": baseline,
                            "median_error": float(np.median(errors)),
                            "mean_error": float(np.mean(errors)),
                            "p95_error": float(np.quantile(errors, 0.95)),
                        }
                    )

    per_world = pd.DataFrame(forecast_rows)
    forecast_summary = per_world.groupby(
        ["horizon", "baseline"], as_index=False
    ).agg(
        median_error=("median_error", "median"),
        lower_quartile=("median_error", lambda values: values.quantile(0.25)),
        upper_quartile=("median_error", lambda values: values.quantile(0.75)),
        mean_p95_error=("p95_error", "mean"),
        worlds=("world", "nunique"),
    )
    forecast_summary["error_plus"] = (
        forecast_summary["upper_quartile"] - forecast_summary["median_error"]
    )
    forecast_summary["error_minus"] = (
        forecast_summary["median_error"] - forecast_summary["lower_quartile"]
    )

    distance_values = np.array(
        [row["distance"] for row in step_distances], dtype=float
    )
    step_summary = pd.DataFrame(
        [
            {
                "step_count": len(distance_values),
                "median_distance": float(np.median(distance_values)),
                "p95_distance": float(np.quantile(distance_values, 0.95)),
                "stationary_percent": float(np.mean(distance_values <= 1) * 100),
            }
        ]
    )
    return {
        "forecast_summary": forecast_summary,
        "per_world_forecasts": per_world,
        "step_summary": step_summary,
        "step_distances": pd.DataFrame(step_distances),
    }


def collect_speed_plot_data(worlds):
    """Summarize speeds and check the 100-unit destination approach rule."""
    step_rows = []
    ship_rows = []

    for world_id, (_, truth_info) in worlds.items():
        movements = truth_info.get_moves()
        for ship_id, ship_moves in movements.groupby("id"):
            ship_moves = ship_moves.sort_values("t")
            times = ship_moves["t"].to_numpy(dtype=int)
            positions = ship_moves[["x", "y", "z"]].to_numpy(dtype=float)
            at_destination_rows = np.array(
                [
                    str(value).strip().lower() in {"true", "1", "yes"}
                    for value in ship_moves["at_dest"].to_numpy()
                ]
            )
            intervals = np.diff(times)
            valid = intervals == 1
            valid_step_indices = np.flatnonzero(valid)
            speeds = (
                np.linalg.norm(np.diff(positions, axis=0), axis=1)[valid]
                / intervals[valid]
            )
            at_destination = at_destination_rows[1:][valid]
            arrival_indices = np.flatnonzero(at_destination_rows)
            en_route_speeds = speeds[~at_destination]
            destination_speeds = speeds[at_destination]
            destination_moving = destination_speeds[destination_speeds > 1]

            ship_rows.append(
                {
                    "world": world_id,
                    "ship": ship_id,
                    "en_route_steps": len(en_route_speeds),
                    "en_route_mean": float(np.mean(en_route_speeds)) if len(en_route_speeds) else np.nan,
                    "en_route_max_deviation": (
                        float(np.max(np.abs(en_route_speeds - 100)))
                        if len(en_route_speeds)
                        else np.nan
                    ),
                    "destination_steps": len(destination_speeds),
                    "destination_stationary_percent": (
                        float(np.mean(destination_speeds <= 1) * 100)
                        if len(destination_speeds)
                        else np.nan
                    ),
                    "destination_moving_median": (
                        float(np.median(destination_moving))
                        if len(destination_moving)
                        else np.nan
                    ),
                }
            )
            for step_index, speed, is_at_destination in zip(
                valid_step_indices, speeds, at_destination
            ):
                future_arrivals = arrival_indices[arrival_indices > step_index]
                if len(future_arrivals):
                    target_index = int(future_arrivals[0])
                    destination = positions[target_index]
                    remaining_distance = float(
                        np.linalg.norm(destination - positions[step_index])
                    )
                    predicted_position = step_toward_destination(
                        positions[step_index], destination
                    )
                    rule_speed = float(
                        np.linalg.norm(predicted_position - positions[step_index])
                    )
                    rule_error = abs(float(speed) - rule_speed)
                else:
                    remaining_distance = np.nan
                    rule_speed = np.nan
                    rule_error = np.nan

                step_rows.append(
                    {
                    "world": world_id,
                    "ship": ship_id,
                    "speed": float(speed),
                    "phase": "At destination" if is_at_destination else "En route",
                    "remaining_distance": remaining_distance,
                    "rule_speed": rule_speed,
                    "rule_error": rule_error,
                    }
                )

    steps = pd.DataFrame(step_rows)
    per_ship = pd.DataFrame(ship_rows)
    en_route_steps = steps.loc[steps["phase"] == "En route", "speed"]
    destination_steps = steps.loc[steps["phase"] == "At destination", "speed"]
    rule_checks = steps.dropna(subset=["rule_error"])
    summary = pd.DataFrame(
        [
            {
                "ship_worlds": len(per_ship),
                "ships_observed_en_route": int((per_ship["en_route_steps"] > 0).sum()),
                "en_route_steps": len(en_route_steps),
                "en_route_speed_min": float(en_route_steps.min()),
                "en_route_speed_max": float(en_route_steps.max()),
                "max_deviation_from_100": float(
                    per_ship["en_route_max_deviation"].max()
                ),
                "destination_steps": len(destination_steps),
                "destination_stationary_percent": float(
                    np.mean(destination_steps <= 1) * 100
                ),
                "destination_moving_median": float(
                    destination_steps.loc[destination_steps > 1].median()
                ),
                "rule_checked_steps": len(rule_checks),
                "rule_matches_1e_6": int((rule_checks["rule_error"] <= 1e-6).sum()),
                "rule_max_abs_error": float(rule_checks["rule_error"].max()),
            }
        ]
    )
    return {"summary": summary, "per_ship": per_ship, "steps": steps}


def collect_loc_plot_data(worlds):
    """Return LOC residual distributions and world-balanced error profiles."""
    residuals = pd.concat(
        [
            _collect_loc_residuals(world_id, public_info, truth_info)
            for world_id, (public_info, truth_info) in worlds.items()
        ],
        ignore_index=True,
    )
    axis_errors = residuals.melt(
        id_vars=["world", "t", "time_bin", "space_bin"],
        value_vars=["error_x", "error_y", "error_z"],
        var_name="axis",
        value_name="error",
    )
    axis_errors["axis"] = axis_errors["axis"].str[-1].str.upper()
    axis_summary = axis_errors.groupby("axis", as_index=False).agg(
        bias=("error", "mean"),
        standard_deviation=("error", "std"),
        mean_absolute_error=("error", lambda values: values.abs().mean()),
        absolute_p95=("error", lambda values: values.abs().quantile(0.95)),
    )

    time_by_world = residuals.groupby(
        ["world", "time_bin"], observed=True, as_index=False
    ).agg(mean_3d=("error_3d", "mean"))
    time_profile = time_by_world.groupby(
        "time_bin", observed=True, as_index=False
    ).agg(
        mean_3d=("mean_3d", "mean"),
        world_std=("mean_3d", "std"),
        worlds=("world", "nunique"),
    )

    space_by_world = residuals.groupby(
        ["world", "space_bin"], as_index=False
    ).agg(mean_3d=("error_3d", "mean"))
    space_profile = space_by_world.groupby(
        "space_bin", as_index=False
    ).agg(
        mean_3d=("mean_3d", "mean"),
        world_std=("mean_3d", "std"),
        worlds=("world", "nunique"),
    )
    return {
        "residuals": residuals,
        "axis_errors": axis_errors,
        "axis_summary": axis_summary,
        "time_profile": time_profile,
        "space_profile": space_profile,
    }


def collect_leak_plot_data(worlds):
    """Return per-rebel-normalized leak profiles by time and position."""
    profile_rows = []
    for world_id, (public_info, truth_info) in worlds.items():
        exposures = _build_exposures(public_info, truth_info)
        for message_type in MESSAGE_TYPES:
            typed_exposures = exposures.loc[
                exposures["flavour"] == message_type
            ].copy()
            if typed_exposures.empty:
                continue
            typed_exposures["emitted_type"] = (
                typed_exposures["msg"] == message_type
            )
            for dimension in ("time_bin", "x_bin", "y_bin", "z_bin"):
                normalized = _within_rebel_rate_range(
                    typed_exposures, dimension
                )
                if normalized is None:
                    continue
                _, profile = normalized
                profile = profile.reset_index(names="bin")
                profile["world"] = world_id
                profile["message_type"] = message_type
                profile["dimension"] = dimension
                profile_rows.append(profile)

    per_world = pd.concat(profile_rows, ignore_index=True)
    profiles = per_world.groupby(
        ["message_type", "dimension", "bin"],
        observed=True,
        as_index=False,
    ).agg(
        relative_rate=("mean", "mean"),
        world_std=("mean", "std"),
        worlds=("world", "nunique"),
    )
    spatial_axis = {"COT": "x_bin", "NEA": "z_bin", "LOC": "y_bin"}
    spatial_profiles = pd.concat(
        [
            profiles.loc[
                (profiles["message_type"] == message_type)
                & (profiles["dimension"] == dimension)
            ].assign(coordinate=dimension[0].upper())
            for message_type, dimension in spatial_axis.items()
        ],
        ignore_index=True,
    )
    return {
        "profiles": profiles,
        "time_profiles": profiles.loc[profiles["dimension"] == "time_bin"].copy(),
        "spatial_profiles": spatial_profiles,
    }


def _print_leak_rate_analysis(worlds):
    """Compare message emission rates across time and coordinate bins."""
    print("\nLeak rates by type, time, and position (percent per rebel-time)")
    print("  Ranges are per-world; n/bin gives the exposure count range.")
    profile_rows = []

    for world_id, (public_info, truth_info) in worlds.items():
        exposures = _build_exposures(public_info, truth_info)
        unknown_flavour = int(exposures["flavour"].isna().sum())
        if unknown_flavour:
            print(
                f"  {world_id}: {unknown_flavour} rebel-time rows have no "
                "observed flavour; excluded from type-specific rates"
            )

        print(f"  {world_id}:")
        for message_type in MESSAGE_TYPES:
            typed_exposures = exposures.loc[
                exposures["flavour"] == message_type
            ].copy()
            if typed_exposures.empty:
                print(f"    {message_type}: no known-flavour exposure rows")
                continue
            typed_exposures["emitted_type"] = (
                typed_exposures["msg"] == message_type
            )
            overall_rate = typed_exposures["emitted_type"].mean() * 100
            dimensions = ("time_bin", "x_bin", "y_bin", "z_bin")
            ranges = {}
            for dimension in dimensions:
                raw_range = _rate_range(typed_exposures, dimension)
                normalized = _within_rebel_rate_range(
                    typed_exposures, dimension
                )
                if normalized is None:
                    ranges[dimension] = (raw_range, None)
                    continue
                normalized_range, profile = normalized
                profile = profile.reset_index(names="bin")
                profile["world"] = world_id
                profile["message_type"] = message_type
                profile["dimension"] = dimension
                profile_rows.append(profile)
                ranges[dimension] = (raw_range, normalized_range)
            range_text = []
            for dimension, (raw_range, normalized_range) in ranges.items():
                if raw_range is None:
                    continue
                minimum_rate, maximum_rate, minimum_n, maximum_n = raw_range
                within_rebel_text = ""
                if normalized_range is not None:
                    within_rebel_text = (
                        f", within-rebel={normalized_range[0]:.2f}-"
                        f"{normalized_range[1]:.2f}x"
                    )
                range_text.append(
                    f"{dimension.removesuffix('_bin')}="
                    f"{minimum_rate:.2f}-{maximum_rate:.2f}% "
                    f"(n/bin {minimum_n}-{maximum_n}"
                    f"{within_rebel_text})"
                )
            print(
                f"    {message_type}: overall={overall_rate:.2f}%; "
                + "; ".join(range_text)
            )

    if not profile_rows:
        return

    profiles = pd.concat(profile_rows, ignore_index=True)
    print("\nWorld-balanced, within-rebel normalized rate profiles")
    print("  Values near 1.0 mean the bin is near that rebel's overall rate.")
    for message_type in MESSAGE_TYPES:
        for dimension in ("time_bin", "x_bin", "y_bin", "z_bin"):
            subset = profiles.loc[
                (profiles["message_type"] == message_type)
                & (profiles["dimension"] == dimension)
            ]
            summary = subset.groupby("bin", observed=True)["mean"].agg(
                world_mean="mean",
                world_min="min",
                world_max="max",
            )
            print(f"  {message_type} by {dimension.removesuffix('_bin')}:")
            for bin_label, row in summary.iterrows():
                print(
                    f"    {bin_label}: mean={row['world_mean']:.2f}x, "
                    f"world range={row['world_min']:.2f}-"
                    f"{row['world_max']:.2f}x"
                )

    coordinate_centers = np.array([125, 375, 625, 875], dtype=float) / 1000
    print("\nSpatial linear-trend check (relative rate per +1000 coordinate)")
    for message_type in MESSAGE_TYPES:
        for axis in "xyz":
            dimension = f"{axis}_bin"
            subset = profiles.loc[
                (profiles["message_type"] == message_type)
                & (profiles["dimension"] == dimension)
            ]
            world_slopes = []
            for _, world_profile in subset.groupby("world"):
                bin_means = world_profile.set_index("bin")["mean"]
                values = bin_means.reindex(COORDINATE_LABELS).to_numpy(
                    dtype=float
                )
                if np.isfinite(values).all():
                    world_slopes.append(
                        float(np.polyfit(coordinate_centers, values, 1)[0])
                    )

            pooled_means = subset.groupby("bin", observed=True)["mean"].mean()
            pooled_values = pooled_means.reindex(COORDINATE_LABELS).to_numpy(
                dtype=float
            )
            if not world_slopes or not np.isfinite(pooled_values).all():
                continue
            slope, intercept = np.polyfit(coordinate_centers, pooled_values, 1)
            predicted_values = slope * coordinate_centers + intercept
            residual_sum = np.square(pooled_values - predicted_values).sum()
            total_sum = np.square(pooled_values - pooled_values.mean()).sum()
            fit_score = 1 - residual_sum / total_sum if total_sum else 1.0
            negative_worlds = sum(value < 0 for value in world_slopes)
            print(
                f"  {message_type} by {axis}: pooled slope={slope:.2f}, "
                f"R2={fit_score:.3f}; negative slope in "
                f"{negative_worlds}/{len(world_slopes)} worlds, "
                f"world slope range={min(world_slopes):.2f}-"
                f"{max(world_slopes):.2f}"
            )


def load_training_worlds(data_dir: str | Path):
    """Load the ten labeled worlds for notebook diagnostics."""
    data_dir = Path(data_dir)
    return {
        world_id: _load_world(data_dir, world_id)
        for world_id in TRAINING_WORLDS
    }


def show_route_predictability(worlds) -> None:
    """Display persistence and constant-velocity route baselines."""
    _print_route_predictability(worlds)


def show_loc_error_analysis(worlds) -> None:
    """Display LOC residuals by coordinate axis, time, and location."""
    residuals = [
        _collect_loc_residuals(world_id, public_info, truth_info)
        for world_id, (public_info, truth_info) in worlds.items()
    ]
    _print_loc_error_analysis(pd.concat(residuals, ignore_index=True))


def show_leak_rate_analysis(worlds) -> None:
    """Display leak-rate bins and cross-world coordinate trends."""
    _print_leak_rate_analysis(worlds)


def run_pattern_analysis(data_dir: str | Path) -> None:
    """Run all route, LOC residual, and leak-rate diagnostics.

    Route forecasts start from true positions, so they are optimistic motion
    diagnostics, not end-to-end prediction scores. Leak-rate ranges are
    descriptive; repeated observations within a world are not independent.
    """
    worlds = load_training_worlds(data_dir)
    show_route_predictability(worlds)
    show_loc_error_analysis(worlds)
    show_leak_rate_analysis(worlds)