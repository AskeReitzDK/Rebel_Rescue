"""Assemble public COT, LOC, and NEA evidence for regional inference."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .paths import find_data_dir
from ..readers import parse_public_data
from .validation import _cot_components, make_loc_predictions


NEA_SAMPLE_COLUMNS = [
    "component_id",
    "component_members",
    "messenger",
    "t",
    "closestStar",
    "x",
    "y",
    "z",
    "loc_reports_at_time",
    "has_loc_track",
    "has_same_time_loc",
]
DEVELOPMENT_WORLDS = tuple(f"{index:04d}" for index in range(1, 8))


def collect_nearby_nea_anchors(
    public_info, max_time: int = 1000, max_time_gap: int = 3
) -> pd.DataFrame:
    """Pair NEA messages with the nearest public LOC in their COT group.

    The LOC remains a noisy observation at its own time; it is not assumed to
    be the star's coordinate. Equidistant LOC times choose the earlier report.
    """
    if max_time < 1:
        raise ValueError("max_time must be at least one")
    if not isinstance(max_time_gap, int) or isinstance(max_time_gap, bool) or max_time_gap < 0:
        raise ValueError("max_time_gap must be a nonnegative integer")
    columns = ["component_id", "messenger", "t", "closestStar", "loc_t", "time_gap", "x", "y", "z"]
    groups = _cot_components(public_info)
    component_for = {
        name: component for component, members in enumerate(groups) for name in members
    }
    loc = public_info.get_loc().copy()
    nea = public_info.get_nea().copy()
    if loc.empty or nea.empty:
        return pd.DataFrame(columns=columns)
    loc = loc.loc[loc["t"].between(1, max_time)].copy()
    nea = nea.loc[nea["t"].between(1, max_time)].copy()
    loc["component_id"] = loc["messenger"].map(component_for)
    nea["component_id"] = nea["messenger"].map(component_for)
    loc = loc.groupby(["component_id", "t"], as_index=False)[["x", "y", "z"]].mean()
    rows = []
    for event in nea.itertuples(index=False):
        candidates = loc.loc[loc["component_id"] == event.component_id].copy()
        if candidates.empty:
            continue
        candidates["time_gap"] = (candidates["t"] - event.t).abs()
        candidates = candidates.loc[candidates["time_gap"] <= max_time_gap]
        if candidates.empty:
            continue
        closest = candidates.sort_values(["time_gap", "t"]).iloc[0]
        rows.append((
            event.component_id, event.messenger, event.t, event.closestStar,
            int(closest["t"]), int(closest["time_gap"]),
            closest["x"], closest["y"], closest["z"],
        ))
    return pd.DataFrame(rows, columns=columns)


def fit_star_id_proximity(
    star_catalogs, max_id_gap: int = 20, near_distance: float = 50.0
) -> tuple[float, ...]:
    """Estimate P(star separation <= near_distance | ID gap) from training worlds.

    The returned table contains only pooled probabilities, never star positions
    or IDs from any training world. Gap zero identifies the same star. Missing
    gap observations receive zero weight; other estimates use Laplace smoothing.
    """
    if not isinstance(max_id_gap, int) or isinstance(max_id_gap, bool) or max_id_gap < 1:
        raise ValueError("max_id_gap must be a positive integer")
    if not np.isfinite(near_distance) or near_distance <= 0:
        raise ValueError("near_distance must be positive and finite")
    successes = np.zeros(max_id_gap + 1, dtype=int)
    counts = np.zeros(max_id_gap + 1, dtype=int)
    for stars in star_catalogs:
        parsed = stars.copy()
        parsed["number"] = pd.to_numeric(
            parsed["id"].astype(str).str.extract(r"^StarID_(\d+)$", expand=False),
            errors="coerce",
        )
        parsed = parsed.dropna(subset=["number"]).set_index("number")
        if not parsed.index.is_unique:
            raise ValueError("Star IDs must be unique within each catalog")
        positions = parsed[["x", "y", "z"]].astype(float)
        if not np.isfinite(positions.to_numpy()).all():
            raise ValueError("Star coordinates must be finite")
        for gap in range(1, max_id_gap + 1):
            neighbors = positions.reindex(positions.index + gap)
            valid = neighbors.notna().all(axis=1).to_numpy()
            distances = np.linalg.norm(
                positions.to_numpy()[valid] - neighbors.to_numpy()[valid], axis=1
            )
            counts[gap] += len(distances)
            successes[gap] += int(np.count_nonzero(distances <= near_distance))
    if not counts[1:].any():
        raise ValueError("Training catalogs contain no star pairs within the ID gap range")
    probabilities = np.zeros(max_id_gap + 1, dtype=float)
    probabilities[0] = 1.0
    observed = counts[1:] > 0
    probabilities[1:][observed] = (successes[1:][observed] + 1) / (counts[1:][observed] + 2)
    return tuple(float(value) for value in probabilities)


def predict_nearby_nea_regions(
    public_info, id_proximity: tuple[float, ...], max_time: int = 1000,
    max_time_gap: int = 3,
) -> pd.DataFrame:
    """Use nearby LOC/NEA observations as heuristic, weighted ship regions.

    The probability table describes star separation, not ship positions, so
    output weights are not calibrated position probabilities. Same-group
    anchors exclude the target event and target-time LOC reports, though other
    same-group evidence is still correlated with the LOC baseline.
    """
    probabilities = np.asarray(id_proximity, dtype=float)
    if (probabilities.ndim != 1 or len(probabilities) < 2
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()):
        raise ValueError("id_proximity must be a finite probability table")
    columns = [
        "component_id", "messenger", "t", "closestStar", "anchor_component_id",
        "anchor_t", "loc_t", "time_gap", "anchor_star", "id_gap", "x", "y", "z", "weight",
    ]
    anchors = collect_nearby_nea_anchors(public_info, max_time, max_time_gap)
    if anchors.empty:
        return pd.DataFrame(columns=columns)
    groups = _cot_components(public_info)
    component_for = {
        name: component for component, members in enumerate(groups) for name in members
    }
    nea = public_info.get_nea().copy()
    nea = nea.loc[nea["t"].between(1, max_time)].copy()
    nea["component_id"] = nea["messenger"].map(component_for)
    for frame in (anchors, nea):
        frame["star_number"] = pd.to_numeric(
            frame["closestStar"].astype(str).str.extract(r"^StarID_(\d+)$", expand=False),
            errors="coerce",
        )
    anchors = anchors.dropna(subset=["star_number"])
    rows = []
    for event in nea.dropna(subset=["star_number"]).itertuples(index=False):
        candidates = anchors.loc[
                        ~((anchors["component_id"] == event.component_id)
                            & ((anchors["t"] == event.t) | (anchors["loc_t"] == event.t)))
        ].copy()
        candidates["id_gap"] = (candidates["star_number"] - event.star_number).abs().astype(int)
        candidates = candidates.loc[candidates["id_gap"] < len(probabilities)]
        if candidates.empty:
            continue
        component_counts = candidates.groupby("component_id")["component_id"].transform("size")
        raw_weights = probabilities[candidates["id_gap"].to_numpy(dtype=int)]
        raw_weights = raw_weights * np.exp(-candidates["time_gap"].to_numpy(dtype=float) / 3.0)
        raw_weights = raw_weights / component_counts.to_numpy()
        if raw_weights.sum() <= 0:
            continue
        candidates = candidates.assign(weight=raw_weights / raw_weights.sum())
        for anchor in candidates.itertuples(index=False):
            rows.append((
                event.component_id, event.messenger, event.t, event.closestStar,
                anchor.component_id, anchor.t, anchor.loc_t, anchor.time_gap,
                anchor.closestStar, anchor.id_gap, anchor.x, anchor.y, anchor.z, anchor.weight,
            ))
    return pd.DataFrame(rows, columns=columns)


def collect_nea_region_samples(public_info, max_time: int = 1000) -> pd.DataFrame:
    """Pair NEA labels with public-only, COT-group LOC-smoothed positions.

    The coordinates are trajectory estimates, not inferred star coordinates.
    A NEA label states which star is nearest, so downstream models should use
    these rows as soft regional evidence rather than treating ``closestStar``
    as a point location.
    """
    if max_time < 1:
        raise ValueError("max_time must be at least one")

    nea_messages = public_info.get_nea().copy()
    if nea_messages.empty:
        return pd.DataFrame(columns=NEA_SAMPLE_COLUMNS)

    groups = _cot_components(public_info)
    component_for = {
        rebel_name: component_id
        for component_id, members in enumerate(groups)
        for rebel_name in members
    }
    members_for = {
        component_id: ", ".join(members)
        for component_id, members in enumerate(groups)
    }
    nea_messages["component_id"] = nea_messages["messenger"].map(component_for)
    nea_messages["component_members"] = nea_messages["component_id"].map(members_for)

    loc_predictions = make_loc_predictions(
        public_info,
        "cot_group_linear_interpolation",
        max_time=max_time,
    )
    loc_predictions["component_id"] = loc_predictions["name"].map(component_for)
    group_positions = loc_predictions.groupby(
        ["component_id", "t"], as_index=False
    )[["x", "y", "z"]].mean()

    loc_messages = public_info.get_loc().copy()
    loc_messages["component_id"] = loc_messages["messenger"].map(component_for)
    loc_counts = (
        loc_messages.groupby(["component_id", "t"])
        .size()
        .rename("loc_reports_at_time")
        .reset_index()
    )

    samples = nea_messages.merge(
        group_positions,
        on=["component_id", "t"],
        how="left",
        validate="many_to_one",
    ).merge(
        loc_counts,
        on=["component_id", "t"],
        how="left",
        validate="many_to_one",
    )
    samples["loc_reports_at_time"] = (
        samples["loc_reports_at_time"].fillna(0).astype(int)
    )
    samples["has_loc_track"] = samples["x"].notna()
    samples["has_same_time_loc"] = samples["loc_reports_at_time"].gt(0)
    return samples[NEA_SAMPLE_COLUMNS].sort_values(
        ["component_id", "t", "messenger"],
        ignore_index=True,
    )


def predict_nea_regions(
    public_info, max_time: int = 1000, max_id_gap: int = 5, id_scale: float = 2.0
) -> pd.DataFrame:
    """Return weighted ship-region anchors for NEA events, using public data only.

    Anchors pair same-time NEA and LOC reports within a COT component. Each
    target excludes its own component. Base weights decrease with ID gap and
    are adjusted for the number of anchors from each source component.
    Positions represent noisy ship observations, not star positions;
    normalized weights are heuristic mixture weights, not calibrated posterior
    probabilities. Unsupported targets are omitted.
    """
    if not isinstance(max_id_gap, int) or isinstance(max_id_gap, bool) or max_id_gap < 0:
        raise ValueError("max_id_gap must be a nonnegative integer")
    if not np.isfinite(id_scale) or id_scale <= 0:
        raise ValueError("id_scale must be positive and finite")

    columns = [
        "component_id", "messenger", "t", "closestStar", "anchor_component_id",
        "anchor_star", "id_gap", "x", "y", "z", "weight",
    ]
    samples = collect_nea_region_samples(public_info, max_time=max_time)
    samples = samples.loc[samples["t"].between(1, max_time)]
    if samples.empty:
        return pd.DataFrame(columns=columns)

    def star_number(star_id):
        match = re.fullmatch(r"StarID_(\d+)", str(star_id))
        return int(match.group(1)) if match else None

    samples = samples.copy()
    samples["star_number"] = samples["closestStar"].map(star_number)
    anchors = samples.loc[
        samples["has_same_time_loc"] & samples["has_loc_track"]
    ].dropna(subset=["star_number"])
    anchors = anchors.groupby(
        ["component_id", "closestStar", "star_number"], as_index=False
    )[["x", "y", "z"]].median()

    rows = []
    for query in samples.dropna(subset=["star_number"]).itertuples(index=False):
        candidates = anchors.loc[anchors["component_id"] != query.component_id].copy()
        candidates["id_gap"] = (candidates["star_number"] - query.star_number).abs()
        candidates = candidates.loc[candidates["id_gap"] <= max_id_gap]
        if candidates.empty:
            continue
        component_counts = candidates.groupby("component_id")["component_id"].transform("size")
        gaps = candidates["id_gap"].to_numpy(dtype=float)
        raw_weights = np.exp(-(gaps - gaps.min()) / id_scale)
        raw_weights /= component_counts.to_numpy()
        candidates = candidates.assign(weight=raw_weights / raw_weights.sum())
        for anchor in candidates.itertuples(index=False):
            rows.append(
                (query.component_id, query.messenger, query.t, query.closestStar,
                 anchor.component_id, anchor.closestStar, int(anchor.id_gap),
                 anchor.x, anchor.y, anchor.z, anchor.weight)
            )
    return pd.DataFrame(rows, columns=columns)


def evaluate_nea_regions(public_info, truth_info, max_time: int = 1000) -> dict:
    """Evaluate provisional region centers at NEA times against truth.

    The region center is the weighted mean of the mixture, used only for this
    error comparison. The LOC baseline is compared on the same covered events.
    """
    regions = predict_nea_regions(public_info, max_time=max_time)
    summary = {
        "nea_events": int(public_info.get_nea()["t"].between(1, max_time).sum()),
        "covered_events": 0,
        "paired_events": 0,
        "region_mean_error": float("nan"),
        "region_median_error": float("nan"),
        "paired_region_mean_error": float("nan"),
        "paired_loc_mean_error": float("nan"),
        "paired_region_win_fraction": float("nan"),
    }
    if regions.empty:
        return summary

    keys = ["component_id", "messenger", "t", "closestStar"]
    weighted = regions.copy()
    for axis in ("x", "y", "z"):
        weighted[axis] *= weighted["weight"]
    estimates = weighted.groupby(keys, as_index=False)[["x", "y", "z"]].sum()
    estimates["ship_id"] = estimates["messenger"].map(truth_info.rebels)
    truth = truth_info.moves.rename(columns={"id": "ship_id"})[
        ["ship_id", "t", "x", "y", "z"]
    ]
    estimates = estimates.merge(
        truth, on=["ship_id", "t"], how="left", suffixes=("", "_truth"),
        validate="many_to_one",
    )
    if estimates[["x_truth", "y_truth", "z_truth"]].isna().any().any():
        raise ValueError("An NEA event has no corresponding truth position")
    actual = estimates[["x_truth", "y_truth", "z_truth"]].to_numpy(dtype=float)
    region_error = np.linalg.norm(estimates[["x", "y", "z"]].to_numpy() - actual, axis=1)
    estimates["region_error"] = region_error

    baseline = make_loc_predictions(public_info, "cot_group_linear_interpolation", max_time)
    baseline = baseline.rename(columns={"name": "messenger", "x": "loc_x", "y": "loc_y", "z": "loc_z"})
    estimates = estimates.merge(
        baseline[["messenger", "t", "loc_x", "loc_y", "loc_z"]],
        on=["messenger", "t"], how="left", validate="many_to_one",
    )
    paired = estimates.dropna(subset=["loc_x", "loc_y", "loc_z"])
    summary.update({
        "covered_events": len(estimates),
        "paired_events": len(paired),
        "region_mean_error": float(region_error.mean()),
        "region_median_error": float(np.median(region_error)),
    })
    if not paired.empty:
        paired_actual = paired[["x_truth", "y_truth", "z_truth"]].to_numpy(dtype=float)
        loc_error = np.linalg.norm(paired[["loc_x", "loc_y", "loc_z"]].to_numpy() - paired_actual, axis=1)
        paired_region_error = paired["region_error"].to_numpy()
        summary.update({
            "paired_region_mean_error": float(paired_region_error.mean()),
            "paired_loc_mean_error": float(loc_error.mean()),
            "paired_region_win_fraction": float((paired_region_error < loc_error).mean()),
        })
    return summary


def compare_nearby_models(
    data_dir: str | Path, worlds: tuple[str, ...] = DEVELOPMENT_WORLDS,
    max_time: int = 1000, uncertainty: float = 0.5,
) -> pd.DataFrame:
    """Compare three public-only predictors using development-world folds.

    Each fold fits ID-gap probabilities on the other worlds' truth star
    catalogs. The target world's truth is used only after prediction to score
    results. Fixed hyperparameters are exploratory, not tuned in these folds.
    """
    from ..predictors import CotLocInterpolation, CotLocNearbyNea, CotLocNeaRegions
    from ..readers import parse_truth_data
    from ..scoring import score_predictions
    from .validation import _position_diagnostics

    worlds = tuple(worlds)
    if len(worlds) < 2 or len(set(worlds)) != len(worlds):
        raise ValueError("Provide at least two unique development worlds")
    if not set(worlds).issubset(DEVELOPMENT_WORLDS):
        raise ValueError("Only development worlds 0001-0007 may be used")
    if max_time < 1 or not np.isfinite(uncertainty) or uncertainty <= 0:
        raise ValueError("max_time and uncertainty must be positive")
    data_dir = Path(data_dir)
    truth_worlds = {
        world: parse_truth_data(data_dir / f"{world}_truth.txt") for world in worlds
    }
    rows = []
    for world in worlds:
        prior = fit_star_id_proximity([
            truth_worlds[training_world].stars
            for training_world in worlds if training_world != world
        ])
        public_info = parse_public_data(data_dir / f"{world}_public.txt")
        predictors = {
            "loc_cot": CotLocInterpolation(),
            "original_nea": CotLocNeaRegions(),
            "nearby_nea": CotLocNearbyNea(prior),
        }
        truth_info = truth_worlds[world]
        baseline = None
        for model_name, predictor in predictors.items():
            predictions = predictor.predict(public_info, max_time=max_time)
            if baseline is None:
                baseline = predictions
            compared = predictions.merge(
                baseline[["t", "name", "x", "y", "z"]],
                on=["t", "name"], how="left", suffixes=("", "_baseline"),
                validate="one_to_one",
            )
            differences = np.linalg.norm(
                compared[["x", "y", "z"]].to_numpy(dtype=float)
                - compared[["x_baseline", "y_baseline", "z_baseline"]].to_numpy(dtype=float),
                axis=1,
            )
            compared["changed"] = np.isnan(differences) | (differences > 1e-9)
            nea_events = public_info.get_nea()
            nea_events = nea_events.loc[nea_events["t"].between(1, max_time)]
            event_changes = nea_events.merge(
                compared[["t", "name", "changed"]], left_on=["t", "messenger"],
                right_on=["t", "name"], how="left", validate="many_to_one",
            )
            scored = predictions.assign(uncertainty=uncertainty)
            result = score_predictions(truth_info, scored)
            diagnostics = _position_diagnostics(truth_info, scored)
            paired = compared.dropna(subset=["x_baseline", "y_baseline", "z_baseline"])
            paired_model = paired[["t", "name", "x", "y", "z"]].assign(uncertainty=uncertainty)
            paired_baseline = paired[["t", "name", "x_baseline", "y_baseline", "z_baseline"]].rename(
                columns={"x_baseline": "x", "y_baseline": "y", "z_baseline": "z"}
            ).assign(uncertainty=uncertainty)
            paired_model_error = _position_diagnostics(truth_info, paired_model)["mean_position_error"]
            paired_baseline_error = _position_diagnostics(truth_info, paired_baseline)["mean_position_error"]
            expected_rows = len(truth_info.rebels) * max_time
            rows.append({
                "world": world, "model": model_name, "uncertainty": uncertainty,
                "score": result.overall_score,
                "coverage": len(predictions) / expected_rows if expected_rows else 0.0,
                "predictions": len(predictions),
                "changed_or_new_rows": int(compared["changed"].sum()),
                "nea_events": len(nea_events),
                "nea_events_changed_or_added": int(event_changes["changed"].fillna(False).sum()),
                "paired_rows": len(paired),
                "paired_mean_error": paired_model_error,
                "paired_loc_error": paired_baseline_error,
                **diagnostics,
            })
    return pd.DataFrame(rows)


def _development_summary(data_dir: Path) -> pd.DataFrame:
    """Summarize public NEA/LOC support for development worlds only."""
    rows = []
    for world_id in DEVELOPMENT_WORLDS:
        public_info = parse_public_data(data_dir / f"{world_id}_public.txt")
        samples = collect_nea_region_samples(public_info)
        repeated_across_components = (
            samples.groupby("closestStar")["component_id"].nunique().ge(2).sum()
            if not samples.empty
            else 0
        )
        rows.append(
            {
                "world": world_id,
                "nea_events": len(samples),
                "events_with_loc_track": int(samples["has_loc_track"].sum()),
                "events_with_same_time_loc": int(samples["has_same_time_loc"].sum()),
                "unique_star_ids": samples["closestStar"].nunique(),
                "star_ids_in_multiple_components": int(repeated_across_components),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Summarize development evidence, with optional truth-only evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate-development", action="store_true",
        help="Compare NEA regions against truth and LOC baselines in worlds 0001-0007",
    )
    parser.add_argument(
        "--compare-nearby", action="store_true",
        help="Compare nearby-anchor and previous models in development-world folds",
    )
    args = parser.parse_args()
    data_dir = find_data_dir()
    summary = _development_summary(data_dir)
    print(summary.to_string(index=False))
    if args.evaluate_development:
        from ..readers import parse_truth_data

        rows = []
        for world_id in DEVELOPMENT_WORLDS:
            public_info = parse_public_data(data_dir / f"{world_id}_public.txt")
            truth_info = parse_truth_data(data_dir / f"{world_id}_truth.txt")
            rows.append({"world": world_id, **evaluate_nea_regions(public_info, truth_info)})
        print("\nNEA region evaluation at public NEA event times:")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    if args.compare_nearby:
        comparison = compare_nearby_models(data_dir)
        print("\nLeave-one-world-out development comparison (fixed uncertainty=0.5):")
        print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nWorlds 0008-0010 are intentionally not loaded by this script.")


if __name__ == "__main__":
    main()