"""Plot labeled-world truth and public-only trajectory predictions in 3D."""

import argparse
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .diagnostics.nea_smoother import (
    fit_star_id_proximity,
    predict_nearby_nea_regions,
    predict_nea_regions,
)
from .diagnostics.paths import find_data_dir
from .diagnostics.validation import _cot_components
from .models import PublicInfo, TruthInfo
from .predictors import CotLocInterpolation, CotLocNearbyNea, CotLocNeaRegions, TrajectoryPredictor
from .readers import parse_public_data, parse_truth_data


def plot_stars(truth_info: TruthInfo) -> go.Figure:
    """Plot all known stars from a labeled world's truth catalog."""
    stars = truth_info.stars
    figure = go.Figure(go.Scatter3d(
        x=stars["x"], y=stars["y"], z=stars["z"],
        customdata=stars[["id", "nNeigh"]].to_numpy(),
        mode="markers", name="Truth catalog stars",
        marker={"size": 3, "color": "#147e82", "opacity": 0.8},
        hovertemplate=(
            "%{customdata[0]}<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}"
            "<br>Catalog neighbors=%{customdata[1]}<extra></extra>"
        ),
    ))
    figure.update_layout(
        title=f"Truth star catalog | {len(stars):,} stars",
        font={"size": 14, "color": "#182b2e"},
        scene={
            "xaxis_title": "X", "yaxis_title": "Y", "zaxis_title": "Z",
            "aspectmode": "cube",
        },
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
    )
    return figure


def plot_world(
    public_info: PublicInfo,
    truth_info: TruthInfo,
    predictors: Mapping[str, TrajectoryPredictor] | None = None,
    max_time: int = 1000,
) -> go.Figure:
    """Plot truth tracks alongside predictions constructed from public data.

    Truth ship assignments are used for visual labels only, after prediction.
    Predictions remain separate for disconnected COT components, even where
    truth reveals that those components share a ship.
    """
    if max_time < 1:
        raise ValueError("max_time must be at least one")
    if predictors is None:
        predictors = {
            "LOC + COT": CotLocInterpolation(),
            "LOC + COT + NEA (experimental)": CotLocNeaRegions(),
        }
    predictions = {
        label: predictor.predict(public_info, max_time=max_time)
        for label, predictor in predictors.items()
    }
    figure = go.Figure()
    ship_ids = sorted(truth_info.moves["id"].unique())
    trace_ships = []
    optional_traces = set()

    for ship_id in ship_ids:
        track = truth_info.moves.loc[
            (truth_info.moves["id"] == ship_id) & truth_info.moves["t"].between(1, max_time)
        ].sort_values("t")
        figure.add_trace(go.Scatter3d(
            x=track["x"], y=track["y"], z=track["z"],
            customdata=track["t"], mode="lines", name=f"{ship_id} | truth",
            legendgroup=str(ship_id), line={"color": "#172b2e", "width": 7},
            hovertemplate="Truth t=%{customdata}<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}<extra></extra>",
        ))
        trace_ships.append({ship_id})

    timeline = pd.Index(range(1, max_time + 1), name="t")
    for index, members in enumerate(_cot_components(public_info)):
        representative = members[0]
        truth_ships = sorted({truth_info.rebels[name] for name in members if name in truth_info.rebels})
        label = ", ".join(truth_ships) if truth_ships else "unknown ship"
        for model_index, (model_name, model_predictions) in enumerate(predictions.items()):
            track = model_predictions.loc[model_predictions["name"] == representative].set_index("t")
            if track.empty:
                continue
            track = track.reindex(timeline)
            color = ["#167b80", "#d45128", "#7053a4"][model_index % 3]
            figure.add_trace(go.Scatter3d(
                x=track["x"], y=track["y"], z=track["z"],
                customdata=track.index, mode="lines+markers" if track["x"].notna().sum() == 1 else "lines",
                name=f"{label} | group {index + 1} | {model_name}",
                legendgroup=f"component-{index}-{model_index}",
                line={"color": color, "width": 5, "dash": "dash" if model_index == 0 else "dot"},
                marker={"size": 4, "color": color},
                connectgaps=False,
                hovertemplate="Prediction t=%{customdata}<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}<extra>%{fullData.name}</extra>",
            ))
            trace_ships.append(set(truth_ships))

    baseline = predictions.get("LOC + COT")
    with_nea = predictions.get("LOC + COT + NEA (experimental)")
    if baseline is not None and with_nea is not None:
        baseline_groups = []
        for members in _cot_components(public_info):
            baseline_groups.append(members[0])
        comparison = with_nea.loc[with_nea["name"].isin(baseline_groups)].merge(
            baseline, on=["t", "name"], how="left", suffixes=("_nea", "_loc"),
            validate="one_to_one",
        )
        differences = np.linalg.norm(
            comparison[["x_nea", "y_nea", "z_nea"]].to_numpy(dtype=float)
            - comparison[["x_loc", "y_loc", "z_loc"]].to_numpy(dtype=float), axis=1
        )
        changed = comparison.loc[np.isnan(differences) | (differences > 1e-9)]
        changed = changed.assign(ship_id=changed["name"].map(truth_info.rebels))
        for ship_id, ship_changes in changed.groupby("ship_id"):
            figure.add_trace(go.Scatter3d(
                x=ship_changes["x_nea"], y=ship_changes["y_nea"], z=ship_changes["z_nea"],
                customdata=ship_changes[["t", "name"]].to_numpy(), mode="markers",
                name="NEA-supported changes", marker={"size": 6, "color": "#d92f67", "symbol": "diamond"},
                hovertemplate="NEA-supported t=%{customdata[0]}<br>Passenger=%{customdata[1]}<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}<extra></extra>",
            ))
            trace_ships.append({ship_id})

    if any(isinstance(predictor, CotLocNeaRegions) and predictor.nea_fraction > 0
           for predictor in predictors.values()):
        has_nearby_model = any(isinstance(predictor, CotLocNearbyNea) for predictor in predictors.values())
        anchors = predict_nea_regions(public_info, max_time=max_time)
        if not anchors.empty:
            anchors = anchors.assign(ship_id=anchors["messenger"].map(truth_info.rebels))
            for ship_id, ship_anchors in anchors.groupby("ship_id"):
                figure.add_trace(go.Scatter3d(
                    x=ship_anchors["x"], y=ship_anchors["y"], z=ship_anchors["z"],
                    customdata=ship_anchors[[
                        "t", "messenger", "closestStar", "anchor_star", "id_gap", "weight"
                    ]].to_numpy(),
                    mode="markers", name=("Original NEA anchors (LOC-derived)" if has_nearby_model
                                         else "NEA anchors (LOC-derived)"),
                    marker={"size": 7, "color": "#ad6a00", "symbol": "cross"},
                    hovertemplate=(
                        "Target NEA t=%{customdata[0]}<br>Passenger=%{customdata[1]}"
                        "<br>Target star=%{customdata[2]}<br>Anchor star=%{customdata[3]}"
                        "<br>ID gap=%{customdata[4]}<br>Heuristic weight=%{customdata[5]:.3f}"
                        "<br>LOC-derived anchor (not star coordinate)"
                        "<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}<extra></extra>"
                    ),
                ))
                trace_ships.append({ship_id})

    for predictor in predictors.values():
        if not isinstance(predictor, CotLocNearbyNea) or predictor.nea_fraction == 0:
            continue
        nearby_anchors = predict_nearby_nea_regions(
            public_info, predictor.id_proximity, max_time=max_time,
            max_time_gap=predictor.max_time_gap,
        )
        if nearby_anchors.empty:
            continue
        nearby_anchors = nearby_anchors.assign(
            ship_id=nearby_anchors["messenger"].map(truth_info.rebels)
        )
        for ship_id, ship_anchors in nearby_anchors.groupby("ship_id"):
            figure.add_trace(go.Scatter3d(
                x=ship_anchors["x"], y=ship_anchors["y"], z=ship_anchors["z"],
                customdata=ship_anchors[[
                    "t", "messenger", "closestStar", "anchor_star", "id_gap", "weight",
                    "anchor_t", "loc_t", "time_gap",
                ]].to_numpy(),
                mode="markers", name="Nearby NEA anchors (optional)",
                marker={"size": 5, "color": "#7053a4", "symbol": "cross", "opacity": 0.65},
                hovertemplate=(
                    "Target NEA t=%{customdata[0]}<br>Passenger=%{customdata[1]}"
                    "<br>Target star=%{customdata[2]}<br>Anchor star=%{customdata[3]}"
                    "<br>ID gap=%{customdata[4]}<br>Heuristic weight=%{customdata[5]:.3f}"
                    "<br>Source NEA t=%{customdata[6]}<br>Source LOC t=%{customdata[7]}"
                    "<br>Source time gap=%{customdata[8]}"
                    "<br>LOC-derived anchor (not star coordinate)"
                    "<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}<extra></extra>"
                ),
            ))
            optional_traces.add(len(figure.data) - 1)
            trace_ships.append({ship_id})

    stars = truth_info.stars
    if not stars.empty:
        figure.add_trace(go.Scatter3d(
            x=stars["x"], y=stars["y"], z=stars["z"], customdata=stars["id"],
            mode="markers", name="Truth stars (evaluation only)", visible="legendonly",
            marker={"size": 2, "color": "#858585", "opacity": 0.4},
            hovertemplate="%{customdata}<br>x=%{x:.1f}, y=%{y:.1f}, z=%{z:.1f}<extra></extra>",
        ))
        trace_ships.append(None)
    if ship_ids:
        def visibility(ship_id):
            return [
                "legendonly" if ships is None or (index in optional_traces and ship_id in ships)
                else ship_id in ships
                for index, ships in enumerate(trace_ships)
            ]

        for trace, visible in zip(figure.data, visibility(ship_ids[0])):
            trace.visible = visible
        buttons = [
            {
                "label": str(ship_id),
                "method": "update",
                "args": [
                    {"visible": visibility(ship_id)},
                    {"title": f"{ship_id} | truth and public-only predictions"},
                ],
            }
            for ship_id in ship_ids
        ]
        figure.update_layout(updatemenus=[{
            "buttons": buttons, "direction": "down", "showactive": True,
            "x": 0, "xanchor": "left", "y": 1.05, "yanchor": "bottom",
        }])

    timed_indices = [index for index, ships in enumerate(trace_ships) if ships is not None]
    timed_data = []
    for index in timed_indices:
        trace = figure.data[index]
        customdata = np.asarray(trace.customdata)
        times = customdata[:, 0] if customdata.ndim == 2 else customdata
        timed_data.append({
            "times": np.asarray(times, dtype=int),
            "x": np.asarray(trace.x), "y": np.asarray(trace.y), "z": np.asarray(trace.z),
            "customdata": customdata,
        })

    def window_data(start, end):
        updates = {"x": [], "y": [], "z": [], "customdata": []}
        for data in timed_data:
            mask = (data["times"] >= start) & (data["times"] <= end)
            for key in updates:
                updates[key].append(data[key][mask].tolist())
        return updates

    if timed_indices:
        windows = [(start, min(start + 99, max_time)) for start in range(1, max_time + 1, 100)]
        steps = [
            {"label": f"{start}-{end}", "method": "restyle", "args": [window_data(start, end), timed_indices]}
            for start, end in windows
        ]
        steps.append({"label": "All", "method": "restyle", "args": [window_data(1, max_time), timed_indices]})
        initial = window_data(*windows[0])
        for position, index in enumerate(timed_indices):
            for key in initial:
                setattr(figure.data[index], key, initial[key][position])
        figure.update_layout(sliders=[{
            "active": 0, "currentvalue": {"prefix": "Time: ", "font": {"size": 15}},
            "pad": {"t": 35}, "steps": steps,
        }])
    figure.update_layout(
        title=(f"{ship_ids[0]} | truth and public-only predictions" if ship_ids else "No ship tracks"),
        font={"size": 14, "color": "#182b2e"},
        scene={"xaxis_title": "X", "yaxis_title": "Y", "zaxis_title": "Z", "aspectmode": "data"},
        legend={"groupclick": "togglegroup", "font": {"size": 14}},
        margin={"l": 0, "r": 0, "t": 100, "b": 45},
    )
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=None, help="Public message file (defaults to world 0001)")
    parser.add_argument("--truth", type=Path, default=None, help="Truth file for visualization only (defaults to world 0001)")
    parser.add_argument("--stars-only", action="store_true", help="Plot the truth star catalog without ship paths")
    parser.add_argument(
        "--compare-nearby", action="store_true",
        help="Add nearby-anchor NEA for world 0001, fitted on worlds 0002-0007",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output HTML path")
    args = parser.parse_args()
    if args.compare_nearby and (args.stars_only or args.public is not None or args.truth is not None):
        parser.error("--compare-nearby is restricted to the default world 0001 plot")
    if args.stars_only and args.public is not None:
        parser.error("--public is not used with --stars-only")
    if not args.stars_only and (args.public is None) != (args.truth is None):
        parser.error("--public and --truth must be supplied together")
    if args.truth is None:
        data_dir = find_data_dir()
        truth_path = data_dir / "0001_truth.txt"
        public_path = data_dir / "0001_public.txt"
    else:
        public_path = args.public
        truth_path = args.truth
    truth_info = parse_truth_data(truth_path)
    if args.stars_only:
        figure = plot_stars(truth_info)
    else:
        public_info = parse_public_data(public_path)
        if args.compare_nearby:
            data_dir = find_data_dir()
            prior = fit_star_id_proximity([
                parse_truth_data(data_dir / f"{world:04d}_truth.txt").stars
                for world in range(2, 8)
            ])
            figure = plot_world(public_info, truth_info, {
                "LOC + COT": CotLocInterpolation(),
                "LOC + COT + NEA (experimental)": CotLocNeaRegions(),
                "LOC + COT + nearby NEA (experimental)": CotLocNearbyNea(prior),
            })
        else:
            figure = plot_world(public_info, truth_info)
    output = args.output or Path(
        "solution/plots/world_0001_stars.html" if args.stars_only
        else "solution/plots/world_0001_nearby_nea.html" if args.compare_nearby
        else "solution/plots/world_0001.html"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(output), include_plotlyjs=True)
    print(f"Wrote {output.resolve()}")


if __name__ == "__main__":
    main()