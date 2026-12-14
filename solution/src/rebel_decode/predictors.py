"""Public-only trajectory predictors for exploratory model comparison."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .diagnostics.nea_smoother import predict_nearby_nea_regions, predict_nea_regions
from .diagnostics.validation import ANSWER_COLUMNS, _cot_components, make_loc_predictions
from .models import PublicInfo


class TrajectoryPredictor(Protocol):
    """Produce rebel-time estimates from one world's public messages."""

    def predict(self, public_info: PublicInfo, max_time: int = 1000) -> pd.DataFrame:
        ...


@dataclass(frozen=True)
class CotLocInterpolation:
    """Offline interpolation of pooled LOC messages in confirmed COT groups."""

    def predict(self, public_info: PublicInfo, max_time: int = 1000) -> pd.DataFrame:
        return make_loc_predictions(public_info, "cot_group_linear_interpolation", max_time)


@dataclass(frozen=True)
class CotLocNearest:
    """Offline nearest-in-time pooled LOC report in confirmed COT groups."""

    def predict(self, public_info: PublicInfo, max_time: int = 1000) -> pd.DataFrame:
        return make_loc_predictions(public_info, "cot_group_nearest", max_time)


def _blend_nea_regions(
    public_info: PublicInfo, baseline: pd.DataFrame, regions: pd.DataFrame, fraction: float
) -> pd.DataFrame:
    if regions.empty or fraction == 0:
        return baseline
    regions = regions.copy()
    for axis in ("x", "y", "z"):
        regions[axis] *= regions["weight"]
    events = regions.groupby(
        ["component_id", "messenger", "t", "closestStar"], as_index=False
    )[["x", "y", "z"]].sum()
    events = events.groupby(["component_id", "t"], as_index=False)[["x", "y", "z"]].mean()
    groups = _cot_components(public_info)
    rows = []
    for event in events.itertuples(index=False):
        for name in groups[event.component_id]:
            rows.append({"t": event.t, "name": name, "nea_x": event.x,
                         "nea_y": event.y, "nea_z": event.z})
    adjustments = pd.DataFrame(rows)
    combined = baseline.merge(adjustments, on=["t", "name"], how="outer", validate="one_to_one")
    for axis in ("x", "y", "z"):
        loc = combined[axis]
        nea = combined[f"nea_{axis}"]
        blended = (1 - fraction) * loc + fraction * nea
        combined[axis] = blended.where(loc.notna() & nea.notna(), loc.combine_first(nea))
    return combined[ANSWER_COLUMNS].sort_values(["name", "t"], ignore_index=True)


@dataclass(frozen=True)
class CotLocNeaRegions:
    """Experimental NEA region adjustments at supported NEA event times."""

    nea_fraction: float = 0.25

    def predict(self, public_info: PublicInfo, max_time: int = 1000) -> pd.DataFrame:
        if not np.isfinite(self.nea_fraction) or not 0 <= self.nea_fraction <= 1:
            raise ValueError("nea_fraction must be between zero and one")
        baseline = CotLocInterpolation().predict(public_info, max_time)
        regions = predict_nea_regions(public_info, max_time=max_time)
        return _blend_nea_regions(public_info, baseline, regions, self.nea_fraction)


@dataclass(frozen=True)
class CotLocNearbyNea:
    """Experimental predictor using nearby LOC/NEA anchors and a fitted ID prior."""

    id_proximity: tuple[float, ...]
    max_time_gap: int = 3
    nea_fraction: float = 0.25
    loc_method: str = "cot_group_linear_interpolation"

    def predict(self, public_info: PublicInfo, max_time: int = 1000) -> pd.DataFrame:
        if not np.isfinite(self.nea_fraction) or not 0 <= self.nea_fraction <= 1:
            raise ValueError("nea_fraction must be between zero and one")
        if self.loc_method not in (
            "cot_group_carry_forward", "cot_group_linear_interpolation", "cot_group_nearest"
        ):
            raise ValueError("loc_method must be a COT-group LOC smoother")
        baseline = make_loc_predictions(public_info, self.loc_method, max_time=max_time)
        regions = predict_nearby_nea_regions(
            public_info, self.id_proximity, max_time=max_time, max_time_gap=self.max_time_gap
        )
        return _blend_nea_regions(public_info, baseline, regions, self.nea_fraction)