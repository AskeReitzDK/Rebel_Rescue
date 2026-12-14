"""Movement helpers for stepping toward a known destination."""

from collections.abc import Sequence

import numpy as np


def step_toward_destination(
    current: Sequence[float] | np.ndarray,
    destination: Sequence[float] | np.ndarray,
    max_speed: float = 100.0,
) -> np.ndarray:
    """Advance toward a known 3D destination by at most ``max_speed``.

    If the destination is within one step, this returns the exact destination
    coordinate. Otherwise, it moves exactly ``max_speed`` units along the
    straight line toward it.
    """
    current_position = np.asarray(current, dtype=float)
    destination_position = np.asarray(destination, dtype=float)
    if current_position.shape != (3,) or destination_position.shape != (3,):
        raise ValueError("current and destination must each contain three coordinates")
    if not np.isfinite(current_position).all() or not np.isfinite(destination_position).all():
        raise ValueError("coordinates must be finite")
    if not np.isfinite(max_speed) or max_speed <= 0:
        raise ValueError("max_speed must be finite and greater than zero")

    displacement = destination_position - current_position
    distance = float(np.linalg.norm(displacement))
    if distance <= max_speed:
        return destination_position.copy()
    return current_position + displacement * (max_speed / distance)