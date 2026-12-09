"""Readers that turn public and truth log files into data containers."""

import logging
from pathlib import Path
from typing import TextIO

import pandas as pd

from .models import PublicInfo, TruthInfo
from .parsing import (
    parse_location,
    parse_msg,
    parse_movement,
    parse_public,
    parse_rebel,
    parse_starsystem,
)


LOGGER = logging.getLogger(__name__)
_PUBLIC_COLUMNS = {
    "COT": ["messenger", "t", "cotraveller"],
    "NEA": ["messenger", "t", "closestStar"],
    "LOC": ["messenger", "t", "x", "y", "z"],
}
_TRUTH_COLUMNS = {
    "stars": ["x", "y", "z", "nNeigh", "id"],
    "moves": ["t", "x", "y", "z", "id", "at_dest"],
    "messages": ["t", "id", "name", "x", "y", "z", "msg", "shipid"],
}


def _read_lines(path: str | Path) -> TextIO:
    """Open a UTF-8 log file; kept as a small helper for consistent errors."""
    return Path(path).open("r", encoding="utf-8")


def parse_public_data(path: str | Path) -> PublicInfo:
    """Read public broadcasts and group them by flavour and rebel.

    Args:
        path: Path to a public log.

    Returns:
        A ``PublicInfo`` with full flavour tables and per-rebel tables.
    """
    records: dict[str, list[dict[str, object]]] = {
        flavour: [] for flavour in _PUBLIC_COLUMNS
    }
    flavours: dict[str, str] = {}
    log_path = Path(path)

    with _read_lines(log_path) as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if not line.strip():
                continue
            try:
                time, flavour, name, message = parse_public(line)
                if flavour not in records:
                    raise ValueError(f"Unknown public message flavour {flavour!r}")
                previous_flavour = flavours.setdefault(name, flavour)
                if previous_flavour != flavour:
                    raise ValueError(
                        f"Rebel {name!r} has both {previous_flavour} and {flavour} messages"
                    )

                record: dict[str, object] = {"messenger": name, "t": time}
                if flavour == "COT":
                    record["cotraveller"] = message
                elif flavour == "NEA":
                    record["closestStar"] = message
                else:
                    record["x"], record["y"], record["z"] = parse_location(message)
                records[flavour].append(record)
            except ValueError as error:
                raise ValueError(f"{log_path}:{line_number}: {error}") from error

    tables = {
        flavour: pd.DataFrame(rows, columns=_PUBLIC_COLUMNS[flavour])
        for flavour, rows in records.items()
    }
    per_rebel = {
        name: tables[flavour].loc[tables[flavour]["messenger"] == name].copy()
        for name, flavour in flavours.items()
    }
    LOGGER.info("Parsed %d public messages from %s", sum(map(len, records.values())), log_path)
    return PublicInfo(
        rebs=per_rebel,
        cot=tables["COT"],
        nea=tables["NEA"],
        loc=tables["LOC"],
        flavour_dict=flavours,
    )


def parse_truth_data(path: str | Path) -> TruthInfo:
    """Read a truth log into star, movement, message, and passenger data.

    Args:
        path: Path to a labeled truth log.

    Returns:
        A ``TruthInfo`` containing dataframes and ship/rebel mappings.
    """
    log_path = Path(path)
    stars: list[tuple[float, float, float, int, str]] = []
    movements: list[tuple[int, float, float, float, str, str]] = []
    messages: list[tuple[int, str, str, float, float, float, str, str]] = []
    ships: dict[str, list[str]] = {}
    rebels: dict[str, str] = {}

    with _read_lines(log_path) as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if line.startswith("StarSystem"):
                parser = parse_starsystem
                target = stars
            elif line.startswith("MOVE"):
                parser = parse_movement
                target = movements
            elif line.startswith("MSG"):
                try:
                    time, rebel_id, name, ship_id, x, y, z, flavour = parse_msg(line)
                    messages.append((time, rebel_id, name, x, y, z, flavour, ship_id))
                except ValueError as error:
                    raise ValueError(f"{log_path}:{line_number}: {error}") from error
                continue
            elif line.startswith("RebelID_"):
                try:
                    name, ship_id = parse_rebel(line)
                    if name in rebels:
                        raise ValueError(f"Duplicate rebel record for {name!r}")
                    rebels[name] = ship_id
                    ships.setdefault(ship_id, []).append(name)
                except ValueError as error:
                    raise ValueError(f"{log_path}:{line_number}: {error}") from error
                continue
            else:
                continue

            try:
                target.append(parser(line))
            except ValueError as error:
                raise ValueError(f"{log_path}:{line_number}: {error}") from error

    return TruthInfo(
        stars=pd.DataFrame(stars, columns=_TRUTH_COLUMNS["stars"]),
        moves=pd.DataFrame(movements, columns=_TRUTH_COLUMNS["moves"]),
        messages=pd.DataFrame(messages, columns=_TRUTH_COLUMNS["messages"]),
        ships=ships,
        rebels=rebels,
    )