"""Low-level parsers for individual Rebel Rescue log and answer lines."""

import re


_FLOAT = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_COORDINATES = (
    rf"\(\s*(?P<x>{_FLOAT}),\s*(?P<y>{_FLOAT}),\s*(?P<z>{_FLOAT})\s*\)"
)

_PUBLIC_LINE = re.compile(
    r"t=(?P<time>\d+), (?P<flavour>\w+), "
    r"(?P<name>\w+), (?P<message>.*)"
)
_ANSWER_LINE = re.compile(
    r"(?P<time>\S+)\s+(?P<name>\S+)\s+(?P<x>\S+)\s+"
    r"(?P<y>\S+)\s+(?P<z>\S+)\s+(?P<uncertainty>\S+)"
)
_STAR_LINE = re.compile(
    rf"StarSystem\{{loc={_COORDINATES}, nNeigh=(?P<neighbours>\d+), "
    r"name='(?P<star_id>\w+)'\}"
)
_REBEL_LINE = re.compile(
    r"RebelID_\d+,\s*(?P<name>\w+)\s*,\s*\w+\s*,\s*"
    r"(?P<ship_id>\w+_\d+)"
)
_MESSAGE_LINE = re.compile(
    rf"MSG (?P<time>\d+) (?P<rebel_id>\w+)\((?P<name>\w+)\) "
    rf"(?P<ship_id>\w+) loc={_COORDINATES} MSG\((?P<flavour>\w+)\)"
)
_MOVEMENT_LINE = re.compile(
    rf"MOVE (?P<time>\d+) (?P<ship_id>\w+) {_COORDINATES} "
    r"(?P<at_destination>\w+)"
)
_LOCATION_MESSAGE = re.compile(rf"{_COORDINATES}")


def _match(pattern: re.Pattern[str], line: str, record_type: str) -> re.Match[str]:
    """Match one complete record or raise a useful parse error."""
    match = pattern.fullmatch(line.strip())
    if match is None:
        raise ValueError(f"Invalid {record_type} record: {line.rstrip()!r}")
    return match


def parse_public(line: str) -> tuple[int, str, str, str]:
    """Parse a public line into time, flavour, rebel name, and message."""
    match = _match(_PUBLIC_LINE, line, "public message")
    return (
        int(match["time"]),
        match["flavour"],
        match["name"],
        match["message"],
    )


def parse_answer(line: str) -> tuple[int, str, float, float, float, float]:
    """Parse one six-column answer row."""
    match = _match(_ANSWER_LINE, line, "answer")
    try:
        return (
            int(match["time"]),
            match["name"],
            float(match["x"]),
            float(match["y"]),
            float(match["z"]),
            float(match["uncertainty"]),
        )
    except ValueError as error:
        raise ValueError(f"Invalid numeric value in answer record: {line.rstrip()!r}") from error


def parse_starsystem(line: str) -> tuple[float, float, float, int, str]:
    """Parse a star's coordinates, neighbor count, and ID."""
    match = _match(_STAR_LINE, line, "star system")
    return (
        float(match["x"]),
        float(match["y"]),
        float(match["z"]),
        int(match["neighbours"]),
        match["star_id"],
    )


def parse_rebel(line: str) -> tuple[str, str]:
    """Parse a rebel's name and ship ID from a truth record."""
    match = _match(_REBEL_LINE, line, "rebel")
    return match["name"], match["ship_id"]


def parse_msg(line: str) -> tuple[int, str, str, str, float, float, float, str]:
    """Parse a truth message's identity, position, and flavour."""
    match = _match(_MESSAGE_LINE, line, "truth message")
    return (
        int(match["time"]),
        match["rebel_id"],
        match["name"],
        match["ship_id"],
        float(match["x"]),
        float(match["y"]),
        float(match["z"]),
        match["flavour"],
    )


def parse_movement(line: str) -> tuple[int, float, float, float, str, str]:
    """Parse a ship movement's time, position, ship ID, and destination flag."""
    match = _match(_MOVEMENT_LINE, line, "movement")
    return (
        int(match["time"]),
        float(match["x"]),
        float(match["y"]),
        float(match["z"]),
        match["ship_id"],
        match["at_destination"],
    )


def parse_location(message: str) -> tuple[float, float, float]:
    """Parse the coordinate payload of a LOC public message."""
    match = _match(_LOCATION_MESSAGE, message, "location message")
    return float(match["x"]), float(match["y"]), float(match["z"])