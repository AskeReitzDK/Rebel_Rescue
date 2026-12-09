"""Data containers returned by the Rebel Rescue readers."""

from dataclasses import dataclass

import pandas as pd


@dataclass(slots=True)
class PublicInfo:
    """Public messages grouped by flavour and rebel."""

    rebs: dict[str, pd.DataFrame]
    cot: pd.DataFrame
    nea: pd.DataFrame
    loc: pd.DataFrame
    flavour_dict: dict[str, str]

    def get_rebs(self) -> dict[str, pd.DataFrame]:
        """Return each observed rebel's message DataFrame."""
        return self.rebs

    def get_cot(self) -> pd.DataFrame:
        """Return all co-traveller messages."""
        return self.cot

    def get_nea(self) -> pd.DataFrame:
        """Return all nearest-star messages."""
        return self.nea

    def get_loc(self) -> pd.DataFrame:
        """Return all location messages."""
        return self.loc

    def get_flavour_dict(self) -> dict[str, str]:
        """Return the observed rebel-to-message-flavour mapping."""
        return self.flavour_dict


@dataclass(slots=True)
class TruthInfo:
    """Truth dataframes and fixed ship/passenger relationships."""

    stars: pd.DataFrame
    moves: pd.DataFrame
    messages: pd.DataFrame
    ships: dict[str, list[str]]
    rebels: dict[str, str]

    def get_stars(self) -> pd.DataFrame:
        """Return star coordinates and metadata."""
        return self.stars

    def get_moves(self) -> pd.DataFrame:
        """Return ship positions by time."""
        return self.moves

    def get_messages(self) -> pd.DataFrame:
        """Return truth messages with their true positions."""
        return self.messages

    def get_max_time(self) -> int | float:
        """Return the latest time represented in the movement table."""
        if self.moves.empty:
            return 0
        return self.moves["t"].max()

    def get_ships(self) -> dict[str, list[str]]:
        """Return the mapping from ship ID to passenger names."""
        return self.ships

    def get_rebels(self) -> dict[str, str]:
        """Return the mapping from rebel name to ship ID."""
        return self.rebels