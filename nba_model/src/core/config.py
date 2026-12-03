"""Load ``config.yaml`` and resolve project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class Config:
    """Parsed configuration plus the directory it was loaded from.

    Attributes:
        data: The raw YAML mapping.
        root: Directory that relative paths in the config are resolved against.
    """

    data: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Return a top-level config value, or ``default`` if absent."""
        return self.data.get(key, default)

    def path(self, name: str) -> Path:
        """Absolute path for an entry under ``paths:`` (e.g. ``"raw"``)."""
        return (self.root / self.data["paths"][name]).resolve()


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config file.

    Args:
        path: Config file; defaults to ``nba_model/config.yaml``.

    Returns:
        The parsed :class:`Config`.
    """
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config {p} is not a mapping")
    for required in ("paths", "seasons", "ingest", "asof"):
        if required not in data:
            raise ValueError(f"config {p} is missing required section '{required}'")
    return Config(data=data, root=p.resolve().parent)
