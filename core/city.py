from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    """Город, заданный координатами на плоскости."""

    x: float
    y: float
