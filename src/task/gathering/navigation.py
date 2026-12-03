"""Finite map-pixel coordinates and progress limits for observed route steps."""

from dataclasses import dataclass
from math import hypot, isfinite


MAX_STEP_PIXELS = 30.0


class NavigationError(ValueError):
    """Unsafe coordinates, position observations, or navigation limits."""


def _finite(value: float, name: str) -> None:
    try:
        valid = isfinite(value)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise NavigationError(f'{name} must be finite')


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __post_init__(self):
        _finite(self.x, 'x')
        _finite(self.y, 'y')


class ProgressGuard:
    """One fixed target, with an initial observation followed by at most 40 steps.

    Call observe once before movement, then once after every pulse. Return
    True means stop at the target. Two observations without at least 1 px of
    cumulative improvement over the best accepted distance abort the loop.
    A failed guard stays failed; create a new instance for a new target/run.
    """

    def __init__(self, target: Point, tolerance: float = 3.0):
        _finite(tolerance, 'Tolerance')
        if tolerance < 0:
            raise NavigationError('Tolerance must not be negative')
        self._target = target
        self._tolerance = tolerance
        self._previous = None
        self._best_distance = None
        self._steps = 0
        self._stalls = 0
        self._failed = False

    def _reject(self, message: str):
        self._failed = True
        raise NavigationError(message)

    def observe(self, position: Point) -> bool:
        if self._failed:
            raise NavigationError('Navigation guard already failed; use a new instance')
        distance = hypot(self._target.x - position.x, self._target.y - position.y)
        if not isfinite(distance):
            self._reject('Observed target distance is not finite')
        if self._previous is not None:
            jump = hypot(position.x - self._previous.x, position.y - self._previous.y)
            if not isfinite(jump) or jump > MAX_STEP_PIXELS:
                self._reject('Observed position jumped more than 30 pixels')
            self._steps += 1
            if self._steps > 40:
                self._reject('Navigation exceeded 40 movement steps')
        self._previous = position
        if distance <= self._tolerance:
            return True
        if self._best_distance is None or self._best_distance - distance >= 1.0:
            self._best_distance = distance
            self._stalls = 0
        else:
            self._stalls += 1
            if self._stalls >= 2:
                self._reject('Navigation made no measurable progress twice')
        return False
