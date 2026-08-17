"""Configuration helpers for automatic solver convergence."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral


@dataclass(frozen=True)
class ConvergenceCriteria:
    """Stopping criteria for one solver stage."""

    barrier_rtol: float
    barrier_atol: float
    path_rtol: float
    path_atol: float
    min_iterations: int
    patience: int

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-compatible representation."""
        return asdict(self)

    def solver_args(self) -> list[str]:
        """Return the native command-line arguments for these criteria."""
        return [
            "--convergence",
            "--barrier-rtol",
            str(self.barrier_rtol),
            "--barrier-atol",
            str(self.barrier_atol),
            "--path-rtol",
            str(self.path_rtol),
            "--path-atol",
            str(self.path_atol),
            "--min-iterations",
            str(self.min_iterations),
            "--patience",
            str(self.patience),
        ]


_FIELDS = frozenset(ConvergenceCriteria.__dataclass_fields__)


def _finite_nonnegative(name: str, value: object, *, stage: int) -> float:
    if isinstance(value, bool):
        raise ValueError(f"convergence stage {stage}: {name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"convergence stage {stage}: {name} must be a number"
        ) from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(
            f"convergence stage {stage}: {name} must be finite and non-negative"
        )
    return number


def _positive_integer(name: str, value: object, *, stage: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"convergence stage {stage}: {name} must be an integer")
    if value < 1:
        raise ValueError(f"convergence stage {stage}: {name} must be positive")
    return int(value)


def _criteria_from_mapping(
    values: Mapping[str, object],
    *,
    stage: int,
    iteration_limit: int,
    frame_count: int,
    fixed_endpoints: bool,
) -> ConvergenceCriteria:
    unknown = set(values) - _FIELDS
    missing = _FIELDS - set(values)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"convergence stage {stage}: unknown values: {names}")
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"convergence stage {stage}: missing values: {names}")

    barrier_rtol = _finite_nonnegative(
        "barrier_rtol", values["barrier_rtol"], stage=stage
    )
    barrier_atol = _finite_nonnegative(
        "barrier_atol", values["barrier_atol"], stage=stage
    )
    path_rtol = _finite_nonnegative("path_rtol", values["path_rtol"], stage=stage)
    path_atol = _finite_nonnegative("path_atol", values["path_atol"], stage=stage)
    min_iterations = _positive_integer(
        "min_iterations", values["min_iterations"], stage=stage
    )
    patience = _positive_integer("patience", values["patience"], stage=stage)

    if barrier_rtol == 0 and barrier_atol == 0:
        raise ValueError(
            f"convergence stage {stage}: the barrier tolerance cannot be identically zero"
        )
    if path_rtol == 0 and path_atol == 0:
        raise ValueError(
            f"convergence stage {stage}: the path tolerance cannot be identically zero"
        )
    if min_iterations + patience - 1 > iteration_limit:
        raise ValueError(
            f"convergence stage {stage}: min_iterations + patience - 1 exceeds "
            f"the iteration limit {iteration_limit}"
        )
    if fixed_endpoints and frame_count < 3:
        raise ValueError(
            f"convergence stage {stage}: at least three frames are required when "
            "fixed endpoints are excluded from the path metric"
        )

    return ConvergenceCriteria(
        barrier_rtol=barrier_rtol,
        barrier_atol=barrier_atol,
        path_rtol=path_rtol,
        path_atol=path_atol,
        min_iterations=min_iterations,
        patience=patience,
    )


def normalize_convergence(
    value: object,
    *,
    max_iterations: Sequence[int],
    frame_counts: Sequence[int],
    fixed_endpoints: bool,
) -> tuple[ConvergenceCriteria | None, ...]:
    """Normalize one shared or a per-stage convergence configuration."""
    stage_count = len(max_iterations)
    if stage_count < 1:
        raise ValueError("at least one solver stage is required")
    if len(frame_counts) != stage_count:
        raise ValueError("F and max_iterations must have the same length")

    if value is None:
        raw_stages: list[object] = [None] * stage_count
    elif isinstance(value, Mapping):
        raw_stages = [value] * stage_count
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        raw_stages = list(value)
        if len(raw_stages) != stage_count:
            raise ValueError(
                "a per-stage convergence sequence must have the same length as max_iterations"
            )
    else:
        raise ValueError(
            "convergence must be None, a criteria mapping, or a per-stage sequence"
        )

    normalized = []
    for stage, (raw, iteration_limit, frame_count) in enumerate(
        zip(raw_stages, max_iterations, frame_counts, strict=True)
    ):
        if raw is None:
            normalized.append(None)
            continue
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"convergence stage {stage}: expected a criteria mapping or None"
            )
        normalized.append(
            _criteria_from_mapping(
                raw,
                stage=stage,
                iteration_limit=int(iteration_limit),
                frame_count=int(frame_count),
                fixed_endpoints=fixed_endpoints,
            )
        )

    return tuple(normalized)
