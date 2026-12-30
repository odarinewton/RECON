"""Settings shared by every extraction method."""

from __future__ import annotations

from dataclasses import dataclass

from recon.extraction.probe import ProbeSettings


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """Search domain ``[-radius, radius]^d``, matching tolerance and verification budget.

    A candidate is accepted only when it matches the oracle on ``verification_count``
    random points and agrees with it about every kink on ``verification_lines`` random
    segments (positions within ``kink_position_tolerance``, ignoring slope changes weaker
    than ``min_kink_strength``). Each failed round searches again from the failures.
    """

    radius: float = 3.0
    seed: int = 0
    probe: ProbeSettings = ProbeSettings()
    match_tolerance: float = 1e-6
    refinement_rounds: int = 4
    counterexample_lines: int = 30
    verification_count: int = 2_000
    verification_tolerance: float = 1e-6
    verification_lines: int = 20
    kink_position_tolerance: float = 1e-5
    min_kink_strength: float = 1e-4
    query_budget: int | None = None

    def __post_init__(self) -> None:
        positive = (
            self.radius,
            self.match_tolerance,
            self.verification_count,
            self.verification_tolerance,
            self.kink_position_tolerance,
            self.min_kink_strength,
        )
        if min(positive) <= 0:
            raise ValueError("radius, tolerances and verification_count must be positive")
        if min(self.refinement_rounds, self.counterexample_lines, self.verification_lines) < 0:
            raise ValueError("round, line and counterexample counts must be non-negative")
