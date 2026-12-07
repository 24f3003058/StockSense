"""Central, documented configuration and assumptions.

Every default here is an *assumption* and is surfaced in the UI and README.
Owners can override any of them; nothing is hidden inside other modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class IngestLimits:
    """Safety limits applied to every uploaded file."""

    allowed_table_extensions: tuple[str, ...] = (".csv", ".tsv", ".txt", ".xlsx")
    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    max_table_bytes: int = 15 * 1024 * 1024  # 15 MB
    max_image_bytes: int = 8 * 1024 * 1024  # 8 MB
    max_rows: int = 300_000
    max_columns: int = 60


@dataclass(frozen=True)
class CleaningConfig:
    """Options for the cleaning stage."""

    # Exact duplicate rows (every column equal) are treated as accidental
    # double entries. Turn off for raw bill-line data without a bill number.
    drop_exact_duplicates: bool = True
    # Dates in Indian exports are usually day-first (05-11-2026 = 5 Nov).
    dayfirst: bool = True
    # Fuzzy header-matching cut-off (0..1) used after exact synonym matching.
    fuzzy_cutoff: float = 0.82
    # Rows further than this into the future (vs. latest date) are dropped.
    max_future_days: int = 1


@dataclass(frozen=True)
class Assumptions:
    """Business assumptions used when the owner's data is silent.

    These are stated in the UI next to every number that depends on them.
    """

    # Days between placing an order and stock arriving, if not given per item.
    default_lead_time_days: int = 7
    # Cost as a share of selling price, if no cost price and no similar items.
    default_cost_ratio: float = 0.70


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration passed to ``run_pipeline``."""

    ingest: IngestLimits = field(default_factory=IngestLimits)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    assumptions: Assumptions = field(default_factory=Assumptions)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view (used for run history)."""
        return asdict(self)
