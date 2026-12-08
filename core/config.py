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
class FeatureConfig:
    """How demand statistics are measured from sales history."""

    # Recent window used for "current" demand rate and variability (days).
    demand_window_days: int = 90
    # Longest history used for weekly variability / intermittency (weeks).
    history_weeks: int = 52
    # Minimum weeks of history before a CV (XYZ) is trusted.
    min_weeks_for_cv: int = 4


@dataclass(frozen=True)
class ClassificationConfig:
    """Thresholds for health, ABC and XYZ classes (all owner-adjustable)."""

    # Health: no sale for this many days -> Dead.
    dead_after_days: int = 90
    # No sale for this many days, or more stock cover than slow_cover_days -> Slow.
    slow_after_days: int = 45
    slow_cover_days: float = 120.0
    # Among items still selling, the top share by sales speed -> Fast.
    fast_top_share: float = 0.20
    # ABC: cumulative revenue share boundaries (A up to 80 %, B up to 95 %).
    abc_a_cut: float = 0.80
    abc_b_cut: float = 0.95
    # XYZ: coefficient of variation of weekly units.
    xyz_x_cut: float = 0.50
    xyz_y_cut: float = 1.00


@dataclass(frozen=True)
class ReorderConfig:
    """Inventory-policy settings used by the reorder formulas."""

    # Chance of NOT running out during a replenishment cycle (cycle service level).
    service_level: float = 0.95
    # "cover": order up to lead time + target_cover_days of demand; "eoq": economic order quantity.
    order_method: str = "cover"
    target_cover_days: int = 30
    # EOQ inputs: fixed cost per purchase order and yearly holding cost as share of unit cost.
    ordering_cost: float = 300.0
    holding_cost_rate: float = 0.24
    # Horizon for the headline stock-out probability (days); 0 means "use lead time".
    risk_horizon_days: int = 0


@dataclass(frozen=True)
class ForecastConfig:
    """Forecast horizon, backtest design and interval level."""

    # Weeks ahead to forecast (4 to 12).
    horizon_weeks: int = 8
    # Final holdout: the last weeks, never used for choosing a model, used only to
    # report honest accuracy against the naive baseline.
    holdout_weeks: int = 8
    # Model choice: rolling origins (each forecasting selection_horizon weeks) placed
    # just before the holdout.
    selection_origins: int = 2
    selection_horizon: int = 4
    # Items with fewer weeks since their first sale use the naive average.
    min_weeks: int = 12
    # Weeks averaged by the naive baseline.
    naive_weeks: int = 4
    # Central prediction interval (0.80 -> 10th to 90th percentile).
    interval_level: float = 0.80


@dataclass(frozen=True)
class ActionConfig:
    """Rules and stated assumptions of the action engine."""

    # Dead items unsold this long (or never sold) are liquidated rather than discounted.
    liquidate_after_days: int = 180
    # Discount steps tried in order (shares of selling price).
    discount_steps: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50)
    # Lowest allowed discounted price = cost x (1 + floor). Slow items keep a margin;
    # dead items may go down to cost.
    slow_margin_floor: float = 0.10
    dead_margin_floor: float = 0.00
    # ASSUMPTION: price elasticity of demand. Speed multiplies by (1 - discount)^-elasticity,
    # so 20 % off with elasticity 2 sells about 1.56x faster.
    price_elasticity: float = 2.0
    # Days a clearance has to work, and the share of stock it should clear.
    clearance_window_days: int = 60
    target_sell_through: float = 0.80
    # A dead-stock markdown must be expected to clear at least this share of stock in the
    # window; otherwise it only delays liquidation while capital stays tied up.
    min_clearance_share: float = 0.25
    # ASSUMPTION: a discounted dead item sells at this share of its old average speed.
    revival_share: float = 0.25
    # ASSUMPTION: bulk liquidation to a clearance buyer recovers this share of cost.
    liquidation_recovery: float = 0.60
    # Off-season stock is held for next season when that is cheaper than marking it down
    # and the season starts within this many days.
    max_season_hold_days: int = 300
    # Recent 13 weeks at or below this share of the 13 before -> stop buying.
    stop_trend_ratio: float = 0.50
    # Bundle a slow item with a fast seller costing at least price / ratio, at this pair discount.
    bundle_price_ratio: float = 0.75
    bundle_discount: float = 0.10


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration passed to ``run_pipeline``."""

    ingest: IngestLimits = field(default_factory=IngestLimits)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    assumptions: Assumptions = field(default_factory=Assumptions)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    reorder: ReorderConfig = field(default_factory=ReorderConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    actions: ActionConfig = field(default_factory=ActionConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view (used for run history)."""
        return asdict(self)
