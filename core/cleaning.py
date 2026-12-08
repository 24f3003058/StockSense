"""Cleaning stage: map messy columns, parse values, validate and report.

Input is the all-text table from :mod:`core.ingest`. Output is a canonical
sales table, an optional stock table and a product master, together with a
``CleanReport`` that lists every change made, so nothing happens silently.

Canonical sales columns: ``date, sku, product_name, category, qty,
unit_price, unit_cost, supplier`` (plus ``stock_on_hand`` / ``lead_time_days``
if the owner keeps stock in the same sheet).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core.config import Assumptions, CleaningConfig


class CleaningError(ValueError):
    """Raised with a plain-language message when data cannot be used."""


# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------

#: Canonical field -> header spellings seen in Indian billing/Tally/Excel exports.
FIELD_SYNONYMS: dict[str, tuple[str, ...]] = {
    "date": (
        "date",
        "bill date",
        "invoice date",
        "inv date",
        "sale date",
        "sales date",
        "txn date",
        "transaction date",
        "order date",
        "voucher date",
        "day",
        "dt",
        "tarikh",
        "bill dt",
    ),
    "sku": (
        "sku",
        "sku code",
        "item code",
        "product code",
        "code",
        "barcode",
        "item id",
        "product id",
        "article",
        "article no",
        "article code",
        "style code",
        "item no",
        "part no",
        "hsn item code",
        "stock code",
        "stockcode",
        "stock no",
        "item sku",
        "product sku",
        "variant sku",
    ),
    "product_name": (
        "product",
        "product name",
        "item",
        "item name",
        "item description",
        "description",
        "particulars",
        "name",
        "product description",
        "item details",
        "goods",
    ),
    "category": (
        "category",
        "group",
        "item group",
        "department",
        "dept",
        "product category",
        "section",
        "stock group",
        "sub category",
        "type",
    ),
    "qty": (
        "qty",
        "quantity",
        "units",
        "units sold",
        "qty sold",
        "sold qty",
        "sale qty",
        "sales qty",
        "quantity sold",
        "pcs",
        "nos",
        "no of units",
        "unit sold",
        "billed qty",
        "pieces",
    ),
    "unit_price": (
        "rate",
        "price",
        "selling price",
        "sale price",
        "sales price",
        "mrp",
        "unit price",
        "sp",
        "sale rate",
        "selling rate",
        "mrp sale rate",
        "retail price",
        "s p",
    ),
    "unit_cost": (
        "cost",
        "cost price",
        "purchase price",
        "purchase rate",
        "cp",
        "landing cost",
        "landed cost",
        "buy price",
        "buying price",
        "unit cost",
        "purchase cost",
        "c p",
    ),
    "amount": (
        "amount",
        "total",
        "net amount",
        "line total",
        "value",
        "sale value",
        "sales value",
        "bill amount",
        "total amount",
        "net value",
    ),
    "supplier": (
        "supplier",
        "vendor",
        "supplier name",
        "vendor name",
        "party",
        "party name",
        "distributor",
        "wholesaler",
        "supplied by",
    ),
    "stock_on_hand": (
        "stock",
        "closing stock",
        "current stock",
        "on hand",
        "stock on hand",
        "stock qty",
        "balance",
        "balance qty",
        "qty in stock",
        "inventory",
        "soh",
        "closing qty",
        "available stock",
        "in stock",
    ),
    "lead_time_days": ("lead time", "lead time days", "delivery days", "supply days", "lead days"),
}

SALES_REQUIRED = ("date", "sku", "qty")
STOCK_REQUIRED = ("sku", "stock_on_hand")

#: Words used to locate the header row in exports with title lines on top.
HEADER_HINT_WORDS: set[str] = {
    w for syns in FIELD_SYNONYMS.values() for s in syns for w in s.split() if len(w) >= 3
}


def normalise_header(header: str) -> str:
    """Lower-case, strip symbols and units, collapse spaces: 'Qty (Pcs.)' -> 'qty pcs'."""
    h = str(header).lower().replace("₹", " ").replace("_", " ")
    h = re.sub(r"[^a-z0-9]+", " ", h)
    return re.sub(r"\s+", " ", h).strip()


def _header_score(norm: str, synonyms: tuple[str, ...]) -> float:
    """Score how well a normalised header matches one field (0..1)."""
    if not norm:
        return 0.0
    if norm in synonyms:
        return 1.0
    tokens = set(norm.split())
    best = 0.0
    for syn in synonyms:
        syn_tokens = syn.split()
        # Every word of the synonym appears in the header, e.g. "qty sold pcs".
        if set(syn_tokens) <= tokens:
            coverage = len(syn_tokens) / len(tokens)
            best = max(best, 0.80 + 0.15 * coverage)
        # Typos / abbreviations, e.g. "quantiy", "prodct name".
        best = max(best, difflib.SequenceMatcher(None, norm, syn).ratio() * 0.97)
    return best


@dataclass
class ColumnMapping:
    """Result of mapping raw headers onto canonical fields."""

    mapping: dict[str, str]  # raw header -> canonical field
    scores: dict[str, float]  # raw header -> confidence
    unmapped: list[str]

    def field_to_header(self) -> dict[str, str]:
        return {v: k for k, v in self.mapping.items()}


def map_columns(
    columns: list[str],
    cutoff: float = 0.82,
    override: dict[str, str] | None = None,
) -> ColumnMapping:
    """Map raw headers to canonical fields, one-to-one, best matches first.

    Args:
        columns: raw header names as found in the file.
        cutoff: minimum confidence to accept a fuzzy match.
        override: owner corrections ``{raw header: field}``; always win.
    """
    override = {k: v for k, v in (override or {}).items() if k in columns and v in FIELD_SYNONYMS}
    candidates: list[tuple[float, str, str]] = []
    for col in columns:
        if col in override:
            continue
        norm = normalise_header(col)
        for fld, syns in FIELD_SYNONYMS.items():
            s = _header_score(norm, syns)
            if s >= cutoff:
                candidates.append((s, col, fld))
    # Greedy one-to-one assignment by score; ties broken by column order.
    order = {c: i for i, c in enumerate(columns)}
    candidates.sort(key=lambda t: (-t[0], order[t[1]]))
    mapping = dict(override)
    scores = {c: 1.0 for c in override}
    used_fields = set(override.values())
    for s, col, fld in candidates:
        if col in mapping or fld in used_fields:
            continue
        mapping[col] = fld
        scores[col] = round(s, 3)
        used_fields.add(fld)
    unmapped = [c for c in columns if c not in mapping]
    return ColumnMapping(mapping=mapping, scores=scores, unmapped=unmapped)


# ---------------------------------------------------------------------------
# Value parsing
# ---------------------------------------------------------------------------

_NUM_STRIP = re.compile(r"(rs\.?|inr|₹|/-|pcs|nos|units?|,|\s)", re.IGNORECASE)


def parse_numbers(series: pd.Series) -> pd.Series:
    """Parse amounts like '₹1,25,000.50', 'Rs. 450/-', '(5)', '12 pcs' into floats.

    Unparseable values become NaN (reported by the caller, never guessed).
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s = series.astype("string").str.strip()
    negative = s.str.match(r"^\(.*\)$", na=False)  # accounting negatives
    s = s.str.replace(r"[()]", "", regex=True).str.replace(_NUM_STRIP, "", regex=True)
    out = pd.to_numeric(s, errors="coerce").astype(float)
    out[negative] = -out[negative]
    return out


_DATE_FORMATS_DAYFIRST = (
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%d.%m.%y",
    "%d-%m-%y",
    "%d/%m/%y",
    "%d-%b-%Y",
    "%d %b %Y",
    "%d-%b-%y",
    "%d %B %Y",
)
_DATE_FORMATS_MONTHFIRST = ("%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%b %d %Y", "%B %d %Y")


def _parse_one_date(value: Any, dayfirst: bool) -> pd.Timestamp:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, (pd.Timestamp, np.datetime64)) or hasattr(value, "year"):
        ts = pd.Timestamp(value)
        return ts.tz_localize(None) if ts.tzinfo else ts
    text = str(value).strip()
    if not text:
        return pd.NaT
    # Excel serial day numbers (1955..2120).
    if re.fullmatch(r"\d{5}(\.\d+)?", text):
        serial = float(text)
        if 20_000 <= serial <= 80_000:
            return pd.Timestamp("1899-12-30") + pd.to_timedelta(int(serial), unit="D")
        return pd.NaT
    text = text.split("T")[0] if re.match(r"^\d{4}-\d{2}-\d{2}T", text) else text
    text = re.sub(r"\s+\d{1,2}:\d{2}(:\d{2})?(\s*[ap]m)?$", "", text, flags=re.IGNORECASE)
    if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", text):  # ISO-like, unambiguous
        return pd.to_datetime(text.replace("/", "-").replace(".", "-"), errors="coerce")
    formats = (
        (_DATE_FORMATS_DAYFIRST + _DATE_FORMATS_MONTHFIRST)
        if dayfirst
        else (_DATE_FORMATS_MONTHFIRST + _DATE_FORMATS_DAYFIRST)
    )
    for fmt in formats:
        try:
            return pd.Timestamp(pd.to_datetime(text, format=fmt))
        except (ValueError, TypeError):
            continue
    return pd.NaT


def parse_dates(series: pd.Series, dayfirst: bool = True) -> pd.Series:
    """Parse mixed date formats (Indian day-first by default) to midnight timestamps.

    Each distinct value is parsed once, so 300k rows with 365 distinct dates
    cost 365 parses.
    """
    uniques = pd.unique(series.astype(object))
    lookup = {u: _parse_one_date(u, dayfirst) for u in uniques}
    parsed = series.astype(object).map(lookup)
    return pd.to_datetime(parsed, errors="coerce").dt.normalize()


def _clean_text(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return s.mask(s.str.lower().isin(["", "nan", "none", "null", "na", "n/a", "-"]))


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass
class CleanReport:
    """Everything the cleaning stage changed, in owner-friendly terms."""

    rows_in: int = 0
    rows_out: int = 0
    column_mapping: dict[str, str] = field(default_factory=dict)
    mapping_confidence: dict[str, float] = field(default_factory=dict)
    unmapped_columns: list[str] = field(default_factory=list)
    issues: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def add(self, issue: str, count: int, warning: str | None = None) -> None:
        """Record a counted issue (ignored when ``count`` is 0)."""
        if count:
            self.issues[issue] = self.issues.get(issue, 0) + int(count)
            if warning:
                self.warnings.append(warning.format(n=f"{int(count):,}"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _apply_mapping(
    raw: pd.DataFrame,
    cfg: CleaningConfig,
    required: tuple[str, ...],
    override: dict[str, str] | None,
    report: CleanReport,
    what: str,
) -> pd.DataFrame:
    cm = map_columns(list(raw.columns), cfg.fuzzy_cutoff, override)
    report.column_mapping = cm.mapping
    report.mapping_confidence = cm.scores
    report.unmapped_columns = cm.unmapped
    df = raw[list(cm.mapping)].rename(columns=cm.mapping)
    # Owners often have only a product name, no code: use the name as the code.
    if "sku" not in df.columns and "product_name" in df.columns:
        df["sku"] = df["product_name"]
        report.warnings.append("No item-code column found, so product names are used as codes.")
    missing = [f for f in required if f not in df.columns]
    if missing:
        nice = {
            "date": "a date",
            "sku": "an item code or product name",
            "qty": "quantity sold",
            "stock_on_hand": "current stock",
        }
        need = ", ".join(nice.get(m, m) for m in missing)
        found = ", ".join(map(str, raw.columns[:12]))
        raise CleaningError(
            f"The {what} file needs a column for {need}. Columns found: {found}. "
            "Rename the column or choose it under 'Fix column mapping' on the Data screen."
        )
    return df


# ---------------------------------------------------------------------------
# Sales
# ---------------------------------------------------------------------------


@dataclass
class CleanResult:
    """A cleaned canonical table plus its report."""

    data: pd.DataFrame
    report: CleanReport


def clean_sales(
    raw: pd.DataFrame,
    cfg: CleaningConfig | None = None,
    override: dict[str, str] | None = None,
    today: pd.Timestamp | None = None,
) -> CleanResult:
    """Clean a raw sales table into canonical columns.

    Rules (each counted in the report):
      * rows without a readable date, item or quantity are dropped;
      * negative quantities are returns and are excluded from demand;
      * zero-quantity rows are dropped;
      * dates after ``today + max_future_days`` are dropped;
      * exact duplicate rows are removed (configurable);
      * missing prices are filled from the same item's median price.
    """
    cfg = cfg or CleaningConfig()
    report = CleanReport(rows_in=len(raw))
    if raw.empty:
        raise CleaningError("The sales file has no rows.")
    df = _apply_mapping(raw, cfg, SALES_REQUIRED, override, report, "sales")

    if cfg.drop_exact_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        report.add(
            "duplicate_rows_removed",
            before - len(df),
            "{n} exact duplicate row(s) removed (treated as double entries).",
        )

    out = pd.DataFrame(index=df.index)
    out["date"] = parse_dates(df["date"], cfg.dayfirst)
    out["sku"] = _clean_text(df["sku"])
    out["qty"] = parse_numbers(df["qty"])
    for col in ("product_name", "category", "supplier"):
        if col in df.columns:
            out[col] = _clean_text(df[col])
    for col in ("unit_price", "unit_cost", "amount", "stock_on_hand", "lead_time_days"):
        if col in df.columns:
            out[col] = parse_numbers(df[col])

    raw_date_blank = _clean_text(df["date"].astype("string")).isna()
    report.add(
        "missing_date",
        int((out["date"].isna() & raw_date_blank).sum()),
        "{n} row(s) had no date and were removed.",
    )
    report.add(
        "unreadable_date",
        int((out["date"].isna() & ~raw_date_blank).sum()),
        "{n} row(s) had a date we could not read and were removed.",
    )
    report.add(
        "missing_item",
        int(out["sku"].isna().sum()),
        "{n} row(s) had no item code/name and were removed.",
    )
    report.add(
        "missing_qty",
        int(out["qty"].isna().sum()),
        "{n} row(s) had no readable quantity and were removed.",
    )
    out = out.dropna(subset=["date", "sku", "qty"])

    report.add(
        "returns_excluded",
        int((out["qty"] < 0).sum()),
        "{n} negative-quantity row(s) look like returns and were left out of demand.",
    )
    report.add("zero_qty_rows", int((out["qty"] == 0).sum()))
    out = out[out["qty"] > 0]

    today = (today or pd.Timestamp.today()).normalize()
    future = out["date"] > today + pd.Timedelta(days=cfg.max_future_days)
    report.add("future_dates", int(future.sum()), "{n} row(s) dated in the future were removed.")
    out = out[~future]

    # Unit price: explicit rate > amount/qty > item median > left NaN (filled in product master).
    if "unit_price" not in out.columns:
        out["unit_price"] = np.nan
    if "amount" in out.columns:
        derived = out["amount"] / out["qty"]
        fill = out["unit_price"].isna() & derived.notna()
        out.loc[fill, "unit_price"] = derived[fill]
        out = out.drop(columns="amount")
    missing_price = out["unit_price"].isna() | (out["unit_price"] <= 0)
    if missing_price.any():
        med = out.loc[~missing_price].groupby("sku")["unit_price"].median()
        out.loc[missing_price, "unit_price"] = (
            out.loc[missing_price, "sku"].map(med).astype(float).to_numpy()
        )
        report.add(
            "prices_filled",
            int(missing_price.sum()),
            "{n} missing/zero price(s) filled with the item's usual price.",
        )

    # Unusually large quantities are flagged, never silently changed.
    if len(out):
        med_qty = out.groupby("sku")["qty"].transform("median")
        report.add(
            "large_qty_flagged",
            int((out["qty"] > 50 * med_qty.clip(lower=1)).sum()),
            "{n} row(s) have a quantity over 50x the item's usual sale; please check them.",
        )

    if out.empty:
        raise CleaningError(
            "No usable sales rows remained after cleaning. "
            "Please check the date and quantity columns."
        )
    out = out.sort_values(["date", "sku"]).reset_index(drop=True)
    report.rows_out = len(out)
    return CleanResult(data=out, report=report)


# ---------------------------------------------------------------------------
# Stock list
# ---------------------------------------------------------------------------


def clean_stock(
    raw: pd.DataFrame,
    cfg: CleaningConfig | None = None,
    override: dict[str, str] | None = None,
) -> CleanResult:
    """Clean a current-stock / item-master table (one row per item)."""
    cfg = cfg or CleaningConfig()
    report = CleanReport(rows_in=len(raw))
    if raw.empty:
        raise CleaningError("The stock file has no rows.")
    df = _apply_mapping(raw, cfg, STOCK_REQUIRED, override, report, "stock")

    out = pd.DataFrame(index=df.index)
    out["sku"] = _clean_text(df["sku"])
    out["stock_on_hand"] = parse_numbers(df["stock_on_hand"])
    for col in ("product_name", "category", "supplier"):
        if col in df.columns:
            out[col] = _clean_text(df[col])
    for col in ("unit_price", "unit_cost", "lead_time_days"):
        if col in df.columns:
            out[col] = parse_numbers(df[col])

    report.add(
        "missing_item",
        int(out["sku"].isna().sum()),
        "{n} stock row(s) had no item code and were removed.",
    )
    out = out.dropna(subset=["sku"])
    report.add(
        "missing_stock",
        int(out["stock_on_hand"].isna().sum()),
        "{n} item(s) had a blank stock count; taken as 0.",
    )
    out["stock_on_hand"] = out["stock_on_hand"].fillna(0)
    report.add(
        "negative_stock",
        int((out["stock_on_hand"] < 0).sum()),
        "{n} item(s) showed negative stock (a billing-system artefact); taken as 0.",
    )
    out["stock_on_hand"] = out["stock_on_hand"].clip(lower=0)
    before = len(out)
    out = out.drop_duplicates(subset="sku", keep="last")
    report.add(
        "duplicate_items",
        before - len(out),
        "{n} item code(s) appeared twice in the stock list; the last row was kept.",
    )
    out = out.reset_index(drop=True)
    report.rows_out = len(out)
    return CleanResult(data=out, report=report)


# ---------------------------------------------------------------------------
# Product master
# ---------------------------------------------------------------------------

PRODUCT_COLUMNS = [
    "sku",
    "product_name",
    "category",
    "supplier",
    "unit_price",
    "unit_cost",
    "stock_on_hand",
    "lead_time_days",
    "price_estimated",
    "cost_estimated",
    "stock_known",
]


def build_products(
    sales: pd.DataFrame,
    stock: pd.DataFrame | None,
    assumptions: Assumptions | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Combine sales and stock into one row per item, filling gaps transparently.

    Filling order for each attribute is: stock list > sales file > category
    median > stated assumption. ``price_estimated``/``cost_estimated`` flag any
    item whose money values were not in the owner's data.

    Returns:
        (products, warnings)
    """
    a = assumptions or Assumptions()
    warnings: list[str] = []
    last = sales.sort_values("date").groupby("sku")
    from_sales = pd.DataFrame(
        {
            "unit_price": sales.groupby("sku")["unit_price"].median(),
            "product_name": last["product_name"].last() if "product_name" in sales else None,
            "category": last["category"].last() if "category" in sales else None,
            "supplier": last["supplier"].last() if "supplier" in sales else None,
            "unit_cost": sales.groupby("sku")["unit_cost"].median()
            if "unit_cost" in sales
            else None,
            "stock_on_hand": last["stock_on_hand"].last() if "stock_on_hand" in sales else None,
            "lead_time_days": last["lead_time_days"].last() if "lead_time_days" in sales else None,
        }
    )
    if stock is not None and len(stock):
        st = stock.set_index("sku")
        skus = from_sales.index.union(st.index)
        prod = st.reindex(skus).combine_first(from_sales.reindex(skus))
        only_stock = st.index.difference(from_sales.index)
        if len(only_stock):
            warnings.append(
                f"{len(only_stock)} item(s) are in stock but have no sales in the file; "
                "they are treated as not selling."
            )
        no_stock_row = from_sales.index.difference(st.index)
        if len(no_stock_row):
            warnings.append(
                f"{len(no_stock_row)} sold item(s) are missing from the stock list; "
                "their stock is taken as 0."
            )
    else:
        prod = from_sales.copy()
    prod.index.name = "sku"
    prod = prod.reset_index()
    for col in PRODUCT_COLUMNS:
        if col not in prod.columns:
            prod[col] = np.nan

    # Stock is known for the whole file or not at all: when a stock list (or a stock
    # column) exists, an item missing from it is taken as 0, as warned above; with no
    # stock data at all, stock stays unknown (NaN) instead of being assumed to be 0.
    known = bool(prod["stock_on_hand"].notna().any())
    prod["stock_known"] = known
    stock_qty = pd.to_numeric(prod["stock_on_hand"], errors="coerce")
    if known:
        prod["stock_on_hand"] = stock_qty.fillna(0).clip(lower=0)
    else:
        prod["stock_on_hand"] = np.nan
        warnings.append(
            "No stock quantities were provided, so stock is treated as unknown: "
            "reorder quantities, stock-out risk, dead-stock value and recoverable "
            "cash are not calculated. Upload a stock list for full results."
        )
    for col in ("sku", "product_name", "category", "supplier"):
        prod[col] = prod[col].astype("string")
    prod["product_name"] = prod["product_name"].fillna(prod["sku"])
    prod["category"] = prod["category"].fillna("Uncategorised")
    prod["supplier"] = prod["supplier"].fillna("Unknown supplier")

    for col in ("unit_price", "unit_cost", "lead_time_days"):
        prod[col] = pd.to_numeric(prod[col], errors="coerce")
    prod.loc[prod["unit_price"] <= 0, "unit_price"] = np.nan
    prod.loc[prod["unit_cost"] <= 0, "unit_cost"] = np.nan

    prod["price_estimated"] = prod["unit_price"].isna()
    cat_price = prod.groupby("category")["unit_price"].transform("median")
    prod["unit_price"] = prod["unit_price"].fillna(cat_price)
    if prod["unit_price"].isna().any():
        prod["unit_price"] = prod["unit_price"].fillna(prod["unit_price"].median())
    prod["unit_price"] = prod["unit_price"].fillna(0.0)

    prod["cost_estimated"] = prod["unit_cost"].isna()
    ratio = (prod["unit_cost"] / prod["unit_price"]).where(prod["unit_cost"] < prod["unit_price"])
    cat_ratio = ratio.groupby(prod["category"]).transform("median").fillna(a.default_cost_ratio)
    prod["unit_cost"] = prod["unit_cost"].fillna(prod["unit_price"] * cat_ratio)
    n_cost = int(prod["cost_estimated"].sum())
    if n_cost:
        warnings.append(
            f"{n_cost} item(s) had no cost price; estimated from similar items "
            f"(or {a.default_cost_ratio:.0%} of selling price)."
        )
    n_price = int(prod["price_estimated"].sum())
    if n_price:
        warnings.append(f"{n_price} item(s) had no selling price; estimated from their category.")

    n_lead = int(prod["lead_time_days"].isna().sum())
    prod["lead_time_days"] = prod["lead_time_days"].fillna(a.default_lead_time_days).clip(lower=1)
    if n_lead:
        warnings.append(
            f"{n_lead} item(s) had no supplier lead time; assumed {a.default_lead_time_days} days."
        )
    return prod[PRODUCT_COLUMNS].sort_values("sku").reset_index(drop=True), warnings
