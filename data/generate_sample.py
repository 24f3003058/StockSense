"""Generate the SYNTHETIC demo dataset for StockSense.

Everything produced here is made up. It imitates a small Indian
clothing-and-gifts shop so the demo shows every decision path:

* fast movers (socks, innerwear) - some about to stock out;
* steady medium sellers with size and colour variants (T-shirts, kurtas);
* intermittent slow sellers (suited to Croston/SBA forecasting);
* festival items (Diwali lights and diyas, Holi colours, Rakhi);
* weather items (umbrellas in monsoon, sweaters and shawls in winter);
* items whose demand is rising or falling;
* clearly dead stock (no sale for 3 to 8 months, units still on the shelf).

Messiness is deliberate: Indian day-first dates, Tally-style headers,
"Rs" and comma-formatted amounts, blank cells, duplicate rows, returns
(negative quantities) and a title line above the stock header.

Usage:  python data/generate_sample.py   (writes sample_sales.csv, sample_stock.csv)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = pd.Timestamp("2025-12-01")
END = pd.Timestamp("2026-11-30")  # analysis "as of" date for the demo
OUT_DIR = Path(__file__).resolve().parent

# Approximate 2026 festival dates (Holi ~4 Mar, Raksha Bandhan ~28 Aug, Diwali ~8 Nov).
HOLI = pd.Timestamp("2026-03-04")
RAKHI = pd.Timestamp("2026-08-28")
DIWALI = pd.Timestamp("2026-11-08")

SUPPLIERS = {
    "Shree Ganesh Textiles": 5,
    "Mehta Hosiery Works": 3,
    "Raj Festive Traders": 10,
    "Kumar Footwear Co": 7,
    "Bharat Gift House": 14,
}


@dataclass
class Spec:
    sku: str
    name: str
    category: str
    supplier: str
    price: float
    cost: float
    pattern: str
    base: float  # mean units/day at peak or steady level


def _festival_curve(
    days: pd.DatetimeIndex, centre: pd.Timestamp, before: int, after: int
) -> np.ndarray:
    """Demand multiplier ramping up `before` days ahead of a festival and dying `after` it."""
    delta = (days - centre).days.to_numpy()
    up = np.clip(1 + delta / before, 0, 1) ** 2
    down = np.clip(1 - delta / after, 0, 1)
    return np.where(delta <= 0, up, down)


def _build_catalogue(rng: np.random.Generator) -> list[Spec]:
    specs: list[Spec] = []
    n = 0

    def add(
        name: str,
        cat: str,
        sup: str,
        price: float,
        pattern: str,
        base: float,
        margin: tuple[float, float] = (0.28, 0.45),
    ) -> None:
        nonlocal n
        n += 1
        cost = round(price * (1 - rng.uniform(*margin)), 0)
        specs.append(Spec(f"SS{n:04d}", name, cat, sup, float(price), float(cost), pattern, base))

    # Fast movers (24)
    for item, price in [
        ("Cotton Socks Pair", 99),
        ("Handkerchief 3-Pack", 120),
        ("Men Vest", 149),
        ("Ladies Brief 3-Pack", 299),
        ("Kids Socks Pair", 79),
        ("Hair Band Set", 60),
    ]:
        for size in ("S", "M", "L", "XL"):
            add(
                f"{item} - {size}",
                "Innerwear & Basics",
                "Mehta Hosiery Works",
                price,
                "fast",
                rng.uniform(1.5, 6.0),
            )
    # Medium: T-shirt and kurta variants (36)
    for colour in ("Black", "White", "Navy", "Maroon"):
        for size in ("S", "M", "L", "XL", "XXL"):
            add(
                f"Round Neck T-Shirt - {colour} - {size}",
                "Apparel",
                "Shree Ganesh Textiles",
                399,
                "medium",
                rng.uniform(0.3, 1.4),
            )
    for colour in ("Yellow", "Green", "Pink", "Blue"):
        for size in ("M", "L", "XL", "XXL"):
            add(
                f"Cotton Kurti - {colour} - {size}",
                "Apparel",
                "Shree Ganesh Textiles",
                649,
                "medium",
                rng.uniform(0.2, 0.9),
            )
    # Slow / intermittent (28)
    for item, price, sup, cat in [
        ("Leather Wallet", 499, "Bharat Gift House", "Gifts"),
        ("Photo Frame 8x10", 349, "Bharat Gift House", "Gifts"),
        ("Silk Saree Cover", 249, "Shree Ganesh Textiles", "Home"),
        ("Bedsheet Double", 899, "Shree Ganesh Textiles", "Home"),
        ("Formal Belt", 399, "Kumar Footwear Co", "Accessories"),
        ("Ladies Clutch", 699, "Bharat Gift House", "Accessories"),
        ("Bath Towel", 299, "Shree Ganesh Textiles", "Home"),
    ]:
        for variant in ("Brown", "Black", "Classic", "Premium"):
            add(
                f"{item} - {variant}",
                cat,
                sup,
                price * (1.4 if variant == "Premium" else 1),
                "slow",
                rng.uniform(0.04, 0.3),
            )
    # Footwear (8) medium-slow
    for item in ("Rubber Slipper", "Kids Sandal"):
        for size in ("6", "7", "8", "9"):
            add(
                f"{item} - Size {size}",
                "Footwear",
                "Kumar Footwear Co",
                249 if "Slipper" in item else 449,
                "medium",
                rng.uniform(0.15, 0.6),
            )
    # Festival (16)
    for item, price, fest in [
        ("LED String Lights 10m", 299, "diwali"),
        ("Clay Diya Set of 12", 149, "diwali"),
        ("Rangoli Colour Pack", 99, "diwali"),
        ("Decorative Toran", 399, "diwali"),
        ("Diwali Gift Hamper Box", 999, "diwali"),
        ("Lantern Kandil", 349, "diwali"),
        ("Holi Gulal Pack", 120, "holi"),
        ("Water Pichkari", 199, "holi"),
        ("Holi Herbal Colour Set", 249, "holi"),
        ("Rakhi Designer", 149, "rakhi"),
        ("Rakhi Kids Cartoon", 99, "rakhi"),
        ("Rakhi Gift Combo", 499, "rakhi"),
        ("Silver Coated Pooja Thali", 799, "diwali"),
        ("Festive Kurta Set - M", 1299, "diwali"),
        ("Festive Kurta Set - L", 1299, "diwali"),
        ("Holi White Kurta", 499, "holi"),
    ]:
        add(
            item,
            "Festive",
            "Raj Festive Traders",
            price,
            fest,
            rng.uniform(3, 12),
            margin=(0.35, 0.55),
        )
    # Weather (12)
    for item, price, season in [
        ("Umbrella 3-Fold", 399, "monsoon"),
        ("Kids Raincoat", 549, "monsoon"),
        ("Rain Poncho", 299, "monsoon"),
        ("Waterproof Shoe Cover", 199, "monsoon"),
        ("Woollen Sweater - M", 899, "winter"),
        ("Woollen Sweater - L", 899, "winter"),
        ("Pashmina-Style Shawl", 1199, "winter"),
        ("Thermal Inner Set - M", 599, "winter"),
        ("Thermal Inner Set - L", 599, "winter"),
        ("Woollen Cap", 199, "winter"),
        ("Hand Gloves Woollen", 179, "winter"),
        ("Muffler", 249, "winter"),
    ]:
        add(
            item,
            "Seasonal",
            "Shree Ganesh Textiles" if season == "winter" else "Kumar Footwear Co",
            price,
            season,
            rng.uniform(1.0, 4.0),
        )
    # Trending up (4) and down (6)
    for item in ("Oversized Graphic Tee", "Cargo Joggers", "Co-ord Set", "Printed Tote Bag"):
        add(item, "Apparel", "Shree Ganesh Textiles", 599, "rising", rng.uniform(1.0, 2.5))
    for item in (
        "Denim Jacket Classic",
        "Bootcut Jeans",
        "Printed Leggings",
        "Plain Dupatta",
        "Nehru Jacket",
        "Polo T-Shirt",
    ):
        add(item, "Apparel", "Shree Ganesh Textiles", 799, "falling", rng.uniform(0.8, 2.0))
    # Dead stock (16): sold early, then nothing for months
    for item, price in [
        ("Neon Track Pant", 699),
        ("Glitter Party Top", 899),
        ("Fidget Spinner", 149),
        ("Selfie Stick", 299),
        ("Printed Mask Pack", 99),
        ("Cricket Fan Jersey", 599),
        ("Velvet Blazer", 2499),
        ("Bluetooth Earphone Basic", 799),
        ("Sequin Clutch", 899),
        ("Faux Fur Stole", 1099),
        ("LED Shoe Lace", 199),
        ("Christmas Santa Cap", 149),
        ("Retro Sunglasses", 499),
        ("Embroidered Jutti", 999),
        ("Neon Crocs Style Clog", 799),
        ("Wool Blend Poncho", 1299),
    ]:
        add(
            item,
            "Gifts" if price < 300 else "Apparel",
            "Bharat Gift House",
            price,
            "dead",
            rng.uniform(0.2, 0.8),
        )
    return specs


def _daily_rate(spec: Spec, days: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 1, len(days))
    weekday = np.where(days.day_of_week >= 5, 1.35, 0.93)  # weekend uplift
    month = days.month.to_numpy()
    if spec.pattern in ("fast", "medium", "slow"):
        rate = np.full(len(days), spec.base)
        rate *= 1 + 0.35 * _festival_curve(days, DIWALI, 25, 5)  # general festive lift
    elif spec.pattern == "diwali":
        rate = spec.base * _festival_curve(days, DIWALI, 28, 4) + 0.02
    elif spec.pattern == "holi":
        rate = spec.base * _festival_curve(days, HOLI, 18, 2) + 0.01
    elif spec.pattern == "rakhi":
        rate = spec.base * _festival_curve(days, RAKHI, 20, 2) + 0.01
    elif spec.pattern == "monsoon":
        rate = spec.base * np.isin(month, [6, 7, 8, 9]) * (1 + 0.4 * np.isin(month, [7, 8])) + 0.02
    elif spec.pattern == "winter":
        rate = (
            spec.base * np.isin(month, [11, 12, 1, 2]) * (1 + 0.5 * np.isin(month, [12, 1])) + 0.02
        )
    elif spec.pattern == "rising":
        rate = spec.base * (0.15 + 1.6 * t**1.5)
    elif spec.pattern == "falling":
        rate = spec.base * (1.6 - 1.45 * t)
    elif spec.pattern == "dead":
        stop = rng.integers(60, 250)  # stop selling between Feb and Aug
        rate = np.where(np.arange(len(days)) < stop, spec.base, 0.0)
    else:
        raise ValueError(spec.pattern)
    return np.clip(rate * weekday, 0, None)


def _stock_for(spec: Spec, recent_rate: float, rng: np.random.Generator) -> int:
    """Closing stock designed to create a realistic mix of situations."""
    if spec.pattern == "dead":
        return int(rng.integers(18, 70))
    if spec.pattern in ("holi", "rakhi"):
        return int(rng.integers(10, 60))  # leftover after the season
    if spec.pattern == "diwali":
        return int(rng.integers(5, 45))
    if spec.pattern == "monsoon":
        return int(rng.integers(15, 50))  # off-season overstock
    roll = rng.random()
    if roll < 0.25:
        return int(max(0, recent_rate * rng.uniform(0, 4)))  # stock-out risk
    if roll < 0.40:
        return int(recent_rate * rng.uniform(90, 160)) + 3  # overstock
    return int(recent_rate * rng.uniform(15, 45)) + 1


def _rs(value: float, rng: np.random.Generator) -> str:
    """Format an amount the way different exports do: 450, 450.00, 'Rs 450', '1,299'."""
    r = rng.random()
    if r < 0.6:
        return f"{value:.0f}"
    if r < 0.8:
        return f"{value:.2f}"
    if r < 0.92:
        return f"Rs {value:,.0f}"
    return f"{value:,.0f}"


def generate(seed: int = SEED) -> tuple[pd.DataFrame, list[list[str]]]:
    """Return (sales rows, stock sheet rows) without writing files."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END, freq="D")
    specs = _build_catalogue(rng)
    sales_parts = []
    stock_rows: list[list[str]] = []
    for spec in specs:
        rate = _daily_rate(spec, days, rng)
        # Negative-binomial noise: overdispersed like real retail demand.
        k = 2.0
        lam = rng.gamma(k, rate / k) if rate.any() else rate
        qty = rng.poisson(lam)
        sold = qty > 0
        if sold.any():
            disc = np.where(
                rng.random(sold.sum()) < 0.12, rng.choice([0.9, 0.85, 0.8], sold.sum()), 1.0
            )
            sales_parts.append(
                pd.DataFrame(
                    {
                        "date": days[sold],
                        "sku": spec.sku,
                        "qty": qty[sold],
                        "rate": np.round(spec.price * disc, 0),
                    }
                )
            )
        recent = float(rate[-28:].mean())
        stock_rows.append(
            [
                spec.sku,
                spec.name,
                spec.category,
                str(_stock_for(spec, recent, rng)),
                _rs(spec.cost, rng),
                _rs(spec.price, rng),
                spec.supplier,
                str(SUPPLIERS[spec.supplier]),
            ]
        )
    sales = (
        pd.concat(sales_parts, ignore_index=True)
        .sort_values(["date", "sku"])
        .reset_index(drop=True)
    )

    # --- deliberate mess -------------------------------------------------
    sales["Bill Date"] = sales["date"].dt.strftime("%d-%m-%Y")
    sales["Rate (Rs)"] = sales["rate"].map(lambda v: _rs(v, rng))
    sales["Qty Sold"] = sales["qty"].astype(str)
    out = sales[["Bill Date", "sku", "Qty Sold", "Rate (Rs)"]].rename(columns={"sku": "Item Code"})
    n = len(out)
    idx = rng.choice(n, 40, replace=False)
    out.loc[idx[:15], "Rate (Rs)"] = ""  # missing prices
    out.loc[idx[15:22], "Qty Sold"] = ""  # missing quantities
    out.loc[idx[22:28], "Bill Date"] = ""  # missing dates
    out.loc[idx[28:34], "Qty Sold"] = "-1"  # returns
    out.loc[idx[34:40], "Bill Date"] = "31-02-2026"  # impossible date
    dups = out.sample(25, random_state=seed)
    out = pd.concat([out, dups]).sort_index(kind="stable").reset_index(drop=True)

    # Stock sheet: a few blanks, as real item masters have.
    for i in rng.choice(len(stock_rows), 6, replace=False):
        stock_rows[i][4] = ""  # missing cost
    for i in rng.choice(len(stock_rows), 4, replace=False):
        stock_rows[i][2] = ""  # missing category
    for i in rng.choice(len(stock_rows), 3, replace=False):
        stock_rows[i][7] = ""  # missing lead time
    return out, stock_rows


def main() -> None:
    sales, stock_rows = generate()
    sales_path = OUT_DIR / "sample_sales.csv"
    stock_path = OUT_DIR / "sample_stock.csv"
    sales.to_csv(sales_path, index=False)
    with stock_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["SYNTHETIC DEMO DATA - Stock Summary as on 30-11-2026"])
        w.writerow(
            [
                "Item Code",
                "Item Description",
                "Category",
                "Closing Stock",
                "Purchase Rate",
                "MRP / Sale Rate",
                "Supplier Name",
                "Lead Time (days)",
            ]
        )
        w.writerows(stock_rows)
    for p in (sales_path, stock_path):
        print(f"{p.name}: {p.stat().st_size / 1024:.0f} KB")
    print(f"{len(sales):,} sales rows, {len(stock_rows)} products")


if __name__ == "__main__":
    main()
