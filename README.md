# StockSense: cash-recovery autopilot for small retailers

[![CI](https://github.com/24f3003058/StockSense/actions/workflows/ci.yml/badge.svg)](https://github.com/24f3003058/StockSense/actions/workflows/ci.yml)

**Live demo:** https://stocksense-demo.streamlit.app/
It opens on a **synthetic** demo shop, so it needs no login, setup or API key.
Upload your own sales export on the **Data** page.

**Chosen vertical:** Industry / Business: inventory management, business analytics,
predictive analytics and intelligent decision-making.

![Money dashboard](docs/screenshots/dashboard.png)

---

## 1. Problem statement

A small Indian shop (clothing, gifts, kirana, footwear) usually has its money stuck in
two places at the same time:

* **Dead and slow stock.** Shelves hold items that have not sold for months. That cash
  cannot pay suppliers, and the owner rarely knows how much it is.
* **Stock-outs of the items that do sell.** Best sellers run out before the next
  delivery, so the shop loses sales it already had demand for.

The owner has a billing app or a spreadsheet full of sales. What they don't have is time
to turn it into answers: *what should I reorder, how much, and what should I clear, how?*
Enterprise planning tools solve this, but they are too expensive and too complex for a
single shop.

### How StockSense meets the problem statement
| Requirement (theme "Build Smarter Ecosystems", Industry / Business vertical) | Where it is met |
|---|---|
| Inventory management | Stock health classes, reorder point, order quantity, stock-out risk per product (sections 5.2, 5.4) |
| Business analytics | Rupee dashboard: cash stuck, sales at risk, recoverable cash, ABC/XYZ grid, health score (5.7) |
| Predictive analytics | Per-item forecasting with model choice, 80 % ranges and *measured* holdout accuracy (5.3, 6) |
| Intelligent decision-making | One explained action per product from ordered rules (5.6); budget-limited purchase optimizer (5.8) |
| Real working logic, not a UI mock-up | 8-stage pipeline in pure Python, 238 tests, run on real public data (6) |
| Dynamic user interaction | Upload your own files, fix column matching, change assumptions, set a budget; everything recomputes |
| Deployable | Public Streamlit deployment, no keys needed |

## 2. Proposed solution

StockSense reads the sales export the shop already has, plus an optional stock list. It
runs an automated, explainable pipeline and returns **one action per product, each with a
reason and a rupee figure**:

| Action | When | Rupee figure shown |
|---|---|---|
| Reorder (with quantity) | stock at or below the reorder point | sales at risk without the order |
| Hold | healthy, or keeping stock for next season | holding cost saved vs a markdown |
| Discount (with %) | slow or dead stock that a markdown can clear | expected cash back |
| Bundle | slow item that can be paired with a fast seller | capital tied up |
| Liquidate | long-dead stock | expected cash back at an assumed recovery rate |
| Stop buying | demand has gone, or is collapsing | purchase avoided |
| Check stock | no stock count was provided | none; shows "keep at least N units" instead |

The dashboard leads with money: cash stuck in dead stock, sales at risk from stock-outs,
cash that can be recovered, and an inventory health score. Every figure can be traced back
to individual products, and the Excel export carries the whole plan for review.
**Nothing is ever ordered or sent automatically.**

## 3. Screens

| Screen | What it does |
|---|---|
| **Dashboard** | KPI cards, stock value by health, action plan, "do these first", ABC×XYZ grid, measured forecast accuracy, Excel/CSV download |
| **Products** | filter by health, action, ABC, category or name; per-product detail with the decision, its reason, weekly sales and forecast, and the maths behind it |
| **Purchase plan** | enter the cash you have; get the orders (including part quantities) that protect the most profit, compared with buying whole orders by risk; purchase-order draft as CSV |
| **Data** | upload files; see what cleaning changed; correct the automatic column matching |
| **Pipeline** | 8-stage tracker with status, time, rows in/out and notes; run history |
| **Assumptions** | every setting in one place; the key ones are editable and re-run everything |

| Products and detail | Pipeline tracker |
|---|---|
| ![Products](docs/screenshots/products.png) | ![Pipeline](docs/screenshots/pipeline.png) |

| Purchase plan (budget optimizer) | Assumptions |
|---|---|
| ![Purchase plan](docs/screenshots/purchase_plan.png) | ![Assumptions](docs/screenshots/assumptions.png) |

| Real public data, sales only (UCI Online Retail II) | Data page after uploading it |
|---|---|
| ![Sales-only dashboard](docs/screenshots/dashboard_sales_only_uci.png) | ![Data page](docs/screenshots/data_uci_upload.png) |

## 4. Working methodology and architecture

```mermaid
flowchart LR
    U[Owner uploads sales export<br/>+ optional stock list] --> I
    subgraph core["core/ (pure Python, no UI imports)"]
        I[1 Ingest<br/>size/type/row limits] --> V[2 Validate<br/>column matching]
        V --> C[3 Clean<br/>dates, duplicates, returns, prices]
        C --> F[4 Features<br/>speed, variability, demand pattern]
        F --> FC[5 Forecast<br/>model choice + holdout]
        FC --> K[6 Classify + reorder maths<br/>health, ABC, XYZ, SS, ROP, risk]
        K --> D[7 Decide<br/>ordered rules + seasonality]
        D --> R[8 Report<br/>rupee KPIs, health score]
    end
    R --> O[Purchase optimizer<br/>knapsack within a budget]
    O --> UI
    R --> UI[Streamlit UI<br/>dashboard, products, purchase plan, data, pipeline]
    R --> X[Excel / CSV action plan<br/>formula-injection safe]
    R --> H[(SQLite run history)]
```

* **`core/`** holds all the logic as plain Python with type hints and docstrings. It
  never imports Streamlit, so every rule can be unit-tested.
* **`ui/`** is a thin Streamlit layer. It only calls `core` and displays results; it never
  computes a business number.
* **Pipeline runner** (`core/pipeline.py`): each stage records its status, duration, rows
  in/out and warnings. A failed stage stops the run with a plain-language message, and the
  last good result stays on screen. Results are cached by a SHA-256 fingerprint of the
  input files and settings, so re-opening the same files is instant. Runs are logged to
  SQLite through SQLAlchemy.

## 5. Approach and decision logic

All numbers are deterministic, and every default below can be changed on the
**Assumptions** page.

### 5.1 Cleaning (stage 3)
* Columns are matched by synonyms used in Indian billing exports (`Bill Date`, `Qty Sold`,
  `Rate (Rs)`, `Closing Stock`, `StockCode`, ...) plus fuzzy matching. The owner can
  correct any match on the Data page.
* Day-first dates are parsed, and impossible dates (31-02) are dropped and counted.
* Exact duplicate rows are removed. Negative quantities are treated as returns and left
  out of demand. Missing prices are filled from the item's usual price. Unusually large
  quantities are flagged, not changed.
* A missing cost price is estimated from similar items, else as **70 % of the selling
  price**, and flagged per product.
* **No stock list → stock is *unknown*, not zero.** Stock-based figures (reorder quantity,
  stock-out risk, dead-stock value, recoverable cash, health score) are not calculated.
  The app says so, and gives a "keep at least N units" level instead.

### 5.2 Classification (stage 6)
| Class | Rule (defaults) |
|---|---|
| Dead | never sold, or no sale for **90 days** |
| Slow | no sale for **45 days**, or stock lasts more than **120 days** at the current speed |
| Fast | top **20 %** of the remaining active items by daily sales |
| Medium | everything else that sells |
| ABC | cumulative revenue share: A = top **80 %**, B = next **15 %**, C = last **5 %** |
| XYZ | coefficient of variation of weekly sales: X ≤ **0.5**, Y ≤ **1.0**, Z above |

Demand pattern (Syntetos–Boylan): ADI = weeks / weeks with sales and CV² of the non-zero
weeks give *smooth, erratic, intermittent* or *lumpy*. The pattern picks the forecasting
models.

### 5.3 Forecasting (stage 5)
* **Models:** naive (mean of the last 4 weeks, the baseline); simple exponential
  smoothing; damped Holt; Croston and SBA for intermittent demand. Parameters come from a
  vectorised grid search.
* **Model choice:** per item, by WAPE on rolling origins placed *before* an
  **8-week holdout**.
* **Honest evaluation:** the chosen model and the naive baseline are both scored on the
  untouched holdout, and those are the numbers shown, including when the model loses.
  WAPE = Σ|actual − forecast| / Σ actual.
* **Intervals:** 80 % ranges come from Poisson or negative-binomial quantiles. Their
  holdout coverage is measured and shown, not assumed.
* One year of data cannot fit a yearly seasonal model, so seasonality is handled by rules
  (5.5).

### 5.4 Reorder maths (stage 6)
With *d* = forecast daily demand, *σ* = its daily standard deviation, *L* = lead time in
days, and *z* from the service level (default **95 %**, z = 1.645):

```
safety stock     SS  = z · σ · √L
reorder point    ROP = d · L + SS
order up to          = d · (L + 30 days cover) + SS        (default "cover" policy)
order quantity       = order-up-to − stock on hand          (when stock ≤ ROP)
EOQ (optional)       = √(2 · annual demand · ordering cost / (unit cost · holding rate))
stock-out risk       = P(demand during L > stock)
```
Demand during *L* is modelled as Poisson (variance ≤ mean) or negative binomial (variance >
mean), matched to *d·L* and *σ²·L*. Near-certain values are shown as "Under 1 %" or
"Over 99 %" instead of being rounded to 0 % or 100 %. Sales at risk = expected shortfall × price.

### 5.5 Seasonality
The calendar holds Indian festivals (Holi, Raksha Bandhan, Diwali, at approximate dates)
plus summer, monsoon and winter. An item counts as seasonal only if sales **rise and fall
again**: the peak 8 weeks hold at least 45 % of the year's units and off-peak sales are low.
A festival label also needs the best week to fall from 28 days before to 13 days after the
festival. One-off fads are rejected.

### 5.6 Action rules (stage 7): ordered; the first rule that applies decides
1. **No stock count:** Dead or falling demand → *Stop buying*; selling → *Check stock* with
   its "keep at least" and "order up to" levels; otherwise *Hold*.
2. **Seasonal:** in or before the season, *Reorder* if short, else *Hold*. Off-season, keep
   stock for next season if holding is cheaper than marking down
   (holding cost = stock at cost × 24 %/year × days to season / 365); otherwise *Discount*.
3. **Dead:** no stock → *Stop buying*. Unsold for 180+ days or never sold → *Liquidate* at
   an assumed **60 %** of cost. Otherwise *Discount* only if it is expected to clear at
   least **25 %** of stock in 60 days *and* beats liquidating now on cash after holding
   cost; else *Liquidate*.
4. **Falling demand** (last 13 weeks ≤ **50 %** of the 13 before): *Stop buying*.
5. **Slow:** *Bundle* with a fast seller (the pair is 10 % off and must stay above cost +
   10 %; each fast seller anchors one bundle). Else the smallest *Discount* that keeps a
   **10 %** margin, else *Hold*.
6. **Stock ≤ reorder point:** *Reorder* the computed quantity.
7. Otherwise *Hold*.

Discount effect uses a stated **price-elasticity assumption of 2.0**: sales speed × (1 −
discount)^−2, so 20 % off sells about 1.56× faster. Discount steps are 10–50 %.

### 5.7 Report (stage 8)
* Cash stuck = stock at cost of Dead items. Sales at risk = sum over Reorder items.
  Recoverable cash = sum over Discount and Liquidate items.
* **Health score** = 100 × (0.6 × share of stock value *not* in Dead/Slow items + 0.4 ×
  share of recent revenue from items with < 50 % stock-out risk).
* Each impact carries its type, and unlike figures are never added together.

### 5.8 Purchase optimizer (budget-limited reorders)
When the owner cannot afford every reorder, `core/optimizer.py` chooses, for each Reorder
item, an order of **0, 25, 50, 75 or 100 %** of the suggested quantity:

```
maximise   Σ value_i(q_i)      subject to   Σ q_i · unit cost_i ≤ budget
value_i(q) = (ES(stock) − ES(stock + q)) × (price − cost)       ES = expected units short
```
* ES uses the same Poisson / negative-binomial demand model as the stock-out risk, over
  lead time + 30 days.
* Value has diminishing returns, so part orders are often the best use of scarce cash.
* It is a multiple-choice knapsack, **solved exactly by dynamic programming** on a rupee
  grid. Costs are rounded up, so the budget is never exceeded.
* Tests compare it with brute-force enumeration on 25 random small cases.
* The app also shows a hand-made baseline on the same budget: buy whole orders by sales
  at risk until the money runs out.

## 6. Measured results (not claimed)

| Data | Rows | Products | Pipeline time | Forecast WAPE, holdout (model vs naive) | 80 % range coverage |
|---|---|---|---|---|---|
| Synthetic demo shop | 20,272 | 150 | ~2 s | **44.8 % vs 45.4 %** | 81 % |
| UCI Online Retail II, 12 months, top 300 items, sales only | 180,896 | 300 | ~11 s | **63.3 % vs 65.7 %** | 72 % |

What these show:
* The models beat the naive baseline, but **only slightly**. Treat forecasts as a guide.
* On real data the 80 % range covers only 72 % of weeks, so it is somewhat too narrow.
* The demo plan: 30 Reorder, 89 Hold, 3 Discount, 5 Bundle, 16 Liquidate, 7 Stop buying.
  Cash stuck in dead stock is Rs 3,55,463 and sales at risk are Rs 3,47,442.
* These are synthetic figures. No savings figure is claimed for any real shop.
* Purchase optimizer on the demo (expected gross profit protected, same model for both
  plans):

  | Budget | Optimizer | Whole orders by risk |
  |---|---|---|
  | Rs 50,000 | Rs 35,000 | Rs 17,378 |
  | Rs 1,45,000 (half the full plan) | Rs 82,184 (69 % of the full plan's Rs 1,19,651) | Rs 65,901 |

  These figures come from the model, not from observed sales.

The UCI run found two real problems, now fixed and covered by tests:
* `StockCode` was not recognised as the item code.
* A missing stock list was being treated as zero stock, which invented "100 % stock-out"
  warnings.

## 7. Technology stack
* **Python 3.11+** (tested locally on 3.14; deployed on Streamlit Community Cloud)
* **pandas, NumPy, SciPy:** cleaning, features, statistics (normal, Poisson and
  negative-binomial quantiles)
* **Forecasting:** implemented in NumPy. **statsmodels** is used in tests as an
  independent oracle for the smoothing models.
* **Plotly:** charts (one accessible palette, direct labels, no dual axes)
* **SQLite + SQLAlchemy Core:** run history
* **openpyxl:** Excel export
* **Streamlit:** UI (top navigation, forms, AppTest UI tests)
* **pytest + pytest-cov:** 238 tests, 96 % line coverage; **ruff** for lint and format;
  GitHub Actions CI

## 8. Assumptions and limitations
**Assumptions (all shown and editable in the app):**
* Service level 95 %; default lead time 7 days; order cover 30 days.
* Dead/slow after 90/45 days without a sale; slow cover 120 days.
* Price elasticity 2.0; bulk liquidation recovers 60 % of cost.
* Holding cost 24 % a year; ordering cost Rs 300; cost = 70 % of price when unknown.

**Limitations:**
* One year of history cannot prove that a season repeats, and festival dates are
  approximate. The calendar is Indian, so data from other countries gets Indian season
  names.
* Elasticity and liquidation recovery are assumptions, not measured from the shop's data.
* Forecast accuracy is modest (see section 6). Erratic items are genuinely hard to predict.
* Amounts are always shown in rupees, so a file priced in another currency is labelled
  Rs.
* Non-product lines such as "POSTAGE" are not filtered out automatically.
* Run history on the free cloud deployment is temporary and resets when the app restarts.
* The purchase optimizer only re-sizes the suggested reorders. It does not consider supplier
  minimum orders or quantity discounts.
* **Not built yet** (planned): Monte-Carlo clearance planner, what-if simulator, supplier PO and WhatsApp drafts, a "would it have worked?"
  backtest, photo-to-data and an assistant. The app does not claim any of these.

## 9. Comparison with existing tools (stated carefully)
| | Billing-first apps (common Indian GST billing software) | Enterprise planning suites | n8n / Zapier-style automations | StockSense |
|---|---|---|---|---|
| Main job | invoices, GST, stock ledger | demand and supply planning for large firms | moving data between apps | decide what to reorder or clear, with reasons |
| Spending a limited budget | no | yes, in larger suites | no | exact optimizer over part orders |
| Stock reports | yes, usually lists and ageing | yes | only if you build them | classes, risk and rupee impact per product |
| Forecasting | usually none or basic | advanced | none built in | per-item model choice with *measured* holdout accuracy |
| Explains each decision | no | partly | no | yes, rule and numbers for every product |
| Cost and setup for one shop | low | high | medium (needs building) | free, upload a CSV |

StockSense does **not** replace a billing app. It sits on top of the export a billing app
already produces. It is a prototype, not a substitute for an enterprise planner.

## 10. Security, code quality, efficiency and accessibility

### Security (details in [SECURITY.md](SECURITY.md))
* Uploads are checked for allowed extensions (`.csv .tsv .txt .xlsx`), 15 MB size,
  300,000 rows and 60 columns, then parsed safely. There is no `pickle` or `eval`.
* Excel and CSV exports neutralise any cell starting with `= + - @`, tab or CR, which
  prevents spreadsheet formula injection. Tests open the real files and check this.
* Text from files is escaped before any HTML is rendered.
* No secrets are in the repo, and none are needed. `.env.example` documents the optional
  database path.
* Streamlit's XSRF and CORS protection are kept on. Run history uses SQLAlchemy bound
  parameters. Nothing is sent to an external service.
* A test uploads a file named `<img src=x onerror=alert(1)>.csv` and checks that it is
  shown escaped.

### Code quality
* `core/` is pure Python with type hints and docstrings, and has no UI imports. `ui/` only
  displays.
* Every setting lives in frozen dataclasses (`core/config.py`); there are no magic numbers
  in the logic.
* Linting and formatting use **ruff** (pycodestyle, pyflakes, import order, bugbear,
  pyupgrade and **bandit security rules**), configured in `pyproject.toml`. It is clean.
* **GitHub Actions CI** runs lint, format check and the full test suite with coverage on
  every push.

### Efficiency
* Results are cached by a SHA-256 fingerprint of the files and settings, so re-opening
  the same data is instant. Exports and purchase plans are cached per run.
* Smoothing-model grid search is vectorised in NumPy. The optimizer DP is vectorised over
  the budget.

| Measured run | Time |
|---|---|
| Demo, 20k rows | ~2 s |
| UCI, 180,896 rows | ~11 s |
| Optimizer | ~0.6 s |

### Reliability
* Each stage reports its status, and a failure shows a plain-language message while the
  last good result stays on screen.
* Missing data is flagged rather than invented. For example, with no stock list, stock is
  treated as *unknown* (section 5.1).

### Accessibility
* **Every chart has a "Show this chart as a table" view** with a one-line text summary,
  so screen-reader and keyboard users get the same numbers (tested).
* Status is never shown by colour alone: it always has a word, and usually an icon too
  ("Done, with notes", "Dead", "Under 1 %").
* Text meets WCAG AA contrast (measured): body text 13.7 : 1, captions and muted text
  6.0 : 1 (Streamlit's default caption grey, about 4.0 : 1, is overridden), demo-data chip
  6.9 : 1, primary button 5.5 : 1.
* The chart palette is a colourblind-safe blue/orange pair; single-series bars are
  labelled directly, and the heatmap uses one hue from light to dark.
* Every metric and control has a visible label, plus help text for anything technical.
  All controls are standard Streamlit widgets that work with a keyboard.
* Wording is plain and non-technical (for example "Cash stuck in dead stock"), amounts use
  Indian digit grouping (Rs 1,28,500), and screenshots in this README have alt text.

## 11. How AI was used, responsibly
* **Inside the app, no AI model makes or computes anything.** Every number comes from the
  formulas above, and every recommendation comes from the ordered rules. The same input
  always gives the same output. No data is sent to any external service.
* **In development,** an AI coding assistant (Claude Code) helped write code, tests and
  this README under the author's direction. Its output was checked by running the test
  suite and by reviewing the running app in a browser after each step. Testing on real
  public data exposed two flaws that were then fixed. Accuracy figures come from measured
  runs, never from the assistant.

## 12. Run locally
```bash
git clone https://github.com/24f3003058/StockSense.git
cd StockSense
python -m venv .venv
.venv/Scripts/activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py            # opens with the synthetic demo shop loaded
```

## 13. Run tests
```bash
pip install -r requirements-dev.txt          # ruff, pytest-cov
python -m pytest --cov          # 238 tests, 96 % line coverage of core/ and ui/
ruff check . && ruff format --check .
```
The tests cover:
* column mapping
* cleaning edge cases: empty file, one product, negative quantities, missing and
  impossible dates, a large file
* ABC/XYZ and health classes
* safety stock, ROP and EOQ, and stock-out probability checked against simulation
* forecasting checked against statsmodels, plus holdout honesty
* seasonality
* every action rule
* sales-only mode
* the purchase optimizer: dynamic programming vs brute force, budget never exceeded,
  never worse than the greedy baseline
* the pipeline runner and cache
* export sanitising and HTML escaping of hostile file names
* headless UI tests of every screen, including the table view of every chart

## 14. Data
* `data/` contains **synthetic** files only, generated by `data/generate_sample.py`
  (seed 42). See `data/README.md`.
* Real-data testing used the public **UCI Online Retail II** dataset: Chen, D. (2012),
  UCI Machine Learning Repository, CC BY 4.0. It is not included in the repo because of
  its size.
