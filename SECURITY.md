# Security

StockSense handles shop sales data, so it is built to be safe with untrusted files.

| Risk | Protection | Where | Tested in |
|---|---|---|---|
| Oversized or malformed uploads | Allowed extensions only (`.csv .tsv .txt .xlsx`); 15 MB, 300,000 rows and 60 columns at most; encoding detection; clear error messages, never a crash | `core/ingest.py`, `core/config.py` | `tests/test_ingest.py` |
| Code execution from data | No `pickle`, `eval`, `exec` or shell calls. Excel is opened read-only with openpyxl and formulas are never evaluated | `core/ingest.py` | lint (ruff `S` / bandit rules) |
| Spreadsheet formula injection in exports | Any text cell starting with `= + - @`, tab or CR is prefixed with `'` in Excel and CSV exports | `core/export.py` | `tests/test_export.py` (opens the real files) |
| HTML / script injection in the UI | File-derived text goes through Streamlit widgets, or is `html.escape`d before any raw HTML | `ui/common.py` | `tests/test_ui.py::test_hostile_file_name_is_escaped_in_html` |
| Cross-site requests | Streamlit XSRF protection and CORS kept on | `.streamlit/config.toml` | |
| Secrets | None needed or stored; `.env` is git-ignored; `.env.example` documents the only optional setting | `.gitignore` | |
| SQL injection | Run history uses SQLAlchemy Core with bound parameters, never string-built SQL | `core/history.py` | `tests/test_pipeline.py` |
| Data leaving the machine | Nothing is sent to any external service; no automatic orders or messages | whole app | |

Uploaded files live only in the user's session memory. Run history stores summaries
(counts, rupee totals, stage timings), not the uploaded rows.

Report a vulnerability by opening a GitHub issue without exploit details, and ask for a
private contact.
