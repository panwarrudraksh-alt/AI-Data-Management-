"""
AI Dataset Manager — helpers.py
Data handling: SQLite storage, dataset CRUD, stats, AI Q&A engine.
"""

import sqlite3
import json
import io
import re
import os
import pandas as pd
from datetime import datetime

# ─────────────────────────────────────────────
# DB CONFIG
# ─────────────────────────────────────────────
DB_PATH = "datamind.db"


def _connect():
    """Return a sqlite3 connection."""
    return sqlite3.connect(DB_PATH)


# ─────────────────────────────────────────────
# INIT
# ─────────────────────────────────────────────
def init_db():
    """Create tables if they don't exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                filename    TEXT    NOT NULL,
                file_type   TEXT    NOT NULL,
                size_bytes  INTEGER NOT NULL,
                rows        INTEGER NOT NULL,
                cols        INTEGER NOT NULL,
                raw_data    BLOB    NOT NULL,
                uploaded_at TEXT    NOT NULL
            )
            """
        )
        conn.commit()


# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
def save_dataset(filename: str, file_type: str, raw_bytes: bytes, rows: int, cols: int):
    """Persist a new dataset."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO datasets (filename, file_type, size_bytes, rows, cols, raw_data, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                file_type,
                len(raw_bytes),
                rows,
                cols,
                raw_bytes,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            ),
        )
        conn.commit()


# ─────────────────────────────────────────────
# LIST
# ─────────────────────────────────────────────
def list_datasets() -> list[dict]:
    """Return metadata for all stored datasets (no blob)."""
    with _connect() as conn:
        cur = conn.execute(
            "SELECT id, filename, file_type, size_bytes, rows, cols, uploaded_at FROM datasets ORDER BY id DESC"
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
def load_dataset(dataset_id: int, file_type: str) -> pd.DataFrame | None:
    """Load raw bytes from DB and parse into a DataFrame."""
    with _connect() as conn:
        cur = conn.execute(
            "SELECT raw_data FROM datasets WHERE id = ?", (dataset_id,)
        )
        row = cur.fetchone()
    if row is None:
        return None

    raw = row[0]
    try:
        if file_type == "csv":
            return pd.read_csv(io.BytesIO(raw))
        elif file_type == "json":
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, list):
                return pd.DataFrame(data)
            elif isinstance(data, dict):
                return pd.DataFrame([data])
        elif file_type == "txt":
            lines = raw.decode("utf-8", errors="replace").splitlines()
            return pd.DataFrame({"line": lines})
    except Exception:
        return None
    return None


# ─────────────────────────────────────────────
# DELETE
# ─────────────────────────────────────────────
def delete_dataset(dataset_id: int):
    """Remove a dataset from the DB."""
    with _connect() as conn:
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        conn.commit()


# ─────────────────────────────────────────────
# SUMMARY STATS
# ─────────────────────────────────────────────
def get_summary_stats(df: pd.DataFrame) -> pd.DataFrame | None:
    """Return describe() for numeric columns, or None if none exist."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return None
    return numeric_df.describe().round(3)


# ─────────────────────────────────────────────
# AI Q&A ENGINE  (rule-based, no paid API)
# ─────────────────────────────────────────────
def ai_answer_question(question: str, df: pd.DataFrame) -> str:
    """
    A rule-based question-answering engine for tabular data.
    Covers common analytical questions without any external API.
    """
    q = question.lower().strip()
    cols = list(df.columns)
    num_cols = df.select_dtypes(include="number").columns.tolist()

    # ── Helper: find a column name mentioned in the question ──
    def find_col(text: str) -> str | None:
        text_l = text.lower()
        for c in cols:
            if c.lower() in text_l:
                return c
        return None

    # ── Helper: format a number ──
    def fmt(v):
        try:
            f = float(v)
            return f"{f:,.4g}"
        except Exception:
            return str(v)

    # ── Row / shape ──
    if any(w in q for w in ["how many rows", "row count", "number of rows", "how many records"]):
        return f"The dataset has **{len(df):,} rows**."

    if any(w in q for w in ["how many columns", "column count", "number of columns"]):
        return f"The dataset has **{len(cols)} columns**: {', '.join(f'`{c}`' for c in cols)}."

    if any(w in q for w in ["shape", "dimensions", "size of"]):
        return f"The dataset has **{len(df):,} rows** and **{len(cols)} columns**."

    # ── Column listing ──
    if any(w in q for w in ["list columns", "show columns", "what columns", "column names", "what are the columns", "what fields"]):
        return "**Columns:** " + ", ".join(f"`{c}`" for c in cols)

    # ── Missing data ──
    if any(w in q for w in ["missing", "null", "nan", "empty", "na values"]):
        nulls = df.isnull().sum()
        missing = nulls[nulls > 0]
        if missing.empty:
            return "✅ No missing values found in the dataset."
        lines = "\n".join(f"- `{col}`: **{cnt}** missing" for col, cnt in missing.items())
        return f"Found missing values in {len(missing)} column(s):\n{lines}"

    # ── Data types ──
    if any(w in q for w in ["data type", "dtype", "types of", "type of column"]):
        lines = "\n".join(f"- `{c}`: {str(df[c].dtype)}" for c in cols)
        return f"**Column data types:**\n{lines}"

    # ── Head / sample ──
    if any(w in q for w in ["first", "head", "top", "preview", "sample"]):
        n = 5
        m = re.search(r"\b(\d+)\b", q)
        if m:
            n = min(int(m.group(1)), 20)
        return f"First {n} rows:\n```\n{df.head(n).to_string(index=False)}\n```"

    # ── Max ──
    if "max" in q or "maximum" in q or "highest" in q or "largest" in q:
        col = find_col(q)
        if col and col in num_cols:
            return f"Maximum of `{col}`: **{fmt(df[col].max())}**"
        if num_cols:
            results = {c: fmt(df[c].max()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Maximum values:**\n{lines}"
        return "No numeric columns found."

    # ── Min ──
    if "min" in q or "minimum" in q or "lowest" in q or "smallest" in q:
        col = find_col(q)
        if col and col in num_cols:
            return f"Minimum of `{col}`: **{fmt(df[col].min())}**"
        if num_cols:
            results = {c: fmt(df[c].min()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Minimum values:**\n{lines}"
        return "No numeric columns found."

    # ── Mean / average ──
    if any(w in q for w in ["mean", "average", "avg"]):
        col = find_col(q)
        if col and col in num_cols:
            return f"Mean of `{col}`: **{fmt(df[col].mean())}**"
        if num_cols:
            results = {c: fmt(df[c].mean()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Mean (average) values:**\n{lines}"
        return "No numeric columns found."

    # ── Sum ──
    if "sum" in q or "total" in q:
        col = find_col(q)
        if col and col in num_cols:
            return f"Sum of `{col}`: **{fmt(df[col].sum())}**"
        if num_cols:
            results = {c: fmt(df[c].sum()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Column sums:**\n{lines}"
        return "No numeric columns found."

    # ── Median ──
    if "median" in q:
        col = find_col(q)
        if col and col in num_cols:
            return f"Median of `{col}`: **{fmt(df[col].median())}**"
        if num_cols:
            results = {c: fmt(df[c].median()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Median values:**\n{lines}"
        return "No numeric columns found."

    # ── Std / deviation ──
    if any(w in q for w in ["std", "standard deviation", "deviation", "variance"]):
        col = find_col(q)
        if col and col in num_cols:
            return f"Std dev of `{col}`: **{fmt(df[col].std())}**"
        if num_cols:
            results = {c: fmt(df[c].std()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Standard deviation values:**\n{lines}"
        return "No numeric columns found."

    # ── Unique values ──
    if any(w in q for w in ["unique", "distinct", "how many different"]):
        col = find_col(q)
        if col:
            uniq = df[col].nunique()
            sample = df[col].dropna().unique()[:8]
            sample_str = ", ".join(str(v) for v in sample)
            return f"`{col}` has **{uniq} unique values**. Sample: {sample_str}{'…' if uniq > 8 else ''}"
        lines = "\n".join(f"- `{c}`: {df[c].nunique()} unique" for c in cols)
        return f"**Unique value counts:**\n{lines}"

    # ── Show averages (quick chip) ──
    if "show averages" in q or "averages" in q:
        if num_cols:
            results = {c: fmt(df[c].mean()) for c in num_cols}
            lines = "\n".join(f"- `{c}`: {v}" for c, v in results.items())
            return f"**Averages for numeric columns:**\n{lines}"
        return "No numeric columns to average."

    # ── Value counts for a specific column ──
    if any(w in q for w in ["value counts", "count of", "frequency", "most common"]):
        col = find_col(q)
        if col:
            vc = df[col].value_counts().head(10)
            lines = "\n".join(f"- `{v}`: {cnt}" for v, cnt in vc.items())
            return f"**Top values in `{col}`:**\n{lines}"
        return "Please mention a column name, e.g. 'count of column_name'."

    # ── Describe / summary ──
    if any(w in q for w in ["describe", "summary", "overview", "statistics", "stats"]):
        if num_cols:
            desc = df[num_cols].describe().round(3)
            return f"**Statistical summary:**\n```\n{desc.to_string()}\n```"
        return "No numeric columns found for statistics."

    # ── Correlation ──
    if any(w in q for w in ["correlat", "relationship"]):
        if len(num_cols) >= 2:
            corr = df[num_cols].corr().round(3)
            return f"**Correlation matrix:**\n```\n{corr.to_string()}\n```"
        return "Need at least 2 numeric columns to compute correlation."

    # ── Duplicates ──
    if any(w in q for w in ["duplicate", "duplicated"]):
        n_dup = df.duplicated().sum()
        if n_dup == 0:
            return "✅ No duplicate rows found."
        return f"Found **{n_dup} duplicate row(s)** in the dataset."

    # ── Column search: filter ──
    m = re.search(r"(?:where|filter|find|rows where)\s+([a-zA-Z_]\w*)\s*(?:=|==|is)\s+['\"]?([^'\"]+)['\"]?", q)
    if m:
        col_name, val = m.group(1), m.group(2).strip()
        real_col = next((c for c in cols if c.lower() == col_name.lower()), None)
        if real_col:
            filtered = df[df[real_col].astype(str).str.lower() == val.lower()]
            return f"**{len(filtered)} rows** where `{real_col}` = '{val}':\n```\n{filtered.head(10).to_string(index=False)}\n```"

    # ── Fallback ──
    return (
        "I can answer questions like: *How many rows?*, *List columns*, *Max of [column]*, "
        "*Average of [column]*, *Any missing data?*, *Show statistics*, *Unique values in [column]*, "
        "*Duplicates?*, *Correlation?*.\n\n"
        f"This dataset has **{len(df):,} rows** and **{len(cols)} columns** "
        f"({', '.join(f'`{c}`' for c in cols[:6])}{'…' if len(cols) > 6 else ''})."
    )
