"""Export labelled feedback to a CSV (columns: text, label). DVC stage `export_feedback`.

label = the CORRECT label. With --snapshot none (the default in params.yaml) no database is
touched and an empty CSV is written, so `dvc repro` works offline. The retrain DAG sets a snapshot
time; rows created in (snapshot - days, snapshot] are exported. The LAST line printed is the row count.

Only `text` and `correct_label` are required in the feedback table. The time column is detected
(created_at, timestamp, ...) so a small naming difference does not break the export.

    python -m ops.scripts.export_feedback --snapshot 2026-12-05T03:00:00+00:00 --days 30
"""
import argparse

import pandas as pd

from ops.config import ROOT

TIME_COLUMNS = ("created_at", "timestamp", "inserted_at", "ts", "time")
DEFAULT_OUT = "data/feedback/feedback.csv"


def pick_time_column(columns):
    """First known time column present in the table, or None (then no date filter is applied)."""
    lower = {c.lower(): c for c in columns}
    for name in TIME_COLUMNS:
        if name in lower:
            return lower[name]
    return None


def fetch(snapshot: str, days: int) -> pd.DataFrame:
    from psycopg2 import sql

    from ops.db import get_conn

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("select column_name from information_schema.columns "
                        "where table_schema = 'public' and table_name = 'feedback'")
            columns = [r[0] for r in cur.fetchall()]
        missing = {"text", "correct_label"} - set(columns)
        if missing:
            raise SystemExit(f"feedback table is missing column(s): {sorted(missing)}; found {columns}")

        time_col = pick_time_column(columns)
        query = sql.SQL("select text, correct_label as label from feedback")
        params = {}
        if time_col:
            query += sql.SQL(" where {t} > %(s)s::timestamptz - make_interval(days => %(d)s) "
                             "and {t} <= %(s)s::timestamptz order by {t}").format(t=sql.Identifier(time_col))
            params = {"s": snapshot, "d": days}
        return pd.read_sql_query(query.as_string(conn), conn, params=params)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default="none", help="ISO-8601 cutoff, or 'none' for no feedback")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    df = (pd.DataFrame(columns=["text", "label"]) if args.snapshot.lower() == "none"
          else fetch(args.snapshot, args.days))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(len(df))  # must stay the last line
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
