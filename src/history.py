"""
Classification history and staff review, stored in SQLite (data/history.db).
"""

import os
import sqlite3
from datetime import datetime

import pandas as pd

from pipeline import ROOT

DB_FILE = os.path.join(ROOT, "data", "history.db")

STATUS_AUTO = "Auto-routed"
STATUS_PENDING = "Pending review"
STATUS_CONFIRMED = "Confirmed"
STATUS_CORRECTED = "Corrected"


def _conn():
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    con = sqlite3.connect(DB_FILE)
    con.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            ticket TEXT,
            model TEXT,
            predicted TEXT,
            confidence REAL,
            nb_pred TEXT,
            lr_pred TEXT,
            svm_pred TEXT,
            status TEXT,
            final_category TEXT,
            reviewed_at TEXT
        )""")
    return con


def save(ticket, model, predicted, confidence, all_preds, needs_review):
    status = STATUS_PENDING if needs_review else STATUS_AUTO
    with _conn() as con:
        con.execute(
            "INSERT INTO tickets (created_at, ticket, model, predicted, confidence,"
            " nb_pred, lr_pred, svm_pred, status, final_category)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), ticket, model, predicted,
             float(confidence), all_preds.get("Naive Bayes (baseline)"),
             all_preds.get("Logistic Regression"), all_preds.get("Linear SVM"),
             status, None if needs_review else predicted))


def save_many(rows):
    for r in rows:
        save(**r)


def load():
    with _conn() as con:
        return pd.read_sql("SELECT * FROM tickets ORDER BY id DESC", con)


def review(ticket_id, final_category):
    with _conn() as con:
        predicted = con.execute("SELECT predicted FROM tickets WHERE id=?",
                                (ticket_id,)).fetchone()[0]
        status = STATUS_CONFIRMED if final_category == predicted else STATUS_CORRECTED
        con.execute("UPDATE tickets SET final_category=?, status=?, reviewed_at=?"
                    " WHERE id=?",
                    (final_category, status,
                     datetime.now().isoformat(timespec="seconds"), ticket_id))


def reviewed_examples():
    """Tickets a person has confirmed or corrected, in the dataset's column format."""
    df = load()
    df = df[df["status"].isin([STATUS_CONFIRMED, STATUS_CORRECTED])]
    return df.rename(columns={"ticket": "Document", "final_category": "Topic_group"})[
        ["Document", "Topic_group"]]
