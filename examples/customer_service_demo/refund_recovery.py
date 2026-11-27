"""Offline refund worker. The caller supplies a directory shared across restarts."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from langdeep.core.process import SQLiteProcessManager


def run(directory, stage):
    store = SQLiteProcessManager(directory / "workflow.db")
    key = "refund:demo-42:1"
    command = {"order_id": "demo-42", "amount_cents": 1250, "currency": "CNY", "plan_version": 1}
    digest = store.propose(key, command, mode="idempotent")
    if stage == "before-approval":
        os._exit(75)
    if stage in {"approve", "after-approval"}:
        store.approve(key, digest, "demo-supervisor")
        if stage == "after-approval":
            os._exit(75)
        return

    def submit(operation_key, approved):
        with closing(sqlite3.connect(directory / "payment.db")) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS refunds "
                "(key TEXT PRIMARY KEY, order_id TEXT, amount_cents INTEGER, currency TEXT)"
            )
            values = (
                operation_key,
                approved["order_id"],
                approved["amount_cents"],
                approved["currency"],
            )
            db.execute("INSERT OR IGNORE INTO refunds VALUES (?,?,?,?)", values)
            if (
                db.execute("SELECT * FROM refunds WHERE key=?", (operation_key,)).fetchone()
                != values
            ):
                raise ValueError("Payment key conflict")
        if stage == "after-payment":
            os._exit(75)
        return {"refund_id": operation_key, "amount_cents": approved["amount_cents"]}

    return store.execute(key, submit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "stage", choices=["approve", "run", "before-approval", "after-approval", "after-payment"]
    )
    options = parser.parse_args()
    print(run(options.directory, options.stage))
