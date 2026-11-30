"""The offline benchmark must detect inconsistent evidence after worker recovery."""

import sqlite3
from contextlib import closing

import pytest

from examples.customer_service_demo import evaluate, refund_recovery


@pytest.mark.parametrize(
    ("filename", "mutation", "expected_error"),
    [
        ("payment.db", "UPDATE refunds SET currency='JPY'", "Payment ledger"),
        (
            "workflow.db",
            "UPDATE operation_events SET key='other' WHERE event='approved'",
            "approval",
        ),
        ("workflow.db", "UPDATE operations SET status='sent'", "incomplete"),
        (
            "workflow.db",
            """UPDATE operations SET receipt='{"refund_id":"other","amount_cents":1250}'""",
            "receipt",
        ),
    ],
)
def test_equal_counts_do_not_hide_invalid_refund_evidence(
    tmp_path, filename, mutation, expected_error
):
    refund_recovery.run(tmp_path, "approve")
    refund_recovery.run(tmp_path, "run")
    with closing(sqlite3.connect(tmp_path / filename)) as db, db:
        db.execute(mutation)
    evidence = {}
    with pytest.raises(ValueError, match=expected_error):
        evaluate.verify_outcome("approved_refund", tmp_path, evidence)
    assert evidence["recorded_payments"] == evidence["simulated_approvals"] == 1


async def test_unreadable_evidence_fails_one_trial_and_preserves_report(monkeypatch):
    async def trial(scenario, directory):
        if scenario == "approved_refund":
            (directory / "payment.db").write_bytes(b"invalid SQLite database")
            raise RuntimeError("worker failed")

    monkeypatch.setattr(evaluate, "trial", trial)
    monkeypatch.setattr(evaluate, "version", lambda name: "test")
    report = await evaluate.evaluate(1)
    lookup, refund, retry = report["trials"]
    assert lookup["success"] and retry["success"]
    assert not refund["success"]
    assert refund["recorded_payments"] is None and refund["duplicate_writes"] is None
    assert "worker failed" in refund["error"] and "Verification failed" in refund["error"]
    assert report["summary"]["approved_refund"]["success_rate"] == 0.0
