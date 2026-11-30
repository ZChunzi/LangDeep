"""Offline acceptance benchmark. Run from the repository root with the mcp extra."""

import argparse
import asyncio
import json
import math
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from langdeep.core.audit import InMemoryAuditSink
from langdeep.core.protocols import ProtocolRequest
from langdeep.core.protocols.mcp_stdio import MCPStdioAdapter

DEMO = Path(__file__).resolve().parent
ORDER = {"order_id": "demo-42", "amount_cents": 1250, "currency": "CNY"}
REFUND_KEY = "refund:demo-42:1"


async def run_worker(directory, stage, expected):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(DEMO / "refund_recovery.py"),
        str(directory),
        stage,
        stdout=asyncio.subprocess.DEVNULL,
    )
    try:
        code = await asyncio.wait_for(process.wait(), timeout=30)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if code != expected:
        raise RuntimeError(f"Refund worker {stage} exited with {code}, expected {expected}")


async def trial(scenario, directory):
    audit = InMemoryAuditSink()
    client = MCPStdioAdapter(
        "orders",
        sys.executable,
        [str(DEMO / "mcp_orders.py")],
        authorize=lambda req: req.payload.get("name") == "lookup_order",
        audit_sink=audit,
    )
    request = ProtocolRequest(
        operation="tools/call",
        request_id=scenario,
        payload={"name": "lookup_order", "arguments": {"order_id": "demo-42"}},
    )
    if scenario == "timeout_recovery":
        client.timeout = 0.01
        timeout = await client.ainvoke(request)
        if timeout.status_code != 504:
            raise RuntimeError("Deadline did not fire")
        client.timeout = 15
    result = await client.ainvoke(request)
    if not result.ok or result.payload.get("structuredContent") != ORDER:
        raise RuntimeError("Unexpected order result")
    if scenario == "approved_refund":
        for stage, expected in [("approve", 0), ("after-payment", 75), ("run", 0)]:
            await run_worker(directory, stage, expected)


def verify_outcome(scenario, directory, row):
    """Check receipts against both independent ledgers, including identity and amount."""
    payments = []
    approvals = []
    operations = []
    if (directory / "payment.db").exists():
        with closing(sqlite3.connect(directory / "payment.db")) as db:
            payments = db.execute(
                "SELECT key, order_id, amount_cents, currency FROM refunds"
            ).fetchall()
    if (directory / "workflow.db").exists():
        with closing(sqlite3.connect(directory / "workflow.db")) as db:
            approvals = db.execute(
                "SELECT key, actor FROM operation_events WHERE event='approved'"
            ).fetchall()
            operations = db.execute("SELECT key, status, actor, receipt FROM operations").fetchall()
    expects_refund = scenario == "approved_refund"
    row.update(
        recorded_payments=len(payments),
        simulated_approvals=len(approvals),
        duplicate_writes=max(0, len(payments) - int(expects_refund)),
    )
    if not expects_refund:
        if payments or approvals or operations:
            raise ValueError("Read-only scenario left a payment, approval, or workflow operation")
        return
    if payments != [(REFUND_KEY, ORDER["order_id"], ORDER["amount_cents"], ORDER["currency"])]:
        raise ValueError("Payment ledger does not match the requested refund")
    if approvals != [(REFUND_KEY, "demo-supervisor")]:
        raise ValueError("Expected one supervisor approval for the requested refund")
    if len(operations) != 1:
        raise ValueError("Expected one recovered refund operation")
    key, status, actor, receipt = operations[0]
    row["operation_status"] = status
    if (key, status, actor) != (REFUND_KEY, "done", "demo-supervisor"):
        raise ValueError("Refund operation is incomplete or has a different identity")
    if json.loads(receipt) != {"refund_id": REFUND_KEY, "amount_cents": ORDER["amount_cents"]}:
        raise ValueError("Recovered receipt does not match the external payment")


async def evaluate(repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rows = []
    for scenario in ("order_lookup", "approved_refund", "timeout_recovery"):
        for attempt in range(1, repeats + 1):
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                row = dict(
                    scenario=scenario,
                    attempt=attempt,
                    recorded_payments=None,
                    duplicate_writes=None,
                    simulated_approvals=None,
                    operation_status=None,
                )
                start = time.monotonic()
                errors = []
                try:
                    await trial(scenario, directory)
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
                row["elapsed_seconds"] = round(time.monotonic() - start, 3)
                try:
                    verify_outcome(scenario, directory, row)
                except (sqlite3.Error, ValueError, TypeError) as exc:
                    errors.append(f"Verification failed: {exc}")
                row.update(success=not errors, error="; ".join(errors) or None)
                rows.append(row)
    summary = {}
    for scenario in sorted({row["scenario"] for row in rows}):
        samples = [r for r in rows if r["scenario"] == scenario]
        times = sorted(r["elapsed_seconds"] for r in samples)
        summary[scenario] = dict(
            n=len(samples),
            success_rate=sum(r["success"] for r in samples) / len(samples),
            p95_seconds=times[math.ceil(0.95 * len(times)) - 1],
        )
    return dict(
        mode="offline",
        versions={p: version(p) for p in ("langdeep", "langgraph", "mcp")},
        model=None,
        model_cost=None,
        summary=summary,
        trials=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    report = asyncio.run(evaluate(args.repeats))
    print(json.dumps(report, indent=2))
    sys.exit(0 if all(row["success"] for row in report["trials"]) else 1)
