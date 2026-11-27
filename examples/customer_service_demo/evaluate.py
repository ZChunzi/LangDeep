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
    if not result.ok or result.payload["structuredContent"].get("amount_cents") != 1250:
        raise RuntimeError("Unexpected order result")
    if scenario == "approved_refund":
        for stage, expected in [("approve", 0), ("after-payment", 75), ("run", 0)]:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                str(DEMO / "refund_recovery.py"),
                str(directory),
                stage,
                stdout=asyncio.subprocess.DEVNULL,
            )
            if await process.wait() != expected:
                raise RuntimeError("Unexpected worker exit at " + stage)


async def evaluate(repeats):
    rows = []
    for scenario in ("order_lookup", "approved_refund", "timeout_recovery"):
        for _ in range(repeats):
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                start = time.monotonic()
                error = None
                try:
                    await trial(scenario, directory)
                except Exception as exc:
                    error = type(exc).__name__ + ": " + str(exc)
                elapsed = time.monotonic() - start
                payments = approvals = 0
                if (directory / "payment.db").exists():
                    with closing(sqlite3.connect(directory / "payment.db")) as db:
                        payments = db.execute("SELECT count(*) FROM refunds").fetchone()[0]
                if (directory / "workflow.db").exists():
                    with closing(sqlite3.connect(directory / "workflow.db")) as db:
                        approvals = db.execute(
                            "SELECT count(*) FROM operation_events WHERE event='approved'"
                        ).fetchone()[0]
                expected = int(scenario == "approved_refund")
                rows.append(
                    dict(
                        scenario=scenario,
                        success=error is None and payments == approvals == expected,
                        duplicate_writes=max(0, payments - expected),
                        simulated_approvals=approvals,
                        elapsed_seconds=round(elapsed, 3),
                        error=error,
                    )
                )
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
