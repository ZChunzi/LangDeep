import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from langdeep.core.process import OperationConflict, ReconciliationRequired, SQLiteProcessManager

WORKER = Path(__file__).resolve().parents[1] / "examples/customer_service_demo/refund_recovery.py"


@pytest.mark.parametrize("crash", ["before-approval", "after-approval", "after-payment"])
def test_restart_after_crash(tmp_path, crash):
    def worker(stage):
        return subprocess.run(
            [sys.executable, str(WORKER), str(tmp_path), stage],
            capture_output=True,
            text=True,
            timeout=30,
        )

    if crash == "after-payment":
        assert worker("approve").returncode == 0
    assert worker(crash).returncode == 75
    if crash == "before-approval":
        denied = worker("run")
        assert denied.returncode and "PermissionError" in denied.stderr
        assert not (tmp_path / "payment.db").exists()
        assert worker("approve").returncode == 0
    with ThreadPoolExecutor(2) as pool:
        assert all(r.returncode == 0 for r in pool.map(worker, ["run", "run"]))
    with sqlite3.connect(tmp_path / "payment.db") as db:
        assert db.execute("SELECT order_id,amount_cents,currency FROM refunds").fetchall() == [
            ("demo-42", 1250, "CNY")
        ]
    with sqlite3.connect(tmp_path / "workflow.db") as db:
        assert db.execute("SELECT status,actor FROM operations").fetchall() == [
            ("done", "demo-supervisor")
        ]
        assert db.execute(
            "SELECT count(*) FROM operation_events WHERE event='approved'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("mode", ["manual", "lookup"])
def test_unknown_outcome(tmp_path, mode):
    store = SQLiteProcessManager(tmp_path / "local.db")
    key = "r1"
    digest = store.propose(key, {"amount": 1}, mode=mode)
    store.approve(key, digest, "reviewer")
    store.approve(key, digest, "reviewer")
    with pytest.raises(OperationConflict):
        store.propose(key, {"amount": 2}, mode=mode)
    with pytest.raises(TimeoutError):
        store.execute(key, lambda *_: (_ for _ in ()).throw(TimeoutError()))

    def never_submit(*args):
        pytest.fail("Unknown writes must not be repeated")

    with pytest.raises(ReconciliationRequired):
        store.execute(key, never_submit)
    if mode == "manual":
        store.reconcile(key, "receipt", "supervisor")
    assert store.execute(key, never_submit, lookup=lambda _: "receipt") == "receipt"


def test_snapshot_conflict(tmp_path):
    first = SQLiteProcessManager(tmp_path / "state.db")
    second = SQLiteProcessManager(first.path)
    proc = first.create("refund")
    first.await_human(proc.pid, {"task": "approval"})
    assert second.list_processes()[0].snapshot == {"task": "approval"}
    with pytest.raises(OperationConflict):
        second._persist(proc)
    second.resume(proc.pid, {"approved": True})
    assert first.get_process(proc.pid).snapshot["approved"]


def test_invalid_and_stale_approval_never_dispatch(tmp_path):
    store = SQLiteProcessManager(tmp_path / "state.db")
    with pytest.raises(ValueError):
        SQLiteProcessManager(":memory:")
    with pytest.raises(ValueError):
        store.propose("", {})
    assert store.operation("missing") is None
    digest = store.propose("r", {"amount": 1})
    with pytest.raises(ValueError):
        store.approve("r", digest, " ")
    with pytest.raises(OperationConflict):
        store.approve("r", "stale-digest", "alice")
    with pytest.raises(PermissionError):
        store.execute("r", lambda *_: pytest.fail("unapproved dispatch"))
    with pytest.raises(OperationConflict):
        store.reconcile("r", "receipt", "alice")
    store.approve("r", digest, "alice")
    assert store.execute("r", lambda *_: "receipt") == "receipt"
    assert store.operation("r")["receipt"] == "receipt"
    with pytest.raises(OperationConflict):
        store.reconcile("r", "different receipt", "alice")
    with pytest.raises(ValueError):
        store.reconcile("r", "receipt", "")


def test_workflow_snapshot_lifecycle(tmp_path):
    store = SQLiteProcessManager(tmp_path / "state.db")
    with pytest.raises(KeyError):
        store.save_workflow_snapshot("missing", {}, False)
    process = store.create("approval")
    store.save_workflow_snapshot(process.pid, {"status": "pending"}, True)
    store.save_workflow_snapshot(process.pid, {"status": "completed"}, False)
    assert store.get_process(process.pid).last_resumed_at is not None
    store.terminate(process.pid)
    with pytest.raises(OperationConflict):
        store.save_workflow_snapshot(process.pid, {}, False)


def test_concurrent_open_by_business_key(tmp_path):
    store = SQLiteProcessManager(tmp_path / "orders.db")

    def open_run(_):
        return store.get_or_create("tenant-A:refund:42", "refund")

    with ThreadPoolExecutor(2) as workers:
        first, second = workers.map(open_run, range(2))
    assert first.pid == second.pid
    assert len(store.list_processes()) == 1
    with pytest.raises(OperationConflict):
        store.get_or_create(first.pid, "shipping")
