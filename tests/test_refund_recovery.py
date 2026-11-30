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


@pytest.mark.parametrize("transition", ["suspend", "terminate"])
def test_process_stop_between_approval_and_dispatch(tmp_path, transition, monkeypatch):
    from langdeep.core.orchestrator import ApprovedOperationRunner

    store = SQLiteProcessManager(tmp_path / "flow.db")
    other = SQLiteProcessManager(store.path)
    proc = store.create("refund", {"step": "review"})
    calls = []
    runner = ApprovedOperationRunner(
        store, {"refund": lambda key, command: calls.append(key) or "paid"}
    )
    task = {"id": "1", "agent": "refund", "input": {"amount": 10}}
    state = {"task_context": {"process_id": proc.pid}}
    key = runner.operation_key(proc.pid, "1")
    assert runner.run(task, [], state, {})["status"] == "waiting_confirmation"
    store.approve(key, store.operation(key)["digest"], "reviewer")
    execute = store.execute

    def stop_then_dispatch(*args, **kwargs):
        getattr(other, transition)(proc.pid)
        return execute(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(store, "execute", stop_then_dispatch)
        with pytest.raises(OperationConflict):
            runner.run(task, [], state, {})
    assert not calls
    assert store.operation(key)["status"] == "approved"
    assert not runner.run(task, [], state, {})["success"]
    assert not calls
    with pytest.raises(OperationConflict):
        store.save_workflow_snapshot(proc.pid, {"step": "new"}, waiting=True)
    assert store.get_process(proc.pid).snapshot == {"step": "review"}
    if transition == "suspend":
        store.resume(proc.pid)
        assert runner.run(task, [], state, {})["success"]
        assert calls == [key]


@pytest.mark.parametrize("mode", ["manual", "lookup"])
def test_runner_waits_immediately_on_lost_payment_reply(tmp_path, mode):
    from langdeep.core.orchestrator import ApprovedOperationRunner

    store = SQLiteProcessManager(tmp_path / "flow.db")
    pid = store.create("refund").pid
    submitted = []

    def submit(key, command):
        submitted.append(key)
        raise TimeoutError("reply lost")

    runner = ApprovedOperationRunner(
        store,
        {"refund": submit},
        recovery_modes={"refund": mode},
        lookups={"refund": lambda key: "paid"},
    )
    task = {"id": "1", "agent": "refund"}
    state = {"task_context": {"process_id": pid}}
    key = runner.operation_key(pid, task["id"])
    runner.run(task, [], state, {})
    store.approve(key, store.operation(key)["digest"], "alice")
    result = runner.run(task, [], state, {})
    assert result["status"] == "waiting_confirmation"
    assert result["reason"] == "operation_requires_reconciliation"
    assert store.operation(key)["status"] == "sent"
    if mode == "manual":
        store.reconcile(key, "paid", "supervisor")
    assert runner.run(task, [], state, {})["success"]
    assert submitted == [key]


def test_inflight_payment_records_receipt_after_process_stops(tmp_path):
    store = SQLiteProcessManager(tmp_path / "flow.db")
    pid = store.create("refund").pid
    digest = store.propose("payment", {"amount": 10})
    store.approve("payment", digest, "reviewer")

    def in_flight(key, command):
        SQLiteProcessManager(store.path).terminate(pid)
        return "paid"

    assert store.execute("payment", in_flight, process_id=pid) == "paid"
    operation = store.operation("payment")
    assert operation["status"] == "done"
    assert operation["receipt"] == "paid"
