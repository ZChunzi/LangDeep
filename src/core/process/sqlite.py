"""SQLite-backed process snapshots and approved external operations."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import datetime
from uuid import uuid4

from .manager import ProcessManager
from .models import Process, ProcessSignal, ProcessState


class OperationConflict(ValueError):
    """The proposal or checkpoint changed since it was read."""


class ReconciliationRequired(RuntimeError):
    """The external outcome must be checked before another write."""


class SQLiteProcessManager(ProcessManager):
    """File-backed manager. All processes sharing a file share its operation keys."""

    def __init__(self, path):
        super().__init__()
        self.path = str(path)
        if self.path == ":memory:":
            raise ValueError("A persistent SQLite file is required")
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS processes "
                "(pid TEXT PRIMARY KEY, version INTEGER, document TEXT)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS operations (
                key TEXT PRIMARY KEY, proposal TEXT NOT NULL, digest TEXT NOT NULL,
                mode TEXT NOT NULL, status TEXT NOT NULL, actor TEXT, receipt TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS operation_events (
                key TEXT, event TEXT, actor TEXT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP)""")

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            yield db

    def create(self, workflow_name, initial_snapshot=None):
        proc = Process(
            pid=uuid4().hex, workflow_name=workflow_name, snapshot=initial_snapshot or {}
        )
        self._persist(proc)
        return proc

    def get_or_create(self, run_id, workflow_name, initial_snapshot=None):
        """Open a workflow by a stable host-supplied business request identifier."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("A stable run ID is required")
        with self.transaction() as db:
            row = db.execute("SELECT * FROM processes WHERE pid=?", (run_id,)).fetchone()
            if row:
                process = self._decode(row)
                if process.workflow_name != workflow_name:
                    raise OperationConflict("Run ID belongs to a different workflow")
                return process
            process = Process(
                pid=run_id, workflow_name=workflow_name, snapshot=initial_snapshot or {}
            )
            db.execute("INSERT INTO processes VALUES (?,1,?)", (run_id, self._encode(process)))
            process._sqlite_version = 1
            return process

    @staticmethod
    def _encode(process):
        data = asdict(process)
        data.update(
            state=process.state.value,
            signals=[s.value for s in process.signals],
            created_at=process.created_at.isoformat(),
            last_resumed_at=process.last_resumed_at.isoformat()
            if process.last_resumed_at
            else None,
        )
        return json.dumps(data, allow_nan=False)

    def _persist(self, process):
        version = getattr(process, "_sqlite_version", 0)
        doc = self._encode(process)
        with self.transaction() as db:
            if version == 0:
                db.execute("INSERT INTO processes VALUES (?,1,?)", (process.pid, doc))
            elif not db.execute(
                "UPDATE processes SET version=version+1, document=? WHERE pid=? AND version=?",
                (doc, process.pid, version),
            ).rowcount:
                raise OperationConflict("Concurrent process update")
        process._sqlite_version = version + 1

    @staticmethod
    def _decode(row):
        data = json.loads(row["document"])
        data.update(
            state=ProcessState(data["state"]),
            signals=[ProcessSignal(s) for s in data["signals"]],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_resumed_at=datetime.fromisoformat(data["last_resumed_at"])
            if data["last_resumed_at"]
            else None,
        )
        proc = Process(**data)
        proc._sqlite_version = row["version"]
        return proc

    def _get(self, pid):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM processes WHERE pid=?", (pid,)).fetchone()
            return self._decode(row) if row else None

    def list_processes(self, state_filter=None):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            processes = [self._decode(row) for row in db.execute("SELECT * FROM processes")]
        return [p for p in processes if state_filter is None or p.state == state_filter]

    def save_workflow_snapshot(self, pid, snapshot, waiting):
        process = self._get(pid)
        if process is None:
            raise KeyError(pid)
        self._require_runnable(process.state)
        if waiting:
            process.state = ProcessState.AWAITING_HUMAN
        elif process.state == ProcessState.AWAITING_HUMAN:
            process.state = ProcessState.ACTIVE
            process.last_resumed_at = datetime.now()
        process.snapshot = snapshot
        self._persist(process)

    def operation(self, key):
        """Return the approved proposal, its digest, and the current execution state."""
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["proposal"] = json.loads(result["proposal"])
            if result["receipt"] is not None:
                result["receipt"] = json.loads(result["receipt"])
            return result

    def propose(self, key, proposal, *, mode="manual"):
        """Bind a stable business key to the complete command, including its plan version."""
        if not key or mode not in {"idempotent", "lookup", "manual"}:
            raise ValueError("Provide an operation key and a supported recovery mode")
        body = json.dumps(proposal, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(body.encode()).hexdigest()
        with self.transaction() as db:
            row = db.execute("SELECT digest, mode FROM operations WHERE key=?", (key,)).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO operations VALUES (?,?,?,?,'pending',NULL,NULL)",
                    (key, body, digest, mode),
                )
                self._event(db, key, "proposed")
            elif row["digest"] != digest or row["mode"] != mode:
                self._event(db, key, "proposal_conflict")
            else:
                return digest
        if row is not None:
            raise OperationConflict("Changed command requires a new proposal and approval")
        return digest

    @staticmethod
    def _event(db, key, event, actor=None):
        db.execute(
            "INSERT INTO operation_events(key,event,actor) VALUES (?,?,?)", (key, event, actor)
        )

    def approve(self, key, digest, actor):
        """Called by the host after authenticating and authorizing the reviewer."""
        if not actor or not actor.strip():
            raise ValueError("Reviewer identity is required")
        with self.transaction() as db:
            row = db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            if row is None or row["digest"] != digest:
                raise OperationConflict("Proposal does not match approval")
            if row["status"] == "pending":
                db.execute(
                    "UPDATE operations SET actor=?, status='approved' WHERE key=?", (actor, key)
                )
                self._event(db, key, "approved", actor)

    @staticmethod
    def _require_runnable(state):
        if state not in (ProcessState.ACTIVE, ProcessState.AWAITING_HUMAN):
            raise OperationConflict(f"Process is {state.value}")

    def execute(self, key, submit, *, lookup=None, process_id=None):
        """Claim a dispatch before calling submit(key, approved_command).

        When a process ID is supplied, a pause or termination committed before this
        claim prevents dispatch. In-flight operations can still record their receipts.
        """
        with self.transaction() as db:
            if process_id is not None:
                process = db.execute(
                    "SELECT document FROM processes WHERE pid=?", (process_id,)
                ).fetchone()
                if process is None:
                    raise KeyError(process_id)
                self._require_runnable(ProcessState(json.loads(process["document"])["state"]))
            row = db.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            if row is None or row["status"] == "pending":
                raise PermissionError("Approval required")
            if row["status"] == "done":
                return json.loads(row["receipt"])
            recovering = row["status"] == "sent"
            db.execute("UPDATE operations SET status='sent' WHERE key=?", (key,))
            self._event(db, key, "recover" if recovering else "dispatch")
        if recovering and row["mode"] != "idempotent":
            receipt = lookup(key) if row["mode"] == "lookup" and lookup else None
            if receipt is None:
                raise ReconciliationRequired(key)
        else:
            receipt = submit(key, json.loads(row["proposal"]))
        return self._finish(key, receipt)

    def reconcile(self, key, receipt, actor):
        """Record a confirmed external receipt after authorized manual verification."""
        if not actor or not actor.strip() or receipt is None:
            raise ValueError("Verified receipt and reviewer identity required")
        return self._finish(key, receipt, actor)

    def _finish(self, key, receipt, actor=None):
        with self.transaction() as db:
            row = db.execute("SELECT status,receipt FROM operations WHERE key=?", (key,)).fetchone()
            if row and row["status"] == "done":
                if json.loads(row["receipt"]) != receipt:
                    raise OperationConflict("Conflicting external receipts")
                return receipt
            if not row or row["status"] != "sent":
                raise OperationConflict("No dispatched operation")
            db.execute(
                "UPDATE operations SET status='done', receipt=? WHERE key=?",
                (json.dumps(receipt, allow_nan=False), key),
            )
            self._event(db, key, "reconciled" if actor else "completed", actor)
            return receipt
