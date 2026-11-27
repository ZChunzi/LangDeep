import sys
from pathlib import Path

import pytest

from langdeep.core.audit import InMemoryAuditSink
from langdeep.core.protocols import ProtocolRequest
from langdeep.core.protocols.mcp_stdio import MCPStdioAdapter

pytest.importorskip("mcp")
SERVER = Path(__file__).resolve().parents[1] / "examples/customer_service_demo/mcp_orders.py"


async def test_order_lookup():
    audit = InMemoryAuditSink()
    client = MCPStdioAdapter(
        "orders",
        sys.executable,
        [str(SERVER)],
        audit_sink=audit,
        authorize=lambda req: req.request_id == "run-1",
    )

    async def call(op, payload, request_id="run-1"):
        return await client.ainvoke(
            ProtocolRequest(operation=op, payload=payload, request_id=request_id)
        )

    listing = await call("tools/list", {})
    assert "lookup_order" in listing.payload["tools"]
    params = {"name": "lookup_order", "arguments": {"order_id": "demo-42"}}
    assert (await call("tools/call", params, "blocked")).status_code == 403
    result = await call("tools/call", params)
    assert result.payload["structuredContent"]["amount_cents"] == 1250
    assert (await call("tools/call", {"name": "lookup_order"})).status_code == 400
    client.timeout = 0.01
    assert (await call("tools/list", {})).status_code == 504
    assert [e.outcome for e in audit.list_events()] == ["ok", "denied", "ok", "failed", "timeout"]


async def test_local_policy_blocks_before_starting_server():
    from langdeep.core.registry.tool_registry import ToolMetadata

    sink = InMemoryAuditSink()
    client = MCPStdioAdapter(
        "orders",
        "nonexistent-command",
        [],
        authorize=lambda _: True,
        audit_sink=sink,
        tool_metadata={"refund": ToolMetadata("refund", "refund", requires_confirmation=True)},
    )
    request = ProtocolRequest(
        operation="tools/call", payload={"name": "refund", "arguments": {"token": "private"}}
    )
    assert (await client.ainvoke(request)).status_code == 403
    assert "private" not in str(sink.list_events())


async def test_missing_tool_and_remote_tool_failure():
    async def allow(req):
        return req.request_id == "allowed"

    client = MCPStdioAdapter(
        "orders", sys.executable, [str(SERVER)], authorize=allow, audit_sink=InMemoryAuditSink()
    )
    req = ProtocolRequest(operation="tools/call", request_id="allowed", payload={"name": "missing"})
    assert (await client.ainvoke(req)).status_code == 404
    req.payload.update(name="lookup_order", arguments={"order_id": "unknown"})
    assert not (await client.ainvoke(req)).ok


async def test_timeout_reaps_stdio_child(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("POSIX process-liveness probe")
    ready = tmp_path / "pid"
    script = "import os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
    client = MCPStdioAdapter(
        "slow",
        sys.executable,
        ["-c", script, str(ready)],
        timeout=1,
        authorize=lambda _: True,
        audit_sink=InMemoryAuditSink(),
    )
    assert (await client.ainvoke(ProtocolRequest(operation="tools/list"))).status_code == 504
    with pytest.raises(ProcessLookupError):
        os.kill(int(ready.read_text()), 0)
