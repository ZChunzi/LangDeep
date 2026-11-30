"""Optional MCP stdio adapter for locally configured, trusted server commands."""

import asyncio
import inspect
from copy import deepcopy

from ..audit import AuditEvent
from ..errors import ToolPolicyError
from ..tools.policy import ToolExecutionPolicy
from .models import ProtocolAdapter, ProtocolResponse, make_mcp_endpoint


class MCPStdioAdapter(ProtocolAdapter):
    """Start an isolated stdio session per request; authorize is supplied by the host."""

    def __init__(
        self,
        name,
        command,
        args,
        *,
        authorize,
        audit_sink,
        timeout=15,
        tool_policy=None,
        tool_metadata=None,
    ):
        super().__init__(make_mcp_endpoint(name, capabilities=["tools/list", "tools/call"]))
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.command = command
        self.args = tuple(args)
        self.authorize = authorize
        self.audit_sink = audit_sink
        self.timeout = timeout
        self.tool_policy = tool_policy or ToolExecutionPolicy()
        self.tool_metadata = dict(tool_metadata or {})

    def invoke(self, request):
        return asyncio.run(self.ainvoke(request))

    async def ainvoke(self, request):
        # Policy, transport, and audit must refer to the same invocation even when
        # a caller reuses its request object while authorization or I/O is pending.
        request = deepcopy(request)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout
        outcome = "failed"
        tool = request.payload.get("name") if request.operation == "tools/call" else None
        try:
            allowed = self.can_handle(request) and self.authorize(request)
            if inspect.isawaitable(allowed):
                allowed = await asyncio.wait_for(allowed, timeout=deadline - loop.time())
            if allowed is not True:
                outcome = "denied"
                return ProtocolResponse.failure("Access denied", status_code=403)
            if isinstance(tool, str):
                self.tool_policy.validate(
                    tool, self.tool_metadata.get(tool), request.payload.get("arguments", {})
                )
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError()
            exchange = asyncio.create_task(self._exchange(request))
            try:
                done, _ = await asyncio.wait({exchange}, timeout=remaining)
                if not done:
                    raise asyncio.TimeoutError()
                response = exchange.result()
            finally:
                if not exchange.done():
                    exchange.cancel()
                    await asyncio.gather(exchange, return_exceptions=True)
            outcome = "ok" if response.ok else "failed"
            return response
        except ToolPolicyError:
            outcome = "denied"
            return ProtocolResponse.failure("Tool policy denied the request", status_code=403)
        except asyncio.TimeoutError:
            outcome = "timeout"
            return ProtocolResponse.failure("MCP deadline exceeded", status_code=504)
        finally:
            self.audit_sink.record(
                AuditEvent(
                    event_type="mcp.request",
                    outcome=outcome,
                    request_id=request.request_id or "",
                    tenant_id=request.tenant_id,
                    attributes={
                        "server": self.name,
                        "operation": request.operation,
                        "tool": tool if isinstance(tool, str) else None,
                    },
                )
            )

    async def _exchange(self, request):
        from jsonschema.validators import validator_for
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from referencing import Registry

        params = StdioServerParameters(command=self.command, args=list(self.args))
        async with stdio_client(params) as channels, ClientSession(*channels) as session:
            await session.initialize()
            tools = {}
            cursor = None
            while True:
                page = await session.list_tools(cursor=cursor)
                tools.update((tool.name, tool.inputSchema) for tool in page.tools)
                cursor = page.nextCursor
                if not cursor:
                    break
            if request.operation == "tools/list":
                return ProtocolResponse.success({"tools": tools})
            name = request.payload.get("name")
            if not isinstance(name, str) or name not in tools:
                return ProtocolResponse.failure("Unknown tool", status_code=404)
            args = request.payload.get("arguments", {})
            schema = tools[name]
            validator = validator_for(schema)(schema, registry=Registry())
            if not isinstance(args, dict) or not validator.is_valid(args):
                return ProtocolResponse.failure("Invalid tool arguments", status_code=400)
            result = await session.call_tool(name, args)
            if result.isError:
                return ProtocolResponse.failure("Remote tool reported an error")
            return ProtocolResponse.success(result.model_dump(mode="json", by_alias=True))
