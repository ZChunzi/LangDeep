# Customer Service Demo

This demo shows a small but realistic e-commerce support workflow using only
local mock components. It is intended as a learning entry point for LangDeep
runtime wiring.

It demonstrates:

- model registration with the built-in `mock` provider
- agent routing and multi-turn chat through `FlowOrchestrator.chat_text()`
- registered tools backed by a local mock knowledge base
- in-memory session memory
- tool execution policy with confirmation for case creation
- tool audit records and in-process metrics

Run from the repository root:

```bash
python examples/customer_service_demo/demo.py
```

The script runs a three-turn support conversation for order `LD-1001`, opens a
return case after the user confirms the action, and prints memory, audit, and
metrics summaries.

To adapt this demo for a real provider, replace `support_demo_mock_chat` with
your production model registration and keep the same agent, tool, memory, and
policy structure.

## Refund recovery and MCP order lookup

Install the development and MCP extras on Python 3.12 and run from the repository root.

```bash
python -m pip install -e ".[dev,mcp]"
python -m pytest tests/test_refund_recovery.py tests/test_mcp_stdio.py
python examples/customer_service_demo/evaluate.py --repeats 3
```

The evaluator starts an independent stdio MCP order server and uses separate SQLite
files for workflow state and the simulated payment provider. It checks order lookup,
approval followed by a crash after payment, and recovery from an MCP deadline.
Each trial gets an empty directory. Simulated approvals count as interventions.
The JSON report includes raw trials and nearest-rank P95 timings, including subprocess startup.

For a workflow integration, pass the same SQLiteProcessManager to FlowOrchestrator
and ApprovedOperationRunner. Register trusted handlers by agent name and retain the
process ID and original plan. An authorized host reads the proposal with
`store.operation(runner.operation_key(process_id, task_id))`, checks its parameters,
and passes the key, displayed digest and authenticated reviewer ID to `store.approve`.
Resubmit with the original process ID, task ID and plan version. Register
`idempotent` only when the external service enforces deduplication for the supplied key.
In lookup mode, an unknown outcome remains pending verification. An authorized operator
can record a verified receipt with `store.reconcile`. See
`test_approved_operation_via_orchestrator` for the complete invocation.

A pause or termination committed before the durable dispatch claim prevents the
payment handler from starting. A payment already claimed may finish and record
its receipt. If a manual or lookup-mode payment loses its reply, the runner
marks the task as waiting for reconciliation. The offline report checks the
order, amount, currency, approval, terminal operation state, and recovered
receipt against the independent payment ledger.
