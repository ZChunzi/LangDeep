# Orchestrator

`FlowOrchestrator` is the main runtime entry point.

## Core Methods

- `invoke()`
- `ainvoke()`
- `astream()`
- `chat()`
- `chat_text()`
- `invoke_messages()`
- `invoke_state()`
- `health()`
- `get_metrics()`

## Inputs

`invoke()` accepts a string, one LangChain message, a sequence of messages, a
state dict with `messages`, or wrapper dicts with `input`, `user_input`, or
`content`.

## Multi-Turn Chat

Use `chat()` or `chat_text()` with a registered memory backend and stable
`session_id`.

```python
text = orchestrator.chat_text("Continue the case", session_id="case-123")
```

## Workflow checkpoints

The default orchestrator enables LangGraph's in-memory checkpointer. To keep and
inspect a workflow across calls, pass a stable `thread_id` in the invocation
context. Use an identifier scoped to the workflow and its owner. Synchronous,
asynchronous and streaming calls use the same checkpoint format.

```python
context = {"thread_id": "tenant-a:case-123"}
result = orchestrator.invoke("Start the review", context=context)
snapshot = orchestrator.graph.get_state({"configurable": context})
```

Without a thread ID each call runs in isolation. The built-in saver releases
anonymous threads after use when its LangGraph version supports thread deletion.
With a supplied saver, LangDeep retains the checkpoints and returns the generated
thread ID in the final state's `task_context`. For streaming, supply the ID before
starting to make it available to the host. Use `session_id` for the separate chat
memory backend.
