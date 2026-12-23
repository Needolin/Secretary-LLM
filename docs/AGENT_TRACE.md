# Agent execution trace

`logs/agent_trace.jsonl` contains one JSON object per line. Each request receives its own `trace_id`, allowing records to be grouped even when many chats use the application.

## What is recorded

- Request boundary, command, chat ID, schedule ID, retry flag.
- Loaded context sizes and pending structured action.
- Orchestrator route and resolved object IDs.
- Agent input/work order (unless `SECRETARY_TRACE_PROMPTS=0`).
- Function Calling tool name, raw arguments, Pydantic-validated arguments, tool result summary and duration.
- Deterministic fallback reasons, exception types/messages and traceback.
- Before/after event move proposals and conflict validation outcomes.

This is an operational trace, not a chain-of-thought log. Hidden internal model reasoning is not recorded. The trace is intended to answer: which route was selected, what input was sent to each agent, what function the model requested, which arguments passed validation, what operation ran, and where an error/fallback occurred.

## Configuration

```dotenv
SECRETARY_AGENT_TRACE=1
SECRETARY_TRACE_FILE=logs/agent_trace.jsonl
SECRETARY_TRACE_PROMPTS=1
```

Set `SECRETARY_AGENT_TRACE=0` to disable tracing. Set `SECRETARY_TRACE_PROMPTS=0` to omit the full work-order payload while retaining route, fingerprint, validated tool arguments, results and errors.

Sensitive-key names such as `api_key`, `api-key`, `secret`, `password`, `authorization`, `access_token`, `refresh_token`, and `token` are redacted recursively. Nevertheless, schedule names and user messages can be personal; inspect a log before sharing it.

## Useful event names

| Event | Meaning |
|---|---|
| `request.started` / `request.finished` | Start/end of a traced request |
| `request.context_loaded` | Context/memory snapshot metadata |
| `orchestrator.command_received` | Normalized command received by OrchestratorAgent |
| `orchestrator.route_selected` | Chosen workflow |
| `orchestrator.entity_resolved` | Resolved event/task identity |
| `orchestrator.clarification_required` | Why a follow-up is required |
| `agent.input_received` / `agent.work_order` | Input delivered to a specialist |
| `agent.tool_call.received` | Tool/function selected by the model |
| `agent.tool_call.validated` | Arguments accepted by the schema |
| `agent.tool_call.completed` | Tool result summary and duration |
| `agent.llm_fallback` | Specialist switched to deterministic behavior |
| `agent.operation.failed` | Deterministic operation failed |

A quick PowerShell viewer:

```powershell
Get-Content .\logs\agent_trace.jsonl -Wait
```
