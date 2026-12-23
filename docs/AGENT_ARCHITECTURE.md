# Agent architecture — delegated execution model

## Design goal

The orchestrator is the only component that sees the full conversation and decides what the user means. Specialist agents receive a bounded work order: a natural-language instruction, the relevant current data, explicit constraints and an expected output. They use their own model profile and function-calling tools, but cannot bypass application validation or write to storage except through TaskAgent.

This is deliberately not a collection of autonomous agents chatting with one another. That pattern is harder to debug, makes context drift likely and can create loops. The orchestrator owns the flow; specialist agents own narrow capabilities.

## Shared hand-off contract

`Application/Agents/common/contracts.py` defines `AgentTask`:

- `instruction`: what this specialist is being asked to do;
- `user_request`: original wording, for interpretation only;
- `context`: trusted input data required for this step;
- `constraints`: immutable rules for this call;
- `expected_output`: the required shape/meaning of the result.

All specialist LLM calls receive this envelope. Do not send an entire chat transcript to every agent. The orchestrator resolves references and selects the smallest relevant context before delegation.

Each specialist has its own function-calling boundary:

| Agent | Allowed function | What the function is allowed to do |
|---|---|---|
| TaskAgent | `execute_task_operation` | Execute exactly one orchestrator-approved CRUD/read/batch operation. |
| PlannerAgent | `execute_planning_operation` / `rebalance_schedule` | Run a read-only deterministic plan from the supplied snapshot. |
| ConflictAgent | `report_conflict_review` | Explain a verdict already calculated by the deterministic validator; it cannot change the verdict. |
| ExplanationAgent | `deliver_explanation` | Return a concise explanation based only on verified operation facts. |

Function calling is intentionally narrow. It is not a request for the model to invent database parameters: approved IDs, operations and constraints remain controlled by Python. The model's job is to follow the work order and select/call its one allowed function.

## Responsibilities

### OrchestratorAgent

1. Reads the latest user message, relevant dialogue history, long-term preferences and selected schedule metadata.
2. Classifies the request and identifies the required specialist workflow.
3. Resolves follow-up answers only when there is an active clarification that they actually answer.
4. Creates an execution path; it does not write JSON/SQLite itself.
5. Collects agent results and sends verified facts to ExplanationAgent.

The orchestrator must distinguish at least these operation families: create/read/update/delete, recolor, plan/rebalance, conflict check, and post-action reporting. Multi-part requests may require more than one step. Example: create an event, then read the updated schedule and report the new event count.

### TaskAgent

Owns schedule storage operations: read, create, update, move and delete. The orchestrator supplies the approved operation and the relevant instruction. TaskAgent's function-calling boundary only accepts the typed operation; its LLM cannot invent IDs, change the target schedule or alter trusted values.

Bulk changes must be atomic. For color changes, `update_events` updates only the selected ordinary event IDs in one storage write; tasks/deadlines are not eligible. The selector has explicit modes: exact title (`с названием "Учёба"`), thematic match (`связанные с учёбой`, matched against title and description), or explicit all-events scope (`все события`). If a qualifier is not understood, the operation asks for clarification; a failed selector must never degrade to the all-events mode.

### PlannerAgent

Reads a schedule snapshot and returns a candidate plan. It does not write to storage. It must preserve IDs, titles, durations and user constraints unless explicitly asked otherwise. Rebalancing uses actual daily load, not only a count of events.

### ConflictAgent

Independently validates a candidate plan against the latest known non-moving items. Its deterministic validator owns the verdict. The LLM can explain that verdict, but cannot override it.

### ExplanationAgent

Receives verified operation results and requested reporting tasks. It can turn facts into concise language, but it does not invent or recalculate facts. For a request like “create a workout and tell me how many events there will be”, the orchestrator reads the schedule before and after the write; ExplanationAgent receives both counts.

## Typical workflows

### Create an event and report the resulting count

`Orchestrator → TaskAgent(read before) → TaskAgent(create) → TaskAgent(read after) → ExplanationAgent`

If duration or day is missing, the workflow pauses with one clarification. It must not write a guessed event. A one-off event without a named weekday is not silently placed on Monday. A workout without an explicit duration asks how long it should last.

### Recolor all study-related events

`Orchestrator → TaskAgent(read events) → TaskAgent(atomic update_events) → ExplanationAgent`

The orchestrator resolves the thematic selector against actual titles/descriptions. Only selected event IDs are passed to TaskAgent. If the scope is ambiguous or matches nothing, no changes are written.

### Rebalance the schedule

`Orchestrator → TaskAgent(read via function call) → PlannerAgent(propose via function call) → ConflictAgent(validate via function call) → TaskAgent(commit via function call) → ExplanationAgent`

A conflict or stale snapshot aborts the whole write. Tasks/deadlines are not modified by an event-only rebalance.

## Reliability rules

- LLMs interpret and select tools; deterministic code validates schemas, permissions, IDs, dates, time ranges, conflicts and atomic writes.
- Specialist LLM failures may fall back to deterministic code only when the operation is fully specified and safe.
- An Orchestrator LLM connection failure before delegation is retryable. Authentication/configuration failures are not.
- The UI displays “Отправить запрос повторно” only for a server-classified transient LLM connection failure. The retry endpoint verifies that the latest user turn is the failed command and reuses it without adding a duplicate user message.
- If a retry HTTP response itself is lost, the UI does not blindly submit the operation a second time; the result may already have been committed.
- Every mutating operation must have either idempotent semantics or an expected-state check. Never claim success based only on a model response.

## Why not pass only plain text?

A plain-text instruction is useful and should be part of every hand-off. But text alone is not a safe interface: an agent may not know which schedule is active, which event IDs are valid, whether it may update tasks, or which facts are trusted. The correct unit is text **plus** scoped data **plus** constraints **plus** the allowed functions. This keeps the natural-language UX while making tool execution testable.

## Future extension rule

When adding an operation, add it to the typed intent/operation schema, the owning agent's tool schema, the orchestrator route and tests. Do not add a new agent for a capability that fits an existing role. Keep the existing agent directories and their model settings isolated.

### Create and update a deadline task

- If a create-deadline request specifies a date and colour but no title, ask for the title; do not turn the colour phrase into the title.
- Store a date-only deadline without an invented time. The weekly UI places that marker near the end of the due date to mean "due by the end of this day"; this is a visual convention, not a stored 23:xx time.
- Persist the created task ID in the schedule-mutation episode. A follow-up such as "передвинь его на 17:00 и измени название ..." resolves the pronoun against the latest relevant task mutation and updates that task through TaskAgent.
- Event references and task references are separate. A failed task lookup must not silently target an ordinary event, and a newer mutation of another object forms a reference boundary.
