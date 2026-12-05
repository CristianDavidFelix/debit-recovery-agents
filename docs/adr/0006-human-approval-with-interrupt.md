# ADR 0006: Human approval of actions with `interrupt()`, re-validation and an audit log

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

The assistant can schedule debit retries and create payment agreements: actions with
consequences for members' money. Policies POL-COB-001 and POL-COB-002 require a person
to approve every one (a supervisor above certain amounts) and the approver, date and
reason to be recorded. A request may wait minutes or hours for a reviewer, across
process restarts, and the data can change in the meantime.

Options considered for the approval step:

1. **Confirm in the chat** ("¿confirmas? sí/no"): the model reads the answer. A model
   decides whether a human approved, and any message containing "sí" could trigger it.
2. **Separate approval queue** outside the graph (a table polled by a worker): works,
   but the conversation and the action drift apart, and resuming the dialogue after
   the decision needs custom plumbing.
3. **LangGraph `interrupt()` + `Command(resume=...)`** with a persistent checkpointer:
   the graph itself pauses at a known node, its state is saved, and a typed decision
   resumes it exactly there.

## Decision

Use option 3, with these rules:

- **The model proposes, code decides.** The model only picks the action and member.
  `prepare_action` computes the concrete plan (debit, date, amounts) and checks the
  policies. Violations end the turn with an explanation: nobody is asked to approve
  what the policy forbids.
- **Planning and pausing are separate nodes.** LangGraph re-runs the interrupted node
  from the start on resume, so `human_review` contains no logic with effects before
  `interrupt()`: the stored plan is what the reviewer saw and what gets approved.
- **Typed decision.** The resume value must validate as `ReviewDecision`
  (`approve`/`reject`, reviewer, role, reason). An invalid answer re-asks; it is not
  an approval. Supervisor-only plans refuse an operator's approval.
- **Execute only what was approved.** The tool runs only with an approval for its own
  `tool_call_id`, and `execute_plan` re-plans inside `BEGIN IMMEDIATE`, writing only
  if the fresh plan equals the approved one (closes the time-of-check/time-of-use gap).
- **Audit everything, append-only.** `action_audit` records requested, blocked,
  approved, rejected, executed and execution_blocked events. Triggers reject UPDATE
  and DELETE. The "executed" record is committed in the same transaction as the action.
- **Persistent checkpoints.** `SqliteSaver` (`langgraph-checkpoint-sqlite`) stores
  conversations in `data/checkpoints.db`, separate from the business database, so a
  pending approval survives restarts and reseeding the demo data keeps conversations.
- **One service for every client.** `AssistantService` (ask, review, pending reviews)
  refuses new messages on a thread that waits for a review, so requests are never
  silently abandoned. The CLI uses it now; the API and UI will too.

## Consequences

- Approval is a deterministic step outside the model; an LLM can never approve itself.
- Every action leaves a complete, tamper-resistant trail that answers "who approved
  what, when and why" and "what is waiting right now".
- A thread with a pending approval is blocked for chat until someone decides. That is
  intended for this domain; a production UI would show the pending card prominently.
- SQLite checkpoints suit a single-node deployment. Several API replicas would need
  a shared checkpointer (for example `langgraph-checkpoint-postgres`); the swap happens
  in `bootstrap.py` only.
- The audit log lives in the business database so the action and its record share a
  transaction. Retention (5 years in POL-COB-004) and export are not implemented.
