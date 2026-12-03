# ADR 0001: Parameterized query tools instead of text-to-SQL

- **Status:** Accepted
- **Date:** 2026-12-03

## Context

The data agent answers questions about members, failed debits and collection calls stored
in SQLite. Two common designs exist:

1. **Text-to-SQL:** give the LLM the schema and let it write SQL for each question.
2. **Predefined tools:** expose a small set of functions with fixed, parameterized SQL
   (`get_member_status`, `get_failed_debits`, `get_last_call_outcome`); the LLM only
   chooses a tool and fills in validated arguments.

The data contains personal and financial information, and users include members
chatting with the system, i.e. untrusted input.

## Decision

Use predefined tools with parameterized SQL. Specifically:

- every value reaches SQLite as a `?` parameter, never via string formatting;
- tool arguments are validated with Pydantic (`member_id` must match `^M\d{4}$`,
  `months` must be 1-12) before any SQL runs; invalid arguments return an error
  message to the model instead of raising;
- tools open the database **read-only** (`mode=ro`), so even a bug cannot write;
- tools return only the fields an agent needs: no national ID, no phone, and only
  the last 4 digits of the account (data minimization).

## Consequences

**Benefits**

- **Security:** no SQL injection surface, through either user input or prompt injection
  ("ignore previous instructions and `SELECT * FROM members`").
- **Privacy:** the model cannot query columns we did not expose.
- **Predictability:** the same question always runs the same SQL, so results are
  reproducible, easy to test, and easy to evaluate ("did it pick the right tool?").
- **Performance and cost:** queries are reviewed and indexed; no tokens are spent
  sending the schema or generating SQL.

**Costs**

- Questions outside the tool set ("which cooperative has the most delinquent members?")
  cannot be answered until a new tool is added. Coverage grows by writing code.
- More upfront work per question type.

## When text-to-SQL would be the better choice

- Internal analytics for trusted staff, where open-ended questions matter more than
  a fixed set of intents.
- With guardrails: a read-only replica, a restricted database user, views that hide
  PII columns, an allowlist of tables, query timeouts and row limits, and ideally
  SQL validation (parse the query, reject anything that is not a single `SELECT`).

A hybrid is also possible: predefined tools for member-facing flows and a separate,
guarded text-to-SQL agent for an internal analytics dashboard.
