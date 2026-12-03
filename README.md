# Debit Recovery Agents

> Work in progress. LangGraph multi-agent system for failed-debit recovery at a fictional
> credit union: data tools, policy RAG with citations, human-in-the-loop approvals and
> post-call transcript analysis. All data is synthetic.

## Development setup (Windows / PowerShell)

```powershell
uv sync                                  # create .venv and install locked dependencies
uv run pre-commit install                # run ruff + secret scan on every commit
uv run python scripts/seed_db.py         # build the synthetic SQLite database
uv run pytest                            # tests + coverage
```

Other checks: `uv run ruff check .`, `uv run ruff format .`, `uv run mypy`.

## Ask the assistant (demo mode, no API key)

```powershell
Copy-Item .env.example .env                 # DEMO_MODE=true by default
uv run python scripts/ask.py "¿Cuál es el estado del socio M0001?"
uv run python scripts/ask.py --mermaid      # graph diagram
```

The script prints every graph step (router decision, tool calls, results) and the answer.

## Synthetic data

`scripts/seed_db.py` creates `data/debit_recovery.db` with a fixed seed (42): three invented
cooperatives, 60 members, six months of monthly debits, collection calls and payment
agreements. Names come from Faker; national IDs start with `99` (not a valid province code)
and phones with `0900`, so no record can match a real person.
