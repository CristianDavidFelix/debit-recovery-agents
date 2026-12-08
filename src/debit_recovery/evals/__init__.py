"""Offline evaluation of the assistant and the post-call pipeline.

Each suite runs the project's real code (router node, policy chain, full graph,
post-call graph) on hand-labelled cases and compares with the expected result.
Run: ``uv run python scripts/run_evals.py``. Numbers from the demo model only show
that the harness works; quality numbers come from runs with a real model.
"""
