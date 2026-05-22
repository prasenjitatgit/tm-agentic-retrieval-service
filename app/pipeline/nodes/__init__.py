"""LangGraph node implementations.

Every node is a pure function ``state -> dict`` (or ``state -> partial dict``)
that LangGraph merges into the global ``PipelineState``. Nodes do not raise
exceptions out into LangGraph: caught failures are recorded onto the state
so the centralized ``retry_handler`` can decide what to do next.
"""
