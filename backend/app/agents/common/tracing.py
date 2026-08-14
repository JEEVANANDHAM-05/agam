"""
Langfuse Tracing Integration for Agam 2.0 Agents.

Provides `@traced_node` decorator to record agent step inputs, outputs, latencies,
and retry state transitions into Langfuse observability tool.
"""

import os
import time
import functools
import logging
from typing import Callable, Any

logger = logging.getLogger("agam.agents.tracing")

# Global Langfuse client reference
_langfuse_client = None


def get_langfuse_client():
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client

    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")

    if not public_key or not secret_key:
        logger.debug("Langfuse credentials not set in environment. Tracing running in passive mode.")
        return None

    try:
        from langfuse import Langfuse
        _langfuse_client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host
        )
        return _langfuse_client
    except Exception as e:
        logger.warning(f"Failed to initialize Langfuse client: {e}")
        return None


def traced_node(node_name: str):
    """
    Decorator wrapping LangGraph node functions to log step execution, latency,
    input context, and return state into Langfuse tracing system.
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(state: Any, *args, **kwargs):
            start_time = time.time()
            client = get_langfuse_client()

            trace_id = None
            if isinstance(state, dict):
                trace_id = state.get("trace_id") or state.get("document_id") or state.get("property_id")

            logger.info(f"[NODE START] {node_name} | Target ID: {trace_id}")

            span = None
            if client and trace_id:
                try:
                    span = client.span(
                        name=node_name,
                        trace_id=str(trace_id),
                        input={"state_summary": str(state)[:500]}
                    )
                except Exception as ex:
                    logger.debug(f"Langfuse span creation error: {ex}")

            try:
                result = func(state, *args, **kwargs)
                elapsed = time.time() - start_time
                logger.info(f"[NODE END] {node_name} completed in {elapsed:.2f}s")

                if client and span:
                    try:
                        span.end(output={"result_summary": str(result)[:500]}, latency=elapsed)
                    except Exception:
                        pass

                return result
            except Exception as err:
                elapsed = time.time() - start_time
                logger.error(f"[NODE ERROR] {node_name} failed after {elapsed:.2f}s: {err}")

                if client and span:
                    try:
                        span.end(output={"error": str(err)}, level="ERROR")
                    except Exception:
                        pass
                raise err

        return wrapper
    return decorator
