"""
LiteLLM Wrapper for LangSmith Tracing

Provides a wrap_litellm() function similar to LangSmith's wrap_openai()
that automatically traces all LiteLLM completion calls.

Usage:
    from litellm_wrapper import wrap_litellm
    import litellm

    wrap_litellm()

    # Now all litellm.completion() and litellm.acompletion() calls are traced
    response = await litellm.acompletion(model="gpt-4o-mini", messages=[...])
"""
import functools
import litellm
from typing import Optional, Any
from langsmith import traceable
from langsmith.run_trees import RunTree


_original_completion = None
_original_acompletion = None
_is_wrapped = False


def wrap_litellm(
    *,
    name: str = "LiteLLM",
    tracing_extra: Optional[dict] = None
) -> None:
    """Wrap LiteLLM to automatically trace completion calls to LangSmith.

    This function patches litellm.completion() and litellm.acompletion() to add
    automatic tracing similar to LangSmith's wrap_openai().

    Args:
        name: The name to use for traced runs (default: "LiteLLM")
        tracing_extra: Additional metadata to include in traces

    Example:
        >>> from litellm_wrapper import wrap_litellm
        >>> import litellm
        >>>
        >>> wrap_litellm()
        >>>
        >>> # All calls are now traced
        >>> response = await litellm.acompletion(
        ...     model="gpt-4o-mini",
        ...     messages=[{"role": "user", "content": "Hello"}]
        ... )
    """
    global _original_completion, _original_acompletion, _is_wrapped

    if _is_wrapped:
        return  # Already wrapped

    # Store original functions
    _original_completion = litellm.completion
    _original_acompletion = litellm.acompletion

    @traceable(run_type="llm", name=name)
    def traced_completion(*args, **kwargs):
        """Traced wrapper for litellm.completion"""
        # Extract metadata for tracing
        model = kwargs.get("model", args[0] if args else "unknown")

        # Add metadata to the trace
        metadata = {
            "model": model,
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens"),
            **(tracing_extra or {})
        }

        # Call original function
        result = _original_completion(*args, **kwargs)
        return result

    @traceable(run_type="llm", name=name)
    async def traced_acompletion(*args, **kwargs):
        """Traced wrapper for litellm.acompletion"""
        # Extract metadata for tracing
        model = kwargs.get("model", args[0] if args else "unknown")

        # Add metadata to the trace
        metadata = {
            "model": model,
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens"),
            **(tracing_extra or {})
        }

        # Call original function
        result = await _original_acompletion(*args, **kwargs)
        return result

    # Replace with wrapped versions
    litellm.completion = traced_completion
    litellm.acompletion = traced_acompletion

    _is_wrapped = True


def unwrap_litellm() -> None:
    """Restore original LiteLLM functions, removing tracing.

    This is useful for cleanup or testing purposes.
    """
    global _original_completion, _original_acompletion, _is_wrapped

    if not _is_wrapped:
        return  # Not wrapped

    if _original_completion:
        litellm.completion = _original_completion
    if _original_acompletion:
        litellm.acompletion = _original_acompletion

    _is_wrapped = False


def is_wrapped() -> bool:
    """Check if LiteLLM is currently wrapped for tracing.

    Returns:
        True if wrapped, False otherwise
    """
    return _is_wrapped
