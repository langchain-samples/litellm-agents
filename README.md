# Simple ReAct Agent with LangGraph + LiteLLM

A straightforward implementation of the ReAct (Reasoning + Acting) pattern using LangGraph and LiteLLM.

## Overview

This is a simplified version of a LangGraph agent that:
- Uses **LiteLLM** for unified access to any LLM provider (OpenAI, Anthropic, Gemini, etc.)
- Implements the **ReAct pattern** for reasoning and tool use
- Includes basic example tools (weather, calculator, knowledge search)
- No multiagent complexity - just a clean, single-agent implementation

## Features

- **Universal LLM Support**: Use any LLM through LiteLLM's unified interface
- **LangSmith Tracing**: Custom `wrap_litellm()` wrapper for automatic tracing (similar to `wrap_openai()`)
- **Tool Integration**: Easy-to-understand tool definition and execution
- **State Management**: Uses LangGraph's MessagesState for conversation tracking
- **Async Support**: Built with async/await for better performance

## Installation

1. Install dependencies:
```bash
uv sync
```

2. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys and preferred model
```

## Configuration

Edit `.env` to configure:
- `LLM_MODEL`: Any model supported by LiteLLM (e.g., `gpt-4o-mini`, `claude-3-5-sonnet-20241022`, `gemini/gemini-pro`)
- `LLM_TEMPERATURE`: Temperature for response generation (0-1)
- API keys for your chosen provider

## Usage

Run the example script:
```bash
python agent.py
```

The script includes several example queries demonstrating:
- Single tool usage (weather lookup)
- Mathematical calculations
- Knowledge base searches
- Multiple tool usage in one query

## Architecture

The agent follows the ReAct pattern:

1. **Agent Node**: Uses LiteLLM to decide which tools to call
2. **Tool Node**: Executes the selected tools
3. **Conditional Logic**: Routes between agent/tools/end based on the agent's decisions

### Workflow Graph

```
START → agent → [should_continue?]
                ↓              ↓
              tools          END
                ↓
              agent (loop)
```

## Adding Your Own Tools

Tools are defined using LangChain's `@tool` decorator:

```python
from langchain_core.tools import tool

@tool
def my_custom_tool(param: str) -> str:
    \"\"\"Description of what the tool does.

    Args:
        param: Description of the parameter
    \"\"\"
    # Your implementation here
    return "result"
```

Then add the tool to the tools list in `create_react_agent()`:

```python
tools = [get_weather, calculate, search_knowledge, my_custom_tool]
```

## LiteLLM Wrapper for LangSmith

This project includes a custom `wrap_litellm()` function that follows the same pattern as LangSmith's built-in wrappers like `wrap_openai()`.

### Usage

```python
from litellm_wrapper import wrap_litellm
import litellm

# Wrap LiteLLM for automatic tracing
wrap_litellm(name="LiteLLM")

# All litellm calls are now automatically traced
response = await litellm.acompletion(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}]
)
```

### Features

- Automatically traces all `litellm.completion()` and `litellm.acompletion()` calls
- Appears in LangSmith with `run_type="llm"`
- Captures model, temperature, and other metadata
- Can be unwrapped with `unwrap_litellm()`

### API

```python
wrap_litellm(
    *,
    name: str = "LiteLLM",
    tracing_extra: Optional[dict] = None
) -> None
```

## Comparison to Multiagent Version

This simple version removes:
- MCP (Model Context Protocol) integration
- OpenTelemetry tracing
- Multiple specialized agents
- Complex tool interceptors

It focuses on the core ReAct pattern with LiteLLM integration, plus a reusable LangSmith wrapper.

## License

This is example code for demonstration purposes.
