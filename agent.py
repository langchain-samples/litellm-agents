"""
Simple ReAct Agent using LangGraph + LiteLLM

A basic implementation of the ReAct pattern without multiagent complexity.
Uses LiteLLM for model calls, supporting any LLM provider.
"""
import os
import asyncio
import warnings
from typing import Literal
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
import litellm

# Import utilities
from litellm_wrapper import wrap_litellm
from utils import convert_langchain_to_litellm_messages, convert_litellm_to_langchain_message

load_dotenv()

# Wrap LiteLLM for automatic LangSmith tracing
wrap_litellm(name="LiteLLM")

# Configuration
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))


# Define some simple tools
@tool
def get_weather(location: str) -> str:
    """Get the current weather for a given location.

    Args:
        location: The city or location to get weather for
    """
    # Mock weather data
    weather_data = {
        "san francisco": "Sunny, 68°F",
        "new york": "Cloudy, 55°F",
        "london": "Rainy, 52°F",
        "tokyo": "Clear, 72°F",
    }
    location_lower = location.lower()
    return weather_data.get(location_lower, f"Weather data not available for {location}")


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression.

    Args:
        expression: A mathematical expression to evaluate (e.g., "2 + 2", "10 * 5")
    """
    try:
        # Safe evaluation of simple math expressions
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"


class AgentState(MessagesState):
    """State for the ReAct agent"""
    pass


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """Determine whether to continue with tools or end."""
    messages = state["messages"]
    last_message = messages[-1]

    # If there are tool calls, continue to tools node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # Otherwise, end
    return END


async def agent_node(state: AgentState):
    """Agent node that uses LiteLLM to decide which tools to call."""
    import langsmith as ls

    messages = state["messages"]

    # Add custom metadata to current trace
    run_tree = ls.get_current_run_tree()
    if run_tree:
        run_tree.metadata["message_count"] = len(messages)
        run_tree.metadata["model"] = LLM_MODEL
        run_tree.metadata["temperature"] = LLM_TEMPERATURE

    # Convert tools to OpenAI format for LiteLLM
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.args_schema.model_json_schema() if tool.args_schema else {}
            }
        }
        for tool in [get_weather, calculate]
    ]

    # Convert LangChain messages to LiteLLM format
    litellm_messages = convert_langchain_to_litellm_messages(messages)

    # Call LiteLLM (automatically traced via wrap_litellm)
    response = await litellm.acompletion(
        model=LLM_MODEL,
        messages=litellm_messages,
        tools=tools_schema,
        temperature=LLM_TEMPERATURE,
    )

    # Convert response back to LangChain format
    response_message = response.choices[0].message
    ai_message = convert_litellm_to_langchain_message(response_message)

    # Add custom metrics after response
    if run_tree:
        run_tree.metadata["response_finish_reason"] = response.choices[0].finish_reason
        run_tree.metadata["has_tool_calls"] = bool(hasattr(response_message, 'tool_calls') and response_message.tool_calls)
        if hasattr(response, 'usage'):
            run_tree.metadata["prompt_tokens"] = response.usage.prompt_tokens
            run_tree.metadata["completion_tokens"] = response.usage.completion_tokens
            run_tree.metadata["total_tokens"] = response.usage.total_tokens

    return {"messages": [ai_message]}


def create_react_agent():
    """Create and compile the ReAct agent workflow."""

    # Define available tools
    tools = [get_weather, calculate]

    # Build the workflow
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    # Add edges
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END}
    )
    workflow.add_edge("tools", "agent")

    # Compile and return
    return workflow.compile()


async def run_agent(query: str):
    """Run the ReAct agent with a given query."""

    print(f"\n{'='*60}")
    print(f"Simple ReAct Agent with LiteLLM")
    print(f"Model: {LLM_MODEL}")
    print(f"Query: {query}")
    print(f"{'='*60}\n")

    # System prompt
    system_prompt = """You are a helpful AI assistant with access to tools.

Available tools:
- get_weather: Get current weather for a location
- calculate: Evaluate mathematical expressions

Use these tools to answer user questions. Think step by step and use tools when needed."""

    # Create agent
    agent = create_react_agent()

    # Run the agent
    result = await agent.ainvoke({
        "messages": [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
    })

    print(f"\n{'='*60}")
    print("Agent Response:")
    print(f"{'='*60}\n")

    # Extract final response
    final_response = result["messages"][-1].content
    print(final_response)

    return result


async def main():
    """Main entry point with example queries."""

    # Example 1: Simple weather query
    await run_agent("What's the weather like in San Francisco?")

    print("\n" + "="*60 + "\n")

    # Example 2: Math calculation
    await run_agent("What is 15 multiplied by 23?")

    print("\n" + "="*60 + "\n")

    # Example 3: Multiple tool use
    await run_agent("What's the weather in Tokyo and what is 100 divided by 5?")


if __name__ == "__main__":
    asyncio.run(main())
