"""
Demonstrate Configurable Sampling Rates with LangSmith

This script shows how to use different sampling rates for different operations
using the tracing_context context manager.

Usage:
    python sampling.py
"""
import asyncio
from dotenv import load_dotenv
from langsmith import Client, tracing_context
from langchain_core.messages import SystemMessage, HumanMessage

# Import the agent creation function
from agent import create_react_agent

load_dotenv()


async def run_with_sampling():
    """Demonstrate different sampling rates for the same agent."""

    print("="*60)
    print("Configurable Sampling Rate Demo")
    print("="*60)
    print()

    # Create clients with different sampling rates
    client_100 = Client(tracing_sampling_rate=1.0)    # 100% - always trace
    client_50 = Client(tracing_sampling_rate=0.5)     # 50% - trace half
    client_25 = Client(tracing_sampling_rate=0.25)    # 25% - trace quarter
    client_no_trace = Client(tracing_sampling_rate=0.0)  # 0% - never trace

    # Create the agent
    agent = create_react_agent()

    # System prompt
    system_prompt = """You are a helpful AI assistant with access to tools.

Available tools:
- get_weather: Get current weather for a location
- calculate: Evaluate mathematical expressions

Use these tools to answer user questions. Think step by step and use tools when needed."""

    # Test 1: 100% sampling (always traced)
    print("Test 1: Running with 100% sampling rate (always traced)")
    print("-" * 60)
    with tracing_context(client=client_100):
        result = await agent.ainvoke({
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content="What's the weather in San Francisco?")
            ]
        })
        print(f"Query: What's the weather in San Francisco?")
        print(f"Result: {result['messages'][-1].content}")
        print("✓ This run will appear in LangSmith\n")

    # Test 2: 50% sampling (50% chance of being traced)
    print("Test 2: Running with 50% sampling rate (50% chance)")
    print("-" * 60)
    with tracing_context(client=client_50):
        result = await agent.ainvoke({
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content="What is 15 multiplied by 23?")
            ]
        })
        print(f"Query: What is 15 multiplied by 23?")
        print(f"Result: {result['messages'][-1].content}")
        print("? This run has 50% chance of appearing in LangSmith\n")

    # Test 3: 25% sampling (25% chance of being traced)
    print("Test 3: Running with 25% sampling rate (25% chance)")
    print("-" * 60)
    with tracing_context(client=client_25):
        result = await agent.ainvoke({
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content="What's the weather in Tokyo?")
            ]
        })
        print(f"Query: What's the weather in Tokyo?")
        print(f"Result: {result['messages'][-1].content}")
        print("? This run has 25% chance of appearing in LangSmith\n")

    # Test 4: 0% sampling (never traced)
    print("Test 4: Running with 0% sampling rate (never traced)")
    print("-" * 60)
    with tracing_context(client=client_no_trace):
        result = await agent.ainvoke({
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content="What is 100 divided by 5?")
            ]
        })
        print(f"Query: What is 100 divided by 5?")
        print(f"Result: {result['messages'][-1].content}")
        print("✗ This run will NOT appear in LangSmith\n")


    print("="*60)
    print("Summary")
    print("="*60)
    print("• 100% sampling: Always traces (good for development)")
    print("• 50% sampling: Traces half the runs (balanced)")
    print("• 25% sampling: Traces quarter of runs (high-volume production)")
    print("• 0% sampling: Never traces (when tracing is not needed)")
    print()
    print("Check your LangSmith dashboard to see which runs were traced!")
    print("https://smith.langchain.com/")


if __name__ == "__main__":
    asyncio.run(run_with_sampling())
