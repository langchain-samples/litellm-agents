"""
Annotate Recent Traces with Feedback

This script retrieves the most recent traces from LangSmith and adds
random helpfulness feedback scores (0-1) to demonstrate feedback capabilities.

Usage:
    python annotate.py
"""
import random
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()


def annotate_recent_traces(num_traces: int = 3):
    """Annotate the most recent traces with random helpfulness scores.

    Args:
        num_traces: Number of recent traces to annotate (default: 3)
    """
    # Initialize LangSmith client
    client = Client()

    print(f"Fetching {num_traces} most recent traces from LangSmith...")
    print("="*60)

    # List recent runs from the project
    # Filter for root runs only (traces, not child runs)
    runs = client.list_runs(
        project_name="paypal-litellm",
        is_root=True,  # Only get trace roots, not child runs
        limit=num_traces
    )

    # Convert to list and get the most recent ones
    recent_runs = list(runs)[:num_traces]

    if not recent_runs:
        print("No traces found in the project.")
        return

    print(f"Found {len(recent_runs)} trace(s)\n")

    # Annotate each trace with random feedback
    for idx, run in enumerate(recent_runs, 1):
        # Generate random scores between 0 and 1
        helpfulness_score = random.uniform(0, 1)
        correctness_score = random.uniform(0, 1)

        print(f"Trace {idx}:")
        print(f"  ID: {run.id}")
        print(f"  Name: {run.name}")
        print(f"  Status: {run.status}")
        print(f"  Start Time: {run.start_time}")

        # Create helpfulness feedback
        client.create_feedback(
            run_id=run.id,
            key="helpfulness",
            score=helpfulness_score,
            comment=f"Automated feedback annotation (score: {helpfulness_score:.2f})"
        )

        # Create correctness feedback
        client.create_feedback(
            run_id=run.id,
            key="correctness",
            score=correctness_score,
            comment=f"Automated feedback annotation (score: {correctness_score:.2f})"
        )

        print(f"  ✓ Added feedback: helpfulness = {helpfulness_score:.3f}")
        print(f"  ✓ Added feedback: correctness = {correctness_score:.3f}")
        print()

    print("="*60)
    print(f"Successfully annotated {len(recent_runs)} trace(s)!")
    print("\nView feedback in LangSmith:")
    print("https://smith.langchain.com/")


if __name__ == "__main__":
    annotate_recent_traces(num_traces=3)
