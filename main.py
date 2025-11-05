import asyncio
import json
import random
from collections.abc import Callable
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, TypedDict
import os
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

MAX_TOKENS = 8000

os.environ["ANTHROPIC_API_KEY"] = "sk-XXXXXXX"

class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
    try:
        namespace = {}
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


def generate_synthetic_dataset(seed: int = 42) -> str:
    """
    Generates a synthetic dataset of user activity logs.
    Returns the dataset as a JSON string.

    Args:
        seed: Random seed for reproducibility (default: 42)
    """
    random.seed(seed)

    action_types = ["model_training", "data_preprocessing", "model_evaluation", "data_loading", "visualization"]
    user_ids = [f"user_{i:03d}" for i in range(1, 31)]  # 30 users

    dataset = []
    for i in range(80):  # 80 rows (reduced from 150 to fit token budget)
        entry = {
            "user_id": random.choice(user_ids),
            "timestamp": f"2024-01-{random.randint(1, 28):02d}T{random.randint(0, 23):02d}:{random.randint(0, 59):02d}:00",
            "action_type": random.choice(action_types),
            "duration_seconds": random.randint(10, 7200),  # 10 seconds to 2 hours
            "success_flag": random.choice([True, False]),
        }
        dataset.append(entry)

    return json.dumps(dataset)


def get_dataset_tool() -> dict[str, str]:
    """
    Tool that returns the synthetic dataset.
    """
    return {"dataset": generate_synthetic_dataset()}


def calculate_expected_answer(dataset_json: str) -> dict[str, float | int]:
    """
    Calculates the expected answer for the dataset filtering task.

    Args:
        dataset_json: JSON string containing the dataset

    Returns:
        Dictionary with 'median_duration' and 'unique_users' keys
    """
    dataset = json.loads(dataset_json)
    filtered = [
        entry for entry in dataset
        if entry["action_type"] in ["model_training", "data_preprocessing"]
        and 60 <= entry["duration_seconds"] <= 3600
        and entry["success_flag"] is True
    ]
    durations = sorted([entry["duration_seconds"] for entry in filtered])
    median_duration = (
        durations[len(durations) // 2]
        if len(durations) % 2 == 1
        else (durations[len(durations) // 2 - 1] + durations[len(durations) // 2]) / 2
    )
    unique_users = len(set(entry["user_id"] for entry in filtered))

    return {"median_duration": median_duration, "unique_users": unique_users}


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-haiku-4-5",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages
        )

        assert response.stop_reason in ["max_tokens", "tool_use", "end_turn"], (
            f"unsupported stop_reason {response.stop_reason}"
        )
        if response.stop_reason == "max_tokens":
            print(
                f"Model reached max_tokens limit {MAX_TOKENS}. Increase "
                "MAX_TOKENS, simplify your task, or update the code to provide "
                "a message back to the model when it exceeds MAX_TOKENS."
            )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        if isinstance(tool_input, dict) and "expression" in tool_input:
                            if verbose:
                                print("\nInput:")
                                print("```")
                                for line in tool_input["expression"].split("\n"):
                                    print(f"{line}")
                                print("```")
                            result = handler(tool_input["expression"])
                            if verbose:
                                print("\nOutput:")
                                print("```")
                                print(result)
                                print("```")
                        else:
                            result = {"result": None, "error": "Invalid tool input format"}
                    elif tool_name == "submit_answer":
                        assert isinstance(tool_input, dict) and "answer" in tool_input
                        result = handler(tool_input["answer"])
                        submitted_answer = result["answer"]
                    elif tool_name == "get_dataset":
                        result = handler()
                        if verbose:
                            print(f"\nDataset retrieved (length: {len(result['dataset'])} chars)")
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    base_tool_handlers: dict[str, Callable[..., Any]],
    verbose: bool = False,
) -> tuple[int, bool, Any]:
    print(f"\n{'=' * 60}")
    print(f"Starting RUN {run_id}/{num_runs}")
    print(f"{'=' * 60}")
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    # Generate unique dataset for this run
    seed = 42 + run_id
    dataset_json = generate_synthetic_dataset(seed=seed)
    expected_answer = calculate_expected_answer(dataset_json)

    if verbose:
        print(f"Generated dataset with seed {seed}")
        print(f"Expected answer for this run: {expected_answer}")

    # Create run-specific tool handler for get_dataset
    def get_dataset_for_this_run() -> dict[str, str]:
        return {"dataset": dataset_json}

    # Combine base handlers with run-specific get_dataset
    run_tool_handlers = {
        **base_tool_handlers,
        "get_dataset": get_dataset_for_this_run,
    }

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=run_tool_handlers,
        max_steps=5,
        verbose=verbose,
    )

    success = result == expected_answer

    if success:
        print(f"✓ Run {run_id}/{num_runs}: SUCCESS - Got {result}")
    else:
        print(f"✗ Run {run_id}/{num_runs}: FAILURE - Got {result}, expected {expected_answer}")

    print(f"Completed RUN {run_id}/{num_runs}")

    return run_id, success, result


async def main(concurrent: bool = True):
    tools: list[ToolUnionParam] = [
        {
            "name": "get_dataset",
            "description": "Retrieves the synthetic dataset of user activity logs",
            "input_schema": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Will be passed to exec(). Use print() to output something. Returns stdout. ",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The final answer to submit"}},
                "required": ["answer"],
            },
        },
    ]

    # Base tool handlers (get_dataset will be added per-run with unique data)
    base_tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # Run the test 10 times and track success rate
    num_runs = 10
    prompt = """You are given a dataset of synthetic user activity logs with columns: user_id, timestamp, action_type, duration_seconds, and success_flag.

Your task:
1. Use the get_dataset tool to retrieve the dataset (it returns a JSON string)
2. Filter the dataset to include only entries where:
   - action_type is 'model_training' OR 'data_preprocessing'
   - duration_seconds is between 60 and 3600 (inclusive)
   - success_flag is True
3. Calculate the median duration_seconds for the filtered data
4. Count how many unique user_ids appear in the filtered data
5. Submit your answer as a dict with keys: 'median_duration' and 'unique_users'

Use the python_expression tool to process the data and calculate the required statistics."""

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"\n{'#' * 60}")
    print(f"# STARTING RL TASK EVALUATION")
    print(f"# Running {num_runs} test iterations {execution_mode}")
    print(f"# Each run will have a unique dataset")
    print(f"{'#' * 60}\n")

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools,
            base_tool_handlers=base_tool_handlers,
            verbose=True,
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        print(f"Running tests concurrently...")
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            print(f"Progress: {len(results)}/{num_runs} tests completed")
    else:
        # Run sequentially by awaiting each task in order
        results = []
        print(f"Running tests sequentially...")
        for i, task in enumerate(tasks, 1):
            print(f"\n>>> Starting test {i}/{num_runs}...")
            result = await task
            results.append(result)
            successes_so_far = sum(1 for _, success, _ in results)
            print(f">>> Progress: {i}/{num_runs} tests completed ({successes_so_far} passed so far)")
            print(f">>> Current pass rate: {(successes_so_far/i)*100:.1f}%")

    # Count successes
    successes = sum(1 for _, success, _ in results)

    # Calculate and display pass rate
    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # Set to True for concurrent execution, False for sequential execution
    asyncio.run(main(concurrent=False))
