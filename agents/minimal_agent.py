# -*- coding: utf-8 -*-
"""
Created on Mon Sep 21 19:29:51 2026

@author: chengzhi
"""

"""
minimal_agent.py
================
A minimal ReAct-style agent using Qwen3-4B served via llama.cpp.

Requires:
- llama.cpp server running at http://localhost:8080
- Python packages: requests

Start the server with:
    llama serve -hf mradermacher/Qwen3-4B-GGUF:Q4_K_M
"""

import json
import re
import requests


# =============================================================================
# 1. Tool Registry
# =============================================================================

def calculator(expression):
    """Evaluate a mathematical expression safely."""
    try:
        # Restrict to safe characters
        if not re.match(r"^[0-9+\-*/(). ]+$", expression):
            return "Error: unsafe characters in expression"
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def reverse_string(s):
    """Reverse a string."""
    return s[::-1]


def word_count(s):
    """Count words in a string."""
    return str(len(s.split()))


TOOLS = {
    "calculator": calculator,
    "reverse_string": reverse_string,
    "word_count": word_count,
}

TOOL_DESCRIPTIONS = """
- calculator(expression): Evaluate a mathematical expression. Example: calculator("17 * 23")
- reverse_string(s): Reverse a string. Example: reverse_string("hello")
- word_count(s): Count words in a string. Example: word_count("hello world")
"""


# =============================================================================
# 2. Prompt Builder
# =============================================================================

SYSTEM_PROMPT = f"""You are a reasoning agent with access to the following tools:

{TOOL_DESCRIPTIONS}

To use a tool, output a line in the following format:
Action: tool_name(argument)

After receiving the tool's result, continue reasoning. When you have the final answer, output:
Answer: <your final answer>

Always think step by step. Do not guess; use tools when calculations are needed.
"""


def build_prompt(question, history):
    """Build the prompt from the question and the action history."""
    prompt = SYSTEM_PROMPT + "\n"
    prompt += f"Question: {question}\n"
    for entry in history:
        prompt += entry + "\n"
    prompt += "Thought:"
    return prompt


# =============================================================================
# 3. Action Parser
# =============================================================================

def parse_action(text):
    """Extract an Action line from the model's output, if present."""
    match = re.search(r"Action:\s*(\w+)\((.*?)\)", text)
    if match:
        return match.group(1), match.group(2)
    return None, None


def parse_answer(text):
    """Extract the final Answer line, if present."""
    match = re.search(r"Answer:\s*(.+)", text)
    if match:
        return match.group(1).strip()
    return None


# =============================================================================
# 4. Model Interface
# =============================================================================

def query_model(prompt, max_tokens=256):
    """Send a prompt to the locally served Qwen3-4B and return the response."""
    response = requests.post(
        "http://localhost:8080/v1/completions",
        json={
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "top_p": 0.8,
            "stop": ["\nObservation:", "\nQuestion:"],
        },
    )
    response.raise_for_status()
    return response.json()["choices"][0]["text"].strip()


# =============================================================================
# 5. Agent Loop
# =============================================================================

def run_agent(question, max_steps=6, verbose=True):
    """Run the agent on the given question."""
    history = []

    for step in range(max_steps):
        prompt = build_prompt(question, history)
        output = query_model(prompt)

        if verbose:
            print(f"\n--- Step {step + 1} ---")
            print(f"Model output: {output}")

        # Check for a final answer
        answer = parse_answer(output)
        if answer is not None:
            if verbose:
                print(f"\nFinal answer: {answer}")
            return answer

        # Check for an action
        tool_name, argument = parse_action(output)
        if tool_name is None:
            # No action and no answer; nudge the model
            history.append("Observation: No action was taken. Please use a tool or provide an answer.")
            continue

        # Execute the action
        if tool_name not in TOOLS:
            observation = f"Error: unknown tool '{tool_name}'"
        else:
            argument = argument.strip().strip('"').strip("'")
            observation = TOOLS[tool_name](argument)

        if verbose:
            print(f"Tool call: {tool_name}({argument}) -> {observation}")

        history.append(f"Thought: {output}")
        history.append(f"Observation: {observation}")

    return "Error: max steps reached without an answer."


# =============================================================================
# 6. Demonstration
# =============================================================================

if __name__ == "__main__":
    questions = [
        "What is 17 times 23?",
        "What is the reverse of the string 'language model'?",
        "How many words are in the sentence 'the quick brown fox jumps over the lazy dog'?",
        "What is 128 divided by 8, then multiplied by 3?",
    ]

    for q in questions:
        print(f"\n{'=' * 64}")
        print(f"Question: {q}")
        print(f"{'=' * 64}")
        answer = run_agent(q)
        print()