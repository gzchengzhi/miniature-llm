"""
imo_reasoning.py
================
A multi-agent system for competition-level mathematical reasoning.

Demonstrates: verification-based collaboration on problems that exceed the
capability of a single model, with honest reporting of partial progress.

Model: Qwen3-4B served via llama.cpp at http://localhost:8080
Requires: requests

Recommended server startup command:
    llama-server -hf mradermacher/Qwen3-4B-GGUF:Q4_K_M \
        --jinja --chat-template-kwargs '{"enable_thinking": false}'
"""

import json
import os
import re
import time

import requests


# =============================================================================
# Configuration
# =============================================================================

MODEL_ENDPOINT = "http://localhost:8080/v1/chat/completions"
TIME_LIMIT_SECONDS = 600   # 10 minutes
MAX_ROUNDS = 3
ENABLE_THINKING = False    # Qwen3 hybrid mode: False for competition reasoning
LOG_DIR = "logs"


# =============================================================================
# The Problem: 2025 IMO Problem 1 (Sunny Lines)
# =============================================================================

PROBLEM = """
A line in the plane is called sunny if it is not parallel to any of the x-axis,
the y-axis, and the line x + y = 0.

Let n >= 3 be a given integer. Determine all nonnegative integers k such that
there exist n distinct lines in the plane satisfying both of the following:

1. For all positive integers a and b with a + b <= n + 1, the point (a, b)
   lies on at least one of the lines.

2. Exactly k of the n lines are sunny.

Provide your answer in the form: k = { ... }
"""


# =============================================================================
# Dual Logger
# =============================================================================

class DualLogger:
    """Prints to console and writes to a log file simultaneously."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Clear the file at start
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("")

    def log(self, text=""):
        print(text)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(str(text) + "\n")

    def pause(self, prompt="\n[Press Enter to continue...]"):
        try:
            input(prompt)
        except EOFError:
            pass


# =============================================================================
# Model Interface
# =============================================================================

def query_model(prompt, max_tokens=1500, temperature=0.6,
                enable_thinking=ENABLE_THINKING):
    """Send a prompt to the locally served Qwen3-4B."""
    try:
        response = requests.post(
            MODEL_ENDPOINT,
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 0.95,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            },
            timeout=180,
        )
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]

        content = message.get("content", "") or ""
        reasoning = message.get("reasoning_content", "") or ""

        # If content is empty but reasoning is present, return reasoning as fallback
        if not content and reasoning:
            return f"[THINKING OUTPUT — content was empty]\n{reasoning}"
        return content.strip()
    except Exception as e:
        return f"[Model error: {e}]"


# =============================================================================
# Solver
# =============================================================================

SOLVER_PROMPT = """You are a mathematician attempting a competition problem.
Think carefully and produce a rigorous solution.

Problem:
{problem}

{context}

Provide:
1. Your exploration and intuition
2. A proof attempt, as complete as you can make it
3. Your final answer in the form: k = {{ ... }}

Be honest about any steps you are uncertain about.
"""


def solve(problem, context=""):
    return query_model(
        SOLVER_PROMPT.format(problem=problem, context=context),
        temperature=0.6,
    )


# =============================================================================
# Verifier
# =============================================================================

VERIFIER_PROMPT = """You are a strict mathematical verifier. Examine the
following solution to a competition problem.

Problem:
{problem}

Proposed solution:
{solution}

Identify:
1. Critical errors (steps that are logically invalid)
2. Justification gaps (steps that need more explanation)

Classify the solution as one of:
- COMPLETE: fully rigorous, no critical errors
- PARTIAL: significant progress, but incomplete
- WRONG: contains critical errors

Respond in JSON:
{{
  "verdict": "COMPLETE" | "PARTIAL" | "WRONG",
  "critical_errors": ["..."],
  "gaps": ["..."],
  "progress_note": "What did this attempt achieve?"
}}
"""


def verify(problem, solution):
    prompt = VERIFIER_PROMPT.format(problem=problem, solution=solution)
    response = query_model(prompt, temperature=0.2)
    match = re.search(r"\{.*\}", response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {
        "verdict": "UNKNOWN",
        "critical_errors": [],
        "gaps": [response],
        "progress_note": "",
    }


# =============================================================================
# Explorer
# =============================================================================

EXPLORER_PROMPT = """You are helping solve a hard competition problem by
exploring simpler cases.

Problem:
{problem}

Solve the problem for small n (n = 3, 4, 5). For each n, find all possible k
values and describe explicit constructions.

After exploring, state a conjecture about the general answer.
"""


def explore(problem):
    return query_model(
        EXPLORER_PROMPT.format(problem=problem),
        temperature=0.7,
    )


# =============================================================================
# Coordinator / Main Loop
# =============================================================================

def run(problem, time_limit=TIME_LIMIT_SECONDS):
    start = time.time()
    timestamp = int(start)
    logger = DualLogger(f"{LOG_DIR}/imo_run_{timestamp}.log")

    log = []
    attempt = ""
    context = ""

    logger.log("=" * 72)
    logger.log("MULTI-AGENT MATHEMATICAL REASONING")
    logger.log(f"Time limit: {time_limit}s | Max rounds: {MAX_ROUNDS}")
    logger.log(f"Thinking mode: {ENABLE_THINKING}")
    logger.log("=" * 72)
    logger.log(f"\nProblem:\n{problem}\n")

    terminated = False

    for round_num in range(1, MAX_ROUNDS + 1):
        elapsed = int(time.time() - start)
        if elapsed >= time_limit:
            logger.log(f"\n[TIME LIMIT REACHED at {elapsed}s]")
            terminated = True
            break

        logger.log(f"\n{'─' * 72}")
        logger.log(f"Round {round_num} (elapsed: {elapsed}s)")
        logger.log(f"{'─' * 72}")

        # ---------------------------------------------------------------
        # Step 1: Solver
        # ---------------------------------------------------------------
        logger.log("\n[SOLVER] Attempting solution...")
        attempt = solve(problem, context=context)
        logger.log(f"[SOLVER] Generated {len(attempt)} characters")
        logger.log("-" * 72)
        logger.log(attempt)
        logger.log("-" * 72)

        # ---------------------------------------------------------------
        # Step 2: Verifier
        # ---------------------------------------------------------------
        logger.log("\n[VERIFIER] Checking solution...")
        verdict = verify(problem, attempt)
        logger.log(f"[VERIFIER] Verdict: {verdict.get('verdict')}")
        logger.log(json.dumps(verdict, indent=2, ensure_ascii=False))
        logger.log("-" * 72)

        log.append({
            "round": round_num,
            "attempt": attempt,
            "verdict": verdict,
        })

        # ---------------------------------------------------------------
        # Step 3: Stop if complete
        # ---------------------------------------------------------------
        if verdict.get("verdict") == "COMPLETE":
            logger.log("\n" + "=" * 72)
            logger.log("COMPLETE SOLUTION FOUND")
            logger.log("=" * 72)
            logger.log(attempt)
            return log, "COMPLETE"

        # ---------------------------------------------------------------
        # Step 4: Explore small cases
        # ---------------------------------------------------------------
        if round_num <= 1:
            logger.log("\n[EXPLORER] Exploring small cases...")
            exploration = explore(problem)
            logger.log(f"[EXPLORER] Generated {len(exploration)} characters")
            logger.log("-" * 72)
            logger.log(exploration)
            logger.log("-" * 72)
            log.append({"round": round_num, "exploration": exploration})

            context = (
                f"Previous attempt failed verification. "
                f"Critical errors: {verdict.get('critical_errors', [])[:2]}. "
                f"Gaps: {verdict.get('gaps', [])[:2]}. "
                f"Small-case exploration:\n{exploration[:1500]}\n"
                f"Now attempt the full solution, addressing these issues."
            )
        else:
            context = (
                f"Previous attempt failed. "
                f"Critical errors: {verdict.get('critical_errors', [])[:2]}. "
                f"Gaps: {verdict.get('gaps', [])[:2]}. "
                f"Try a different approach."
            )

        logger.log(f"\n[ROUND {round_num} COMPLETE]")
        logger.pause("\n[Press Enter to continue to the next round...]")

    # -------------------------------------------------------------------
    # Termination without complete solution
    # -------------------------------------------------------------------
    if not terminated:
        logger.log(f"\n[MAX ROUNDS REACHED ({MAX_ROUNDS})]")

    logger.log("\n" + "=" * 72)
    logger.log("PROCESS TERMINATED WITHOUT A COMPLETE SOLUTION")
    logger.log("=" * 72)
    logger.log(
        "\nThe problem is at IMO level, beyond the single-model capability\n"
        "of Qwen3-4B. The system did not solve it within the time limit.\n"
    )
    logger.log(
        "However, the process below documents what was attempted,\n"
        "what was verified, and what partial progress was made.\n"
    )

    # Final Report
    logger.log("=" * 72)
    logger.log("FINAL REPORT")
    logger.log("=" * 72)

    if log:
        last = log[-1]
        if "attempt" in last:
            logger.log("\nBest attempt (final round):")
            logger.log("-" * 72)
            logger.log(last["attempt"])
            logger.log("-" * 72)

            logger.log("\nVerifier assessment:")
            logger.log(json.dumps(last.get("verdict", {}),
                                  indent=2, ensure_ascii=False))

        for entry in log:
            if "exploration" in entry:
                logger.log(
                    f"\nSmall-case exploration (round {entry['round']}):"
                )
                logger.log("-" * 72)
                logger.log(entry["exploration"])
                logger.log("-" * 72)

    logger.log(f"\nFull log saved to: {logger.path}")

    return log, "INCOMPLETE"


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    run(PROBLEM)