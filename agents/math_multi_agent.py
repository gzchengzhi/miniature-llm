# -*- coding: utf-8 -*-
"""
Created on Mon Sep 21 19:57:29 2026

@author: chengzhi
"""

"""
math_multi_agent.py
===================
A multi-agent system for solving GSM8K-style math word problems.

Agents: Coordinator, Solver (×3), Verifier, Explorer.
Model: Qwen3-4B served via llama.cpp at http://localhost:8080

Requires:
    pip install requests datasets
"""

import json
import re
import requests
from collections import Counter


# =============================================================================
# 1. Model Interface
# =============================================================================

def query_model(prompt, max_tokens=2048, temperature=0.3):
    """Send a prompt to the locally served Qwen3-4B."""
    response = requests.post(
        "http://localhost:8080/v1/chat/completions",
        json={
            "model": "qwen3-4b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.8,
        },
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"].strip()
    return content


# =============================================================================
# 2. Answer Normalization
# =============================================================================

def normalize_answer(ans):
    """
    Normalize an answer string so that semantically identical answers
    written in different ways compare equal.

    Examples:
        "72"                          -> "72"
        "72.0"                        -> "72"
        "(2,1),(3,1),(5,2)"           -> "(1,2),(1,3),(2,5)"
        "(2, 1), (3, 1), (5, 2)"      -> "(1,2),(1,3),(2,5)"
        "n=2,m=1; n=3,m=1; n=5,m=2"   -> "(1,2),(1,3),(2,5)"
    """
    if ans is None:
        return ""
    s = str(ans).strip()

    # Strip common prefixes
    s = re.sub(r"^(final answer|answer)\s*[:：]\s*", "", s, flags=re.IGNORECASE)

    # Remove whitespace
    s = re.sub(r"\s+", "", s)

    # Unify punctuation
    s = s.replace("，", ",").replace("；", ";").replace("、", ",")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("[", "(").replace("]", ")")
    s = s.replace(";", ",")

    # Strip trailing period
    s = s.rstrip(".")

    # Pure number: strip trailing .0
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", s):
        try:
            f = float(s)
            if f.is_integer():
                return str(int(f))
        except ValueError:
            pass
        return s

    # Otherwise: split on commas, normalize each part, sort, dedupe
    parts = [p for p in s.split(",") if p]
    parts = [normalize_tuple_part(p) for p in parts]
    parts = sorted(set(parts))
    return ",".join(parts)


def normalize_tuple_part(p):
    """
    Normalize a single part of an answer, e.g. "(2,1)" -> "(1,2)".
    If the part contains numbers, sort them inside the parentheses.
    """
    p = p.strip()
    p = p.strip("()")
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?", p)
    if nums:
        normalized_nums = []
        for n in nums:
            try:
                f = float(n)
                normalized_nums.append(str(int(f)) if f.is_integer() else str(f))
            except ValueError:
                normalized_nums.append(n)
        return "(" + ",".join(sorted(normalized_nums)) + ")"
    return p


# =============================================================================
# 3. Solver Prompts
# =============================================================================

SOLVER_DIRECT = """Solve the following math problem. Be concise and accurate.

Problem: {problem}

Respond with a JSON object in exactly this format:
{{"reasoning": "<your reasoning>", "answer": "<final answer>"}}

The "answer" field can be a number, a tuple, a set of tuples, an expression,
or a short string. If there are multiple solutions, list them separated by
commas, e.g. "(2,1),(3,1),(5,2)". Do not wrap the JSON in markdown code fences.
"""

SOLVER_STEP_BY_STEP = """Solve the following math problem carefully. Show all
steps of your reasoning, one at a time. Check each arithmetic operation.

Problem: {problem}

Respond with a JSON object in exactly this format:
{{"reasoning": "<your reasoning>", "answer": "<final answer>"}}

The "answer" field can be a number, a tuple, a set of tuples, an expression,
or a short string. If there are multiple solutions, list them separated by
commas, e.g. "(2,1),(3,1),(5,2)". Do not wrap the JSON in markdown code fences.
"""

SOLVER_BACKWARD = """Solve the following math problem by working backward from
the goal. First identify what quantity is being asked for. Then determine what
information is needed to compute it. Then work backward to the given data.

Problem: {problem}

Respond with a JSON object in exactly this format:
{{"reasoning": "<your reasoning>", "answer": "<final answer>"}}

The "answer" field can be a number, a tuple, a set of tuples, an expression,
or a short string. If there are multiple solutions, list them separated by
commas, e.g. "(2,1),(3,1),(5,2)". Do not wrap the JSON in markdown code fences.
"""


# =============================================================================
# 4. Verifier Prompt
# =============================================================================

VERIFIER_PROMPT = """You are a verifier. Check the following solution to a math
problem. Examine each step carefully. Look for arithmetic errors, unjustified
steps, and misinterpretations of the problem.

Problem: {problem}

Proposed solution:
{solution}

Respond with a JSON object in one of the following two forms:

If correct:
{{"verdict": "correct", "answer": "<the answer>", "reason": "<brief reason>"}}

If incorrect:
{{"verdict": "incorrect", "answer": "<the proposed answer>",
  "correction": "<the correct answer>", "reason": "<brief reason>"}}

The answer can be a number, a tuple, a set of tuples, an expression, or a short
string. Do not wrap the JSON in markdown code fences.
"""


# =============================================================================
# 5. Explorer Prompt
# =============================================================================

EXPLORER_PROMPT = """The following problem has resisted several attempts at
solution. Try a completely different approach. Consider whether the problem can
be reformulated, whether a simpler sub-problem can be solved first, or whether
an analogy with a known problem type applies.

Problem: {problem}

Previous attempts (all failed verification):
{attempts}

Respond with a JSON object in exactly this format:
{{"reasoning": "<your reasoning>", "answer": "<final answer>"}}

The "answer" field can be a number, a tuple, a set of tuples, an expression,
or a short string. If there are multiple solutions, list them separated by
commas, e.g. "(2,1),(3,1),(5,2)". Do not wrap the JSON in markdown code fences.
"""


# =============================================================================
# 6. Agent Classes
# =============================================================================

class Solver:
    def __init__(self, name, prompt_template, temperature=0.3):
        self.name = name
        self.prompt_template = prompt_template
        self.temperature = temperature

    def solve(self, problem):
        prompt = self.prompt_template.format(problem=problem)
        response = query_model(prompt, temperature=self.temperature)
        parsed = self._parse_response(response)
        return {
            "agent": self.name,
            "solution": response,
            "reasoning": parsed.get("reasoning", ""),
            "answer": parsed.get("answer", ""),
        }

    @staticmethod
    def _parse_response(text):
        """Parse a model response, preferring JSON, falling back to text."""
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        # Fallback: old "Final answer:" format
        m = re.search(r"Final answer:\s*(.+)", text, re.IGNORECASE)
        if m:
            return {"reasoning": text, "answer": m.group(1).strip().rstrip(".")}

        # Fallback: last non-empty line
        lines = [l for l in text.strip().split("\n") if l.strip()]
        return {
            "reasoning": text,
            "answer": lines[-1].strip() if lines else "",
        }


class Verifier:
    def __init__(self, name):
        self.name = name

    def verify(self, problem, solution):
        prompt = VERIFIER_PROMPT.format(problem=problem, solution=solution)
        response = query_model(prompt, temperature=0.2)
        return self._parse_verdict(response)

    @staticmethod
    def _parse_verdict(text):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        return {"verdict": "unknown", "reason": text}


class Explorer:
    def __init__(self, name):
        self.name = name

    def explore(self, problem, failed_attempts):
        attempts_text = "\n\n".join(
            f"Attempt {i + 1}:\n{a['solution']}"
            for i, a in enumerate(failed_attempts)
        )
        prompt = EXPLORER_PROMPT.format(problem=problem, attempts=attempts_text)
        response = query_model(prompt, temperature=0.7)
        parsed = Solver._parse_response(response)
        return {
            "agent": self.name,
            "solution": response,
            "reasoning": parsed.get("reasoning", ""),
            "answer": parsed.get("answer", ""),
        }


class Coordinator:
    def __init__(self, name):
        self.name = name
        self.solvers = [
            Solver("direct", SOLVER_DIRECT, temperature=0.2),
            Solver("step_by_step", SOLVER_STEP_BY_STEP, temperature=0.3),
            Solver("backward", SOLVER_BACKWARD, temperature=0.4),
        ]
        self.verifier = Verifier("verifier")
        self.explorer = Explorer("explorer")

    def solve(self, problem, verbose=True):
        # Phase 1: Parallel solving
        if verbose:
            print(f"\n{'=' * 64}")
            print(f"Problem: {problem}")
            print(f"{'=' * 64}")
            print("\nPhase 1: Parallel solving")

        solutions = []
        for solver in self.solvers:
            result = solver.solve(problem)
            solutions.append(result)
            if verbose:
                print(f"  [{result['agent']}] answer = {result['answer']!r}")

        # Phase 2: Verification
        if verbose:
            print("\nPhase 2: Verification")

        verified = []
        for sol in solutions:
            verdict = self.verifier.verify(problem, sol["solution"])
            verified.append({**sol, "verdict": verdict})
            if verbose:
                print(f"  [{sol['agent']}] verdict = {verdict.get('verdict')}")

        # Phase 3: Decision — majority among verified-correct answers
        correct_answers = [
            normalize_answer(v["answer"]) for v in verified
            if v["verdict"].get("verdict") == "correct"
        ]
        correct_answers = [a for a in correct_answers if a]

        if correct_answers:
            if verbose:
                print("\nPhase 3: Consensus reached")
                print(f"  normalized answers = {correct_answers}")
            return self._majority(correct_answers)

        # Phase 4: Exploration
        if verbose:
            print("\nPhase 4: Exploration (all attempts failed verification)")

        failed = [v for v in verified if v["verdict"].get("verdict") != "correct"]
        exploration = self.explorer.explore(problem, failed)
        verdict = self.verifier.verify(problem, exploration["solution"])

        if verbose:
            print(f"  [explorer] answer = {exploration['answer']!r}")
            print(f"  [explorer] verdict = {verdict.get('verdict')}")

        if verdict.get("verdict") == "correct":
            return normalize_answer(exploration["answer"])

        # Phase 5: Fall back to majority vote (even among incorrect solutions)
        if verbose:
            print("\nPhase 5: Fallback to majority vote")

        all_answers = [normalize_answer(v["answer"]) for v in verified]
        all_answers.append(normalize_answer(exploration["answer"]))
        all_answers = [a for a in all_answers if a]

        if verbose:
            print(f"  normalized answers = {all_answers}")

        if all_answers:
            return self._majority(all_answers)
        return ""

    @staticmethod
    def _majority(answers):
        counter = Counter(answers)
        most_common, _ = counter.most_common(1)[0]
        return most_common


# =============================================================================
# 7. Evaluation
# =============================================================================

def extract_gsm8k_answer(solution):
    """Extract the final numeric answer from a GSM8K reference solution."""
    match = re.search(r"####\s*([-\d.,]+)", solution)
    if match:
        return match.group(1).replace(",", "").strip()
    return ""


def evaluate_on_gsm8k(n_problems=20, verbose=False):
    """Run the multi-agent system on a subset of GSM8K."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Install the 'datasets' library: pip install datasets")
        return

    dataset = load_dataset("gsm8k", "main", split="test")
    coord = Coordinator("coordinator")

    correct = 0
    total = 0

    for i, item in enumerate(dataset):
        if i >= n_problems:
            break
        problem = item["question"]
        reference = extract_gsm8k_answer(item["answer"])

        predicted = coord.solve(problem, verbose=verbose)

        predicted_norm = normalize_answer(predicted)
        reference_norm = normalize_answer(reference)

        is_correct = predicted_norm == reference_norm
        correct += int(is_correct)
        total += 1

        print(f"[{i + 1}/{n_problems}] "
              f"predicted={predicted_norm}, reference={reference_norm}, "
              f"{'OK' if is_correct else 'WRONG'}")

    accuracy = correct / total if total > 0 else 0
    print(f"\nAccuracy: {correct}/{total} = {accuracy * 100:.1f}%")
    return accuracy


# =============================================================================
# 8. Demonstration
# =============================================================================

if __name__ == "__main__":
    coord = Coordinator("coordinator")

    # Single-problem demonstration (non-numeric answer)
    demo_problem = (
        "Solve the indeterminate equation (n-1)! + 1 = n^m within the range "
        "of positive integers."
    )
    final = coord.solve(demo_problem, verbose=True)
    print(f"\nFinal answer: {final}")

    # Numeric demonstration (GSM8K-style)
    numeric_problem = (
        "Natalia sold clips to 48 friends in April, and then she sold half "
        "as many clips in May. How many clips did Natalia sell altogether "
        "in April and May?"
    )
    final_numeric = coord.solve(numeric_problem, verbose=True)
    print(f"\nFinal answer: {final_numeric}")

    # Full evaluation (uncomment to run)
    # evaluate_on_gsm8k(n_problems=20)