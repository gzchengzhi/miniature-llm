"""
multi_agent_v2.py
=================
A multi-agent problem-solving system using Qwen3-4B (llama.cpp).

v2 关键修复（相对于 v1）：
  1. problem 贯穿所有 agent —— solver/verifier 都能看到原题上下文
  2. Qwen3 thinking 处理 —— 默认关闭 thinking，并兜底剥离  thinking 块
  3. verifier 三态+兜底 —— no_solution / correct / incorrect，空答案不再判 correct
  4. coordinator 显式 fallback —— 只有在上游全失效时才自己解
  5. solver 真并行 —— concurrent.futures.ThreadPoolExecutor
  6. 链路有效性检查 —— 输出本次协作是"真协作"还是"coordinator 单干"
  7. [本版] 修 driver 传参与 Verifier.run 接口不一致导致的 KeyError: 'content'
  8. [本版] _extract_answer 洗掉 markdown 残留（** / ` / _ / #）
  9. [本版] solver 日志带子任务编号，便于在并发乱序下阅读

Requires:
    pip install requests
"""

import json
import re
import requests
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed


# =============================================================================
# 1. Message Bus and Shared Memory
# =============================================================================

class MessageBus:
    def __init__(self):
        self.queues = {}
        self.log = []

    def register(self, agent_name):
        self.queues[agent_name] = deque()

    def send(self, sender, recipient, msg_type, content, context=None):
        message = {
            "sender": sender,
            "recipient": recipient,
            "type": msg_type,
            "content": content,
            "context": context or {},
        }
        if recipient == "broadcast":
            for name in self.queues:
                self.queues[name].append(message)
        else:
            self.queues[recipient].append(message)
        self.log.append(message)

    def receive(self, agent_name):
        if self.queues.get(agent_name):
            return self.queues[agent_name].popleft()
        return None


class SharedMemory:
    def __init__(self):
        self.data = {}

    def write(self, key, value):
        self.data[key] = value

    def read(self, key):
        return self.data.get(key)


# =============================================================================
# 2. Model Interface —— 处理 Qwen3 thinking + 更合理的 token 预算
# =============================================================================

THINK_BLOCK_RE = re.compile(r" thinking.*?", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """剥掉 Qwen3 的  thinking... 块（含未闭合的情况）。"""
    text = THINK_BLOCK_RE.sub("", text)
    # 处理被截断、只有  thinking 没有  的情况
    if " thinking" in text:
        text = text.split(" thinking")[0]
    return text.strip()


def query_model(prompt, max_tokens=1024, temperature=0.3, disable_thinking=True):
    """调用本地 llama.cpp 上的 Qwen3-4B。"""
    payload = {
        "model": "qwen3-4b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.8,
    }
    # llama.cpp 对 Qwen3 的 thinking 开关（不同版本 key 可能不同，见文末说明）
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    response = requests.post(
        "http://localhost:8080/v1/chat/completions",
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    raw = response.json()["choices"][0]["message"]["content"]
    return strip_thinking(raw)


# =============================================================================
# 3. Agent Base
# =============================================================================

class Agent:
    def __init__(self, name, bus, memory):
        self.name = name
        self.bus = bus
        self.memory = memory
        bus.register(name)

    def log(self, message):
        print(f"[{self.name}] {message}")


# =============================================================================
# 4. Planner
# =============================================================================

PLANNER_PROMPT = """You are a planner. Decompose the problem into at most three
sub-tasks.

CRITICAL: Each sub-task MUST be fully self-contained. Include all relevant
numbers and entities from the original problem inside every sub-task, so that
a solver reading ONLY that sub-task can answer it without seeing the original.

The problem:
{problem}

Respond ONLY with a JSON list of strings, no prose:
["sub-task 1 with all numbers", "sub-task 2 with all numbers"]
"""


class Planner(Agent):
    def run(self, problem):
        prompt = PLANNER_PROMPT.format(problem=problem)
        response = query_model(prompt)

        match = re.search(r"\[.*\]", response, re.DOTALL)
        sub_tasks = [problem]
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                    sub_tasks = [s.strip() for s in parsed if s.strip()] or [problem]
            except json.JSONDecodeError:
                pass

        # 硬性上限：最多 3 个
        sub_tasks = sub_tasks[:3]

        self.log(f"Decomposed into {len(sub_tasks)} sub-tasks")
        for i, st in enumerate(sub_tasks, 1):
            self.log(f"  sub-task {i}: {st[:80]}{'...' if len(st) > 80 else ''}")

        self.memory.write("sub_tasks", sub_tasks)
        self.bus.send(self.name, "coordinator", "plan",
                      sub_tasks, {"original_problem": problem})
        return sub_tasks


# =============================================================================
# 5. Solver
# =============================================================================

SOLVER_DIRECT_PROMPT = """You are a careful problem solver.

Original problem (for context):
{problem}

Your sub-task:
{sub_task}

Solve the sub-task step by step. Show your reasoning, then end with a line:
Final answer: <your answer>
"""

SOLVER_STEP_PROMPT = """You are a very careful problem solver. Break the problem
into explicit numbered steps.

Original problem (for context):
{problem}

Your sub-task:
{sub_task}

Work through numbered steps, then end with a line:
Final answer: <your answer>
"""


class Solver(Agent):
    def __init__(self, name, bus, memory, approach="direct"):
        super().__init__(name, bus, memory)
        self.approach = approach

    def run(self, sub_task, problem, tag=""):
        template = (
            SOLVER_DIRECT_PROMPT if self.approach == "direct"
            else SOLVER_STEP_PROMPT
        )
        prompt = template.format(problem=problem, sub_task=sub_task)
        response = query_model(prompt, max_tokens=1024)
        answer = self._extract_answer(response)

        tag_str = f"[{tag}] " if tag else ""
        self.log(f"Solved {tag_str}: {answer[:100] if answer else '<empty>'}")
        self.bus.send(
            self.name, "verifier", "solution",
            {"sub_task": sub_task, "solution": response, "answer": answer},
            {"approach": self.approach, "original_problem": problem},
        )
        return response

    @staticmethod
    def _extract_answer(text):
        match = re.search(r"Final answer:\s*(.+)", text, re.IGNORECASE)
        if match:
            ans = match.group(1).strip()
        else:
            lines = [l for l in text.strip().split("\n") if l.strip()]
            ans = lines[-1].strip() if lines else ""
        # 洗掉 markdown 残留（** / ` / _ / #）
        ans = re.sub(r"[\*`_#]+", "", ans).strip()
        return ans


# =============================================================================
# 6. Verifier —— 带 no_solution 兜底
# =============================================================================

VERIFIER_PROMPT = """You are a strict verifier. Decide whether the proposed
solution correctly answers the sub-task, in the context of the original problem.

Original problem:
{problem}

Sub-task:
{sub_task}

Proposed solution:
{solution}

Check:
- Does it actually give a concrete answer (not "insufficient information")?
- Is the arithmetic / reasoning correct?
- Does the answer fit the original problem's numbers?

Respond with ONLY a JSON object:
{{"verdict": "correct" | "incorrect", "reason": "..."}}
If incorrect, add a "correction" field with the right answer.
"""


class Verifier(Agent):
    def run(self, solution_message):
        """
        注意：solution_message 是 bus 里的【完整 message】dict，
        形如 {"sender":..., "recipient":..., "type":..., "content":{...}, "context":{...}}
        driver 必须传 msg 本身，而不是 msg["content"]。
        """
        content = solution_message["content"]
        ctx = solution_message.get("context", {}) or {}
        sub_task = content.get("sub_task", "")
        solution = content.get("solution", "")
        answer = content.get("answer", "")
        problem = ctx.get("original_problem", "")

        # ---- 兜底：空/过短答案直接 no_solution，不浪费模型调用 ----
        if not solution.strip() or not answer.strip() or len(answer.strip()) < 2:
            verdict = {
                "verdict": "no_solution",
                "reason": "Solver produced empty or unusable answer.",
            }
        else:
            prompt = VERIFIER_PROMPT.format(
                problem=problem, sub_task=sub_task, solution=solution
            )
            response = query_model(prompt, max_tokens=512)
            match = re.search(r"\{.*\}", response, re.DOTALL)
            verdict = None
            if match:
                try:
                    verdict = json.loads(match.group(0))
                except json.JSONDecodeError:
                    verdict = None
            if not isinstance(verdict, dict) or "verdict" not in verdict:
                verdict = {"verdict": "unknown", "reason": response[:200]}

        self.log(f"Verdict: {verdict.get('verdict')}  (answer={answer[:40]!r})")
        self.bus.send(
            self.name, "coordinator", "verification",
            verdict,
            {"sub_task": sub_task, "answer": answer,
             "original_problem": problem},
        )
        return verdict


# =============================================================================
# 7. Coordinator —— 显式 fallback
# =============================================================================

COORDINATOR_PROMPT = """You are a coordinator. Synthesize a final answer to the
original problem.

Original problem:
{problem}

Collected solutions and verifications:
{material}

Instructions:
- If at least one sub-task has a verified-correct solution, use it.
- If a solution is marked incorrect, use its correction.
- If ALL material is empty, unusable, or marked incorrect/no_solution,
  solve the original problem yourself from scratch.
- Always end with a line: Final answer: <answer>
"""


class Coordinator(Agent):
    def __init__(self, name, bus, memory):
        super().__init__(name, bus, memory)
        self.solutions = []
        self.verifications = []

    def collect(self, message):
        if message["type"] == "solution":
            self.solutions.append(message)
        elif message["type"] == "verification":
            self.verifications.append(message)

    def _effective_answers(self):
        """返回被 verifier 认为 correct 的答案列表。"""
        good = []
        for ver in self.verifications:
            if ver["content"].get("verdict") == "correct":
                ans = ver.get("context", {}).get("answer", "")
                if ans:
                    good.append(ans)
        return good

    def synthesize(self, problem):
        material_lines = []
        for sol in self.solutions:
            material_lines.append(f"[solution] {sol['content'].get('answer', '')}")
        for ver in self.verifications:
            c = ver["content"]
            material_lines.append(
                f"[verification] {c.get('verdict')} - {c.get('reason', '')[:120]}"
            )
        material = "\n".join(material_lines) or "(no usable material)"

        good = self._effective_answers()
        if good:
            self.log(f"Using {len(good)} verified answer(s); synthesizing.")
        else:
            self.log("No verified answer upstream; coordinator will solve from scratch.")

        prompt = COORDINATOR_PROMPT.format(problem=problem, material=material)
        response = query_model(prompt, max_tokens=1024)
        return response


# =============================================================================
# 8. Driver —— 真并行 + 链路有效性报告
# =============================================================================

def solve_problem(problem, verbose=True):
    bus = MessageBus()
    memory = SharedMemory()

    planner = Planner("planner", bus, memory)
    solver_a = Solver("solver_a", bus, memory, approach="direct")
    solver_b = Solver("solver_b", bus, memory, approach="step_by_step")
    verifier = Verifier("verifier", bus, memory)
    coordinator = Coordinator("coordinator", bus, memory)

    # ---- Step 1: planner ----
    sub_tasks = planner.run(problem)

    # ---- Step 2: solvers 真并行（每个 sub_task × 每个 solver 一个任务）----
    jobs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, sub_task in enumerate(sub_tasks, 1):
            jobs.append(pool.submit(solver_a.run, sub_task, problem, f"T{i}-A"))
            jobs.append(pool.submit(solver_b.run, sub_task, problem, f"T{i}-B"))
        for fut in as_completed(jobs):
            fut.result()  # 有异常就抛出来

    # ---- Step 3: verifier 处理所有 solution ----
    # 注意：传完整 message（msg），不是 msg["content"]！
    while True:
        msg = bus.receive("verifier")
        if msg is None:
            break
        verifier.run(msg)

    # ---- Step 4: coordinator 收集 ----
    while True:
        msg = bus.receive("coordinator")
        if msg is None:
            break
        coordinator.collect(msg)

    # ---- Step 5: 链路有效性报告 ----
    verdicts = [v["content"].get("verdict") for v in coordinator.verifications]
    n_correct = verdicts.count("correct")
    n_total = len(verdicts)
    good = coordinator._effective_answers()

    if verbose:
        print(f"\n{'=' * 64}")
        print(f"Link report: {n_correct}/{n_total} verifications marked correct")
        if not good:
            print("  → No verified upstream answer. Coordinator solved from scratch.")
        else:
            print(f"  → {len(good)} verified answer(s) available upstream.")
        print(f"{'=' * 64}")

    # ---- Step 6: coordinator 综合 ----
    final = coordinator.synthesize(problem)

    if verbose:
        print(f"\n{'=' * 64}")
        print("Final synthesis:")
        print(f"{'=' * 64}")
        print(final)

    return final


# =============================================================================
# 9. Demo
# =============================================================================

if __name__ == "__main__":
    problem = (
        "A farmer has 17 chickens and 23 ducks. Each chicken lays 2 eggs per day, "
        "and each duck lays 1 egg per day. How many eggs does the farmer collect "
        "in one week?"
    )

    print(f"{'=' * 64}")
    print(f"Problem: {problem}")
    print(f"{'=' * 64}\n")

    solve_problem(problem)