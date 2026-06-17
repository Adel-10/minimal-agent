"""
Stage 3: The full loop — PLAN -> EXECUTE (tools) -> REFLECT -> FINALIZE.

What changed vs stage 2:
  When the executor produces a draft answer, we no longer trust it blindly.
  A separate REFLECTION call inspects the draft and either ACCEPTS it or
  sends it back with a critique for another round.

What reflection actually checks (see REFLECT_SYSTEM below):
  1. Completeness — does the draft answer every part of the task?
  2. Grounding — are the numbers in the draft actually backed by tool
     results, or did the model "remember" a number it never computed?
     (This is the hallucinated-tool-output failure mode: the model can't
     fake a tool_result block, but it CAN quietly do mental math and skip
     the tool. Reflection compares the draft against the real tool log.)
  3. Plan adherence — did execution skip a planned step?

Why a SEPARATE call with a SEPARATE transcript view, instead of asking the
executor "are you sure?" in the same conversation:
  - Self-review inside one context tends to rubber-stamp: the model already
    committed to its answer and is biased toward defending it.
  - The reflector gets a clean, minimal view (task + plan + tool log +
    draft) and a different role ("you are a strict reviewer"), which
    empirically catches more errors than in-context double-checking.

Loop guards in this file (each one exists because of a real failure mode):
  - MAX_TURNS        -> executor can't tool-call forever
  - MAX_REFLECTIONS  -> reflector can't demand revisions forever (a too-picky
                        reviewer is its own infinite loop)
  - errors-as-data   -> tool exceptions become strings the model can react to
  - JSON fallback    -> if the reflector emits malformed JSON, we accept the
                        draft rather than crash (fail open, log it)

Run:  ANTHROPIC_API_KEY=sk-... python stage3_reflection.py
"""

import ast
import json
import operator

import anthropic

MODEL = "claude-sonnet-4-6"
MAX_TURNS = 10        # cap on executor iterations (tool calls + revisions)
MAX_REFLECTIONS = 2   # cap on revision rounds requested by the reflector
client = anthropic.Anthropic()

# --------------------------------------------------------------------------
# Tool: safe calculator (identical to stage 2)
# --------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval")))
    except Exception as e:
        return f"ERROR: {e}"


TOOLS = [{
    "name": "calculator",
    "description": (
        "Evaluate an arithmetic expression. Supports + - * / // % ** and "
        "parentheses, numbers only. Use this for ANY arithmetic instead of "
        "computing in your head."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
    },
}]

# --------------------------------------------------------------------------
# The three roles. Same model, different system prompts — "modules" of the
# agent are just differently-framed calls sharing state.
# --------------------------------------------------------------------------
PLAN_SYSTEM = (
    "You are the planning module of an agent with one tool: a calculator. "
    "Produce a short numbered plan (2-5 steps) for the task, noting where "
    "the calculator is needed. Do NOT answer the task — only plan."
)

EXECUTE_SYSTEM = (
    "You are the execution module of an agent. Follow the given plan. Use "
    "the calculator tool for ALL arithmetic — never compute numbers in your "
    "head. When done, state the final answer plainly."
)

REFLECT_SYSTEM = (
    "You are the reflection module of an agent: a strict reviewer. You get "
    "the task, the plan, a log of every real tool call made, and a draft "
    "answer. Check:\n"
    "1. COMPLETENESS: does the draft address every part of the task?\n"
    "2. GROUNDING: is every number in the draft traceable to the tool log? "
    "Flag any figure that was never actually computed.\n"
    "3. PLAN ADHERENCE: were planned steps skipped?\n"
    "Reply with ONLY a JSON object, no other text:\n"
    '{"verdict": "accept" | "revise", "critique": "<specific, actionable '
    'critique if revise; empty string if accept>"}'
)


def make_plan(task: str) -> str:
    response = client.messages.create(
        model=MODEL, system=PLAN_SYSTEM, max_tokens=512,
        messages=[{"role": "user", "content": f"Task: {task}"}],
    )
    return response.content[0].text


def reflect(task: str, plan: str, tool_log: list[str], draft: str) -> dict:
    """One reflection call. Returns {"verdict": ..., "critique": ...}."""
    log_text = "\n".join(tool_log) if tool_log else "(no tool calls were made)"
    user = (
        f"Task: {task}\n\nPlan:\n{plan}\n\n"
        f"Tool call log (ground truth):\n{log_text}\n\n"
        f"Draft answer:\n{draft}"
    )
    response = client.messages.create(
        model=MODEL, system=REFLECT_SYSTEM, max_tokens=512,
        messages=[{"role": "user", "content": user}],
    )
    raw = response.content[0].text.strip()
    try:
        # Tolerate the model wrapping JSON in extra prose/markdown fences.
        start, end = raw.index("{"), raw.rindex("}") + 1
        verdict = json.loads(raw[start:end])
        assert verdict.get("verdict") in ("accept", "revise")
        return verdict
    except (ValueError, AssertionError, json.JSONDecodeError):
        # Fail open: a broken reviewer shouldn't take down the agent.
        print(f"[reflect] unparseable verdict, accepting draft. Raw: {raw!r}")
        return {"verdict": "accept", "critique": ""}


def run_agent(task: str) -> str:
    print(f"\n=== TASK ===\n{task}")
    plan = make_plan(task)
    print(f"\n=== PLAN ===\n{plan}")

    messages = [{
        "role": "user",
        "content": f"Task: {task}\n\nPlan:\n{plan}\n\nExecute the plan.",
    }]
    tool_log: list[str] = []  # ground-truth record reflection checks against
    reflections_used = 0

    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, system=EXECUTE_SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=1024,
        )
        messages.append({"role": "assistant", "content": response.content})

        # --- Branch 1: the model wants to act -> run tools, loop again. ---
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = (calculator(**block.input)
                              if block.name == "calculator"
                              else f"ERROR: unknown tool '{block.name}'")
                    entry = f"calculator({block.input.get('expression')!r}) -> {result}"
                    tool_log.append(entry)
                    print(f"[turn {turn}] {entry}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})
            continue

        # --- Branch 2: the model produced a draft answer -> reflect. ---
        draft = "".join(b.text for b in response.content if b.type == "text")
        print(f"\n[turn {turn}] DRAFT:\n{draft}")

        if reflections_used >= MAX_REFLECTIONS:
            print("[reflect] budget exhausted — accepting draft as-is.")
            return draft

        verdict = reflect(task, plan, tool_log, draft)
        reflections_used += 1

        if verdict["verdict"] == "accept":
            print(f"\n=== FINAL ANSWER (accepted on reflection "
                  f"{reflections_used}) ===\n{draft}")
            return draft

        # Revision requested: inject the critique as a user turn so the
        # executor sees exactly what to fix, then loop again. The executor
        # may answer directly or make more tool calls first — both flow
        # naturally through the same loop.
        print(f"[reflect] revise: {verdict['critique']}")
        messages.append({
            "role": "user",
            "content": (
                "A reviewer rejected your draft with this critique:\n"
                f"{verdict['critique']}\n"
                "Fix these issues. Use the calculator for any number that "
                "was not actually computed, then give a corrected answer."
            ),
        })

    return "Agent stopped: hit MAX_TURNS without an accepted answer."


if __name__ == "__main__":
    run_agent("I invest $5,000 at 4.5% annual interest, compounded yearly, "
              "for 6 years. How much do I end up with, how much of that is "
              "interest, and what percentage gain is that over the initial "
              "investment?")
