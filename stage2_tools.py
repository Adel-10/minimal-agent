"""
Stage 2: Add a real tool — the agent can now ACT on the world.

What changed vs stage 1:
  - We define a TOOL (calculator) and pass its JSON schema to the API.
  - Execution is no longer one call; it's a LOOP. The model can respond with
    stop_reason == "tool_use" (meaning "run this tool for me and tell me what
    happened") instead of a final answer. We run the tool, append the result,
    and call the model again. This request → tool → result → request cycle IS
    the agent loop that every framework wraps.

Key mechanics to notice:
  1. The model NEVER executes anything. It emits a structured request
     ({"name": "calculator", "input": {"expression": "..."}}); OUR Python
     code runs it. This is why tool outputs can't be hallucinated *in this
     step*: the tool_result block we append comes from real execution, not
     from the model. (The model can still misuse or misread results — that's
     what stage 3's reflection guards.)
  2. State lives in `messages`. The conversation list is the agent's entire
     working memory. Each iteration appends the assistant's tool request and
     our tool result, so the model always sees the full history of what it
     tried and what came back.
  3. MAX_TURNS is the guard against infinite loops. A model can get stuck
     calling the same tool forever (e.g., a tool that keeps erroring).
     A hard iteration cap is the simplest, most reliable circuit breaker.

Run:  ANTHROPIC_API_KEY=sk-... python stage2_tools.py
"""

import ast
import operator

import anthropic

MODEL = "claude-sonnet-4-6"
MAX_TURNS = 8  # circuit breaker: hard cap on loop iterations
client = anthropic.Anthropic()


# --------------------------------------------------------------------------
# The tool itself: a SAFE calculator.
# Never use eval() on model-generated strings — a model (or a prompt-injected
# user) could emit arbitrary code. We parse the expression into an AST and
# only evaluate a whitelist of arithmetic node types.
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
    """Tools should return strings and NEVER raise: an exception here would
    crash the loop, but an 'ERROR: ...' string goes back to the model, which
    can read it and try a corrected expression. Errors-as-data keeps the
    loop self-healing."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval")))
    except Exception as e:
        return f"ERROR: {e}"


# The schema the model sees. The description matters a lot: it's the only
# documentation the model has for when/how to use the tool.
TOOLS = [{
    "name": "calculator",
    "description": (
        "Evaluate an arithmetic expression. Supports + - * / // % ** and "
        "parentheses, numbers only (no variables or functions). Use this for "
        "ANY arithmetic instead of computing in your head — mental math on "
        "large numbers is unreliable."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The expression, e.g. '(17.5 * 12) / 3'",
            }
        },
        "required": ["expression"],
    },
}]


def make_plan(task: str) -> str:
    """Same planning step as stage 1, but now the planner knows which tools
    exist, so plans can include 'use the calculator for step 2'."""
    system = (
        "You are the planning module of an agent. The agent has one tool: a "
        "calculator for arithmetic. Produce a short numbered plan (2-5 steps) "
        "for the task, noting where the calculator should be used. Do NOT "
        "answer the task — only plan."
    )
    response = client.messages.create(
        model=MODEL, system=system, max_tokens=512,
        messages=[{"role": "user", "content": f"Task: {task}"}],
    )
    return response.content[0].text


def run_agent(task: str) -> str:
    print(f"\n=== TASK ===\n{task}")
    plan = make_plan(task)
    print(f"\n=== PLAN ===\n{plan}")

    system = (
        "You are the execution module of an agent. Follow the given plan. "
        "Use the calculator tool for all arithmetic. When you have the final "
        "answer, state it plainly."
    )
    # `messages` is the agent's working memory; everything appends here.
    messages = [{
        "role": "user",
        "content": f"Task: {task}\n\nPlan:\n{plan}\n\nExecute the plan.",
    }]

    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, system=system, messages=messages,
            tools=TOOLS, max_tokens=1024,
        )
        # Echo the assistant's turn (including tool requests) into memory.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            # The model asked us to run one or more tools. Run them ALL and
            # answer each request by its id (the API requires a result for
            # every tool_use block).
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    if block.name == "calculator":
                        result = calculator(**block.input)
                    else:
                        result = f"ERROR: unknown tool '{block.name}'"
                    print(f"\n[turn {turn}] calculator({block.input.get('expression')!r}) -> {result}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})
            continue  # loop: let the model see the results and decide next move

        # No tool requested -> the model believes it's done. Extract the text.
        answer = "".join(b.text for b in response.content if b.type == "text")
        print(f"\n=== ANSWER (after {turn + 1} turn(s)) ===\n{answer}")
        return answer

    return "Agent stopped: hit MAX_TURNS without finishing (circuit breaker)."


if __name__ == "__main__":
    # A task where mental math typically fails — forces real tool use.
    run_agent("A laptop costs $1,847. It's discounted 15%, then a 8.25% sales "
              "tax is applied to the discounted price. What is the final "
              "price, and how much total did the discount save compared to "
              "buying at full price with the same tax?")
