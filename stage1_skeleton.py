"""
Stage 1: The skeleton — PLAN, then ANSWER. No tools yet.

The whole point of this stage is to see the shape of an agent before any
tool machinery exists. An "agent" at its core is just:

    1. a PLANNING call  (decide what to do)
    2. an EXECUTION call (do it)

Why separate planning from execution into two LLM calls instead of one?
  - You can inspect/log the plan independently. When the agent fails later,
    the first debugging question is always "was the plan bad, or did the
    execution drift from a good plan?" One combined call makes that opaque.
  - The plan acts as a contract. In stage 3, the reflection step will check
    the answer *against the plan* — that check is impossible if the plan
    only ever existed implicitly inside one big completion.
  - It mirrors how real agent frameworks work under the hood: they're all
    just sequenced LLM calls with different system prompts and shared state.

Run:  ANTHROPIC_API_KEY=sk-... python stage1_skeleton.py
"""

import anthropic

MODEL = "claude-sonnet-4-6"   # any current Claude model works
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def call_llm(system: str, user: str, max_tokens: int = 1024) -> str:
    """One stateless LLM call. Every 'agent step' is ultimately just this."""
    response = client.messages.create(
        model=MODEL,
        system=system,
        messages=[{"role": "user", "content": user}],
        max_tokens=max_tokens,
    )
    return response.content[0].text


def make_plan(task: str) -> str:
    """PLANNING step: ask the model to think about HOW before doing."""
    system = (
        "You are the planning module of an agent. Given a task, produce a "
        "short numbered plan (2-5 steps) for how to answer it. Do NOT answer "
        "the task itself — only plan. Be concrete about what each step needs."
    )
    return call_llm(system, f"Task: {task}")


def execute_plan(task: str, plan: str) -> str:
    """EXECUTION step: answer the task, guided by the plan."""
    system = (
        "You are the execution module of an agent. You are given a task and "
        "a plan written by the planning module. Follow the plan and produce "
        "the final answer. Be direct and complete."
    )
    user = f"Task: {task}\n\nPlan:\n{plan}\n\nNow produce the final answer."
    return call_llm(system, user)


def run_agent(task: str) -> str:
    print(f"\n=== TASK ===\n{task}")

    plan = make_plan(task)
    print(f"\n=== PLAN ===\n{plan}")

    answer = execute_plan(task, plan)
    print(f"\n=== ANSWER ===\n{answer}")
    return answer


if __name__ == "__main__":
    # Try it on something multi-part so the plan is actually visible/useful.
    run_agent("Explain the difference between supervised and reinforcement "
              "learning, and give one real-world example of each.")
