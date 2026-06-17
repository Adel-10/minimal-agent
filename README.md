# Minimal Agent Loop

A working LLM agent built from scratch in pure Python — no LangChain, no framework, just the `anthropic` SDK and ~230 lines. The goal was to understand what an "agent" actually *is* by building the loop by hand instead of importing one.

It's structured as three runnable stages, each adding one concept on top of the last. You can `diff` consecutive files to see exactly what each idea costs in code:

```bash
diff stage1_skeleton.py stage2_tools.py    # what "tools + a loop" adds
diff stage2_tools.py stage3_reflection.py  # what "reflection" adds
```

## What it does

Given a task, the agent plans an approach, executes it (calling a calculator tool for any real arithmetic), then has a separate reviewer check the draft before returning a final answer. The headline insight: an agent isn't a magic object — it's **sequenced LLM calls with different system prompts sharing one piece of state** (the message history).

| Stage | Adds | Core idea |
|---|---|---|
| `stage1_skeleton.py` | plan → execute | Splitting planning from execution so you can debug "bad plan" vs. "bad execution" separately. |
| `stage2_tools.py` | a tool + the agent loop | The model emits a structured tool *request*; your code runs it and feeds the result back. That handshake is the entire tool-use abstraction. |
| `stage3_reflection.py` | a reviewer call | A draft isn't trusted until a fresh call checks it for completeness, grounding, and plan adherence. |

## The loop

```
  task
   │
   ▼
 PLAN ───────────────────────────────────────────────┐
   │  (numbered steps, notes where the tool is needed) │
   ▼                                                   │ plan threaded
 EXECUTE ◀────────────────────────────┐                │ into every
   │                                  │ append         │ later step
   ├─ stop_reason == "tool_use"? ─────┤ tool_result    │
   │     run tool in MY python,       │ and loop       │
   │     append result ───────────────┘                │
   │                                                   │
   └─ plain-text draft ──▶ REFLECT ◀───────────────────┘
                            │  (task + plan + real tool log + draft)
                            │
              ┌── accept ───┴─── revise ──┐
              ▼                            ▼
          FINAL ANSWER         inject critique as a user
                               turn, loop back to EXECUTE
```

Two hard caps keep it from running away: `MAX_TURNS` (the executor can't tool-call forever) and `MAX_REFLECTIONS` (a too-picky reviewer can't demand revisions forever).

## Decisions I'd call out

**Tools return errors as data, not exceptions.** The calculator returns `"ERROR: ..."` strings instead of raising. An exception would crash the loop; an error string goes back into the message history, where the model reads it and retries with a corrected expression. That one choice is the difference between a brittle loop and a self-healing one — the agent recovers from its own mistakes without any special handling code.

**Reflection is a *separate* call with a clean transcript, not "are you sure?" in the same chat.** A model reviewing its own in-context answer tends to rubber-stamp it — it's already committed and biased toward defending the draft. So the reviewer gets a fresh call, a different role ("you are a strict reviewer"), and a minimal view: just the task, the plan, the *real* tool-call log, and the draft. That tool log is the key — it lets the reviewer catch the sneakiest failure mode, where the model skips the calculator and quietly does mental math. The model can't fake a tool result, so any number in the draft that isn't in the log is a red flag.

(One more worth a mention: the calculator parses an AST and whitelists arithmetic nodes rather than calling `eval()` on model output — `eval` on a generated string is a code-injection hole.)

## What I'd add next

- **A web search tool.** With two tools, the model has to *choose* between them, which makes the tool descriptions suddenly matter a lot — and grounding-by-reflection gets far more interesting once answers cite real sources.
- **Real task decomposition.** Have the planner emit structured JSON steps and run the executor loop *per step*, threading each result into the next. That's the jump from a single-loop agent to an orchestrated one, and it surfaces the real design questions: what state passes between steps, and what happens when step 3 invalidates step 1?
- **Context management.** The message history grows unbounded on long runs, eventually hurting cost, latency, and quality. Production agents summarize or truncate old turns — the one guard this project deliberately leaves out.

## Running it

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...   # from console.anthropic.com
python stage1_skeleton.py             # then stage2, then stage3
```

Each stage has a sample task hardcoded at the bottom — swap it to try your own.
