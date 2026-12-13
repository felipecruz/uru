# Uru — An Agent from Agents

A Python toolkit for research on agent composability and orchestration.

```sh
python -m pip install .  # From the checkout
```

Once published, install with `pip install uru-compose`.

## Example

Compare three ways to solve the same puzzle with the same model. Use your
OpenAI-compatible endpoint, model name, and key.

```python
from uru import Backend, back_and_forth, direct, main_sub, totals

model = Backend(
    url="http://localhost:8000/v1",
    model="local-model",
    key="KEY",
)
task = """
Make 24 using 3, 3, 8, and 8 exactly once each.
Use only +, -, *, /, and parentheses. Return a single expression.
"""

for name, run, args, settings in [
    ("direct", direct, (model,), {}),
    ("main_sub", main_sub, (model, model), {"max_attempts": 2}),
    ("back_and_forth", back_and_forth, (model, model), {"rounds": 2}),
]:
    answer, trace, outcome = run(task, *args, **settings)
    usage = totals(trace)
    print(f"{name} | {outcome} | {usage['calls']} calls | {usage['total_tokens']} reported tokens")
    print(answer)
```

Score each expression by checking that it uses the four given numbers and
evaluates to 24. Across repeated trials, compare solve rate alongside calls
and reported tokens. Inspect the trace to see where delegation or critique
changed an answer.

## Role instructions

Pass `main_instructions` or `sub_instructions` as keyword arguments. They are
sent as system messages on each call for that role and recorded in the trace.
Direct uses only `main_instructions`.

```python
answer, trace, outcome = main_sub(
    task, model, model,
    main_instructions="Delegate one arithmetic subtask if you get stuck.",
    sub_instructions="Use exact fractions in your result.",
)
answer, trace, outcome = back_and_forth(
    task, model, model,
    sub_instructions="Check that the draft uses each given number exactly once.",
)
```

## Execution models

Each agent wraps a model. The diagrams show logical handoffs carried by Uru.

### Direct

```mermaid
sequenceDiagram
    participant O as Uru
    participant A as agent(main)

    O->>A: Task
    A-->>O: Final answer
```

### Main–sub

Main decides whether to delegate. Sub receives a self-contained assignment from
main and returns a result. Main can retry that assignment or combine results
from several assignments into its answer.

```mermaid
sequenceDiagram
    participant O as Uru
    participant A as agent(main)
    participant B as agent(sub)

    O->>A: Task
    opt Main delegates
        A->>B: Delegated task
        B-->>A: Answer
        loop Main rejects and attempts remain
            A->>B: Retry with feedback
            B-->>A: Revised answer
        end
    end
    A-->>O: Final answer or give-up reason
```

`max_attempts` caps total subagent calls, including first attempts and retries
(default 2, range 1–8). `max_delegations` caps new tasks. If main rejects the
last attempt, Uru returns `gave_up`.

### Back-and-forth

Sub receives the original task and main’s latest draft every round. It critiques
the draft, and main revises it.

```mermaid
sequenceDiagram
    participant O as Uru
    participant A as agent(main)
    participant B as agent(sub)

    O->>A: Task
    loop Each round
        A->>B: Draft
        B->>A: Critique
        Note right of A: Revise the draft
    end
    A-->>O: Final answer
```

With two rounds, the handoffs are
`agent(main) → agent(sub) → agent(main) → agent(sub) → agent(main) → Uru`.
Main finalizes the last revision before returning it.

## Local server

Set `URU_MAIN_BASE_URL`, `URU_MAIN_MODEL`, and `URU_MAIN_API_KEY`,
plus the matching `URU_SUB_*` variables. Set `URU_API_KEY` for clients.

```sh
uru-server --port 8770
```

Send requests to `http://127.0.0.1:8770/v1/chat/completions` using
`uru-direct`, `uru-main-sub`, or `uru-back-and-forth` as the model.
Use `max_attempts` for main–sub or `rounds` for back-and-forth.
The request also accepts `main_instructions` and `sub_instructions`.

## Development

```sh
python -m pip install -e . 'ruff>=0.14,<1'
ruff check . && ruff format --check .
python -m unittest discover -s tests
```

[MIT license](LICENSE)
