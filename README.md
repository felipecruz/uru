# agent2

A Python toolkit for research on agent composability and orchestration.

```sh
python -m pip install .  # From agent2/
```

## Example

Compare three ways to solve the same puzzle with the same model. Use your
OpenAI-compatible endpoint, model name, and key.

```python
from agent2 import Backend, back_and_forth, direct, main_sub, totals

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

## Execution models

Each agent wraps a model. The diagrams show logical handoffs carried by agent2.

### Direct

```mermaid
sequenceDiagram
    participant O as agent2
    participant A as agent(main)

    O->>A: Task
    A-->>O: Final answer
```

### Main–sub

```mermaid
sequenceDiagram
    participant O as agent2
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
last attempt, agent2 returns `gave_up`.

### Back-and-forth

```mermaid
sequenceDiagram
    participant O as agent2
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
`agent(main) → agent(sub) → agent(main) → agent(sub) → agent(main) → agent2`.
Main finalizes the last revision before returning it.

## Local server

Set `AGENT2_MAIN_BASE_URL`, `AGENT2_MAIN_MODEL`, and `AGENT2_MAIN_API_KEY`,
plus the matching `AGENT2_SUB_*` variables. Set `AGENT2_API_KEY` for clients.

```sh
agent2-server --port 8770
```

Send requests to `http://127.0.0.1:8770/v1/chat/completions` using
`agent2-direct`, `agent2-main-sub`, or `agent2-back-and-forth` as the model.
Use `max_attempts` for main–sub or `rounds` for back-and-forth.

## Development

```sh
python -m pip install -e . 'ruff>=0.14,<1'
ruff check . && ruff format --check .
python -m unittest discover -s tests
```

[MIT license](LICENSE)
