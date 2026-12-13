"""Bounded orchestration patterns for OpenAI-compatible chat endpoints.

Every public pattern returns ``(answer, trace, outcome)``. The trace records each
upstream prompt, answer, and provider-reported usage without hiding handoffs.
"""

import json
import time
from dataclasses import dataclass
from urllib import error, request
from urllib.parse import urlparse


@dataclass(frozen=True)
class Backend:
    url: str
    model: str
    key: str
    max_tokens: int = 1024
    timeout: int = 60


class UpstreamError(RuntimeError):
    """An upstream request failed or returned an unusable response."""


def chat(backend: Backend, messages: list[dict]) -> tuple[str, dict]:
    """Make one non-streaming chat request and return text with reported usage."""
    payload = {
        "model": backend.model,
        "messages": messages,
        "max_tokens": backend.max_tokens,
    }
    if urlparse(backend.url).hostname == "api.openai.com":
        payload["max_completion_tokens"] = payload.pop("max_tokens")

    req = request.Request(
        backend.url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + backend.key,
        },
    )
    try:
        for delay in (0, 5, 15, 30, 60):
            if delay:
                time.sleep(delay)
            try:
                with request.urlopen(req, timeout=backend.timeout) as response:
                    data = json.load(response)
                break
            except error.HTTPError as exc:
                if exc.code != 429 or delay == 60:
                    raise
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise UpstreamError("Upstream returned empty content")
        return content, data.get("usage") or {}
    except error.HTTPError as exc:
        raise UpstreamError(f"Upstream HTTP {exc.code}") from exc
    except (error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
        raise UpstreamError(type(exc).__name__) from exc


def _ask(
    backend: Backend, role: str, prompt: str, trace: list[dict], instructions: str
) -> str:
    messages = []
    entry = {"role": role, "prompt": prompt}
    if instructions:
        messages.append({"role": "system", "content": instructions})
        entry["instructions"] = instructions
    messages.append({"role": "user", "content": prompt})
    answer, usage = chat(backend, messages)
    trace.append({**entry, "answer": answer, "usage": usage})
    return answer


def direct(
    question: str, main: Backend, *, main_instructions: str = ""
) -> tuple[str, list[dict], str]:
    """Ask the main model once."""
    trace = []
    answer = _ask(
        main,
        "main",
        f"User request: {question}\nReturn the final answer.",
        trace,
        main_instructions,
    )
    return answer, trace, "completed"


def main_sub(
    question: str,
    main: Backend,
    sub: Backend,
    max_delegations: int = 2,
    *,
    max_attempts: int = 2,
    main_instructions: str = "",
    sub_instructions: str = "",
) -> tuple[str, list[dict], str]:
    """Delegate tasks and retry rejected answers within a shared attempt budget."""
    if not 0 <= max_delegations <= 8:
        raise ValueError("max_delegations must be 0..8")
    if type(max_attempts) is not int or not 1 <= max_attempts <= 8:
        raise ValueError("max_attempts must be an integer from 1 to 8")

    trace = []
    previous_results = []
    budget_notice = ""
    delegations = 0
    attempts = 0
    task = None
    sub_answer = ""
    for _ in range(max_attempts + 2):
        results = "\n".join(previous_results)
        if task is not None:
            results += f"\nCurrent assignment: {task}\nResult: {sub_answer}"
        prompt = (
            f"User request: {question}\n"
            f"Delegated results: {results or 'No subagent result yet.'}\n"
            f"{budget_notice}"
            f"Delegations used: {delegations}/{max_delegations}. "
            f"Submodel attempts used: {attempts}/{max_attempts}. "
            "Return ONLY JSON with action and content. Action must be delegate, "
            "accept, reject, or giveup. delegate: content is a self-contained "
            "assignment with the context the subagent needs. The original request "
            "is only available to you. accept: content is your final answer, "
            "using delegated results as needed. reject: content is "
            "feedback for retrying the current delegated task. Reject only after "
            "receiving a submodel answer. "
            "giveup: content explains why no answer is possible."
        )
        raw = _ask(main, "main", prompt, trace, main_instructions)
        try:
            decision = json.loads(raw)
        except ValueError as exc:
            raise UpstreamError("Main model returned invalid decision JSON") from exc
        if (
            not isinstance(decision, dict)
            or set(decision) != {"action", "content"}
            or not isinstance(decision["content"], str)
        ):
            raise UpstreamError("Main model returned invalid decision shape")

        action, content = decision["action"], decision["content"]
        if action == "accept":
            return content, trace, "accepted"
        if action == "giveup":
            return content, trace, "gave_up"
        if action == "reject":
            if task is None:
                raise UpstreamError("Main rejected before a submodel answer")
            if attempts >= max_attempts:
                return (
                    f"Submodel attempt limit reached. Main rejected the last answer: {content}",
                    trace,
                    "gave_up",
                )
            retry_context = (
                f"\nPrevious submodel answer: {sub_answer}\nMain's feedback: {content}"
            )
        elif action == "delegate":
            if delegations >= max_delegations or attempts >= max_attempts:
                budget_notice = (
                    "Delegation or attempt limit reached; accept or giveup.\n"
                )
                continue
            if task is not None:
                previous_results.append(f"Assignment: {task}\nResult: {sub_answer}")
            delegations += 1
            task = content
            retry_context = ""
        else:
            raise UpstreamError("Unknown main action")
        attempts += 1
        sub_answer = _ask(
            sub,
            "sub",
            f"Complete this delegated assignment: {task}{retry_context}",
            trace,
            sub_instructions,
        )
        budget_notice = ""
    return "Main model exceeded decision budget", trace, "gave_up"


def back_and_forth(
    question: str,
    first: Backend,
    second: Backend,
    rounds: int = 2,
    *,
    main_instructions: str = "",
    sub_instructions: str = "",
) -> tuple[str, list[dict], str]:
    """Run exactly ``rounds`` A→B→A cycles, then ask A for the final answer."""
    if not 1 <= rounds <= 8:
        raise ValueError("rounds must be 1..8")

    trace = []
    draft = _ask(
        first,
        "first",
        f"User request: {question}\nProduce an initial draft.",
        trace,
        main_instructions,
    )
    for i in range(rounds):
        critique = _ask(
            second,
            "second",
            f"User request: {question}\nCurrent draft: {draft}\n"
            f"Cycle {i + 1}/{rounds}. Critique and propose improvements.",
            trace,
            sub_instructions,
        )
        draft = _ask(
            first,
            "first",
            f"User request: {question}\nCurrent draft: {draft}\n"
            f"Second model feedback: {critique}\nRevise your draft.",
            trace,
            main_instructions,
        )
    final = _ask(
        first,
        "first",
        f"User request: {question}\nFinal draft: {draft}\nReturn the final answer only.",
        trace,
        main_instructions,
    )
    return final, trace, "completed"


def totals(trace: list[dict]) -> dict:
    """Sum reported usage; missing usage contributes zero and remains in trace."""
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {key: sum(item["usage"].get(key, 0) for item in trace) for key in keys} | {
        "calls": len(trace)
    }
