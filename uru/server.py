"""Local, non-streaming OpenAI-compatible facade for uru."""

import argparse
import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .core import Backend, UpstreamError, back_and_forth, direct, main_sub, totals

MODELS = {"uru-direct", "uru-main-sub", "uru-back-and-forth"}


def backends() -> tuple[Backend, Backend]:
    """Load upstream connection settings from environment variables."""

    def make(prefix: str) -> Backend:
        url = os.environ.get(prefix + "_BASE_URL", "")
        model = os.environ.get(prefix + "_MODEL", "")
        key = os.environ.get(prefix + "_API_KEY", "")
        if not url or not model or not key:
            raise ValueError(
                f"Set {prefix}_BASE_URL, {prefix}_MODEL and {prefix}_API_KEY"
            )
        return Backend(
            url,
            model,
            key,
            int(os.environ.get(prefix + "_MAX_TOKENS", "1024")),
            int(os.environ.get(prefix + "_TIMEOUT", "60")),
        )

    return make("URU_MAIN"), make("URU_SUB")


class Handler(BaseHTTPRequestHandler):
    """Serve the model list and one chat completion at a time per request."""

    def send_json(self, obj: dict, status: int = 200) -> None:
        blob = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            return self.send_json({"error": "not_found"}, 404)
        self.send_json(
            {
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "owned_by": "uru"}
                    for model in sorted(MODELS)
                ],
            }
        )

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            return self.send_json({"error": "not_found"}, 404)
        try:
            if (
                self.headers.get("Authorization")
                != "Bearer " + os.environ["URU_API_KEY"]
            ):
                return self.send_json({"error": "unauthorized"}, 401)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 100_000:
                return self.send_json({"error": "invalid_size"}, 400)

            data = json.loads(self.rfile.read(length))
            model = data.get("model")
            messages = data.get("messages")
            rounds = data.get("rounds", int(os.environ.get("URU_ROUNDS", "2")))
            if model not in MODELS or data.get("stream", False):
                raise ValueError("Unsupported model or streaming request")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a nonempty list")
            if type(rounds) is not int:
                raise ValueError("rounds must be an integer")
            main_instructions = data.get("main_instructions", "")
            sub_instructions = data.get("sub_instructions", "")
            if not isinstance(main_instructions, str) or not isinstance(
                sub_instructions, str
            ):
                raise ValueError(
                    "main_instructions and sub_instructions must be strings"
                )
            question = "\n".join(
                str(message.get("content", ""))
                for message in messages
                if isinstance(message, dict)
                and message.get("role") in ("system", "user")
            )
            if not question:
                raise ValueError("User content required")

            main, sub = backends()
            if model == "uru-direct":
                answer, trace, outcome = direct(
                    question, main, main_instructions=main_instructions
                )
            elif model == "uru-main-sub":
                max_attempts = data.get("max_attempts")
                if "max_attempts" not in data:
                    max_attempts = int(os.environ.get("URU_MAX_ATTEMPTS", "2"))
                answer, trace, outcome = main_sub(
                    question,
                    main,
                    sub,
                    max_delegations=rounds,
                    max_attempts=max_attempts,
                    main_instructions=main_instructions,
                    sub_instructions=sub_instructions,
                )
            else:
                answer, trace, outcome = back_and_forth(
                    question,
                    main,
                    sub,
                    rounds=rounds,
                    main_instructions=main_instructions,
                    sub_instructions=sub_instructions,
                )
            self.send_json(
                {
                    "id": "chatcmpl-" + uuid.uuid4().hex,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": totals(trace),
                    "uru": {"outcome": outcome, "trace": trace},
                }
            )
        except (ValueError, KeyError, TypeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except UpstreamError as exc:
            self.send_json({"error": str(exc)}, 502)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve uru patterns over a local chat API"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    if not os.environ.get("URU_API_KEY"):
        parser.error("URU_API_KEY required")
    backends()
    print(f"uru listening on http://{args.host}:{args.port}/v1", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
