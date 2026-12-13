import io
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from uru.core import Backend, back_and_forth, chat, direct, main_sub, totals

A = Backend("http://a.invalid/v1", "main", "k")
B = Backend("http://b.invalid/v1", "sub", "k")


class UruTests(TestCase):
    def test_chat_retries_temporary_capacity_rejection(self):
        response = io.BytesIO(
            b'{"choices":[{"message":{"content":"OK"}}],"usage":{"total_tokens":2}}'
        )
        rejected = HTTPError(
            "http://a.invalid/v1/chat/completions", 429, "capacity", {}, None
        )
        with (
            patch(
                "uru.core.request.urlopen", side_effect=[rejected, response]
            ) as upstream,
            patch("uru.core.time.sleep") as sleep,
        ):
            answer, usage = chat(A, [{"role": "user", "content": "Hi"}])
        self.assertEqual((answer, usage["total_tokens"]), ("OK", 2))
        self.assertEqual(upstream.call_count, 2)
        sleep.assert_called_once_with(5)

    def test_main_delegates_then_accepts(self):
        answers = iter(
            [
                '{"action":"delegate","content":"Compute 2+2"}',
                "4",
                '{"action":"accept","content":"4"}',
            ]
        )
        with patch(
            "uru.core.chat",
            side_effect=lambda b, m: (next(answers), {"total_tokens": 3}),
        ):
            answer, trace, status = main_sub("What is 2+2?", A, B, 1)
        self.assertEqual((answer, status), ("4", "accepted"))
        self.assertEqual([x["role"] for x in trace], ["main", "sub", "main"])
        self.assertEqual(totals(trace)["total_tokens"], 9)

    def test_main_retries_rejected_task_with_feedback(self):
        responses = [
            ('{"action":"delegate","content":"Compute 2+2"}', {}),
            ("5", {}),
            ('{"action":"reject","content":"Check the addition"}', {}),
            ("4", {}),
            ('{"action":"accept","content":"4"}', {}),
        ]
        with patch("uru.core.chat", side_effect=responses):
            answer, trace, status = main_sub("What is 2+2?", A, B, 1, max_attempts=2)
        self.assertEqual((answer, status), ("4", "accepted"))
        self.assertEqual(
            [entry["role"] for entry in trace], ["main", "sub", "main", "sub", "main"]
        )
        self.assertIn("Compute 2+2", trace[3]["prompt"])
        self.assertIn("Previous submodel answer: 5", trace[3]["prompt"])
        self.assertIn("Check the addition", trace[3]["prompt"])

    def test_main_gives_up_on_final_rejection(self):
        responses = [
            ('{"action":"delegate","content":"Compute 2+2"}', {}),
            ("5", {}),
            ('{"action":"reject","content":"Check the addition"}', {}),
        ]
        with patch("uru.core.chat", side_effect=responses) as chat:
            answer, _, status = main_sub("What is 2+2?", A, B, max_attempts=1)
        self.assertEqual(status, "gave_up")
        self.assertIn("Check the addition", answer)
        self.assertEqual(chat.call_count, 3)

    def test_main_sub_scopes_assignments_and_keeps_results(self):
        responses = [
            ('{"action":"delegate","content":"Derive the numerator"}', {}),
            ("Numerator is 8", {}),
            ('{"action":"delegate","content":"Derive the denominator"}', {}),
            ("Denominator is 1/3", {}),
            ('{"action":"accept","content":"24"}', {}),
        ]
        with patch("uru.core.chat", side_effect=responses) as upstream:
            answer, trace, _ = main_sub(
                "Solve the original puzzle",
                A,
                B,
                main_instructions="Split the calculation",
                sub_instructions="Use exact fractions",
            )
        self.assertEqual(answer, "24")
        for index, assignment in [
            (1, "Derive the numerator"),
            (3, "Derive the denominator"),
        ]:
            self.assertEqual(
                upstream.call_args_list[index].args[1],
                [
                    {"role": "system", "content": "Use exact fractions"},
                    {
                        "role": "user",
                        "content": f"Complete this delegated assignment: {assignment}",
                    },
                ],
            )
        self.assertIn("Numerator is 8", trace[-1]["prompt"])
        self.assertIn("Denominator is 1/3", trace[-1]["prompt"])
        self.assertEqual(trace[-1]["instructions"], "Split the calculation")

    def test_back_and_forth_reviewer_gets_original_task_and_draft(self):
        responses = [("draft", {}), ("critique", {}), ("revision", {}), ("final", {})]
        with patch("uru.core.chat", side_effect=responses) as upstream:
            _, trace, _ = back_and_forth(
                "Solve the original puzzle",
                A,
                B,
                1,
                main_instructions="Show your arithmetic",
                sub_instructions="Check every digit",
            )
        messages = [call.args[1] for call in upstream.call_args_list]
        self.assertEqual(
            [call[0]["content"] for call in messages],
            [
                "Show your arithmetic",
                "Check every digit",
                "Show your arithmetic",
                "Show your arithmetic",
            ],
        )
        self.assertEqual(messages[1][0]["role"], "system")
        self.assertIn("Solve the original puzzle", messages[1][1]["content"])
        self.assertIn("Current draft: draft", messages[1][1]["content"])
        self.assertEqual(trace[1]["instructions"], "Check every digit")

    def test_main_budget_exhaustion_is_a_recorded_giveup(self):
        responses = [
            ('{"action":"delegate","content":"Compute 2+2"}', {}),
            ("4", {}),
            ('{"action":"delegate","content":"Try again"}', {}),
            ('{"action":"delegate","content":"Try again"}', {}),
            ('{"action":"delegate","content":"Try again"}', {}),
        ]
        with patch("uru.core.chat", side_effect=responses):
            answer, trace, status = main_sub("What is 2+2?", A, B, 1, max_attempts=2)
        self.assertEqual(status, "gave_up")
        self.assertIn("decision budget", answer)
        self.assertEqual(
            [entry["role"] for entry in trace], ["main", "sub", "main", "main", "main"]
        )

    def test_max_attempts_requires_an_integer_in_range(self):
        for attempts in (0, 9, True, 2.0, None):
            with (
                self.subTest(attempts=attempts),
                self.assertRaisesRegex(ValueError, "max_attempts"),
            ):
                main_sub("q", A, B, max_attempts=attempts)

    def test_back_and_forth_call_bound(self):
        with patch("uru.core.chat", side_effect=[(str(i), {}) for i in range(6)]):
            answer, trace, status = back_and_forth("q", A, B, 2)
        self.assertEqual(answer, "5")
        self.assertEqual(len(trace), 6)
        self.assertEqual(
            [x["role"] for x in trace],
            ["first", "second", "first", "second", "first", "first"],
        )

    def test_direct_is_one_call(self):
        with patch("uru.core.chat", return_value=("answer", {})) as upstream:
            answer, trace, status = direct("q", A)
        self.assertEqual((answer, status, len(trace)), ("answer", "completed", 1))
        upstream.assert_called_once_with(
            A,
            [{"role": "user", "content": "User request: q\nReturn the final answer."}],
        )
        self.assertNotIn("instructions", trace[0])

    def test_limits(self):
        with self.assertRaises(ValueError):
            back_and_forth("q", A, B, 0)
        with self.assertRaises(ValueError):
            main_sub("q", A, B, 9)
