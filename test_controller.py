"""Offline unit tests only. Scripted replies and fake tools never call Ollama."""
import json
import unittest
from unittest.mock import Mock, call, patch

from react_agent import AVAILABLE_TOOLS, parse_reply, run_agent_loop, reply_schema


DONE = "Thought: Report the result.\nFinal Answer: Complete."


def action(name="fit", **args):
    return json.dumps({"Thought": "Test one call.", "Action": name, "Action Input": args})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.fit = Mock(return_value={"ok": True})
        registry = patch.dict(AVAILABLE_TOOLS, {"fit": self.fit}, clear=True)
        registry.start()
        self.addCleanup(registry.stop)

    def simulate(self, replies, **options):
        self.ask = Mock(side_effect=[(reply, {"seconds": 0}) for reply in replies])
        return run_agent_loop("Offline check", ask=self.ask, log=lambda line: None, **options)

    def test_labelled_input_and_answer(self):
        reply = 'Thought: Fit one model.\nAction: fit\nAction Input: {"epochs": 5}'
        parsed = parse_reply(reply)
        self.assertEqual(parsed["Action"], "fit")
        self.assertEqual(parsed["Action Input"], {"epochs": 5})
        self.assertEqual(parse_reply(DONE)["Final Answer"], "Complete.")

    def test_malformed_input(self):
        self.simulate(['Thought: Test.\nAction: fit\nAction Input: {invalid}', DONE])
        self.fit.assert_not_called()
        self.assertIn("format_error", self.ask.call_args.args[0])

    def test_unknown_tool(self):
        results, _, _ = self.simulate([action("unknown"), DONE])
        self.assertEqual(results, [])
        self.fit.assert_not_called()
        self.assertIn("format_error", self.ask.call_args.args[0])

    def check_retry(self, error, bad, good, hint):
        self.fit.side_effect = [error, {"ok": True}]
        results, _, _ = self.simulate([action(**bad), action(**good), DONE])
        prompt, choices = self.ask.call_args_list[1].args
        self.assertEqual(choices, ["fit"])
        self.assertIn(str(error), prompt)
        self.assertIn(hint, prompt)
        self.assertEqual(self.fit.call_args_list, [call(**bad), call(**good)])
        self.assertEqual(results, [("fit", good, {"ok": True})])

    def test_invalid_parameter(self):
        self.check_retry(ValueError("Invalid dropout"), {"dropout": 1.2},
                         {"dropout": 0.3}, "invalid value")

    def test_shape_mismatch(self):
        self.check_retry(ValueError("Shape mismatch"), {"input_dim": 99},
                         {}, "Remove input_dim")

    def test_nan_loss(self):
        self.check_retry(FloatingPointError("NaN loss"), {"lr": 0.01},
                         {"lr": 0.001}, "lr=0.001")

    def test_required_work_and_duplicate(self):
        iris, wine = {"dataset_name": "iris"}, {"dataset_name": "wine"}
        replies = [action(**iris), DONE, action(**iris), action(**wine), DONE]
        results, times, _ = self.simulate(replies, required=[("fit", iris), ("fit", wine)])
        self.assertEqual(len(times), 5)
        self.assertEqual(len(results), 2)
        self.assertEqual(self.fit.call_args_list, [call(**iris), call(**wine)])

    def test_maximum_steps(self):
        with self.assertRaises(RuntimeError):
            self.simulate(["bad reply", "bad reply", DONE], max_iterations=2)
        self.assertEqual(self.ask.call_count, 2)

    def test_shared_split(self):
        fields = {"dataset_name": "wine", "model_type": "random_forest"}
        name = "train_sklearn_model"
        with patch.dict(AVAILABLE_TOOLS, {name: self.fit}):
            self.simulate([action(name, **fields, test_size=0.4), action(name, **fields), DONE],
                          required=[(name, dict(fields, test_size=0.2))])
        self.fit.assert_called_once_with(**fields)
        self.assertEqual(self.ask.call_count, 3)

    def test_remaining_pairs(self):
        key = "train_sklearn_model"
        jobs = [(key, {"dataset_name": d, "model_type": m, "test_size": 0.2})
                for d, m in [("iris", "random_forest"), ("wine", "decision_tree")]]
        def classifier(dataset_name, model_type, test_size=0.2):
            return {}
        with patch.dict(AVAILABLE_TOOLS, {key: classifier}):
            variants = reply_schema([key], jobs)["properties"]["Action Input"]["anyOf"]
        self.assertEqual(len(variants), 2)
        for variant, (_, args) in zip(variants, jobs):
            self.assertEqual(variant["properties"]["dataset_name"]["enum"], [args["dataset_name"]])
            self.assertEqual(variant["properties"]["model_type"]["enum"], [args["model_type"]])


if __name__ == "__main__":
    unittest.main()
