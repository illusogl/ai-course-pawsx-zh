"""只测接口与判分，模拟响应不写入真实实验记录。"""
import json
import unittest
from unittest.mock import patch

from evaluate import align, score
from run import CORPUS, WEIGHTS, CaseLibrary, Model, run_item


def response(content):
    return {"usage": {"prompt_tokens": 15, "completion_tokens": 3},
            "choices": [{"message": {"content": content}}]}


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = CaseLibrary(CORPUS)
        cls.weights = json.loads(WEIGHTS.read_bytes())

    def setUp(self):
        self.model = Model("http://localhost", "deepseek-flash", None, False, 0)
        self.row = {"id": 0, "input": {"text_pair": ["甲前往乙地", "乙前往甲地"]}}

    def test_denominator(self):
        ids = list(range(7))
        rows = [{"id": i, "output": {"label": y}}
                for i, y in [(0, 0), (1, 1), (2, 0), (2, 0), (3, False), (4, "0"), (5, 0)]]
        traces = [{"id": i, "status": "timeout" if i == 5 else "ok"} for i in ids]
        labels = align(ids, rows, traces)
        self.assertEqual(labels, [0, 1, None, None, None, None, None])
        self.assertEqual(score([0] * 7, labels)["accuracy"], 1 / 7)

    def test_timeout(self):
        with patch.object(self.model, "request", side_effect=TimeoutError) as request:
            result, trace = run_item(self.row, self.model, self.library, None)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(trace["status"], "timeout")
        self.assertEqual(result, {"id": 0, "output": None})
        self.assertIsNone(trace["usage"]["cost"])

    def test_retry_and_count(self):
        replies = [response('{"tool":"retrieve_similar","mode":"topic"}'),
                   response('{"label":"0"}'), response('{"label":0}')]
        with patch.object(self.model, "request", side_effect=replies):
            result, trace = run_item(self.row, self.model, self.library, None)
        self.assertEqual(result, {"id": 0, "output": {"label": 0}})
        self.assertEqual(trace["usage"], {"tokens_in": 45, "tokens_out": 9, "tool_calls": 1, "cost": None})
        self.assertEqual([e["step"] for e in trace["events"] if e["event"] == "model"],
                         ["plan", "answer", "answer"])

    def test_margin_inclusive(self):
        for score_value, label in [(-0.8, 0), (0.2, 1)]:
            with patch("run.decision_score", return_value=score_value), patch.object(self.model, "request") as req:
                result, trace = run_item(self.row, self.model, self.library, self.weights)
            req.assert_not_called()
            self.assertEqual(result["output"], {"label": label})
            self.assertTrue(trace["events"][0]["direct"])

    def test_invalid_pair(self):
        result, trace = run_item({"item_id": "bad", "text_pair": ["", "乙"]},
                                 self.model, self.library, self.weights)
        self.assertIsNone(result["output"])
        self.assertEqual(trace["status"], "error")


if __name__ == "__main__":
    unittest.main()
