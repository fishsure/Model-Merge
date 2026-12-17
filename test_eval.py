import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import evaluate as e
from prepare import split
from registry import ROOT


class Evaluation(unittest.TestCase):
    def test_frozen(self):
        for k, n in dict(
            ske=405, scienceworld=1819, valid_seen=140, valid_unseen=134, webshop=200
        ).items():
            self.assertEqual(len(split(k)), n)
            self.assertEqual(len(set(map(str, split(k)))), n)
        for p in (ROOT / "results").glob("*.json"):
            for v in json.loads(p.read_text()).values():
                self.assertAlmostEqual(e.average(v), v["avg"])

    def test_task_metrics(self):
        self.assertIsNone(e.extract_choice("probably A"))
        self.assertEqual(e.extract_choice("Final: A <answer>b</answer>"), "B")
        self.assertEqual(
            e.metrics(
                "alfworld",
                [
                    dict(split="valid_seen", success=1),
                    dict(split="valid_unseen", success=0),
                ],
            ),
            dict(alfworld_seen=100, alfworld_unseen=0),
        )
        rows = [dict(success=1, score=100), dict(success=0, score=-100)]
        self.assertEqual(
            e.metrics("scienceworld", rows),
            dict(scienceworld_score=0, scienceworld_success=50),
        )
        self.assertEqual(
            e.metrics("webshop", [dict(success=0, score=0.75)]),
            dict(webshop_success=0, webshop_score=75),
        )

    def test_http(self):
        args = SimpleNamespace(model="test", url="http://localhost:8000/v1", timeout=10)
        with patch("urllib.request.urlopen") as mock:
            mock.return_value.__enter__.return_value.read.return_value = (
                b'{"choices":[{"finish_reason":"stop","text":"look"}]}'
            )
            self.assertEqual(e.generate(args, [1, 2], 64, "scienceworld"), "look")
            body = json.loads(mock.call_args.args[0].data)
            self.assertEqual(body["prompt"], [1, 2])
            self.assertEqual(body["stop"], ["\n", "\r"])

    def test_action(self):
        with self.assertRaises(ValueError):
            e.sw.parse_action("take OBJ")
        with self.assertRaises(ValueError):
            e.sw.parse_action("look\nlook")
