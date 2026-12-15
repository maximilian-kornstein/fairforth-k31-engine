import json
import unittest
import field_test as f


class Checks(unittest.TestCase):
    def test_units(self):
        plan = f.projections(512, 24, .5, 100)
        self.assertAlmostEqual(plan["weights_gib"], 415.465, places=3)
        self.assertAlmostEqual(plan["ideal_download_hours"], 9.913, places=3)
        self.assertAlmostEqual(plan["transfer_only_tokens_s"], 6.796, places=3)

    def test_speed(self):
        def post(route, body):
            if route == "/tokenize":
                return {"tokens": [11]*513}
            self.assertEqual(len(body["prompt"]), 512)
            self.assertFalse(body["cache_prompt"])
            return dict(truncated=False, tokens=[1]*128, timings=dict(prompt_n=512, predicted_n=128,
                        cache_n=0, prompt_per_second=20, predicted_per_second=4))
        self.assertEqual(f.speed(post, 3)["median_generation_tps"], 4)
        for bad in [dict(cache_n=1), dict(predicted_n=127), dict(prompt_per_second=float("nan"))]:
            def broken(r, b):
                out = post(r, b)
                if "timings" in out:
                    out["timings"].update(bad)
                return out
            with self.assertRaises(ValueError):
                f.speed(broken, 1)

    def test_context(self):
        def post(route, data):
            if route == "/tokenize":
                return {"tokens": list(data["content"])}
            text = "".join(data["prompt"])
            self.assertEqual(len(text), 32768-64)
            self.assertLess(len(text)+data["n_predict"], 32768)
            code = text.split("blue folder is ")[1].split(".")[0]
            return dict(truncated=False, content=code, timings=dict(prompt_n=len(text),
                        cache_n=0, predicted_n=4, prompt_per_second=1))
        for depth in [.1, .5, .9]:
            self.assertTrue(f.retrieval(post, 32768, depth)["exact_first_line"])

    def test_tool_roundtrip(self):
        def post(route, data):
            self.assertEqual(route, "/v1/chat/completions")
            messages = data["messages"]
            number = dict(f.CASES)[messages[0]["content"]]
            reply = dict(role="assistant", content="READY")
            if len(messages) > 1:
                reply["content"] = json.loads(messages[-2]["content"])["pickup_code"]
            elif number:
                reply.update(tool_calls=[dict(id="1", type="function", function=dict(
                    name="lookup_parcel", arguments=json.dumps({"number": number})))])
            return {"choices": [dict(finish_reason="stop", message=reply)]}
        result = f.tools(post)
        self.assertEqual(result["followups_of_5"], 5)
        self.assertTrue(result["control"])
        self.assertEqual(f.tools(lambda *_: {})["calls_of_5"], 0)
        def wrong(r, b):
            res = post(r, b)
            for call in res["choices"][0]["message"].get("tool_calls", []):
                call["function"]["arguments"] = '{"number": "wrong"}'
            return res
        self.assertEqual(f.tools(wrong)["calls_of_5"], 0)

    def test_numeric(self):
        self.assertEqual(f.numeric("#### 1,234.0"), 1234)
        self.assertIsNone(f.numeric("#### 1,2"))
        self.assertIsNone(f.numeric("probably 1234"))
