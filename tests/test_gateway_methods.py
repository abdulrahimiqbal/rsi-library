import json
import unittest

from rsi_library.gateway.methods import (
    MethodError, compatible_methods, draft_tests, execute, minimum_calls, validate_request,
)
from rsi_library.stats import minimum_wins, paired_comparison, permutation_test, sign_test


HOLDOUT = [{"input": f"private holdout input {index}", "expected": "hidden-answer"} for index in range(8)]


def request(method="auto", artifact=None, calls=24, **extra):
    return {
        "method": method,
        "artifact": artifact or {"type": "prompt", "text": "original"},
        "task": {
            "train": [{"input": "first training input", "expected": "first"}, {"input": "second training input", "expected": "second"}],
            "holdout": [dict(case) for case in HOLDOUT],
        },
        "budget": {"max_calls": calls, "max_cost_microusd": 1_000_000, "max_seconds": 30},
        "max_trials": 2,
        "objective": "exact",
        **extra,
    }


class GatewayMethods(unittest.TestCase):
    def test_archive_uses_multiple_parents_and_checks_untouched_holdout(self):
        config = validate_request(request("evolve-v1"))
        proposals = iter(("first improvement", "second improvement"))
        calls = []

        def complete(stage, messages):
            system, user = (message["content"] for message in messages)
            calls.append(stage)
            if stage == "propose":
                self.assertNotIn("private holdout input", user)
                self.assertNotIn("hidden-answer", user)
                parents = json.loads(user)["parents"]
                self.assertEqual(len(parents), calls.count("propose"))
                return json.dumps({"text": next(proposals)})
            if stage.endswith("holdout"):
                self.assertTrue(user.startswith("private holdout input"))
                self.assertNotIn("hidden-answer", system)
                return "hidden-answer" if system == "second improvement" else "miss"
            if system == "second improvement" or system == "first improvement" and user.startswith("first"):
                return user.split()[0]
            return "miss"

        result = execute(config, "evolve-v1", complete, lambda: None)
        self.assertEqual(result["trials"][2]["parent_ids"], [1, 0])
        self.assertEqual((result["baseline_holdout"], result["candidate_holdout"]), (0, 1))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["evidence"]["verdict"], "improved")
        self.assertEqual(result["evidence"]["improved_cases"], 8)
        self.assertEqual(result["evidence"]["p_value"], 1 / 256)
        self.assertEqual(result["artifact"]["text"], "second improvement")
        self.assertEqual(len(result["fixed_cases"]), 5)
        self.assertEqual(result["regressed_cases"], [])
        self.assertIn("-original", result["prompt_diff"])
        self.assertIn("+second improvement", result["prompt_diff"])
        self.assertEqual(result["model_calls"], config["budget"]["max_calls"])

    def test_oneshot_runs_single_revision_and_shorthand_expands(self):
        config = validate_request({
            "optimizer": "oneshot-v1",
            "prompt": "original",
            "target_model": "gemini-2-5-flash",
            "proposer_model": "claude-sonnet-4-5",
            "budget_usd": 0.5,
            "max_trials": 5,
            "objective": "exact",
            "task": {
                "train": [{"input": "a", "expected": "A"}],
                "holdout": [{"input": f"h{i}", "expected": "H"} for i in range(6)],
            },
        })
        self.assertEqual(config["method"], "oneshot-v1")
        self.assertEqual(config["max_trials"], 1)
        self.assertEqual(config["model"], "gemini-2-5-flash")
        self.assertEqual(config["proposer_model"], "claude-sonnet-4-5")
        self.assertEqual(config["budget"]["max_cost_microusd"], 500_000)

        proposals = 0

        def complete(stage, messages):
            nonlocal proposals
            if stage == "propose":
                proposals += 1
                return '{"text":"improved"}'
            system = messages[0]["content"]
            if stage.endswith("holdout"):
                return "H" if system == "improved" else "bad"
            return "A" if system == "improved" else "bad"

        result = execute(config, "oneshot-v1", complete, lambda: None, concurrency=3)
        self.assertEqual(proposals, 1)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["evidence"]["verdict"], "improved")

    def test_reflection_preserves_original_when_holdout_does_not_improve(self):
        config = validate_request(request("reflect-v1", calls=21))
        phases = []

        def complete(stage, messages):
            if stage == "propose":
                return '{"text":"overfits train"}'
            if stage == "candidate_train":
                return messages[-1]["content"].split()[0]
            return "miss"

        result = execute(config, "reflect-v1", complete, lambda: None, progress=phases.append)
        self.assertEqual(result["best_train"], 1)
        self.assertEqual(result["candidate"]["text"], "overfits train")
        self.assertEqual(result["artifact"], config["artifact"])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["evidence"]["verdict"], "not_improved")
        self.assertEqual(phases[-1]["stage"], "candidate_holdout")

    def test_promising_underpowered_gain_is_flagged_without_auto_adopting(self):
        config = validate_request(request("reflect-v1", calls=21))

        def complete(stage, messages):
            system, user = (message["content"] for message in messages)
            if stage == "propose":
                return '{"text":"slightly better"}'
            if stage == "candidate_train":
                return user.split()[0]
            if stage == "candidate_holdout":
                return "hidden-answer" if user[-1] in "012" else "miss"
            return "miss"

        result = execute(config, "reflect-v1", complete, lambda: None)
        evidence = result["evidence"]
        self.assertEqual((evidence["improved_cases"], evidence["regressed_cases"]), (3, 0))
        self.assertEqual(evidence["p_value"], 0.125)
        self.assertEqual(evidence["verdict"], "promising")
        self.assertGreater(evidence["recommended_extra_cases"], 0)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["artifact"], config["artifact"])

    def test_reference_free_rubric_deterministic_and_criteria_scoring(self):
        # Deterministic checks only (0 judge calls) + missing expected allowed!
        det_req = validate_request({
            "optimizer": "reflect-v1",
            "prompt": "Write a long reply.",
            "objective": "rubric",
            "scoring": {"max_words": 10, "must_not_include": ["promise"], "must_include": ["step"]},
            "max_trials": 1,
            "task": {
                "train": [{"input": "Issue 1"}, {"input": "Issue 2"}],
                "holdout": [{"input": f"Holdout issue {i}"} for i in range(6)],
            },
        })
        self.assertEqual(minimum_calls(det_req), 2 * 2 + 1 + 2 * 6)

        def det_complete(stage, messages):
            if stage == "propose":
                return '{"text":"Short concise step."}'
            if messages[0]["content"] == "Short concise step.":
                return "Next step: check billing settings."
            return "We promise to write a very long rambling paragraph that exceeds ten total words easily."

        det_res = execute(det_req, "reflect-v1", det_complete, lambda: None)
        self.assertTrue(det_res["accepted"])
        self.assertEqual(det_res["baseline_holdout"], 0.0)
        self.assertEqual(det_res["candidate_holdout"], 1.0)

        # Rubric with semantic criteria adds 1 batched _rubric call per case
        crit_req = validate_request({
            "optimizer": "reflect-v1",
            "prompt": "Write a reply.",
            "objective": "rubric",
            "scoring": {"max_words": 20, "criteria": ["Clear", "Polite"]},
            "max_trials": 1,
            "task": {
                "train": [{"input": "Train A"}],
                "holdout": [{"input": f"H{i}"} for i in range(6)],
            },
        })
        self.assertEqual(minimum_calls(crit_req), 2 * 2 + 1 + 2 * 6 * 2)

        def crit_complete(stage, messages):
            if stage == "propose":
                return '{"text":"Be clear and polite."}'
            if stage.endswith("_rubric"):
                reply = json.loads(messages[-1]["content"])["reply"]
                ok = "Happy to help" in reply
                return json.dumps({"results": [ok, ok]})
            return "Happy to help with that right away." if "polite" in messages[0]["content"] else "No."

        crit_res = execute(crit_req, "reflect-v1", crit_complete, lambda: None)
        self.assertTrue(crit_res["accepted"])
        self.assertEqual(crit_res["evidence"]["test"], "one-sided paired permutation test on holdout scores")
        self.assertAlmostEqual(crit_res["baseline_holdout"], 1 / 3)
        self.assertAlmostEqual(crit_res["candidate_holdout"], 1.0)

    def test_draft_tests_parses_and_deduplicates(self):
        def fake_drafter(stage, messages):
            self.assertEqual(stage, "draft_tests")
            return json.dumps({
                "objective": "rubric",
                "scoring": {"max_words": 30, "criteria": ["Direct"]},
                "task": {
                    "train": [{"input": "T1"}, {"input": "T1"}, {"input": "T2"}],
                    "holdout": [{"input": f"H{i}"} for i in range(6)],
                },
            })

        drafted = draft_tests({"prompt": "Reply briefly.", "goal": "Short replies"}, fake_drafter)
        self.assertEqual(drafted["objective"], "rubric")
        self.assertEqual(len(drafted["task"]["train"]), 2)
        self.assertEqual(len(drafted["task"]["holdout"]), 6)

    def test_repeated_holdout_tries_use_permutation_test(self):
        config = validate_request(request("reflect-v1", calls=53, holdout_repeats=3))
        self.assertEqual(minimum_calls(config), 2 * 2 + 1 + 2 * 8 * 3)
        tries = {}

        def complete(stage, messages):
            system, user = (message["content"] for message in messages)
            if stage == "propose":
                return '{"text":"sometimes right"}'
            if stage == "candidate_train":
                return user.split()[0]
            if stage == "candidate_holdout":
                tries[user] = tries.get(user, 0) + 1
                return "hidden-answer" if tries[user] != 2 else "miss"
            return "miss"

        result = execute(config, "reflect-v1", complete, lambda: None)
        self.assertEqual(set(tries.values()), {3})
        self.assertAlmostEqual(result["candidate_holdout"], 2 / 3)
        self.assertEqual(result["evidence"]["verdict"], "improved")
        self.assertEqual(result["model_calls"], 53)

    def test_self_revision_uses_inherited_improver(self):
        config = validate_request(request("self-revise-v1"))
        proposal_count = 0

        def complete(stage, messages):
            nonlocal proposal_count
            if stage == "propose":
                proposal_count += 1
                if proposal_count == 1:
                    return '{"text":"original","improver":"Inherited policy goes here"}'
                self.assertIn("Inherited policy goes here", messages[0]["content"])
                return '{"text":"better","improver":"A further revision"}'
            if stage == "candidate_train":
                return messages[-1]["content"].split()[0]
            return "hidden-answer" if stage == "candidate_holdout" else "miss"

        result = execute(config, "self-revise-v1", complete, lambda: None)
        self.assertEqual(result["trials"][2]["parent_ids"], [1])
        self.assertEqual(result["artifact"]["improver"], "A further revision")
        self.assertEqual(compatible_methods(validate_request({**config, "method": "auto", "artifact": result["artifact"]})), ("self-revise-v1",))

    def test_chain_passes_previous_output_and_reserves_both_holdout_passes(self):
        artifact = {"type": "prompt-chain", "steps": [{"name": "parse", "text": "parse"}, {"name": "answer", "text": "original"}]}
        config = validate_request(request("reflect-v1", artifact, calls=41))
        stages = []

        def complete(stage, messages):
            system, user = (message["content"] for message in messages)
            stages.append(stage)
            if stage == "propose":
                return '{"steps":[{"name":"parse","text":"parse"},{"name":"answer","text":"better"}]}'
            if system == "parse":
                return user.split()[0]
            data = json.loads(user)
            self.assertEqual(data["previous"], data["input"].split()[0])
            if system == "better":
                return "hidden-answer" if stage == "candidate_holdout" else data["previous"]
            return "miss"

        self.assertEqual(minimum_calls(config), 41)
        with self.assertRaisesRegex(MethodError, "needs at least 41"):
            execute(config, "reflect-v1", complete, lambda: None, call_capacity=40)
        result = execute(config, "reflect-v1", complete, lambda: None, call_capacity=41)
        self.assertTrue(result["accepted"])
        self.assertEqual(len(stages), 41)

    def test_request_rejects_leakage_small_holdout_and_incompatible_method(self):
        payload = request()
        payload["task"]["holdout"][0]["input"] = " FIRST   training input "
        with self.assertRaisesRegex(MethodError, "unique"):
            validate_request(payload)

        small = request()
        small["task"]["holdout"] = small["task"]["holdout"][:5]
        with self.assertRaisesRegex(MethodError, "between 6 and 64"):
            validate_request(small)

        with self.assertRaisesRegex(MethodError, "holdout_repeats"):
            validate_request(request(holdout_repeats=6))

        artifact = {"type": "prompt", "text": "task", "improver": "custom editor"}
        with self.assertRaisesRegex(MethodError, "does not support"):
            validate_request(request("reflect-v1", artifact))


class PairedEvidence(unittest.TestCase):
    def test_sign_test_and_permutation_test(self):
        self.assertEqual(sign_test(0, 0), 1.0)
        self.assertEqual(sign_test(5, 0), 1 / 32)
        self.assertEqual(sign_test(6, 1), 8 / 128)
        self.assertEqual(minimum_wins(8), 5)
        self.assertIsNone(minimum_wins(4))
        self.assertAlmostEqual(permutation_test([0.5, 0.5, 0.5, 0.5, 0.5]), 1 / 32)
        # Large positive gains vs tiny regression should still reach significance in permutation test!
        p = permutation_test([0.8, 0.8, 0.7, 0.6, 0.5, -0.05])
        self.assertLess(p, 0.05)

    def test_verdicts(self):
        self.assertEqual(paired_comparison([0] * 8, [1] * 5 + [0] * 3)["verdict"], "improved")
        self.assertEqual(paired_comparison([0] * 8, [1] * 4 + [0] * 4)["verdict"], "promising")
        self.assertEqual(paired_comparison([1] * 8, [1] * 8)["verdict"], "not_improved")
        mixed = paired_comparison([1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1])
        self.assertEqual((mixed["improved_cases"], mixed["regressed_cases"]), (6, 2))
        self.assertEqual(mixed["verdict"], "inconclusive")
