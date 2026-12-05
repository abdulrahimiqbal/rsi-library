"""End-to-end tests for REST API, MCP server, Stripe Checkout/webhooks, and proposer/target routing."""

import hashlib
import hmac
import json
import os
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs
from urllib.request import Request, urlopen

from rsi_library.gateway.api import Gateway
from rsi_library.gateway.billing import StripeBilling
from rsi_library.gateway.methods import validate_request
from rsi_library.gateway.providers import load_models
from rsi_library.gateway.routing import Adapter, choose, load_adapters
from rsi_library.gateway.store import Store
from rsi_library.gateway.worker import Worker


def job(model="target-fast", proposer=None, *, template=None, goal=None, steering_note=None):
    payload = {
        "method": "reflect-v1",
        "artifact": {"type": "prompt", "text": "Always return account."},
        "task": {
            "train": [{"input": "Please resend the invoice", "expected": "billing"}],
            "holdout": [{"input": f"Unique holdout {index}: why was I charged?", "expected": "billing"} for index in range(8)],
        },
        "budget": {"max_calls": 19, "max_cost_microusd": 500_000, "max_seconds": 20},
        "max_trials": 1,
        "model": model,
        "objective": "exact",
    }
    if proposer:
        payload["proposer_model"] = proposer
    if template:
        payload["template"] = template
    if goal:
        payload["goal"] = goal
    if steering_note:
        payload["steering_note"] = steering_note
    return payload


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer local-test-token":
            self.send_error(403)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append(payload)
        system = payload["messages"][0]["content"]
        if "high-signal evaluation dataset" in system:
            output = json.dumps({
                "objective": "normalized",
                "scoring": {},
                "task": {
                    "train": [{"input": "Resend invoice", "expected": "billing"}, {"input": "Reset password", "expected": "account"}],
                    "holdout": [{"input": f"Drafted holdout {i}", "expected": "billing"} for i in range(6)],
                },
            })
        elif "training evidence" in system:
            output = json.dumps({"text": "Return billing for invoices or charges."})
        else:
            output = "billing" if "Return billing" in system else "account"
        body = {"choices": [{"message": {"content": output}}]}
        if self.server.include_usage:
            body["usage"] = {"prompt_tokens": 20, "completion_tokens": 5}
        encoded = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class FakeStripe(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/checkout/sessions" or self.headers.get("Authorization") != "Bearer sk_test_local":
            self.send_error(401)
            return
        raw = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        form = parse_qs(raw)
        self.server.sessions.append(form)
        encoded = json.dumps({
            "id": "cs_test_999",
            "url": "https://checkout.stripe.com/c/pay/cs_test_999",
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class GatewayRouting(unittest.TestCase):
    def test_auto_records_benchmark_and_pin_overrides_it(self):
        models = load_models(None, demo=True)
        payload = {**job("demo"), "method": "auto"}
        evidence = [{
            "benchmark": "prompt-baseline-v1", "method": "evolve-v1",
            "model_fingerprint": models["demo"].fingerprint, "artifact_type": "prompt",
            "objective": "exact", "runs": 3, "mean_gain": 0.25,
            "cost_microusd": 0, "calls": 5,
        }]
        adapters = load_adapters()
        selected = choose(validate_request(payload), adapters, models, evidence)
        self.assertEqual(selected["method"], "evolve-v1")
        self.assertEqual(selected["benchmark"], "prompt-baseline-v1")
        pinned = choose(validate_request({**payload, "method": "reflect-v1"}), adapters, models, evidence)
        self.assertEqual(pinned["method"], "reflect-v1")
        self.assertIsNone(pinned["benchmark"])
        private_job = validate_request({**payload, "data_policy": "zero-retention"})
        self.assertEqual(choose(private_job, adapters, models, evidence)["model"], "demo")
        with self.assertRaisesRegex(ValueError, "provider policy"):
            choose(private_job, adapters, {"demo": replace(models["demo"], retention="unspecified")}, evidence)

    def test_external_optimizer_only_gets_train_and_cannot_claim_a_holdout_score(self):
        models = load_models(None, demo=True)
        adapters = load_adapters()
        name = "test-optimizer-v1"

        def optimize(request, method, complete, check, *, call_capacity, progress):
            self.assertEqual(set(request["task"]), {"train"})
            self.assertEqual(call_capacity, 1)
            complete("external-train", [{"role": "user", "content": "test"}])
            return {
                "candidate": {"type": "prompt", "text": "Return account for any request."},
                "accepted": True,
                "candidate_holdout": 1.0,
            }

        adapters[name] = Adapter({"id": name, "artifact_types": ["prompt"]}, optimize, lambda request: 1, external=True)
        payload = {**job("demo"), "method": name, "budget": {**job("demo")["budget"], "max_calls": 17}}
        request = validate_request(payload, adapters.keys())
        request["_routing"] = choose(request, adapters, models, [])
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "gateway.db")
            workspace = store.create_workspace("external")
            queued = store.submit(workspace, request, "external-1")
            self.assertTrue(Worker(store, adapters, models).once())
            result = store.get(workspace, queued["id"])
        self.assertEqual(result["state"], "succeeded")
        self.assertEqual(result["usage"]["calls"], 17)
        self.assertFalse(result["result"]["accepted"])
        self.assertEqual(result["result"]["evidence"]["verdict"], "not_improved")


class GatewayHTTP(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "gateway.db"
        self.store = Store(self.path)
        self.workspace = self.store.create_workspace("alpha", 2_000_000)
        self.key = self.store.create_key(self.workspace)["token"]
        self.reader = self.store.create_key(self.workspace, "read")["token"]
        other = self.store.create_workspace("beta")
        self.other = self.store.create_key(other)["token"]
        patcher = patch.dict(os.environ, {"RSI_TEST_MODEL_SECRET": "local-test-token"})
        patcher.start()
        self.addCleanup(patcher.stop)
        try:
            provider = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
            stripe = ThreadingHTTPServer(("127.0.0.1", 0), FakeStripe)
        except PermissionError as exc:
            self.skipTest(f"Loopback listeners are restricted: {exc}")
        self.provider = provider
        provider.received = []
        provider.include_usage = True
        self._start(provider)

        self.stripe_server = stripe
        stripe.sessions = []
        self._start(stripe)

        self.webhook_secret = "whsec_test_local_secret"
        model_config = self.path.with_suffix(".json")
        model_config.write_text(json.dumps({"models": [
            {
                "id": "target-fast", "name": "Fast Target", "base_url": f"http://127.0.0.1:{provider.server_port}/v1",
                "model": "fast-target-model", "api_key_env": "RSI_TEST_MODEL_SECRET", "role": "target",
                "max_input_tokens": 4096, "max_output_tokens": 256,
                "input_microusd_per_million": 1_000_000, "output_microusd_per_million": 2_000_000,
            },
            {
                "id": "proposer-smart", "name": "Smart Proposer", "base_url": f"http://127.0.0.1:{provider.server_port}/v1",
                "model": "smart-proposer-model", "api_key_env": "RSI_TEST_MODEL_SECRET", "role": "proposer",
                "max_input_tokens": 4096, "max_output_tokens": 256,
                "input_microusd_per_million": 2_000_000, "output_microusd_per_million": 4_000_000,
            },
        ]}), encoding="utf-8")
        self.models = load_models(str(model_config), allow_loopback=True, billing_multiplier=3.0)
        self.adapters = load_adapters()
        billing = StripeBilling(
            secret_key="sk_test_local",
            webhook_secret=self.webhook_secret,
            api_base=f"http://127.0.0.1:{stripe.server_port}",
        )
        self.gateway = Gateway(
            "127.0.0.1", 0, self.store, self.adapters, self.models, [],
            operator_workspace=self.workspace, free_trial_microusd=500_000, billing=billing,
        )
        self._start(self.gateway)

    def _start(self, server):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def _raw(self, path, *, token=None, raw_body=None, content_type="application/json", extra_headers=None):
        headers = dict(extra_headers or {})
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if raw_body is not None:
            headers["Content-Type"] = content_type
        request = Request(f"http://127.0.0.1:{self.gateway.server_port}{path}", data=raw_body, headers=headers)
        with urlopen(request, timeout=10) as response:
            return response.status, response.read(), response.headers

    def _request(self, path, *, token=None, payload=None, idem=None):
        extra = {"Idempotency-Key": idem} if idem else None
        raw = None if payload is None else json.dumps(payload).encode("utf-8")
        code, body, _ = self._raw(path, token=token, raw_body=raw, extra_headers=extra)
        return code, json.loads(body)

    def _status(self, path, **kwargs):
        try:
            return self._request(path, **kwargs)
        except HTTPError as error:
            with error:
                return error.code, json.load(error)

    def test_distillation_proposer_vs_target_billing_markup_and_share_proof(self):
        self.assertEqual(self._status("/v1/catalog")[0], 401)
        self.assertEqual(self._status("/v1/jobs", token=self.reader, payload=job(), idem="job-1")[0], 403)
        # Workspace with 0 credits gets immediate 402
        self.assertEqual(self._status("/v1/optimize", token=self.other, payload=job())[0], 402)

        code, queued = self._request("/v1/optimize", token=self.key, payload=job("target-fast", "proposer-smart"), idem="job-1")
        self.assertEqual(code, 202)
        job_id = queued["id"]
        self.assertIn("/runs/shr_", queued["share_url"])
        self.assertEqual(self._request("/v1/optimize", token=self.key, payload=job("target-fast", "proposer-smart"), idem="job-1")[0], 200)
        self.assertEqual(self._status("/v1/optimize", token=self.key, payload={**job("target-fast", "proposer-smart"), "seed": 9}, idem="job-1")[0], 409)
        self.assertEqual(self._status(f"/v1/jobs/{job_id}", token=self.other)[0], 404)

        worker = Worker(Store(self.path), self.adapters, self.models)
        self.assertTrue(worker.once())
        code, outcome = self._request(f"/v1/jobs/{job_id}", token=self.reader)
        self.assertEqual((code, outcome["state"]), (200, "succeeded"))
        self.assertTrue(outcome["result"]["accepted"])
        self.assertEqual(outcome["result"]["evidence"]["verdict"], "improved")
        self.assertEqual(outcome["usage"]["calls"], 19)

        # Verify proposals hit smart-proposer-model while inference hit fast-target-model!
        proposer_calls = [c for c in self.provider.received if c["model"] == "smart-proposer-model"]
        target_calls = [c for c in self.provider.received if c["model"] == "fast-target-model"]
        self.assertEqual(len(proposer_calls), 1)
        self.assertEqual(len(target_calls), 18)

        # Verify 3x billing markup: target raw = 30 -> billed 90; proposer raw = 60 -> billed 180
        self.assertEqual(outcome["usage"]["spent_microusd"], 18 * 90 + 180)
        _, op = self._request("/v1/operator/usage", token=self.key)
        self.assertEqual(op["usage"]["provider_spent_microusd"], 18 * 30 + 60)
        self.assertEqual(op["usage"]["gross_margin_microusd"], (18 * 90 + 180) - (18 * 30 + 60))

        # Shareable public proof works without auth and hides private workspace details
        share_code, shared = self._request(f"/v1/share/{queued['share_id']}")
        self.assertEqual(share_code, 200)
        self.assertNotIn("workspace_id", shared)
        self.assertTrue(shared["result"]["accepted"])

    def test_self_serve_signup_draft_tests_and_stripe_checkout_webhook(self):
        code, created = self._request("/v1/signup", payload={"email": "founder@example.com", "name": "Founder"})
        self.assertEqual(code, 201)
        token = created["api_key"]
        ws_id = created["workspace_id"]
        self.assertEqual(created["usage"]["remaining_microusd"], 500_000)
        self.assertEqual(self._status("/v1/signup", payload={"email": "founder@example.com"})[0], 409)

        # Draft tests via API
        code, drafted = self._request("/v1/draft-tests", token=token, payload={"prompt": "Route tickets.", "goal": "Billing vs account"})
        self.assertEqual(code, 200)
        self.assertEqual(len(drafted["task"]["train"]), 2)
        self.assertEqual(len(drafted["task"]["holdout"]), 6)

        # Create Stripe checkout session
        code, checkout = self._request("/v1/billing/checkout", token=token, payload={"pack": "builder"})
        self.assertEqual(code, 200)
        self.assertEqual(checkout["checkout_url"], "https://checkout.stripe.com/c/pay/cs_test_999")
        self.assertEqual(self.stripe_server.sessions[0]["metadata[workspace_id]"], [ws_id])

        # Deliver signed Stripe webhook
        event = json.dumps({
            "id": "evt_1",
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": "cs_test_999",
                    "payment_status": "paid",
                    "amount_total": 2900,
                    "client_reference_id": ws_id,
                    "metadata": {"workspace_id": ws_id, "pack_id": "builder"},
                }
            },
        }).encode("utf-8")
        ts = int(time.time())
        sig = hmac.new(self.webhook_secret.encode("utf-8"), f"{ts}.".encode("ascii") + event, hashlib.sha256).hexdigest()

        # Bad signature rejected
        with self.assertRaises(HTTPError) as bad_sig:
            self._raw("/webhooks/stripe", raw_body=event, extra_headers={"Stripe-Signature": f"t={ts},v1=deadbeef"})
        with bad_sig.exception as err:
            self.assertEqual(err.code, 400)

        # Valid signature credits $32 (+32,000,000 microusd)
        wcode, wbody, _ = self._raw("/webhooks/stripe", raw_body=event, extra_headers={"Stripe-Signature": f"t={ts},v1={sig}"})
        self.assertEqual(wcode, 200)
        self.assertTrue(json.loads(wbody)["recorded"])
        # Replay is strictly idempotent
        wcode2, wbody2, _ = self._raw("/webhooks/stripe", raw_body=event, extra_headers={"Stripe-Signature": f"t={ts},v1={sig}"})
        self.assertEqual(wcode2, 200)
        self.assertFalse(json.loads(wbody2)["recorded"])

        _, billing = self._request("/v1/billing", token=token)
        self.assertEqual(billing["usage"]["spend_limit_microusd"], 32_500_000)
        self.assertEqual(len(billing["payments"]), 1)

    def test_mcp_full_chat_flow_signup_draft_optimize_and_buy_credits(self):
        def mcp_call(method, params=None, token=None):
            code, body = self._request("/mcp", token=token, payload={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
            self.assertEqual(code, 200)
            return body["result"]

        init = mcp_call("initialize", {"protocolVersion": "2025-11-25"})
        self.assertEqual(init["serverInfo"]["name"], "rsi-library")
        tools = [t["name"] for t in mcp_call("tools/list")["tools"]]
        self.assertEqual(
            tools,
            [
                "get_catalog", "create_free_key", "run_gpu_trial", "launch_dl_loop", "draft_tests", "optimize_prompt",
                "get_run", "buy_credits", "get_evolution", "predict_model",
                "get_canvas", "steer_run", "branch_run",
            ],
        )

        # 1. Create free key from chat
        created = json.loads(mcp_call("tools/call", {"name": "create_free_key", "arguments": {"name": "Chat user"}})["content"][0]["text"])
        chat_key = created["api_key"]
        self.assertEqual(created["balance_usd"], 0.5)

        # 2. Inspect catalog with Bearer header
        cat = json.loads(mcp_call("tools/call", {"name": "get_catalog", "arguments": {}}, token=chat_key)["content"][0]["text"])
        self.assertEqual(cat["workspace_id"], created["workspace_id"])

        # 3. Draft tests from chat
        drafted = json.loads(mcp_call("tools/call", {
            "name": "draft_tests",
            "arguments": {"prompt": "Always return account.", "goal": "Classify billing vs account"},
        }, token=chat_key)["content"][0]["text"])
        self.assertEqual(len(drafted["task"]["holdout"]), 6)

        # 4. Run optimization asynchronously then run worker + poll get_run
        started = json.loads(mcp_call("tools/call", {
            "name": "optimize_prompt",
            "arguments": {
                "prompt": "Always return account.",
                "target_model": "target-fast",
                "proposer_model": "proposer-smart",
                "task": job()["task"],
                "objective": "exact",
                "max_trials": 1,
                "budget_usd": 0.40,
                "wait": False,
            },
        }, token=chat_key)["content"][0]["text"])
        self.assertEqual(started["state"], "queued")
        self.assertTrue(Worker(Store(self.path), self.adapters, self.models).once())

        done = json.loads(mcp_call("tools/call", {"name": "get_run", "arguments": {"job_id": started["id"]}}, token=chat_key)["content"][0]["text"])
        self.assertEqual(done["state"], "succeeded")
        self.assertTrue(done["result"]["accepted"])

        # 5. Request Stripe checkout URL directly in chat
        bought = json.loads(mcp_call("tools/call", {"name": "buy_credits", "arguments": {"pack": "starter"}}, token=chat_key)["content"][0]["text"])
        self.assertIn("checkout.stripe.com", bought["checkout_url"])

        # 6. Public guide & homepage render cleanly
        g_code, g_body, _ = self._raw("/llms.txt")
        self.assertEqual(g_code, 200)
        self.assertIn("Autonomous Deep Learning via RSI", g_body.decode())
        h_code, h_body, _ = self._raw("/")
        self.assertEqual(h_code, 200)
        self.assertIn("RSI Library", h_body.decode())

    def test_unknown_charge_is_preserved_and_never_replayed(self):
        self.provider.include_usage = False
        _, queued = self._request("/v1/jobs", token=self.key, payload=job(), idem="unknown")
        worker = Worker(self.store, self.adapters, self.models)
        self.assertTrue(worker.once())
        self.assertFalse(Worker(Store(self.path), self.adapters, self.models).once())
        _, outcome = self._request(f"/v1/jobs/{queued['id']}", token=self.key)
        self.assertEqual(outcome["state"], "failed")
        self.assertEqual(outcome["usage"]["calls"], 1)
        self.assertEqual(outcome["usage"]["uncertain_microusd"], self.models["target-fast"].reservation)
        dispatch = self.store.ledger(self.workspace)[0]
        self.store.reconcile(dispatch["id"], 30)
        _, usage = self._request("/v1/usage", token=self.reader)
        self.assertEqual(usage["usage"]["spent_microusd"], 30)
        self.assertEqual(usage["usage"]["uncertain_microusd"], 0)

    def test_preflight_rejects_overlong_messages_without_spend(self):
        self.models["target-fast"] = replace(self.models["target-fast"], max_input_tokens=512)
        payload = job()
        payload["artifact"]["text"] = "a" * 600
        _, queued = self._request("/v1/jobs", token=self.key, payload=payload, idem="long-prompt")
        self.assertTrue(Worker(self.store, self.adapters, self.models).once())
        _, outcome = self._request(f"/v1/jobs/{queued['id']}", token=self.key)
        self.assertEqual(outcome["state"], "failed")
        self.assertIn("input ceiling", outcome["error"])
        self.assertEqual(outcome["usage"]["calls"], 0)
        self.assertEqual(self.provider.received, [])

    def test_prompt_canvas_steering_branching_and_playground_predict(self):
        payload = job(template="prompt-router", goal="Route billing vs account", steering_note="Watch out for login lockouts")
        code, queued = self._request("/v1/optimize", token=self.key, payload=payload)
        self.assertEqual(code, 202)
        cid = queued["canvas_id"]

        # Queue live mid-run steering on prompt run
        st_code, _ = self._request(f"/v1/jobs/{queued['id']}/steer", token=self.key, payload={"instruction": "Prefer account when locked out"})
        self.assertEqual(st_code, 200)

        worker = Worker(self.store, self.adapters, self.models)
        self.assertTrue(worker.once())

        cv_code, canvas = self._request(f"/v1/canvases/{cid}", token=self.key)
        self.assertEqual(cv_code, 200)
        self.assertGreaterEqual(len(canvas["nodes"]), 2)
        self.assertIsNotNone(canvas["champion_node_id"])
        # Prompt winner unlocks live predict_url!
        finished = canvas["jobs"][0]
        self.assertTrue(finished.get("predict_url"))
        p_code, p_out = self._request(f"/v1/models/{finished['id']}/predict", token=self.key, payload={"input": "Locked out of billing page"})
        self.assertEqual(p_code, 200)
        self.assertEqual(p_out["kind"], "prompt")

        # Branch from node 1 with a new example
        br_code, br = self._request(f"/v1/jobs/{finished['id']}/branch", token=self.key, payload={
            "trial_id": 1,
            "steering_note": "Keep output single word",
            "added_examples": [{"input": "Cannot login after paying invoice", "expected": "account"}],
            "max_trials": 1,
        })
        self.assertEqual(br_code, 202)
        self.assertEqual(br["job"]["canvas_id"], cid)
        self.assertTrue(worker.once())
        _, canvas2 = self._request(f"/v1/canvases/{cid}", token=self.key)
        self.assertEqual(canvas2["branch_count"], 2)


if __name__ == "__main__":
    unittest.main()
