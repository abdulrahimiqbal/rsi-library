"""End-to-end tests for Deep-Learning GPU RSI loops, Modal client metering, artifacts, and MCP dispatch."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rsi_library.gateway.api import Gateway
from rsi_library.gateway.billing import StripeBilling
from rsi_library.gateway.dl_loops import DL_LOOP_IDS, STARTER_AUTORESEARCH_CODE, validate_dl_request
from rsi_library.gateway.gallery import GALLERY_MODELS, gallery_catalog
from rsi_library.gateway.methods import MethodError
from rsi_library.gateway.modal_client import GPU_TIERS, ModalClient, public_gpu_tiers
from rsi_library.gateway.providers import load_models
from rsi_library.gateway.routing import load_adapters
from rsi_library.gateway.store import Store
from rsi_library.gateway.worker import Worker


class FakeModalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, secret: str):
        self.secret = secret
        self.calls: list[dict] = []
        self.ar_count = 0
        self.ke_count = 0
        self.meta_scores: list[tuple[float, float]] = [(0.0, 0.875), (0.875, 0.75)]
        self.artifacts: dict[str, bytes] = {
            "ckpt_0123456789abcdef01234567": b"PK\x03\x04fake-lora-zip-bytes",
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _check_auth(self) -> bool:
                if self.headers.get("Authorization") != f"Bearer {self.server.secret}":
                    self.send_response(403)
                    self.end_headers()
                    return False
                return True

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ready"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.startswith("/artifacts/"):
                    if not self._check_auth():
                        return
                    ckpt = self.path.split("/artifacts/", 1)[1]
                    blob = self.server.artifacts.get(ckpt)
                    if blob is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if not self._check_auth():
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                kind = self.path.split("/run/", 1)[1]
                self.server.calls.append({"kind": kind, "payload": payload})
                gpu = payload.get("gpu", "L4")

                if kind == "autoresearch":
                    self.server.ar_count += 1
                    loss = 2.20 if self.server.ar_count == 1 else (0.12 if self.server.ar_count == 2 else 0.08)
                    out = {
                        "ok": True, "val_loss": loss, "metric": loss, "direction": "lower",
                        "steps": 120, "gpu_seconds": 10.0, "gpu_name": f"NVIDIA {gpu}", "logs": f"loss={loss}",
                    }
                elif kind == "kernel-evolve":
                    self.server.ke_count += 1
                    sp = 1.0 if self.server.ke_count == 1 else 14.5
                    out = {
                        "ok": True, "speedup": sp, "metric": sp, "direction": "higher",
                        "baseline_ms": 1.45, "candidate_ms": 1.45 / sp, "max_abs_diff": 0.001,
                        "gpu_seconds": 5.0, "gpu_name": f"NVIDIA {gpu}", "logs": "ok",
                    }
                elif kind == "rlvr-grpo":
                    out = {
                        "ok": True,
                        "base_model": payload["base_model"],
                        "baseline_scores": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        "candidate_scores": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                        "baseline_score": 0.0,
                        "candidate_score": 0.75,
                        "metric": 0.75,
                        "direction": "higher",
                        "step_history": [{"step": 1, "mean_train_reward": 0.6, "updated_samples": 12, "loss": 0.42}],
                        "fixed_cases": [{"input": "x", "expected": "y", "baseline_output": "bad", "candidate_output": "y", "baseline_score": 0.0, "candidate_score": 1.0}],
                        "regressed_cases": [],
                        "checkpoint_id": "ckpt_0123456789abcdef01234567",
                        "artifact_bytes": len(self.server.artifacts["ckpt_0123456789abcdef01234567"]),
                        "gpu_seconds": 20.0,
                        "gpu_name": f"NVIDIA {gpu}",
                    }
                elif kind == "selfplay-sft":
                    pairs_n = len(payload.get("train_pairs") or [])
                    cand_scores = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] if pairs_n > 6 else [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    cand_mean = sum(cand_scores) / len(cand_scores)
                    out = {
                        "ok": True,
                        "base_model": payload["base_model"],
                        "baseline_scores": [0.0] * 8,
                        "candidate_scores": cand_scores,
                        "baseline_score": 0.0,
                        "candidate_score": cand_mean,
                        "metric": cand_mean,
                        "direction": "higher",
                        "epoch_losses": [4.2, 0.8, 0.05],
                        "train_failures": [],
                        "fixed_cases": [],
                        "regressed_cases": [],
                        "checkpoint_id": "ckpt_0123456789abcdef01234567",
                        "artifact_bytes": len(self.server.artifacts["ckpt_0123456789abcdef01234567"]),
                        "gpu_seconds": 12.0,
                        "gpu_name": f"NVIDIA {gpu}",
                    }
                elif kind == "meta-evolve":
                    b_sc, c_sc = self.server.meta_scores.pop(0) if self.server.meta_scores else (0.5, 0.75)
                    out = {
                        "ok": True,
                        "base_model": payload["base_model"],
                        "baseline_scores": [b_sc] * 8,
                        "candidate_scores": [c_sc] * 8,
                        "baseline_score": b_sc,
                        "candidate_score": c_sc,
                        "epoch_losses": [3.8, 1.1, 0.12],
                        "fixed_cases": [{"input": "x", "expected": "y", "baseline_output": "?", "candidate_output": "y"}] if c_sc > b_sc else [],
                        "checkpoint_id": "ckpt_0123456789abcdef01234567",
                        "artifact_bytes": len(self.server.artifacts["ckpt_0123456789abcdef01234567"]),
                        "gpu_seconds": 18.0,
                        "gpu_name": f"NVIDIA {gpu}",
                    }
                elif kind == "predict-lora":
                    out = {
                        "ok": True,
                        "base_model": payload["base_model"],
                        "checkpoint_id": payload["checkpoint_id"],
                        "trained_output": "T1-IAM",
                        "baseline_output": "I cannot determine your internal code." if payload.get("compare_baseline", True) else None,
                        "gpu_seconds": 2.0,
                        "gpu_name": f"NVIDIA {gpu}",
                    }
                else:
                    out = {"ok": False, "error": "unknown"}

                body = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        super().__init__(("127.0.0.1", 0), Handler)


class DeepLearningUnitTest(unittest.TestCase):
    def test_gpu_tier_pricing_and_validation(self):
        tiers = public_gpu_tiers(3.0)
        self.assertEqual([t["id"] for t in tiers], ["T4", "L4", "A10G", "A100"])
        l4 = next(t for t in tiers if t["id"] == "L4")
        self.assertEqual(l4["raw_microusd_per_second"], GPU_TIERS["L4"].raw_microusd_per_second)
        self.assertEqual(l4["billed_microusd_per_second"], GPU_TIERS["L4"].raw_microusd_per_second * 3)

        for loop in DL_LOOP_IDS:
            req = validate_dl_request({"loop": loop, "gpu": "l4"})
            self.assertEqual(req["kind"], "dl")
            self.assertEqual(req["loop"], loop)
            self.assertEqual(req["gpu"], "L4")

        # All 18 curated gallery models validate cleanly
        self.assertEqual(len(GALLERY_MODELS), 18)
        self.assertEqual(len(gallery_catalog()), 18)
        for item in GALLERY_MODELS:
            if item["loop"] in DL_LOOP_IDS:
                req = validate_dl_request({"template": item["id"], "gpu": "L4"})
                self.assertEqual(req["template"], item["id"])
                self.assertEqual(req["loop"], item["loop"])

        with self.assertRaises(MethodError):
            validate_dl_request({"loop": "unknown"})
        with self.assertRaises(MethodError):
            validate_dl_request({"loop": "autoresearch", "max_trials": 99})
        with self.assertRaises(MethodError):
            validate_dl_request({"loop": "kernel-evolve", "reference_code": "def wrong(x): return x"})

    def test_modal_client_follows_same_origin_303_and_blocks_cross_origin(self):
        secret = "redirect_test_secret_987654321"
        state = {"poll_hits": 0}

        class RedirectHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.headers.get("Authorization") != f"Bearer {secret}":
                    self.send_response(403); self.end_headers(); return
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/run/autoresearch":
                    self.send_response(303)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/poll/1")
                    self.end_headers()
                    return
                if self.path == "/run/kernel-evolve":
                    self.send_response(303)
                    self.send_header("Location", "https://evil.example.com/steal")
                    self.end_headers()
                    return
                self.send_response(404); self.end_headers()

            def do_GET(self):
                if self.headers.get("Authorization") != f"Bearer {secret}":
                    self.send_response(403); self.end_headers(); return
                if self.path == "/poll/1":
                    state["poll_hits"] += 1
                    body = json.dumps({"ok": True, "val_loss": 0.42, "gpu_seconds": 3.0}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404); self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            client = ModalClient(f"http://127.0.0.1:{srv.server_port}", secret)
            out = client.run("autoresearch", {"code": "x=1", "time_budget_sec": 10}, gpu="L4", timeout=10.0)
            self.assertTrue(out["ok"])
            self.assertAlmostEqual(out["val_loss"], 0.42)
            self.assertEqual(state["poll_hits"], 1)
            from rsi_library.gateway.modal_client import ModalError
            with self.assertRaises(ModalError):
                client.run("kernel-evolve", {"reference_code": "", "candidate_code": ""}, gpu="L4", timeout=10.0)
        finally:
            srv.shutdown(); srv.server_close()


class DeepLearningGatewayEndToEndTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "gateway.db"
        self.store = Store(self.db_path)
        self.workspace = self.store.create_workspace("owner", 5_000_000)
        self.key = self.store.create_key(self.workspace, "write")["token"]
        self.poor_ws = self.store.create_workspace("poor", 1_000)
        self.poor_key = self.store.create_key(self.poor_ws, "write")["token"]

        self.modal_secret = "test_modal_secret_1234567890"
        self.fake_modal = FakeModalServer(self.modal_secret)
        self.modal_thread = threading.Thread(target=self.fake_modal.serve_forever, daemon=True)
        self.modal_thread.start()
        self.modal_client = ModalClient(
            f"http://127.0.0.1:{self.fake_modal.server_port}",
            self.modal_secret,
            billing_multiplier=3.0,
        )

        self.adapters = load_adapters()
        self.models = load_models(None, demo=True)
        self.gateway = Gateway(
            "127.0.0.1", 0, self.store, self.adapters, self.models, [],
            operator_workspace=self.workspace,
            free_trial_microusd=1_000_000,
            billing=StripeBilling("", ""),
            modal_client=self.modal_client,
        )
        self.gw_thread = threading.Thread(target=self.gateway.serve_forever, daemon=True)
        self.gw_thread.start()
        self.base = f"http://127.0.0.1:{self.gateway.server_port}"

    def tearDown(self):
        self.gateway.shutdown()
        self.gateway.server_close()
        self.fake_modal.shutdown()
        self.fake_modal.server_close()
        self.temp.cleanup()

    def _req(self, path: str, *, token: str | None = None, payload: dict | None = None):
        headers = {}
        data = None
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        req = Request(self.base + path, data=data, headers=headers, method="POST" if data is not None else "GET")
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.read(), dict(resp.headers)

    def _json(self, path: str, *, token: str | None = None, payload: dict | None = None):
        status, body, _ = self._req(path, token=token, payload=payload)
        return status, json.loads(body)

    def test_autoresearch_early_stop_gpu_billing_and_artifact_downloads(self):
        code, info = self._json("/public/info")
        self.assertEqual(code, 200)
        self.assertTrue(info["modal_enabled"])
        self.assertEqual([d["id"] for d in info["dl_loops"]], list(DL_LOOP_IDS))

        # Submit autoresearch with target_score=0.15 so trial 1 (0.12) stops early!
        code, queued = self._json("/v1/optimize", token=self.key, payload={
            "loop": "autoresearch", "gpu": "L4", "max_trials": 3, "target_score": 0.15, "budget_usd": 2.0,
        })
        self.assertEqual(code, 202)
        job_id = queued["id"]
        share_id = queued["share_id"]

        worker = Worker(Store(self.db_path), self.adapters, self.models, modal_client=self.modal_client)
        self.assertTrue(worker.once())

        code, done = self._json(f"/v1/jobs/{job_id}", token=self.key)
        self.assertEqual((code, done["state"]), (200, "succeeded"))
        res = done["result"]
        self.assertTrue(res["accepted"])
        self.assertTrue(res["target_reached"])
        self.assertEqual([t["id"] for t in res["trials"]], [0, 1])  # baseline + trial 1 only (stopped early!)
        self.assertAlmostEqual(res["baseline_metric"], 2.20, places=3)
        self.assertAlmostEqual(res["candidate_metric"], 0.12, places=3)
        self.assertEqual(res["gpu_seconds_total"], 20.0)
        self.assertIn("/artifact", done["download_url"])

        # Exact 3x Modal GPU margin check (20s * 222 raw = 4440 raw -> 13320 billed)
        raw_expected = round(20.0 * GPU_TIERS["L4"].raw_microusd_per_second)
        billed_expected = raw_expected * 3
        self.assertEqual(done["usage"]["spent_microusd"], billed_expected)
        _, op = self._json("/v1/operator/usage", token=self.key)
        self.assertEqual(op["usage"]["provider_spent_microusd"], raw_expected)
        self.assertEqual(op["usage"]["gross_margin_microusd"], billed_expected - raw_expected)

        # Authenticated artifact download + public share artifact download
        dl_code, dl_bytes, dl_hdrs = self._req(f"/v1/jobs/{job_id}/artifact", token=self.key)
        self.assertEqual(dl_code, 200)
        self.assertIn("train.py", dl_hdrs.get("Content-Disposition", ""))
        self.assertIn(b"AdamW", dl_bytes)

        pub_code, pub_bytes, _ = self._req(f"/v1/share/{share_id}/artifact")
        self.assertEqual(pub_code, 200)
        self.assertEqual(pub_bytes, dl_bytes)

        # Shared proof metadata includes DL fields & download_url
        sh_code, sh = self._json(f"/v1/share/{share_id}")
        self.assertEqual(sh_code, 200)
        self.assertEqual(sh["kind"], "dl")
        self.assertEqual(sh["loop"], "autoresearch")
        self.assertIn("/v1/share/", sh["download_url"])

    def test_kernel_evolve_and_lora_mcp_launch_with_zip_download(self):
        # 1. Kernel Evolve via REST
        code, queued = self._json("/v1/optimize", token=self.key, payload={
            "loop": "kernel-evolve", "gpu": "L4", "max_trials": 1, "budget_usd": 1.0,
        })
        self.assertEqual(code, 202)
        worker = Worker(Store(self.db_path), self.adapters, self.models, modal_client=self.modal_client)
        self.assertTrue(worker.once())
        _, done = self._json(f"/v1/jobs/{queued['id']}", token=self.key)
        self.assertTrue(done["result"]["accepted"])
        self.assertAlmostEqual(done["result"]["candidate_metric"], 14.5, places=2)
        _, k_bytes, k_hdrs = self._req(f"/v1/jobs/{queued['id']}/artifact", token=self.key)
        self.assertIn("kernel.py", k_hdrs.get("Content-Disposition", ""))
        self.assertIn(b"triton", k_bytes)

        # 2. RLVR / GRPO via MCP launch_dl_loop tool + LoRA .zip download
        _, mcp_resp = self._json("/mcp", token=self.key, payload={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {
                "name": "launch_dl_loop",
                "arguments": {"loop": "rlvr-grpo", "gpu": "L4", "max_trials": 1, "wait": False},
            },
        })
        started = json.loads(mcp_resp["result"]["content"][0]["text"])
        self.assertEqual(started["state"], "queued")
        self.assertTrue(worker.once())

        _, rlvr_done = self._json(f"/v1/jobs/{started['id']}", token=self.key)
        self.assertEqual(rlvr_done["state"], "succeeded")
        self.assertTrue(rlvr_done["result"]["accepted"])
        self.assertEqual(rlvr_done["result"]["checkpoint_id"], "ckpt_0123456789abcdef01234567")

        z_code, z_bytes, z_hdrs = self._req(f"/v1/jobs/{started['id']}/artifact", token=self.key)
        self.assertEqual(z_code, 200)
        self.assertEqual(z_hdrs.get("Content-Type"), "application/zip")
        self.assertTrue(z_bytes.startswith(b"PK\x03\x04"))

        # 3. Self-Play SFT two-round synthesis
        _, sp_q = self._json("/v1/optimize", token=self.key, payload={
            "loop": "selfplay-sft", "gpu": "L4", "max_trials": 2, "budget_usd": 1.0,
        })
        self.assertTrue(worker.once())
        _, sp_done = self._json(f"/v1/jobs/{sp_q['id']}", token=self.key)
        self.assertEqual(sp_done["state"], "succeeded")
        self.assertTrue(sp_done["result"]["accepted"])
        self.assertAlmostEqual(sp_done["result"]["candidate_metric"], 1.0, places=3)
        self.assertIn("/v1/models/", sp_done["predict_url"])

        # 4. Call hosted inference directly via REST /v1/models/<id>/predict AND via MCP predict_model!
        p_code, pred = self._json(f"/v1/models/{sp_q['id']}/predict", token=self.key, payload={
            "input": "I cannot sign in to view my invoice!", "compare_baseline": True,
        })
        self.assertEqual(p_code, 200)
        self.assertEqual(pred["kind"], "lora")
        self.assertEqual(pred["trained_output"], "T1-IAM")
        self.assertIn("cannot", pred["baseline_output"].lower())
        self.assertGreater(pred["billed_microusd"], 0)

        _, mcp_pred = self._json("/mcp", token=self.key, payload={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "predict_model", "arguments": {"job_id": sp_q["id"], "input": "Locked out after paying"}},
        })
        pred_payload = json.loads(mcp_pred["result"]["content"][0]["text"])
        self.assertEqual(pred_payload["trained_output"], "T1-IAM")

    def test_credit_gate_blocks_insufficient_balance_for_gpu(self):
        with self.assertRaises(HTTPError) as ctx:
            self._req("/v1/optimize", token=self.poor_key, payload={
                "loop": "autoresearch", "gpu": "L4", "max_trials": 1,
            })
        with ctx.exception as err:
            self.assertEqual(err.code, 402)
            err_body = json.loads(err.read())
            self.assertIn("Insufficient credits", err_body["error"])

    def test_platform_meta_rsi_playbooks_opt_out_and_generation_promotion_gate(self):
        # 1. Public evolution starts at Gen 1 with seeded L4 playbooks
        code, evo0 = self._json("/public/evolution")
        self.assertEqual(code, 200)
        self.assertEqual(evo0["active_generation"], 1)
        self.assertGreaterEqual(evo0["strategies_count"], 4)
        self.assertGreaterEqual(evo0["traps_count"], 2)

        # 2. Private opt-out run (allow_platform_learning=False) must NOT record trajectories
        _, optout_q = self._json("/v1/optimize", token=self.key, payload={
            "loop": "kernel-evolve", "gpu": "L4", "max_trials": 1, "allow_platform_learning": False,
        })
        worker = Worker(Store(self.db_path), self.adapters, self.models, modal_client=self.modal_client)
        self.assertTrue(worker.once())
        _, optout_done = self._json(f"/v1/jobs/{optout_q['id']}", token=self.key)
        self.assertFalse(optout_done["result"]["meta_learning"]["learned"])
        self.assertEqual(self._json("/public/evolution")[1]["total_trajectories"], 0)

        # 3. Opt-in verified run reinforces Playbook Bank + records anonymized trajectory + updates bandits
        _, learn_q = self._json("/v1/optimize", token=self.key, payload={
            "loop": "autoresearch", "gpu": "L4", "max_trials": 1, "allow_platform_learning": True,
        })
        self.assertTrue(worker.once())
        _, learn_done = self._json(f"/v1/jobs/{learn_q['id']}", token=self.key)
        ml = learn_done["result"]["meta_learning"]
        self.assertTrue(ml["learned"])
        self.assertTrue(ml["trajectory_saved"])
        self.assertGreaterEqual(len(ml["accelerated_by"]), 1)
        self.assertGreaterEqual(len(ml["promoted_strategies"]), 1)

        _, evo1 = self._json("/public/evolution")
        self.assertEqual(evo1["total_trajectories"], 1)
        self.assertEqual(evo1["pending_trajectories"], 1)
        self.assertGreaterEqual(len(evo1["bandit_leaders"]), 1)

        # 4. Trigger Meta-RSI evolution (Gen 1 -> Gen 2): 0.0 -> 0.875 passes promotion gate!
        ev_code, ev_out = self._json("/v1/operator/evolve", token=self.key, payload={"gpu": "L4", "force": True})
        self.assertEqual(ev_code, 200)
        self.assertTrue(ev_out["promoted"])
        self.assertEqual(ev_out["generation"]["generation"], 2)
        self.assertEqual(ev_out["generation"]["status"], "active")
        self.assertAlmostEqual(ev_out["generation"]["benchmark_candidate"], 0.875, places=3)

        # 5. Next evolution (0.875 -> 0.75) MUST be rejected by promotion gate, keeping Gen 2 active!
        ev_code2, ev_out2 = self._json("/v1/operator/evolve", token=self.key, payload={"gpu": "L4", "force": True})
        self.assertEqual(ev_code2, 200)
        self.assertFalse(ev_out2["promoted"])
        self.assertEqual(ev_out2["generation"]["generation"], 3)
        self.assertEqual(ev_out2["generation"]["status"], "rejected")

        # 6. Verify MCP get_evolution reflects Gen 2 still active & pending trajectories consumed
        _, mcp_evo = self._json("/mcp", payload={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "get_evolution", "arguments": {}},
        })
        evo_final = json.loads(mcp_evo["result"]["content"][0]["text"])
        self.assertEqual(evo_final["active_generation"], 2)
        self.assertEqual(evo_final["pending_trajectories"], 0)
        self.assertAlmostEqual(evo_final["active_benchmark_score"], 0.875, places=3)

    def test_live_rsi_canvas_presets_steering_branching_and_isolation(self):
        # 0. /canvas.js asset is served with strict CSP
        c_code, c_body, c_hdrs = self._req("/canvas.js")
        self.assertEqual(c_code, 200)
        self.assertIn("RSICanvas", c_body.decode("utf-8"))
        self.assertIn("default-src 'self'", c_hdrs.get("Content-Security-Policy", ""))

        # 1. Launch autoresearch using beginner presets + plain-English steering note
        code, ar_q = self._json("/v1/optimize", token=self.key, payload={
            "loop": "autoresearch",
            "gpu": "L4",
            "max_trials": 2,
            "steering_note": "Focus on AdamW optimizer",
            "ux_preset": {"intensity": "quick", "capacity": "large", "exploration": "bold"},
        })
        self.assertEqual(code, 202)
        canvas_id = ar_q["canvas_id"]
        self.assertEqual(canvas_id, ar_q["id"])
        self.assertEqual(ar_q["request"]["time_budget_sec"], 10)
        self.assertEqual(ar_q["request"]["steering_note"], "Focus on AdamW optimizer")

        # 2. Enqueue live mid-run steering while queued
        st_code, st_out = self._json(f"/v1/jobs/{ar_q['id']}/steer", token=self.key, payload={
            "instruction": "Also add cosine learning rate decay",
        })
        self.assertEqual(st_code, 200)
        self.assertEqual(len(st_out["job"]["steering_queue"]), 1)
        self.assertTrue(st_out["canvas"]["any_running"])

        # 3. Run worker; steering note must be consumed and recorded on node #1
        worker = Worker(Store(self.db_path), self.adapters, self.models, modal_client=self.modal_client)
        self.assertTrue(worker.once())

        cv_code, cv_raw, cv_hdrs = self._req(f"/v1/canvases/{canvas_id}", token=self.key)
        self.assertEqual(cv_code, 200)
        etag = cv_hdrs.get("ETag")
        self.assertTrue(etag)
        canvas = json.loads(cv_raw)
        self.assertFalse(canvas["any_running"])
        self.assertEqual(len(canvas["nodes"]), 3)  # baseline + 2 rounds
        self.assertEqual(len(canvas["edges"]), 2)
        self.assertIsNotNone(canvas["champion_node_id"])
        r1 = next(n for n in canvas["nodes"] if n["trial_id"] == 1)
        self.assertTrue(r1["steered"])
        self.assertIn("Also add cosine learning rate decay", " ".join(r1["steered_notes"]))
        self.assertTrue(r1["plain_summary"])
        self.assertTrue(r1["change_tags"])

        # Conditional polling 304 Not Modified check
        req304 = Request(
            f"{self.base}/v1/canvases/{canvas_id}",
            headers={"Authorization": f"Bearer {self.key}", "If-None-Match": etag},
        )
        with self.assertRaises(HTTPError) as ctx304:
            urlopen(req304, timeout=5)
        self.assertEqual(ctx304.exception.code, 304)

        # Steering a completed job returns 409 Conflict with helpful hint to branch
        with self.assertRaises(HTTPError) as ctx_done_steer:
            self._req(f"/v1/jobs/{ar_q['id']}/steer", token=self.key, payload={"instruction": "too late"})
        self.assertEqual(ctx_done_steer.exception.code, 409)

        # 4. Preview plain-English edit before branching (demo mode)
        pv_code, pv_out = self._json("/v1/canvas/rewrite-preview", token=self.key, payload={
            "loop": "autoresearch",
            "instruction": "Tie input and output embeddings to save parameters",
        })
        self.assertEqual(pv_code, 200)
        self.assertIn("Tie input and output embeddings", pv_out["summary"])
        self.assertGreaterEqual(len(pv_out["bullets"]), 2)

        # 5. Branch from trial_id=1 on the canvas — skips redundant baseline GPU eval!
        calls_before_branch = len(self.fake_modal.calls)
        br_code, br_out = self._json(f"/v1/jobs/{ar_q['id']}/branch", token=self.key, payload={
            "trial_id": 1,
            "steering_note": "Try larger batch size",
            "max_trials": 1,
            "ux_preset": {"intensity": "deep"},
        })
        self.assertEqual(br_code, 202)
        branch_job = br_out["job"]
        self.assertEqual(branch_job["canvas_id"], canvas_id)
        self.assertEqual(branch_job["parent_job_id"], ar_q["id"])
        self.assertEqual(branch_job["parent_trial_id"], 1)
        self.assertTrue(worker.once())
        # Only 1 GPU call for the 1-trial branch (baseline inherited from node 1!)
        self.assertEqual(len(self.fake_modal.calls) - calls_before_branch, 1)

        _, canvas2 = self._json(f"/v1/canvases/{canvas_id}", token=self.key)
        self.assertEqual(canvas2["branch_count"], 2)
        self.assertEqual(len(canvas2["nodes"]), 4)  # root(0,1,2) + branch(1) collapsed onto parent
        branch_edge = next((e for e in canvas2["edges"] if e["kind"] == "branch"), None)
        self.assertIsNotNone(branch_edge)
        self.assertEqual(branch_edge["from"], f"{ar_q['id']}:1")

        # 6. Shared proof link includes full read-only canvas tree
        _, shared = self._json(f"/v1/share/{branch_job['share_id']}")
        self.assertEqual(shared["canvas"]["branch_count"], 2)
        self.assertEqual(len(shared["canvas"]["nodes"]), 4)
        self.assertFalse(any(n["can_branch"] for n in shared["canvas"]["nodes"]))

        # 7. Workspace isolation: another workspace cannot read, steer, or branch this canvas
        with self.assertRaises(HTTPError) as ctx_iso1:
            self._req(f"/v1/canvases/{canvas_id}", token=self.poor_key)
        self.assertEqual(ctx_iso1.exception.code, 404)
        with self.assertRaises(HTTPError) as ctx_iso2:
            self._req(f"/v1/jobs/{ar_q['id']}/branch", token=self.poor_key, payload={"trial_id": 1})
        self.assertEqual(ctx_iso2.exception.code, 400)

        # 8. Teach From Mistake branching on selfplay-sft (appends added_examples cleanly)
        _, sp_q = self._json("/v1/optimize", token=self.key, payload={
            "loop": "selfplay-sft", "gpu": "L4", "max_trials": 1,
        })
        self.assertTrue(worker.once())
        _, sp_br = self._json(f"/v1/jobs/{sp_q['id']}/branch", token=self.key, payload={
            "trial_id": 1,
            "steering_note": "Fix login lockout confusion",
            "added_examples": [{"input": "Locked out on billing screen!", "expected": "T1-IAM"}],
            "max_trials": 1,
        })
        self.assertTrue(worker.once())
        # Verify the newly added example reached Modal GPU training payload
        last_sp_call = [c for c in self.fake_modal.calls if c["kind"] == "selfplay-sft"][-1]
        self.assertTrue(any(p["input"] == "Locked out on billing screen!" for p in last_sp_call["payload"]["train_pairs"]))

        # 9. MCP get_canvas + branch_run parity
        _, mcp_cv = self._json("/mcp", token=self.key, payload={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "get_canvas", "arguments": {"canvas_id": canvas_id}},
        })
        mcp_cv_data = json.loads(mcp_cv["result"]["content"][0]["text"])
        self.assertEqual(mcp_cv_data["branch_count"], 2)

        _, mcp_br = self._json("/mcp", token=self.key, payload={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "branch_run", "arguments": {"job_id": ar_q["id"], "trial_id": 2, "steering_note": "MCP steered branch", "max_trials": 1}},
        })
        mcp_br_data = json.loads(mcp_br["result"]["content"][0]["text"])
        self.assertEqual(mcp_br_data["canvas"]["branch_count"], 3)
        self.assertTrue(worker.once())

    def test_agent_driven_run_gpu_trial_rest_and_mcp(self):
        # 1. Trial 0 (baseline autoresearch via POST /v1/gpu/trial)
        code0, out0 = self._json("/v1/gpu/trial", token=self.key, payload={
            "loop": "autoresearch",
            "gpu": "L4",
            "goal": "Minimize held-out validation loss",
            "hypothesis": "Baseline SGD script",
            "time_budget_sec": 15,
            "code": "# baseline\nprint('RSI_RESULT:{\"val_loss\": 2.2}')\n",
        })
        self.assertEqual(code0, 200)
        self.assertTrue(out0["ok"])
        self.assertTrue(out0["kept"])
        job_id = out0["job_id"]
        self.assertAlmostEqual(out0["baseline_metric"], 2.20, places=4)
        self.assertAlmostEqual(out0["best_metric"], 2.20, places=4)
        self.assertTrue(out0["share_url"])
        self.assertTrue(out0["download_url"])
        spent_after_0 = out0["usage"]["spent_microusd"]
        self.assertGreater(spent_after_0, 0)
        # Job usage matches workspace spend (no double-charging!)
        self.assertEqual(out0["job"]["usage"]["spent_microusd"], spent_after_0)

        # 2. Trial 1 (strict improvement appended to same job_id)
        code1, out1 = self._json("/v1/gpu/trial", token=self.key, payload={
            "job_id": job_id,
            "hypothesis": "Switch to AdamW + cosine decay",
            "code": "# adamw winner\nprint('RSI_RESULT:{\"val_loss\": 0.12}')\n",
        })
        self.assertEqual(code1, 200)
        self.assertTrue(out1["kept"])
        self.assertEqual(out1["best_trial_id"], 1)
        self.assertAlmostEqual(out1["best_metric"], 0.12, places=4)
        self.assertEqual(len(out1["canvas"]["nodes"]), 2)
        self.assertIn("+ # adamw winner", out1["trial"]["diff"].replace("+# ", "+ # "))

        # Download winning artifact returns Trial 1 code
        art_code, art_bytes, _ = self._req(f"/v1/jobs/{job_id}/artifact", token=self.key)
        self.assertEqual(art_code, 200)
        self.assertIn(b"# adamw winner", art_bytes)

        # 3. Insufficient credits returns 402
        with self.assertRaises(HTTPError) as ctx_poor:
            self._req("/v1/gpu/trial", token=self.poor_key, payload={
                "loop": "autoresearch", "gpu": "L4", "code": "print('RSI_RESULT:{\"val_loss\": 1.0}')",
            })
        self.assertEqual(ctx_poor.exception.code, 402)

        # 4. Workspace isolation: another workspace cannot append to job_id
        other_ws = self.store.create_workspace("other", 5_000_000)
        other_key = self.store.create_key(other_ws, "write")["token"]
        with self.assertRaises(HTTPError) as ctx_iso:
            self._req("/v1/gpu/trial", token=other_key, payload={
                "job_id": job_id, "code": "print('RSI_RESULT:{\"val_loss\": 0.01}')",
            })
        self.assertEqual(ctx_iso.exception.code, 400)

        # 5. MCP run_gpu_trial for kernel-evolve (inherits reference_code on follow-up trial!)
        ref_src = "import torch\ndef reference_op(x): return x * 2\n"
        cand0 = "import torch\ndef candidate_op(x): return x * 2\n"
        cand1 = "import torch\ndef candidate_op(x): return x + x\n"
        _, mcp0 = self._json("/mcp", token=self.key, payload={
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "run_gpu_trial", "arguments": {
                "loop": "kernel-evolve", "gpu": "L4", "hypothesis": "Baseline kernel",
                "reference_code": ref_src, "candidate_code": cand0,
            }},
        })
        k0 = json.loads(mcp0["result"]["content"][0]["text"])
        self.assertTrue(k0["ok"])
        self.assertAlmostEqual(k0["best_metric"], 1.0, places=2)

        _, mcp1 = self._json("/mcp", token=self.key, payload={
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "run_gpu_trial", "arguments": {
                "job_id": k0["job_id"], "hypothesis": "Fused Triton kernel",
                "candidate_code": cand1,
            }},
        })
        k1 = json.loads(mcp1["result"]["content"][0]["text"])
        self.assertTrue(k1["ok"])
        self.assertTrue(k1["kept"])
        self.assertAlmostEqual(k1["best_metric"], 14.5, places=2)
        self.assertEqual(k1["best_trial_id"], 1)


if __name__ == "__main__":
    unittest.main()
