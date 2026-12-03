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


if __name__ == "__main__":
    unittest.main()
