"""Model providers (OpenRouter / OpenAI-compatible) and metered per-call pricing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class ProviderError(RuntimeError):
    """A provider response could not be verified."""


def _amount(tokens_in: int, tokens_out: int, input_rate: int, output_rate: int) -> int:
    return (tokens_in * input_rate + tokens_out * output_rate + 999_999) // 1_000_000


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class Completion:
    text: str | None
    cost_microusd: int
    input_tokens: int
    output_tokens: int
    provider_cost_microusd: int = 0


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    base_url: str
    model: str
    api_key_env: str
    max_input_tokens: int
    max_output_tokens: int
    input_microusd_per_million: int
    output_microusd_per_million: int
    output_limit_field: str = "max_completion_tokens"
    timeout_seconds: int = 30
    demo: bool = False
    retention: str = "unspecified"
    role: str = "both"
    billing_multiplier: float = 1.0

    def billed(self, provider_cost_microusd: int) -> int:
        if self.demo or provider_cost_microusd <= 0:
            return 0
        return int(math.ceil(provider_cost_microusd * self.billing_multiplier))

    @property
    def reservation(self) -> int:
        raw = _amount(
            self.max_input_tokens, self.max_output_tokens,
            self.input_microusd_per_million, self.output_microusd_per_million,
        )
        return self.billed(raw)

    @property
    def fingerprint(self) -> str:
        data = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    def public(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "provider_model": self.model,
            "role": self.role,
            "input_microusd_per_million": self.billed(self.input_microusd_per_million),
            "output_microusd_per_million": self.billed(self.output_microusd_per_million),
            "max_call_cost_microusd": self.reservation,
            "demo": self.demo,
            "retention": self.retention,
        }

    def available(self) -> bool:
        return self.demo or bool(os.environ.get(self.api_key_env))

    def check_input(self, messages: list[dict[str, str]]) -> None:
        if self.demo:
            return
        if not isinstance(messages, list) or not 1 <= len(messages) <= 16:
            raise ProviderError("A model call needs between 1 and 16 messages.")
        byte_bound = 256
        for message in messages:
            if (
                not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str)
            ):
                raise ProviderError("The optimizer submitted an invalid model message.")
            byte_bound += 64 + len(message["content"].encode("utf-8"))
        if byte_bound > self.max_input_tokens:
            raise ProviderError("The request exceeds the configured input ceiling before dispatch.")

    def _demo_complete(self, stage: str, messages: list[dict[str, str]]) -> Completion:
        if stage == "draft_tests":
            req = json.loads(messages[-1]["content"])
            objective = req.get("preferred_objective") or req.get("objective") or "normalized"
            if objective == "rubric":
                payload = {
                    "objective": "rubric",
                    "scoring": {
                        "max_words": 45,
                        "must_not_include": ["guarantee", "promise"],
                        "criteria": [
                            "Directly addresses the customer issue",
                            "Gives a concrete next step",
                        ],
                    },
                    "task": {
                        "train": [
                            {"input": "My invoice shows two charges for May.", "expected": ""},
                            {"input": "I cannot sign in after changing my email.", "expected": ""},
                            {"input": "Can you cancel my annual renewal right now?", "expected": ""},
                            {"input": "The billing settings page logs me out immediately.", "expected": ""},
                            {"input": "Where do I add our VAT number to receipts?", "expected": ""},
                            {"input": "Our workspace admin left the company.", "expected": ""},
                        ],
                        "holdout": [
                            {"input": "Please resend my April receipt.", "expected": ""},
                            {"input": "Why did my trial convert early?", "expected": ""},
                            {"input": "Password reset emails never arrive.", "expected": ""},
                            {"input": "My card was billed twice for one seat.", "expected": ""},
                            {"input": "How do I transfer ownership of our team account?", "expected": ""},
                            {"input": "Locked out right after paying my invoice.", "expected": ""},
                            {"input": "Need a tax invoice with our company address.", "expected": ""},
                            {"input": "2FA code keeps failing on my new phone.", "expected": ""},
                        ],
                    },
                }
            elif objective == "json":
                payload = {
                    "objective": "json",
                    "scoring": {"fields": ["category", "urgent"]},
                    "task": {
                        "train": [
                            {"input": "Charged twice on card today!", "expected": '{"category":"billing","urgent":true}'},
                            {"input": "Please resend April invoice.", "expected": '{"category":"billing","urgent":false}'},
                            {"input": "Locked out of production workspace!", "expected": '{"category":"account","urgent":true}'},
                            {"input": "How do I update my avatar?", "expected": '{"category":"account","urgent":false}'},
                        ],
                        "holdout": [
                            {"input": "Duplicate debit appeared on bank statement!", "expected": '{"category":"billing","urgent":true}'},
                            {"input": "Add VAT ID to last receipt.", "expected": '{"category":"billing","urgent":false}'},
                            {"input": "SSO broke and nobody can log in!", "expected": '{"category":"account","urgent":true}'},
                            {"input": "Change notification email preference.", "expected": '{"category":"account","urgent":false}'},
                            {"input": "Unauthorized charge on company card!", "expected": '{"category":"billing","urgent":true}'},
                            {"input": "Where do I download past invoices?", "expected": '{"category":"billing","urgent":false}'},
                            {"input": "Admin locked out before launch!", "expected": '{"category":"account","urgent":true}'},
                            {"input": "Update my display name.", "expected": '{"category":"account","urgent":false}'},
                        ],
                    },
                }
            else:
                payload = {
                    "objective": "normalized",
                    "scoring": {},
                    "task": {
                        "train": [
                            {"input": "Could you resend my latest invoice?", "expected": "billing"},
                            {"input": "I asked for a refund last Thursday.", "expected": "billing"},
                            {"input": "My plan renewed after I cancelled it.", "expected": "billing"},
                            {"input": "How do I reset my password?", "expected": "account"},
                            {"input": "Change the email on my profile.", "expected": "account"},
                            {"input": "I am locked out after paying; the invoice is fine.", "expected": "account"},
                        ],
                        "holdout": [
                            {"input": "I need a copy of the April invoice.", "expected": "billing"},
                            {"input": "Is my refund already on the way?", "expected": "billing"},
                            {"input": "There is a duplicate charge on this statement.", "expected": "billing"},
                            {"input": "Two debits appeared for one subscription.", "expected": "billing"},
                            {"input": "My trial ended early and money left my card.", "expected": "billing"},
                            {"input": "Add our tax number to last month's receipt.", "expected": "billing"},
                            {"input": "Why did my annual subscription renew automatically?", "expected": "billing"},
                            {"input": "Where can I update my profile picture?", "expected": "account"},
                            {"input": "The password reset link went to spam.", "expected": "account"},
                            {"input": "My login code never arrives on my new phone.", "expected": "account"},
                            {"input": "How do I invite a teammate to the dashboard?", "expected": "account"},
                            {"input": "The billing page logs me out every time I open it.", "expected": "account"},
                            {"input": "I cannot sign in to view my latest invoice.", "expected": "account"},
                            {"input": "Our admin left; how do I take over the workspace?", "expected": "account"},
                        ],
                    },
                }
            return Completion(json.dumps(payload), 0, 0, 0, 0)

        if stage == "propose":
            evidence = json.loads(messages[-1]["content"])
            artifact = evidence["parents"][0]["artifact"]
            examples = evidence["parents"][0].get("examples", [])
            wants_json = any(isinstance(row.get("expected"), str) and row["expected"].strip().startswith("{") for row in examples)
            wants_rubric = all(not (row.get("expected") or "").strip() for row in examples)
            if wants_json:
                prompt = (
                    "Return valid JSON only with keys category (billing or account) and urgent (boolean). "
                    "Classify invoices, charges, refunds, and receipts as billing; login, SSO, admin, and profile issues as account."
                )
            elif wants_rubric:
                prompt = (
                    "Reply concisely in under 35 words. Address the specific billing or account issue directly, "
                    "state one concrete next step, and never make promises or guarantees."
                )
            else:
                prompt = (
                    "Classify tickets by the user's primary problem, not incidental words: use account for sign-in, "
                    "password, lockouts, workspace access, or profile issues (even if billing is mentioned); "
                    "use billing for invoices, receipts, refunds, renewals, debits, or charges. Return only the label."
                )
            if artifact["type"] == "prompt-chain":
                steps = [*artifact["steps"][:-1], {**artifact["steps"][-1], "text": prompt}]
                result = json.dumps({"steps": steps})
            elif '"improver"' in messages[0]["content"]:
                result = json.dumps({
                    "text": prompt,
                    "improver": "Disambiguate primary user intent from misleading keywords, then return only the required format.",
                })
            else:
                result = json.dumps({"text": prompt})
            return Completion(result, 0, 0, 0, 0)

        if stage.endswith("_rubric"):
            graded = json.loads(messages[-1]["content"])
            reply = graded["reply"].casefold()
            criteria = graded.get("criteria", [])
            good = "next step" in reply or "check" in reply or "help" in reply or len(reply.split()) <= 40
            strict_good = "concise:" in reply or ("step" in reply and "promise" not in reply)
            results = [bool(strict_good if idx == 1 else good) for idx, _ in enumerate(criteria)]
            return Completion(json.dumps({"results": results}), 0, 0, 0, 0)

        if stage.endswith("_judge"):
            graded = json.loads(messages[-1]["content"])
            same = " ".join(graded["reply"].split()).casefold() == " ".join(graded["expected"].split()).casefold()
            return Completion("10" if same else "0", 0, 0, 0, 0)

        text = messages[-1]["content"].casefold()
        instructions = messages[0]["content"].casefold()
        if "json" in instructions and "category" in instructions:
            account_intent = any(w in text for w in ("locked out", "sso", "log in", "login", "avatar", "admin", "notification", "display name"))
            category = "account" if account_intent else "billing"
            urgent = "!" in text or any(w in text for w in ("twice", "duplicate", "unauthorized", "broke", "locked out"))
            if "return valid json only" in instructions:
                result = json.dumps({"category": category, "urgent": urgent})
            else:
                result = json.dumps({"category": "account", "urgent": False})
            return Completion(result, 0, 0, 0, 0)
        if "concise" in instructions or "under 35 words" in instructions:
            result = "We can help with your request right away. Next step: check your workspace settings and reply with your ticket ID."
            return Completion(result, 0, 0, 0, 0)
        if "reply" in instructions and "customer" in instructions:
            result = "Thank you so much for reaching out to our team today! We promise we will guarantee a fast resolution once someone reviews this later on whenever possible."
            return Completion(result, 0, 0, 0, 0)
        account_cues = ("password", "login", "sign in", "locked out", "logs me out", "profile", "teammate", "admin", "workspace")
        billing_cues = ("invoice", "refund", "charge", "billing", "receipt", "debit", "money", "renewed", "tax", "subscription")
        if "primary problem" in instructions:
            if any(w in text for w in account_cues):
                result = "account"
            elif any(w in text for w in billing_cues):
                result = "billing"
            else:
                result = "account"
        else:
            billing = any(w in text for w in ("invoice", "refund", "charge", "billing"))
            result = "billing" if ("billing" in instructions and billing) else "account"
        return Completion(result, 0, 0, 0, 0)

    def complete(self, stage: str, messages: list[dict[str, str]], timeout: float, *, dispatch_id: str = "") -> Completion:
        if self.demo:
            return self._demo_complete(stage, messages)

        secret = os.environ.get(self.api_key_env)
        if not secret:
            raise ProviderError("The selected model credential is unavailable.")
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            self.output_limit_field: self.max_output_tokens,
        }).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://rsilibrary.xyz",
            "X-Title": "RSI Library",
        }
        if dispatch_id:
            headers["X-Client-Request-Id"] = dispatch_id
        request = Request(
            self.base_url.rstrip("/") + "/chat/completions", data=body,
            headers=headers,
            method="POST",
        )
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        deadline = time.monotonic() + timeout
        try:
            with opener.open(request, timeout=timeout) as response:
                chunks = bytearray()
                while chunk := response.read1(65536):
                    chunks.extend(chunk)
                    if len(chunks) > 512_000 or time.monotonic() >= deadline:
                        raise ProviderError("The model response exceeded its time or size limit.")
            payload = json.loads(chunks)
            usage = payload["usage"]
            tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
            if any(type(count) is not int or not 0 <= count <= 100_000_000 for count in (tokens_in, tokens_out)):
                raise ProviderError("The model provider returned invalid token usage.")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("The model call did not return verifiable usage.") from exc
        provider_amount = _amount(tokens_in, tokens_out, self.input_microusd_per_million, self.output_microusd_per_million)
        billed_amount = self.billed(provider_amount)
        try:
            text = payload["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError):
            text = None
        if not isinstance(text, str):
            text = None
        return Completion(text, billed_amount, tokens_in, tokens_out, provider_amount)


def _positive(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def load_models(
    config_path: str | None, *, config_json: str | None = None, demo: bool = False,
    allow_loopback: bool = False, billing_multiplier: float | None = None,
) -> dict[str, Model]:
    models = {}
    if demo:
        models["demo"] = Model(
            "demo", "Demo simulator (free)", "", "demo", "", 1, 1, 0, 0,
            demo=True, retention="zero-retention", role="both", billing_multiplier=1.0,
        )
    if config_json and config_path:
        raise ValueError("Configure models using a file or environment JSON.")
    if not config_path and not config_json:
        return models
    raw = json.loads(config_json if config_json else Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise ValueError("The model configuration needs a 'models' array.")
    for entry in raw["models"]:
        if not isinstance(entry, dict) or "demo" in entry:
            raise ValueError("Each model configuration must be an object.")
        merged = dict(entry)
        if billing_multiplier is not None and "billing_multiplier" not in merged:
            merged["billing_multiplier"] = billing_multiplier
        try:
            model = Model(**merged)
        except TypeError as exc:
            raise ValueError("Invalid model configuration fields.") from exc
        if (
            not isinstance(model.id, str) or not model.id.isascii() or not model.id.replace("-", "").replace("_", "").isalnum()
            or len(model.id) > 64 or model.id in models
            or not all(isinstance(value, str) and value for value in (model.name, model.model, model.api_key_env, model.base_url))
        ):
            raise ValueError("Models need a unique ID, name, endpoint, model ID, and credential variable.")
        url = urlsplit(model.base_url)
        local = allow_loopback and url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost"}
        if not (url.scheme == "https" or local) or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("A model base URL must be a trusted HTTPS endpoint with no embedded credentials.")
        if not (
            _positive(model.max_input_tokens, 1, 2_000_000)
            and _positive(model.max_output_tokens, 1, 64_000)
            and _positive(model.input_microusd_per_million, 0, 2_000_000_000)
            and _positive(model.output_microusd_per_million, 0, 2_000_000_000)
            and _positive(model.timeout_seconds, 1, 120)
            and model.output_limit_field in ("max_completion_tokens", "max_tokens")
            and model.retention in ("unspecified", "zero-retention")
            and model.role in ("target", "proposer", "both")
            and isinstance(model.billing_multiplier, (int, float))
            and not isinstance(model.billing_multiplier, bool)
            and 1.0 <= float(model.billing_multiplier) <= 20.0
        ):
            raise ValueError("A model needs valid token ceilings, pricing, role, billing multiplier, and bounded timeout.")
        models[model.id] = model
    return models
