"""Zero-dependency Stripe Checkout client and webhook signature verifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class BillingError(RuntimeError):
    """A billing or Stripe operation could not be completed."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class CreditPack:
    id: str
    name: str
    description: str
    amount_cents: int
    credit_microusd: int
    bonus_percent: int = 0

    def public(self) -> dict:
        return {
            **asdict(self),
            "price_usd": self.amount_cents / 100,
            "credit_usd": self.credit_microusd / 1_000_000,
        }


CREDIT_PACKS: dict[str, CreditPack] = {
    "starter": CreditPack(
        id="starter",
        name="Starter Pack",
        description="$10 of optimization credits (~40-80 runs on fast models). Never expires.",
        amount_cents=1000,
        credit_microusd=10_000_000,
        bonus_percent=0,
    ),
    "builder": CreditPack(
        id="builder",
        name="Builder Pack",
        description="$32 of optimization credits for $29 (+10% bonus). Ideal for prompt distillation & deeper search.",
        amount_cents=2900,
        credit_microusd=32_000_000,
        bonus_percent=10,
    ),
    "team": CreditPack(
        id="team",
        name="Team Pack",
        description="$115 of optimization credits for $99 (+16% bonus). Built for CI, agents, and high volume.",
        amount_cents=9900,
        credit_microusd=115_000_000,
        bonus_percent=16,
    ),
}


def public_packs() -> list[dict]:
    return [pack.public() for pack in CREDIT_PACKS.values()]


def get_pack(pack_id: object) -> CreditPack:
    if not isinstance(pack_id, str) or pack_id not in CREDIT_PACKS:
        allowed = ", ".join(CREDIT_PACKS)
        raise ValueError(f"Unknown credit pack. Choose one of: {allowed}.")
    return CREDIT_PACKS[pack_id]


class StripeBilling:
    """Create Stripe Checkout sessions and verify webhook events using Python stdlib only."""

    def __init__(
        self,
        secret_key: str | None = None,
        webhook_secret: str | None = None,
        *,
        api_base: str = "https://api.stripe.com",
        timeout: float = 15.0,
    ):
        self.secret_key = (secret_key or "").strip()
        self.webhook_secret = (webhook_secret or "").strip()
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "StripeBilling":
        return cls(
            secret_key=os.environ.get("STRIPE_SECRET_KEY", ""),
            webhook_secret=os.environ.get("STRIPE_WEBHOOK_SECRET", ""),
            api_base=os.environ.get("STRIPE_API_BASE", "https://api.stripe.com"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.secret_key)

    @property
    def webhook_enabled(self) -> bool:
        return bool(self.webhook_secret)

    def create_checkout(
        self,
        workspace_id: str,
        pack: CreditPack,
        *,
        success_url: str,
        cancel_url: str,
        customer_email: str | None = None,
    ) -> dict:
        if not self.secret_key:
            raise BillingError("Stripe billing is not configured on this server yet.")
        form: dict[str, str] = {
            "mode": "payment",
            "success_url": success_url,
            "cancel_url": cancel_url,
            "client_reference_id": workspace_id,
            "line_items[0][quantity]": "1",
            "line_items[0][price_data][currency]": "usd",
            "line_items[0][price_data][unit_amount]": str(pack.amount_cents),
            "line_items[0][price_data][product_data][name]": f"RSI Library — {pack.name}",
            "line_items[0][price_data][product_data][description]": pack.description,
            "metadata[workspace_id]": workspace_id,
            "metadata[pack_id]": pack.id,
            "metadata[credit_microusd]": str(pack.credit_microusd),
            "metadata[amount_cents]": str(pack.amount_cents),
        }
        if customer_email:
            form["customer_email"] = customer_email
        body = urlencode(form).encode("utf-8")
        request = Request(
            self.api_base + "/v1/checkout/sessions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.secret_key}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        try:
            with opener.open(request, timeout=self.timeout) as response:
                data = json.loads(response.read(256_000))
        except HTTPError as exc:
            detail = ""
            try:
                err_body = json.loads(exc.read(65_536))
                detail = err_body.get("error", {}).get("message", "")
            except Exception:
                pass
            raise BillingError(detail or f"Stripe rejected checkout creation (HTTP {exc.code}).") from None
        except (URLError, OSError, ValueError) as exc:
            raise BillingError("Could not reach Stripe to create a checkout session.") from exc
        url = data.get("url")
        session_id = data.get("id")
        if not isinstance(url, str) or not isinstance(session_id, str):
            raise BillingError("Stripe returned an incomplete checkout session.")
        return {
            "session_id": session_id,
            "checkout_url": url,
            "pack": pack.public(),
        }

    def verify_webhook(self, payload: bytes, signature_header: str, *, tolerance_seconds: int = 300, now: float | None = None) -> dict:
        if not self.webhook_secret:
            raise BillingError("Stripe webhook verification secret is not configured.")
        if not isinstance(signature_header, str) or not signature_header.strip():
            raise ValueError("Missing Stripe-Signature header.")
        timestamp: int | None = None
        signatures: list[str] = []
        for part in signature_header.split(","):
            key, _, value = part.strip().partition("=")
            if key == "t" and value.isdigit():
                timestamp = int(value)
            elif key == "v1" and value:
                signatures.append(value)
        if timestamp is None or not signatures:
            raise ValueError("Invalid Stripe-Signature header format.")
        current = time.time() if now is None else now
        if abs(current - timestamp) > tolerance_seconds:
            raise ValueError("Stripe webhook timestamp is outside the allowed tolerance.")
        signed_payload = f"{timestamp}.".encode("ascii") + payload
        expected = hmac.new(self.webhook_secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        if not any(hmac.compare_digest(expected, sig) for sig in signatures):
            raise ValueError("Invalid Stripe webhook signature.")
        try:
            event = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("Stripe webhook payload must be valid JSON.") from exc
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ValueError("Malformed Stripe webhook event.")
        return event


def parse_completed_checkout(event: dict) -> dict | None:
    """Extract workspace credit details from a paid checkout.session.completed event."""
    if event.get("type") not in ("checkout.session.completed", "checkout.session.async_payment_succeeded"):
        return None
    obj = (event.get("data") or {}).get("object")
    if not isinstance(obj, dict):
        return None
    if obj.get("payment_status") != "paid":
        return None
    session_id = obj.get("id")
    meta = obj.get("metadata") or {}
    workspace_id = meta.get("workspace_id") or obj.get("client_reference_id")
    pack_id = meta.get("pack_id")
    if not isinstance(session_id, str) or not isinstance(workspace_id, str) or pack_id not in CREDIT_PACKS:
        raise ValueError("Stripe checkout event is missing required workspace or pack metadata.")
    pack = CREDIT_PACKS[pack_id]
    amount_cents = obj.get("amount_total")
    if type(amount_cents) is not int or amount_cents < pack.amount_cents:
        raise ValueError("Stripe checkout payment amount does not match the selected credit pack.")
    return {
        "stripe_session_id": session_id,
        "workspace_id": workspace_id,
        "pack_id": pack.id,
        "amount_cents": amount_cents,
        "credit_microusd": pack.credit_microusd,
    }
