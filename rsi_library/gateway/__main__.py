"""Operate the RSI Library gateway, Modal GPU worker bridge, workspaces, and billing."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sqlite3
import sys
import threading
import webbrowser
from pathlib import Path

from .api import Gateway
from .billing import StripeBilling
from .modal_client import ModalClient
from .providers import load_models
from .routing import load_adapters, load_evidence
from .store import HOSTED_OWNER_ID, MAX_COST_MICROUSD, Store, StoreError
from .worker import Worker


_DEFAULT_OPENROUTER_CONFIG = Path(__file__).resolve().parents[2] / "deployment" / "models.openrouter.json"


def _print(value: object) -> None:
    print(json.dumps(value, indent=2), flush=True)


def _microusd_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) > MAX_COST_MICROUSD:
        raise ValueError(f"{name} must be a whole number of microdollars, for example 5000000 for $5.")
    return int(raw)


def _multiplier_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number between 1.0 and 20.0.") from exc
    if not 1.0 <= value <= 20.0:
        raise ValueError(f"{name} must be between 1.0 and 20.0.")
    return value


def _serve(args, store, adapters, models, evidence, worker: Worker | None = None, *, drain: int = 3, **options) -> None:
    with Gateway(args.host, args.port, store, adapters, models, evidence, **options) as gateway:
        worker_thread = None
        if worker is not None:
            worker_thread = threading.Thread(target=worker.run, daemon=True)
            worker_thread.start()
        print(
            f"RSI Library listening on {gateway.server_address[0]}:{gateway.server_port} "
            f"(mode={gateway.mode}, modal={gateway.modal_client.enabled})",
            flush=True,
        )
        if getattr(args, "open", False):
            webbrowser.open_new_tab(f"http://127.0.0.1:{gateway.server_port}")

        def terminate(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        try:
            gateway.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            if worker_thread is not None:
                worker.stop.set()
                worker_thread.join(timeout=drain)


def _hosted_storage(path: Path) -> None:
    if not os.environ.get("RAILWAY_ENVIRONMENT_ID"):
        return
    volume = os.environ.get("RAILWAY_VOLUME_MOUNT_PATH")
    if not volume or path.parent.resolve() != Path(volume).resolve() or not Path(volume).is_dir():
        raise ValueError("Attach a persistent Railway volume at the gateway database directory.")
    if os.getuid() != 0:
        return
    for item in (path.parent, path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
        if item.is_symlink():
            raise ValueError("The gateway volume cannot contain a symlink at its database path.")
        if item.exists():
            os.chown(item, 10001, 10001)
    os.chmod(path.parent, 0o700)
    os.setgroups([])
    os.setgid(10001)
    os.setuid(10001)


def _hosted(args, store: Store) -> None:
    args.host = "0.0.0.0"
    args.port = int(os.environ.get("PORT", "8766"))
    if not 1 <= args.port <= 65535:
        raise ValueError("PORT must be between 1 and 65535.")
    demo = os.environ.get("RSI_HOSTED_DEMO") == "1"
    config_json = os.environ.get("RSI_MODEL_CONFIG_JSON")
    config_path = args.models
    if not demo and not config_path and not config_json and os.environ.get("OPENROUTER_API_KEY") and _DEFAULT_OPENROUTER_CONFIG.is_file():
        config_path = str(_DEFAULT_OPENROUTER_CONFIG)
    if demo and (config_path or config_json):
        raise ValueError("Disable RSI_HOSTED_DEMO before configuring paid models.")
    multiplier = _multiplier_env("RSI_BILLING_MULTIPLIER", 3.0)
    models = load_models(config_path, config_json=config_json, demo=demo, billing_multiplier=multiplier)
    if not models or not all(model.available() for model in models.values()):
        raise ValueError("Configure OPENROUTER_API_KEY / model credentials, or explicitly enable RSI_HOSTED_DEMO=1.")
    token_hash = os.environ.get("RSI_BOOTSTRAP_KEY_SHA256", "").strip()
    owner_limit = _microusd_env("RSI_HOSTED_SPEND_LIMIT_MICROUSD")
    if token_hash:
        store.bootstrap_workspace(token_hash)
        if owner_limit is not None:
            store.set_spend_limit(HOSTED_OWNER_ID, owner_limit)
    elif owner_limit is not None:
        raise ValueError("RSI_HOSTED_SPEND_LIMIT_MICROUSD needs RSI_BOOTSTRAP_KEY_SHA256 to identify the owner workspace.")
    adapters = load_adapters(os.environ.get("RSI_METHOD_ADAPTERS", ""))
    evidence = load_evidence(args.evidence, config_json=os.environ.get("RSI_ROUTING_EVIDENCE_JSON"))
    free_trial = _microusd_env("RSI_FREE_TRIAL_MICROUSD")
    modal_client = ModalClient.from_env()
    _serve(
        args, store, adapters, models, evidence,
        Worker(store, adapters, models, modal_client=modal_client),
        drain=40,
        operator_workspace=HOSTED_OWNER_ID if token_hash else None,
        trust_proxy=bool(os.environ.get("RAILWAY_ENVIRONMENT_ID")) or os.environ.get("RSI_TRUST_PROXY") == "1",
        free_trial_microusd=1_000_000 if free_trial is None else free_trial,
        billing=StripeBilling.from_env(),
        modal_client=modal_client,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-gateway", description="Operate RSI Library gateway, Modal GPU bridge, and billing.")
    parser.add_argument("--db", default=os.environ.get("RSI_DB", "rsi-data/gateway.db"))
    parser.add_argument("--models", default=os.environ.get("RSI_MODEL_CONFIG"))
    parser.add_argument("--evidence", default=os.environ.get("RSI_ROUTING_EVIDENCE"))
    commands = parser.add_subparsers(dest="command", required=True)
    workspace = commands.add_parser("workspace", help="provision a workspace")
    workspace.add_argument("name")
    workspace.add_argument("--spend-limit-microusd", type=int, default=0)
    key = commands.add_parser("key", help="issue a key to a workspace")
    key.add_argument("workspace")
    key.add_argument("--role", choices=("read", "write"), default="write")
    revoke = commands.add_parser("revoke-key", help="revoke a workspace key by ID")
    revoke.add_argument("key_id")
    backup = commands.add_parser("backup", help="take a consistent backup of the database")
    backup.add_argument("destination")
    usage = commands.add_parser("usage", help="read recorded usage for a workspace")
    usage.add_argument("workspace")
    usage.add_argument("--ledger", action="store_true")
    limit = commands.add_parser("spend-limit", help="set the total authorized spend for a workspace")
    limit.add_argument("workspace")
    limit.add_argument("cost_microusd", type=int)
    credit = commands.add_parser("add-credits", help="add prepaid credits to a workspace")
    credit.add_argument("workspace")
    credit.add_argument("credit_microusd", type=int)
    reconcile = commands.add_parser("reconcile", help="record a verified provider charge for an uncertain call")
    reconcile.add_argument("reservation")
    reconcile.add_argument("cost_microusd", type=int)
    commands.add_parser("site-usage", help="read revenue, COGS, and usage across every workspace")
    commands.add_parser("worker", help="claim and execute queued jobs")
    commands.add_parser("hosted", help="serve the API, MCP server, web app, and worker together")
    server = commands.add_parser("serve", help="serve the gateway API, MCP server, and web app")
    server.add_argument("--host", default=os.environ.get("RSI_HOST", "127.0.0.1"))
    server.add_argument("--port", type=int, default=8766)
    demo = commands.add_parser("demo", help="run locally with simulated proposer (and live Modal GPUs if configured)")
    demo.add_argument("--port", type=int, default=8766)
    demo.add_argument("--open", action="store_true", help="open the workbench in your browser")
    demo.set_defaults(host="127.0.0.1")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    try:
        path = Path(args.db)
        if args.command == "hosted" or os.environ.get("RAILWAY_ENVIRONMENT_ID"):
            _hosted_storage(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        store = Store(path, site_spend_limit_microusd=_microusd_env("RSI_SITE_SPEND_LIMIT_MICROUSD"))
        modal_client = ModalClient.from_env()
        if args.command == "workspace":
            _print({"id": store.create_workspace(args.name, args.spend_limit_microusd)})
        elif args.command == "key":
            _print(store.create_key(args.workspace, args.role))
        elif args.command == "revoke-key":
            _print({"revoked": store.revoke_key(args.key_id)})
        elif args.command == "backup":
            store.backup(args.destination)
            _print({"backup": args.destination})
        elif args.command == "usage":
            result = {"usage": store.usage(args.workspace)}
            if args.ledger:
                result["ledger"] = store.ledger(args.workspace)
            _print(result)
        elif args.command == "spend-limit":
            _print({"spend_limit_microusd": store.set_spend_limit(args.workspace, args.cost_microusd)})
        elif args.command == "add-credits":
            _print({"spend_limit_microusd": store.add_credits(args.workspace, args.credit_microusd)})
        elif args.command == "reconcile":
            _print(store.reconcile(args.reservation, args.cost_microusd))
        elif args.command == "site-usage":
            _print({"usage": store.site_usage()})
        elif args.command == "demo":
            adapters = load_adapters()
            models = load_models(None, demo=True)
            demo_workspace = store.create_workspace("Local demo", spend_limit_microusd=2_000_000)
            key_info = store.create_key(demo_workspace)
            _print({"workspace_id": demo_workspace, **key_info})
            _serve(
                args, store, adapters, models, [],
                Worker(store, adapters, models, modal_client=modal_client),
                operator_workspace=demo_workspace, free_trial_microusd=1_000_000,
                billing=StripeBilling.from_env(), modal_client=modal_client,
            )
        elif args.command == "hosted":
            _hosted(args, store)
        else:
            adapters = load_adapters(os.environ.get("RSI_METHOD_ADAPTERS", ""))
            multiplier = _multiplier_env("RSI_BILLING_MULTIPLIER", 3.0)
            models = load_models(args.models, billing_multiplier=multiplier)
            if not models:
                raise ValueError("Configure at least one model with --models or RSI_MODEL_CONFIG, or run 'demo'.")
            if args.command == "serve":
                free_trial = _microusd_env("RSI_FREE_TRIAL_MICROUSD")
                _serve(
                    args, store, adapters, models,
                    load_evidence(args.evidence, config_json=os.environ.get("RSI_ROUTING_EVIDENCE_JSON")),
                    operator_workspace=os.environ.get("RSI_OPERATOR_WORKSPACE") or None,
                    trust_proxy=os.environ.get("RSI_TRUST_PROXY") == "1",
                    free_trial_microusd=1_000_000 if free_trial is None else free_trial,
                    billing=StripeBilling.from_env(), modal_client=modal_client,
                )
            else:
                missing = [model.api_key_env for model in models.values() if not model.available()]
                if missing:
                    raise ValueError("Missing worker credentials: " + ", ".join(sorted(set(missing))))
                worker = Worker(store, adapters, models, modal_client=modal_client)
                signal.signal(signal.SIGINT, lambda *_: worker.stop.set())
                signal.signal(signal.SIGTERM, lambda *_: worker.stop.set())
                worker.run()
        return 0
    except (OSError, ValueError, ImportError, AttributeError, sqlite3.Error, StoreError) as exc:
        print(f"RSI Library: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
