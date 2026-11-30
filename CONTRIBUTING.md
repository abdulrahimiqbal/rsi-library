# Contributing to RSI Library

Thank you for helping improve RSI Library. Two high-impact ways to contribute are adding a new optimization algorithm (adapter) or a new scoring objective.

## Add an optimizer

Built-in optimizers live in [`rsi_library/gateway/methods.py`](rsi_library/gateway/methods.py) (`_METHODS`, `_SEARCHES`, `_proposal_messages`). You can also load external trusted optimizer plugins via `RSI_METHOD_ADAPTERS` (`rsi_library/gateway/routing.py`).

Every optimizer must honor the core invariant:
- **Holdout isolation:** Optimizers only ever receive training cases; holdout scoring and paired statistical verification are owned exclusively by the gateway.
- **Bounded metering:** All model calls go through the supplied `complete(stage, messages)` callback so per-job and workspace spend caps cannot be bypassed.

## Add a scoring objective

Objectives live in `OBJECTIVES` in [`rsi_library/gateway/methods.py`](rsi_library/gateway/methods.py):
1. Add the objective metadata and allowed `scoring` keys to `OBJECTIVES`.
2. Implement deterministic scoring in `_Scorer.one` or batched judge scoring in `_Scorer.scores`.
3. Validate `scoring` settings in `_scoring`.
4. Add unit tests in [`tests/test_gateway_methods.py`](tests/test_gateway_methods.py).

## Test locally

```sh
python3 -m unittest discover -s tests
python3 -m rsi_library.gateway --db rsi-data/demo.db demo --open
```

RSI Library uses Python 3.10+ standard library only (zero third-party dependencies). Don't commit API keys, Stripe secrets, or `.db` files.
