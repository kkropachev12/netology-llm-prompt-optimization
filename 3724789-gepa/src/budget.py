"""Shared request-level budget guard and per-provider usage ledger."""

import asyncio
import math
import threading
from decimal import Decimal

from dspy.clients.requests import build_request
from dspy.lm15 import Request
from dspy.utils.exceptions import LMError

from .config import (
    MAX_TOTAL_BUDGET_USD, MODEL_SPECS, ProviderLM, canonical_model, model_token_cost, redact, reservation_token_cost,
)


class BudgetExceeded(RuntimeError):
    pass


def entry_cost(entry: dict, model: str) -> tuple[float, float | None]:
    usage = entry.get("usage") or {}
    estimated = model_token_cost(
        model, usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    )
    reported = usage.get("cost")
    if reported is None and (entry.get("cost_details") or {}).get("kind") in (None, "reported"):
        reported = entry.get("cost")
    if reported is None:
        provider_data = getattr(entry.get("response"), "provider_data", None) or {}
        reported = (provider_data.get("usage") or {}).get("cost")
    if reported is not None:
        try:
            reported = float(reported)
        except (TypeError, ValueError):
            reported = None
        if reported is not None and (not math.isfinite(reported) or reported < 0):
            reported = None
    return estimated, reported


def _empty_usage():
    return dict(calls=0, prompt_tokens=0, completion_tokens=0, total_tokens=0,
                cost_usd=0.0, budget_charged_usd=0.0, unknown_usage_calls=0)


def _amount(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("Budget amounts must be finite and nonnegative.")
    return Decimal(str(value))


class Budget:
    """Reserve before each request and reconcile against its reported token usage."""

    def __init__(self, limit: float = MAX_TOTAL_BUDGET_USD, spent: float = 0.0, *, state=None, on_change=None):
        if not 0 < limit <= MAX_TOTAL_BUDGET_USD:
            raise ValueError(f"Budget must be positive and at most ${MAX_TOTAL_BUDGET_USD:.2f}.")
        self.limit = limit
        self._spent = _amount(spent)
        self._reserved = Decimal(0)
        self.blocked = False
        self.blocked_reservation = None
        self.overrun = None
        self._condition = threading.Condition()
        self._on_change = on_change
        self._models = {model: _empty_usage() for model in MODEL_SPECS}
        self._pending = {model: {"calls": 0, "reserved_usd": 0.0} for model in MODEL_SPECS}
        if state is not None:
            self._spent = _amount(state["spent_usd"])
            for model in MODEL_SPECS:
                self._models[model].update(state["model_breakdown"][model])
                pending = state["pending_reservations"][model]
                # An interrupted in-flight request might have been billed.
                amount = _amount(pending["reserved_usd"])
                self._spent += amount
                self._record(model, pending["calls"], None, 0.0, float(amount))
        if self._spent > _amount(self.limit):
            raise BudgetExceeded("Prior spending and unresolved requests exceed the requested budget.")

    @property
    def spent(self):
        return float(self._spent)

    @property
    def reserved(self):
        return float(self._reserved)

    def snapshot(self):
        with self._condition:
            models = {model: dict(usage) for model, usage in self._models.items()}
            providers = {spec.provider: _empty_usage() for spec in MODEL_SPECS.values()}
            for model, usage in models.items():
                totals = providers[MODEL_SPECS[model].provider]
                for key, value in usage.items():
                    totals[key] += value
            return {
                "max_budget_usd": self.limit,
                "spent_usd": self.spent,
                "total_api_cost_usd": sum(usage["cost_usd"] for usage in models.values()),
                "reserved_usd": self.reserved,
                "provider_breakdown": providers,
                "model_breakdown": models,
                "pending_reservations": {model: dict(value) for model, value in self._pending.items()},
            }

    def _persist(self):
        if self._on_change is not None:
            try:
                self._on_change(self.snapshot())
            except BaseException:
                self.blocked = True
                self._condition.notify_all()
                raise

    def reserve(self, amount: float, model: str | None = None, calls: int = 1) -> None:
        amount = _amount(amount)
        with self._condition:
            limit = _amount(self.limit)
            while not self.blocked and self._spent + self._reserved + amount > limit:
                if self._spent + amount > limit:
                    self.blocked = True
                    self.blocked_reservation = float(amount)
                    self._condition.notify_all()
                    break
                self._condition.wait()
            self.check()
            self._reserved += amount
            if model is not None:
                pending = self._pending[canonical_model(model)]
                pending["calls"] += calls
                pending["reserved_usd"] = float(_amount(pending["reserved_usd"]) + amount)
            self._persist()

    def _record(self, model, calls, usage, cost, charged):
        totals = self._models[canonical_model(model)]
        totals["calls"] += calls
        if usage is None:
            totals["unknown_usage_calls"] += calls
        else:
            for key in ("prompt_tokens", "completion_tokens"):
                totals[key] += usage[key]
            totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
        for key, amount in (("cost_usd", cost), ("budget_charged_usd", charged)):
            totals[key] = float(_amount(totals[key]) + _amount(amount))

    def settle(self, reserved: float, charged: float, model: str | None = None, *,
               calls: int = 1, usage=None, cost: float = 0.0) -> None:
        reserved, charged = _amount(reserved), _amount(charged)
        with self._condition:
            self._reserved -= reserved
            self._spent += charged
            if model is not None:
                pending = self._pending[canonical_model(model)]
                pending["calls"] -= calls
                pending["reserved_usd"] = float(_amount(pending["reserved_usd"]) - reserved)
                self._record(model, calls, usage, cost, float(charged))
            breached = self._spent + self._reserved > _amount(self.limit)
            if breached:
                if charged > reserved:
                    self.overrun = (float(reserved), float(charged),
                                    {k: usage[k] for k in ("prompt_tokens", "completion_tokens")} if usage else None)
                self.blocked = True
            self._condition.notify_all()
            self._persist()
            if breached:
                self.check()

    def check(self) -> None:
        if self.blocked or self._spent > _amount(self.limit):
            message = f"API budget guard stopped requests (limit ${self.limit:.4f}, charged ${self.spent:.6f})."
            if self.blocked_reservation is not None:
                message += f" Next call requires a ${self.blocked_reservation:.6f} reservation."
            if self.overrun is not None:
                message += f" A request reserved ${self.overrun[0]:.9f} but cost ${self.overrun[1]:.9f}."
                message += f" Recorded usage: {self.overrun[2]}."
            raise BudgetExceeded(message)


class BudgetedLM(ProviderLM):
    """Reserve across student and reflection LMs; reconcile each call's usage."""

    def __init__(self, model, *, budget: Budget, **kwargs):
        kwargs.update(cache=False, num_retries=0)
        super().__init__(model, **kwargs)
        self.budget = budget
        self._request_history = threading.local()

    def update_history(self, entry):
        super().update_history(entry)
        self._request_history.entry = entry

    def __call__(self, prompt=None, **options):
        if prompt is None and "request" in options:
            prompt = options.pop("request")
        self._validate_provider_options(options)
        # Text-only AIME prompts: UTF-8 bytes conservatively bound tokenizer
        # counts; include provider framing and structured-response schemas.
        if isinstance(prompt, Request):
            if prompt.model != self.model:
                raise ValueError("Request model must match the budgeted LM.")
            request = prompt
            n = 1
        else:
            request = build_request(self, prompt, options)
            n = options.get("n", options.get("num_generations",
                            self.kwargs.get("n", self.kwargs.get("num_generations", 1))))
        max_tokens = request.config.max_tokens
        system = request.system if isinstance(request.system, str) else repr(request.system or "")
        prompt_bytes = len(system.encode("utf-8"))
        prompt_bytes += sum(
            len((message.text if message.text is not None else repr(message.parts)).encode("utf-8")) + 16
            for message in request.messages
        )
        prompt_bytes += len(repr(request.tools).encode("utf-8"))
        prompt_bytes += len(repr(request.config.response_format).encode("utf-8"))
        if not isinstance(max_tokens, int) or max_tokens <= 0 or not isinstance(n, int) or n <= 0:
            raise ValueError("Budgeted requests require positive token and generation limits.")
        reservation = reservation_token_cost(self.model, (prompt_bytes + 256) * n, max_tokens * n)
        self.budget.reserve(reservation, self.model, n)
        self._request_history.entry = None
        charged = reservation
        cost = 0.0
        usage = None
        try:
            return super().__call__(prompt, **{**options, "cache": False})
        except LMError as exc:
            if n == 1 and self._request_history.entry is None and exc.status in (400, 401, 402, 403, 404, 422, 429):
                charged = 0.0
            exc.message = redact(exc.message)
            exc.args = (redact(str(exc)),)
            raise exc from None
        finally:
            try:
                entry = self._request_history.entry
                recorded = (entry or {}).get("usage") or {}
                if all(isinstance(recorded.get(key), int) and recorded[key] >= 0
                       for key in ("prompt_tokens", "completion_tokens")):
                    usage = recorded
                    estimated, reported = entry_cost(entry, self.model)
                    cost = max(estimated, reported or 0.0)
                    charged = cost
                elif entry:
                    _, reported = entry_cost(entry, self.model)
                    cost = reported or 0.0
                    charged = max(reservation, cost)
            finally:
                self.budget.settle(reservation, charged, self.model, calls=n, usage=usage, cost=cost)

    async def acall(self, prompt=None, **options):
        return await asyncio.to_thread(self, prompt, **options)
