"""Runtime configuration and model prices in USD per million tokens."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import dspy
from dotenv import dotenv_values

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
SCHEMA_VERSION = "aime-1"
MAX_TOTAL_BUDGET_USD = 0.90
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1214"
QWEN = "qwen/qwen3.5-flash-02-23"
STUDENT_MAX_TOKENS = {DEEPSEEK: 1536, QWEN: 2048}
REFLECTION_MAX_TOKENS = 1280
VAL_OPT_SIZE = 20


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    api_base: str
    input_price: float
    output_price: float
    dspy_kwargs: dict

    @property
    def key_env(self):
        return f"{self.provider.upper()}_API_KEY"

    @property
    def base_env(self):
        return f"{self.provider.upper()}_BASE_URL"


MODEL_SPECS = {
    QWEN: ModelSpec("openrouter", "https://openrouter.ai/api/v1", 0.065, 0.26,
                    {"reasoning": {"enabled": False},
                     "provider": {"max_price": {"prompt": 0.065, "completion": 0.26}}}),
    DEEPSEEK: ModelSpec("openrouter", "https://openrouter.ai/api/v1", 0.019, 0.130,
                        {"reasoning": {"enabled": False},
                         "provider": {"max_price": {"prompt": 0.10, "completion": 0.30}}}),
}


def load_env() -> None:
    """Prefer environment settings, falling back to shared and repo dotenv files."""
    shared = dotenv_values(REPO_DIR.parent / ".env.local")
    local = dotenv_values(REPO_DIR / ".env")
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL"):
        value = os.environ.get(name) or shared.get(name) or local.get(name)
        if value:
            os.environ[name] = value


def canonical_model(model: str) -> str:
    return model.removeprefix("openai/")


def model_token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    spec = MODEL_SPECS[canonical_model(model)]
    return round((prompt_tokens * spec.input_price + completion_tokens * spec.output_price) / 1_000_000, 9)


def reservation_token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    spec = MODEL_SPECS[canonical_model(model)]
    prices = spec.dspy_kwargs.get("provider", {}).get("max_price", {})
    return round((prompt_tokens * prices.get("prompt", spec.input_price)
                  + completion_tokens * prices.get("completion", spec.output_price)) / 1_000_000, 9)


def validate_provider_url(model: str, base_url: str) -> str:
    spec = MODEL_SPECS[canonical_model(model)]
    if not isinstance(base_url, str) or base_url.rstrip("/") != spec.api_base:
        raise ValueError(f"{canonical_model(model)} must use the {spec.provider} endpoint {spec.api_base}.")
    return spec.api_base


class ProviderLM(dspy.LM):
    """Keep provider credentials bound to their configured endpoint."""

    def __init__(self, model, **kwargs):
        spec = MODEL_SPECS[canonical_model(model)]
        kwargs["api_base"] = validate_provider_url(model, kwargs.get("api_base", spec.api_base))
        if "base_url" in kwargs:
            validate_provider_url(model, kwargs["base_url"])
        super().__init__(model, **kwargs)

    def _validate_provider_options(self, options):
        validate_provider_url(self.model, self.kwargs.get("api_base"))
        if "base_url" in self.kwargs:
            validate_provider_url(self.model, self.kwargs["base_url"])
        for name in ("api_base", "base_url"):
            if name in options:
                validate_provider_url(self.model, options[name])

    def __call__(self, prompt=None, **options):
        self._validate_provider_options(options)
        return super().__call__(prompt, **options)

    async def acall(self, prompt=None, **options):
        self._validate_provider_options(options)
        return await super().acall(prompt, **options)

    def copy(self, **kwargs):
        self._validate_provider_options(kwargs)
        copied = super().copy(**kwargs)
        copied._validate_provider_options({})
        return copied


def redact(text: str) -> str:
    for spec in MODEL_SPECS.values():
        for name in (spec.key_env, spec.base_env):
            if value := os.environ.get(name):
                text = text.replace(value, "[redacted]")
    return re.sub(r"\bsk-[A-Za-z0-9_-]+", "[redacted]", text)


def build_lm(
    model: str,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    *,
    cache: bool = False,
    budget=None,
) -> dspy.LM:
    load_env()
    model = canonical_model(model)
    spec = MODEL_SPECS[model]
    api_base = validate_provider_url(model, os.environ.get(spec.base_env, spec.api_base))
    if not (api_key := os.environ.get(spec.key_env)):
        raise RuntimeError(f"{spec.key_env} is missing.")
    kwargs = {
        "api_key": api_key,
        "api_base": api_base,
        "temperature": temperature,
        "max_tokens": STUDENT_MAX_TOKENS[model] if max_tokens is None else max_tokens,
        "cache": cache,
        "model_type": "chat",
        "num_retries": 0,
        **spec.dspy_kwargs,
    }
    # DSPy 3.5.1 reserves the constructor's provider argument for training.
    # Generation kwargs carry the OpenRouter routing preferences to lm15.
    routing = kwargs.pop("provider", None)
    if budget is not None:
        from .budget import BudgetedLM

        lm = BudgetedLM(f"openai/{model}", budget=budget, **kwargs)
    else:
        lm = ProviderLM(f"openai/{model}", **kwargs)
    if routing is not None:
        lm.kwargs["provider"] = routing
    return lm
