"""Claude client for the LLM tuner arm (docs/05; decision D20: Claude Sonnet 4.6 on Amazon Bedrock).

LLM_PROVIDER = "bedrock" (default) | "anthropic"

bedrock   : anthropic.AnthropicBedrock (Bedrock runtime; accepts geo inference-profile ids).
            Credentials, in the SDK's normal AWS order: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY [/ AWS_SESSION_TOKEN]
            env vars (Colab: from Colab Secrets), else AWS_PROFILE (local: `VELM`).
            Region: AWS_REGION / AWS_DEFAULT_REGION, default ap-southeast-2 (Sydney).
            Model: the AU geo inference profile `au.anthropic.claude-sonnet-4-6` -> requests are processed in Australia.
            (The Mantle client returned 404 for `au.*` ids; the `unibucks` account has 0 Bedrock quota - see D20.)
anthropic : anthropic.Anthropic() with ANTHROPIC_API_KEY; same model, first-party id `claude-sonnet-4-6`.

The model id is part of the frozen protocol (docs/07) and is recorded in every proposal file.
Credentials are never printed or logged.
"""
from __future__ import annotations

import os

MODELS = {"bedrock": "au.anthropic.claude-sonnet-4-6", "anthropic": "claude-sonnet-4-6"}
DEFAULT_REGION = "ap-southeast-2"


def provider() -> str:
    p = os.environ.get("LLM_PROVIDER", "bedrock").strip().lower()
    if p not in MODELS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(MODELS)}, got {p!r}")
    return p


def model_id(p: str | None = None) -> str:
    return MODELS[p or provider()]


def make_client(p: str | None = None, *, max_retries: int = 4, timeout: float = 300.0):
    """A client exposing `.messages.create(...)`. SDK retries cover throttling / 5xx / connection errors."""
    import anthropic

    p = p or provider()
    if p == "bedrock":
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or DEFAULT_REGION
        kwargs = {"aws_region": region, "max_retries": max_retries, "timeout": timeout}
        profile = os.environ.get("AWS_PROFILE")
        if profile and not os.environ.get("AWS_ACCESS_KEY_ID"):
            kwargs["aws_profile"] = profile
        return anthropic.AnthropicBedrock(**kwargs)
    return anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
