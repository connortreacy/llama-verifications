# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import os
from urllib.parse import urlparse

from openai import OpenAI
from rich.console import Console

from llama_verifications.benchmarks.models.openai_model import OpenAIModel

from .load_provider_confs import load_provider_configs

console = Console()


def _is_url(provider_name_or_url):
    """Check if provider string is a URL"""
    return bool(urlparse(provider_name_or_url).netloc)


def _get_api_key_for_url(url):
    """Detect provider from URL and return appropriate API key"""
    if "llama.com" in url:
        return os.getenv("LLAMA_API_KEY")
    elif "groq.com" in url:
        return os.getenv("GROQ_API_KEY")
    elif "cerebras.ai" in url:
        return os.getenv("CEREBRAS_API_KEY")
    elif "fireworks.ai" in url:
        return os.getenv("FIREWORKS_API_KEY")
    elif "together.xyz" in url:
        return os.getenv("TOGETHER_API_KEY")
    elif "openai.com" in url:
        return os.getenv("OPENAI_API_KEY")
    else:
        # Default fallback
        return os.getenv("API_KEY", os.getenv("OPENAI_API_KEY"))


def get_openai_model(provider_name_or_url, model_id, skip_model_check=False):
    """Get OpenAI model instance for provider/model, handling URLs and named providers.

    Args:
        provider_name_or_url: Either a provider name from config or a base URL
        model_id: The model identifier to use
        skip_model_check: If True, skip the preflight model verification check
    """

    if _is_url(provider_name_or_url):
        # Handle URL provider
        api_key = _get_api_key_for_url(provider_name_or_url)
        base_url = provider_name_or_url
        provider_name = "openai-compat"

        if not api_key:
            console.print(f"[red]❌ Error:[/red] No API key found for URL {provider_name_or_url}")
            return None, None
    else:
        # Handle named provider
        configs = load_provider_configs()
        if provider_name_or_url not in configs:
            console.print(f"[red]❌ Error:[/red] Provider '{provider_name_or_url}' not found in configuration.")
            return None, None

        config = configs[provider_name_or_url]
        api_key = os.getenv(config.api_key_var)
        base_url = config.base_url
        provider_name = config.provider

        if not api_key:
            console.print(
                f"[red]❌ Error:[/red] API key '{config.api_key_var}' not set for provider '{provider_name_or_url}'"
            )
            return None, None

    # Preflight check: verify model works with a minimal chat completion request
    if not skip_model_check:
        try:
            console.print(f"🔍 Verifying model '{model_id}' at {base_url}...")

            client = OpenAI(api_key=api_key, base_url=base_url)
            # Make a minimal request to verify the model exists and is accessible
            client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )

            console.print(f"[green]✅ Model '{model_id}' is available and responding.[/green]")

        except Exception as e:
            error_msg = str(e).lower()
            # Check for common "model not found" error patterns
            if "model" in error_msg and ("not found" in error_msg or "does not exist" in error_msg):
                console.print(
                    f"[red]❌ Error:[/red] Model '{model_id}' not found at {base_url}.\n"
                    f"Use --skip-model-check to bypass this verification."
                )
            else:
                console.print(
                    f"[red]❌ Error:[/red] Failed to verify model '{model_id}' at {base_url}: {e}\n"
                    f"Use --skip-model-check to bypass this verification."
                )
            return None, None
    else:
        console.print(f"[yellow]⚠ Skipping model check for '{model_id}' at {base_url}[/yellow]")

    # Create and return the OpenAI model
    model = OpenAIModel(model_id=model_id, base_url=base_url, api_key=api_key)
    return model, provider_name
