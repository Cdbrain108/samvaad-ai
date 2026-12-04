"""
LLM Factory for Samvaad AI CrewAI Agents
Provides ready-to-use LLM instances across Groq, Gemini, Anthropic, or OpenAI-compatible endpoints.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from crewai import LLM

# Ensure environment is loaded
ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")


_groq_key_index = 0

def get_api_key_from_vault(service_name: str) -> Optional[str]:
    """Fallback to read working API keys from API_KEYS.txt if not in environment."""
    global _groq_key_index
    api_keys_path = ROOT / "API_KEYS.txt"
    if not api_keys_path.exists():
        return None
    try:
        content = api_keys_path.read_text(encoding="utf-8")
        keys = []
        for line in content.splitlines():
            line = line.strip()
            if line.startswith(f"{service_name} ="):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    keys.append(parts[1].strip())
        if keys:
            chosen = keys[_groq_key_index % len(keys)]
            _groq_key_index += 1
            return chosen
    except Exception:
        pass
    return None


def get_crewai_llm(
    provider: str = "auto",
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 500,
    key_index: Optional[int] = None,
) -> LLM:
    """
    Returns a configured CrewAI LLM instance based on available API credentials.
    Priority:
      1. Groq (Ultra-fast, excellent for Hindi QA & agent chains)
      2. Gemini (Google Generative AI)
      3. Anthropic / Claude
      4. OpenAI / Fallback
    """
    # 1. Check Groq
    from llm.memory.key_parser import get_groq_api_keys
    groq_keys = get_groq_api_keys()
    if not groq_keys:
        single_key = os.getenv("GROQ_API_KEY") or get_api_key_from_vault("Groq")
        if single_key:
            groq_keys = [single_key]

    if (provider == "auto" or provider == "groq") and groq_keys:
        target_model = model or "openai/qwen/qwen3.8-27b"
        if not target_model.startswith("openai/"):
            target_model = f"openai/{target_model}"
        
        # Select key based on key_index or vault rotation
        if key_index is not None:
            chosen_key = groq_keys[key_index % len(groq_keys)]
        else:
            chosen_key = get_api_key_from_vault("Groq") or groq_keys[0]

        return LLM(
            model=target_model,
            base_url="https://api.groq.com/openai/v1",
            api_key=chosen_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    # 2. Check Gemini
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if (provider == "auto" or provider == "gemini") and gemini_key:
        target_model = model or "gemini/gemini-1.5-flash"
        return LLM(
            model=target_model,
            api_key=gemini_key,
            temperature=temperature,
        )

    # 3. Check Anthropic
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if (provider == "auto" or provider == "anthropic") and anthropic_key:
        target_model = model or "anthropic/claude-3-5-sonnet-20241022"
        return LLM(
            model=target_model,
            api_key=anthropic_key,
            temperature=temperature,
        )

    # 4. Check OpenAI
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        target_model = model or "openai/gpt-4o-mini"
        return LLM(
            model=target_model,
            api_key=openai_key,
            temperature=temperature,
        )

    # Default fallback: mock or generic config
    return LLM(
        model="openai/gpt-4o-mini",
        api_key=groq_key or "sk-dummy-key",
        temperature=temperature,
    )
