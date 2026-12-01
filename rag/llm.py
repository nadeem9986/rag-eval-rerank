"""One tiny OpenAI-compatible chat client. Pick a free provider with env vars.

  LLM_PROVIDER=groq      needs GROQ_API_KEY      (free tier, console.groq.com)
  LLM_PROVIDER=gemini    needs GEMINI_API_KEY    (free tier, aistudio.google.com)
  LLM_PROVIDER=ollama    local, no key           (ollama serve + ollama pull qwen2.5:3b)
  LLM_PROVIDER=pollinations  no key, public free endpoint, quality and uptime vary, do not send private data
Override with LLM_BASE_URL, LLM_API_KEY, LLM_MODEL. Free-tier limits change, check the provider's page."""
import os
from openai import OpenAI

PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.0-flash"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:3b"),
    "pollinations": ("https://text.pollinations.ai/openai", None, "openai"),
}

def _conf():
    p = os.getenv("LLM_PROVIDER", "pollinations")
    base, keyvar, model = PRESETS[p]
    key = os.getenv("LLM_API_KEY") or (os.getenv(keyvar) if keyvar else "none")
    if not key: raise RuntimeError(f"Set {keyvar} (or LLM_API_KEY) for provider {p}")
    return os.getenv("LLM_BASE_URL", base), key, os.getenv("LLM_MODEL", model)

def chat(messages, temperature=0.0, max_tokens=600):
    base, key, model = _conf()
    r = OpenAI(base_url=base, api_key=key, timeout=60).chat.completions.create(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    return (r.choices[0].message.content or "").strip()
