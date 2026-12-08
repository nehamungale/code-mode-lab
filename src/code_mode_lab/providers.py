"""The model providers both CLIs can use: name -> (call_model, default model)."""

from . import llm, ollama

PROVIDERS = {
    "anthropic": (llm.create_message, llm.DEBUG_MODEL),
    "ollama": (ollama.create_message, ollama.LOCAL_MODEL),
}
