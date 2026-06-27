import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# prompt building
# ------------------------------------------------------------------ #

def build_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Assemble the final prompt that gets sent to the LLM.

    Context chunks are numbered so the model can refer to them by index
    in its answer, which makes citation checking straightforward.
    """
    context_parts = []
    for i, chunk in enumerate(context_chunks, start=1):
        source = chunk["metadata"]["source"]
        page = chunk["metadata"]["page_num"]
        context_parts.append(
            f"[Source {i}: {source}, page {page}]\n{chunk['text']}"
        )

    context_block = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a helpful research assistant. Answer the user's question using \
only the information provided in the context below.

Rules:
- If the answer is not contained in the context, say "I could not find this in the \
provided documents" rather than guessing.
- Always cite your sources at the end of your answer using the format: \
[Source N: filename, page P].
- Keep your answer concise and accurate.

Context:
{context_block}

Question: {query}

Answer:"""

    return prompt


# ------------------------------------------------------------------ #
# LLM backends
# ------------------------------------------------------------------ #

class GroqLLM:
    """Groq cloud inference — very fast, free tier available."""

    def __init__(self, api_key: str, model: str = "llama3-8b-8192"):
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Get a free key at https://console.groq.com and add it to your .env file."
            )
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
        logger.info(f"Groq LLM ready — model: {model}")

    def generate(self, prompt: str, max_tokens: int = 600) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.1,   # low temperature for factual answering
        )
        return response.choices[0].message.content.strip()


class OllamaLLM:
    """Ollama local inference — fully offline, requires Ollama to be running."""

    def __init__(self, model: str = "mistral", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        logger.info(f"Ollama LLM ready — model: {model}  url: {base_url}")

    def generate(self, prompt: str, max_tokens: int = 600) -> str:
        import requests
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.1},
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["response"].strip()
        except Exception as exc:
            logger.error(f"Ollama request failed: {exc}")
            raise


# ------------------------------------------------------------------ #
# factory
# ------------------------------------------------------------------ #

def get_llm(provider: str = "groq", **kwargs):
    """
    Return an LLM instance based on the provider name.

    Pass keyword arguments that are forwarded to the respective class:
        get_llm("groq", api_key="...", model="llama3-8b-8192")
        get_llm("ollama", model="mistral", base_url="http://localhost:11434")
    """
    if provider == "groq":
        api_key = kwargs.get("api_key") or os.getenv("GROQ_API_KEY", "")
        model = kwargs.get("model", "llama3-8b-8192")
        return GroqLLM(api_key=api_key, model=model)

    if provider == "ollama":
        model = kwargs.get("model", "mistral")
        base_url = kwargs.get("base_url", "http://localhost:11434")
        return OllamaLLM(model=model, base_url=base_url)

    raise ValueError(f"Unknown LLM provider: '{provider}'. Choose 'groq' or 'ollama'.")
