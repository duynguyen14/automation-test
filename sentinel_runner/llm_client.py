import json
import re
from typing import Any
import httpx
from .config import RunnerSettings


class OpenAiCompatibleLlmClient:
    """
    Calls local Ollama / vLLM / OpenAI-compatible HTTP endpoint.
    Always runs 1 independent LLM instance per RTX 3090 (CUDA_VISIBLE_DEVICES=0 or 1).
    """

    def __init__(self, settings: RunnerSettings) -> None:
        self._base = settings.llm_base_url.rstrip("/")
        self._model = settings.llm_model
        self._client = httpx.Client(
            base_url=self._base,
            headers={
                "Authorization": f"Bearer {settings.llm_api_key}",
                "Content-Type": "application/json",
            },
            timeout=float(settings.llm_timeout_seconds),
        )

    def close(self) -> None:
        self._client.close()

    def decide_next_action(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return self._extract_json(content)

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        # Strip markdown ```json ... ``` fences if model outputs them
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence:
            cleaned = fence.group(1)
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)
