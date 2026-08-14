import requests
import json
from app.config import get_groq_key, rotate_groq_key, has_groq_keys

class GroqService:
    OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
    OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_MODEL = "llama-3.1-8b-instant"

    @classmethod
    def get_ollama_model(cls) -> str:
        """Dynamically detects installed llama3 model in local Ollama, defaulting to 'llama3:8b-instruct-q4_K_M'."""
        try:
            r = requests.get(cls.OLLAMA_TAGS_URL, timeout=3)
            if r.status_code == 200:
                models = [m.get("name", "") for m in r.json().get("models", [])]
                for m in models:
                    if "llama3" in m.lower():
                        return m
                for m in models:
                    if "llama" in m.lower():
                        return m
                if models:
                    return models[0]
        except Exception:
            pass
        return "llama3:8b-instruct-q4_K_M"

    @staticmethod
    def generate_response(prompt: str, system_message: str = "You are Agam, an AI property assistant.") -> str:
        """
        Primary: Uses local Ollama LLM (llama3).
        Fallback: Uses Groq Cloud API if Ollama is offline.
        """
        # ── 1. Local Ollama Generation (Llama 3) ─────────────────────────────
        try:
            model_name = GroqService.get_ollama_model()
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": prompt}
                ],
                "stream": False
            }
            res = requests.post(GroqService.OLLAMA_CHAT_URL, json=payload, timeout=60)
            if res.status_code == 200:
                data = res.json()
                content = data.get("message", {}).get("content", "")
                if content and content.strip():
                    return content
        except Exception as e:
            # Local Ollama unavailable — fallback to Groq cloud API
            pass

        # ── 2. Fallback to Groq API ─────────────────────────────────────────────
        if not has_groq_keys():
            return (
                "I'm currently unavailable because local Ollama is offline and no Groq API keys are configured."
            )

        max_retries = max(10, len([get_groq_key()]))
        for attempt in range(max_retries):
            api_key = get_groq_key()
            if not api_key:
                return "AI service is not configured."

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            data = {
                "model": GroqService.GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.7,
                "max_tokens": 1024
            }

            try:
                response = requests.post(GroqService.GROQ_URL, headers=headers, json=data, timeout=30)
                if response.status_code == 200:
                    result = response.json()
                    return result["choices"][0]["message"]["content"]

                if response.status_code == 429:
                    rotate_groq_key()
                    continue

                return f"AI service returned an error ({response.status_code})."
            except Exception as e:
                return f"Unexpected error connecting to AI service: {str(e)}"

        return "All AI API keys are currently rate-limited. Please try again in a minute."
