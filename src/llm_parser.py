import requests
from .config import OLLAMA_BASE_URL, LLM_MODEL

SYSTEM = (
 "You parse diet preferences from English natural language into a JSON schema: "
 "{diet:str|null, include:list[str], exclude:list[str], carbs:str|null, fat:str|null, protein:str|null} "
 "Keep it minimal and conservative."
)

def parse_prefs(prompt: str) -> dict:
    payload = {
        "model": LLM_MODEL,
        "prompt": f"{SYSTEM}\n\nUser: {prompt}\nAssistant:",
        "stream": False
    }
    r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=15)
    r.raise_for_status()
    text = r.json().get("response","{}").strip()
    import json, re
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except Exception:
        return {} 