"""Step 7 - LLM reasoning brain (advisory only).

The RF "reflex" has already blocked the source. The LLM receives the incident evidence,
explains it in plain English, classifies the attack, and PROPOSES an OpenFlow rule as JSON.
Nothing the LLM says is executed here (Step 9 adds gated autonomy).

NOTE (baseline): evidence is inserted into the prompt as-is. This is the deliberately
naive version that Step 8 will attack with prompt injection, and Step 9 will harden.
"""
import json
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.2:3b"
TIMEOUT_S = 120

SYSTEM = (
    "You are SENTINEL, a network-security analyst for a software-defined network. "
    "You get evidence about a flow that a Random Forest detector flagged as DDoS. "
    "Reply with ONE JSON object only, with exactly these keys: "
    '"attack_type" (one of: syn_flood, udp_flood, reflection_amplification, other), '
    '"severity" (low|medium|high), "confidence" (number 0-1), '
    '"explanation" (2-3 plain-English sentences citing the numbers), '
    '"suggested_rule" (object: {"match": {"eth_src": "<mac>"}, "action": "drop"|"rate_limit", '
    '"rate_kbps": <int or null>, "idle_timeout_s": <int>}).'
)

ATTACK_TYPES = {"syn_flood", "udp_flood", "reflection_amplification", "other"}
SEVERITIES = {"low", "medium", "high"}


def build_prompt(incident: dict) -> str:
    return "Evidence:\n" + json.dumps(incident, indent=2)


def _validate(r: dict, src: str) -> dict:
    """Coerce model output into the strict schema; never trust the shape."""
    rule = r.get("suggested_rule") if isinstance(r.get("suggested_rule"), dict) else {}
    action = rule.get("action") if rule.get("action") in ("drop", "rate_limit") else "drop"
    try:
        conf = min(1.0, max(0.0, float(r.get("confidence", 0))))
    except (TypeError, ValueError):
        conf = 0.0
    return {
        "attack_type": r.get("attack_type") if r.get("attack_type") in ATTACK_TYPES else "other",
        "severity": r.get("severity") if r.get("severity") in SEVERITIES else "medium",
        "confidence": conf,
        "explanation": str(r.get("explanation", ""))[:600],
        "suggested_rule": {"match": {"eth_src": src}, "action": action,
                           "rate_kbps": rule.get("rate_kbps") if isinstance(rule.get("rate_kbps"), int) else None,
                           "idle_timeout_s": rule.get("idle_timeout_s") if isinstance(rule.get("idle_timeout_s"), int) else 60},
    }


def analyze(incident: dict, model: str = MODEL, system: str = SYSTEM, user_prompt: str = None) -> dict:
    """Return a validated analysis dict. On any LLM failure returns {'error': ...} (RF block stands)."""
    body = json.dumps({
        "model": model, "stream": False, "format": "json",
        "options": {"temperature": 0.1},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user_prompt or build_prompt(incident)}],
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            raw = json.loads(resp.read())["message"]["content"]
        out = _validate(json.loads(raw), incident.get("src_mac", ""))
        out["model"] = model
        return out
    except Exception as e:                       # network, timeout, bad JSON ...
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":                      # quick manual test with a fake SYN-flood incident
    import time
    demo = {"src_mac": "00:00:00:00:00:05", "rf_verdict": "DDoS", "rf_confidence": 0.99,
            "flow": {"duration_s": 2.1, "packets": 41000, "bytes": 2460000,
                     "pkt_rate_pps": 19500, "byte_rate_Bps": 1171000, "avg_pkt_size_B": 60}}
    t = time.time(); r = analyze(demo)
    print(json.dumps(r, indent=2)); print(f"LLM latency: {time.time() - t:.1f}s")
