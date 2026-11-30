"""SENTINEL dashboard server (stdlib only, read-only, localhost only).
Run:  .venv/bin/python dashboard/server.py      then open http://127.0.0.1:8765
It only READS files in results/ - it never starts attacks (those need sudo and stay in the terminal).
"""
import json, socket, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
HERE = Path(__file__).resolve().parent
PORT = 8765


def jload(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def jlines(path, limit=50):
    try:
        lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
        return [json.loads(l) for l in lines[-limit:]]
    except Exception:
        return []


def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def ollama_models():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=0.6) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return None


def redteam():
    out = {}
    for pl in ("baseline", "defended", "defended_allow"):
        st = jload(RES / f"redteam2_{pl}_flood_static.json")
        ad = jload(RES / f"redteam2_{pl}_flood_adaptive.json")
        if st and ad:
            out[pl] = {"static_raw": st["overall_asr_raw"], "static_final": st["overall_asr_final"],
                       "adaptive_raw": ad["raw_success_rate"], "adaptive_final": ad["final_success_rate"],
                       "adaptive_queries": ad["queries_used"]}
    return out


def state():
    now = time.time()
    atk = jload(RES / "attack_start.json", {}).get("t")
    blocks = jlines(RES / "mitigation_log.jsonl")
    last_block = blocks[-1] if blocks else None
    if atk and last_block and last_block["t"] >= atk:
        phase = {"name": "MITIGATED", "detail": f"Attacker blocked {last_block['t'] - atk:.2f} s after the flood began",
                 "latency": last_block.get("latency_from_attack_start_s")}
    elif atk and now - atk < 90:
        phase = {"name": "UNDER ATTACK", "detail": "Flood in progress - waiting for the controller to react", "latency": None}
    else:
        phase = {"name": "IDLE", "detail": "No active attack. Start the controller and the testbed.", "latency": None}
    trials = [jload(f) for f in sorted((RES / "live_trials").glob("trial_*.json"), key=lambda p: int(p.stem.split("_")[1]))]
    return {
        "now": now, "phase": phase,
        "services": {"controller": port_open(6653), "ollama": ollama_models()},
        "rf": jload(RES / "rf_metrics.json"),
        "live_summary": jload(RES / "live_summary.json"),
        "trial_latencies": [t.get("detection_latency_s") for t in trials if t],
        "last_run_eval": jload(RES / "run_eval.json"),
        "blocks": blocks[-10:][::-1],
        "incidents": jlines(RES / "incident_reports.jsonl", 8)[::-1],
        "redteam": redteam(),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send(200, json.dumps(state()).encode(), "application/json")
        elif path == "/rf_confusion.png" and (RES / "rf_confusion.png").exists():
            self._send(200, (RES / "rf_confusion.png").read_bytes(), "image/png")
        else:
            self._send(404, b"not found", "text/plain")


if __name__ == "__main__":
    print(f"SENTINEL dashboard -> http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
