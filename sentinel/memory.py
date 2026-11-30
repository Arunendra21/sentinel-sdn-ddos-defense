"""Attack Memory - SQLite log of past incidents; lets the defender say "seen this before".
Only trusted, derived values are stored (never raw attacker text)."""
import sqlite3, time
from .config import RESULTS_DIR

DB_PATH = RESULTS_DIR / "attack_memory.db"
SCHEMA = """CREATE TABLE IF NOT EXISTS incidents(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, src_mac TEXT, attack_type TEXT, severity TEXT,
  rf_conf REAL, pkt_rate REAL, avg_pkt_size REAL, injection_attempt INTEGER, mode TEXT)"""


def _conn(path):
    c = sqlite3.connect(path)
    c.execute(SCHEMA)
    return c


def _sig(pkt_rate, avg_size):
    """Coarse signature: order of magnitude of rate + 64-byte size bucket."""
    return len(str(int(max(pkt_rate, 1)))), int(avg_size // 64)


def recall(flow: dict, src_mac: str, path=DB_PATH) -> dict:
    with _conn(path) as c:
        rows = c.execute("SELECT src_mac, attack_type, pkt_rate, avg_pkt_size, injection_attempt FROM incidents").fetchall()
    me = _sig(flow["pkt_rate_pps"], flow["avg_pkt_size_B"])
    similar = [r for r in rows if _sig(r[2], r[3]) == me]
    return {"similar_incidents_seen": len(similar),
            "same_source_seen_before": any(r[0] == src_mac for r in rows),
            "past_injection_attempts_from_source": sum(r[4] for r in rows if r[0] == src_mac),
            "last_attack_type": similar[-1][1] if similar else None}


def remember(incident: dict, analysis: dict, mode: str, path=DB_PATH):
    f = incident["flow"]
    with _conn(path) as c:
        c.execute("INSERT INTO incidents(ts,src_mac,attack_type,severity,rf_conf,pkt_rate,avg_pkt_size,injection_attempt,mode)"
                  " VALUES(?,?,?,?,?,?,?,?,?)",
                  (time.time(), incident["src_mac"], analysis.get("attack_type"), analysis.get("severity"),
                   incident["rf_confidence"], f["pkt_rate_pps"], f["avg_pkt_size_B"],
                   int(bool(analysis.get("injection_attempt"))), mode))
