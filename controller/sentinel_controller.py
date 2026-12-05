"""Step 5 - os-ken (Ryu-compatible) controller: learning switch + live RF detection + mitigation.

Loop every POLL_S seconds: request flow stats -> build features (same code as training)
-> RF predict -> if DDoS, install a high-priority drop rule for that source.
Detection latency is logged (time from first attack-flow sighting to drop-rule install).
Run: .venv/bin/osken-manager controller/sentinel_controller.py
"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib
import pandas as pd
from os_ken.base import app_manager
from os_ken.controller import ofp_event
from os_ken.controller.handler import MAIN_DISPATCHER, CONFIG_DISPATCHER, set_ev_cls
from os_ken.lib import hub
from os_ken.lib.packet import packet, ethernet
from os_ken.ofproto import ofproto_v1_3

from sentinel.config import MODEL_DIR, RESULTS_DIR
from sentinel.features import from_flow_stats
from sentinel import defense

POLL_S = 2
DROP_PRIORITY = 100
# advisory only: RF blocks first, LLM explains afterwards; SENTINEL_USE_LLM=0 isolates pure detection latency
USE_LLM = os.environ.get("SENTINEL_USE_LLM", "1") == "1"
BLOCK_TTL_S = 60                   # self-heal: drop rules expire; a still-attacking source is simply re-detected
MIN_PKTS = 20                      # ignore tiny flows (no evidence yet)
# SENTINEL_RECORD_TRACES=1 writes every poll's flow counters to results/flow_traces.jsonl
# (unlabelled testbed traffic for the sequence encoder, see sentinel/train_jepa.py)
RECORD_TRACES = os.environ.get("SENTINEL_RECORD_TRACES", "0") == "1"


class SentinelController(app_manager.OSKenApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        bundle = joblib.load(MODEL_DIR / "rf_ddos.joblib")
        self.model, self.features = bundle["model"], bundle["features"]
        self.mac_to_port, self.datapaths = {}, {}
        self.blocked, self.first_seen = {}, {}      # blocked: src -> time of block
        self.log_path = RESULTS_DIR / "mitigation_log.jsonl"
        RESULTS_DIR.mkdir(exist_ok=True)
        self.run_id = time.time()
        hub.spawn(self._poll_loop)

    # ---- switch plumbing -------------------------------------------------
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def _features(self, ev):
        dp = ev.msg.datapath
        p, ofp = dp.ofproto_parser, dp.ofproto
        self.datapaths[dp.id] = dp
        self.blocked.clear(); self.first_seen.clear(); self.mac_to_port.clear()   # fresh run
        self._add_flow(dp, 0, p.OFPMatch(), [p.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])

    def _add_flow(self, dp, prio, match, actions, idle=0, hard=0):
        p, ofp = dp.ofproto_parser, dp.ofproto
        inst = [p.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)] if actions else []
        dp.send_msg(p.OFPFlowMod(datapath=dp, priority=prio, match=match, instructions=inst, idle_timeout=idle, hard_timeout=hard))

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in(self, ev):
        msg, dp = ev.msg, ev.msg.datapath
        p, ofp = dp.ofproto_parser, dp.ofproto
        in_port = msg.match["in_port"]
        eth = packet.Packet(msg.data).get_protocol(ethernet.ethernet)
        table = self.mac_to_port.setdefault(dp.id, {})
        table[eth.src] = in_port
        out = table.get(eth.dst, ofp.OFPP_FLOOD)
        actions = [p.OFPActionOutput(out)]
        if out != ofp.OFPP_FLOOD:                      # per-(src,dst) flow so stats are per-flow
            match = p.OFPMatch(in_port=in_port, eth_dst=eth.dst, eth_src=eth.src)
            self._add_flow(dp, 1, match, actions, idle=10)
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        dp.send_msg(p.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port,
                                   actions=actions, data=data))

    # ---- detection loop ----------------------------------------------------
    def _poll_loop(self):
        while True:
            for dp in list(self.datapaths.values()):
                dp.send_msg(dp.ofproto_parser.OFPFlowStatsRequest(dp))
            hub.sleep(POLL_S)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _stats_reply(self, ev):
        dp = ev.msg.datapath
        now0 = time.time()
        for m in [m for m, t in self.blocked.items() if now0 - t > BLOCK_TTL_S]:
            del self.blocked[m]; self.first_seen.pop(m, None)      # rule expired on the switch -> allow re-detection
        if RECORD_TRACES:
            self._record_traces(dp, ev.msg.body, now0)
        rows, srcs = [], []
        for st in ev.msg.body:
            src = st.match.get("eth_src")
            if st.priority != 1 or src is None or src in self.blocked or st.packet_count < MIN_PKTS:
                continue
            dur = st.duration_sec + st.duration_nsec / 1e9
            rows.append(from_flow_stats(dur, st.packet_count, st.byte_count))
            srcs.append(src)
        if not rows:
            return
        now = time.time()
        X = pd.DataFrame(rows)[self.features]
        proba = self.model.predict_proba(X)[:, 1]
        for src, row, p in zip(srcs, rows, proba):
            if p >= 0.5:
                self.first_seen.setdefault(src, now)
                self._block(dp, src, now)
                if USE_LLM:
                    hub.spawn(self._explain, src, row, float(p))

    def _record_traces(self, dp, body, now):
        """Append one line per learned flow per poll. attack_start is filled only once topo.py
        has written it during this run (older files belong to earlier runs)."""
        try:
            t_atk = json.loads((RESULTS_DIR / "attack_start.json").read_text())["t"]
            t_atk = t_atk if t_atk >= self.run_id else None
        except Exception:
            t_atk = None
        with open(RESULTS_DIR / "flow_traces.jsonl", "a") as f:
            for st in body:
                src, dst = st.match.get("eth_src"), st.match.get("eth_dst")
                if st.priority != 1 or src is None:
                    continue
                f.write(json.dumps({"run": self.run_id, "t": now, "dpid": dp.id, "src": src, "dst": dst,
                                    "duration": st.duration_sec + st.duration_nsec / 1e9,
                                    "pkts": st.packet_count, "bytes": st.byte_count,
                                    "attack_start": t_atk}) + "\n")

    def _block(self, dp, src_mac, now):
        p = dp.ofproto_parser
        self._add_flow(dp, DROP_PRIORITY, p.OFPMatch(eth_src=src_mac), [], hard=BLOCK_TTL_S)   # no actions = drop
        self.blocked[src_mac] = now
        rec = {"t": now, "src": src_mac, "action": "drop",
               "detect_latency_s": now - self.first_seen[src_mac]}
        try:                                      # end-to-end latency = from real attack start (written by topo.py)
            rec["latency_from_attack_start_s"] = now - json.loads((RESULTS_DIR / "attack_start.json").read_text())["t"]
        except Exception:
            pass
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.logger.warning("DDoS detected -> dropping %s", src_mac)

    def _explain(self, src_mac, row, rf_conf):
        """Runs in its own green thread: LLM is slow (seconds) and must never delay mitigation."""
        incident = {"src_mac": src_mac, "rf_verdict": "DDoS", "rf_confidence": round(rf_conf, 3),
                    "flow": {"duration_s": round(row["flow_duration"], 2), "packets": row["pkt_count"],
                             "bytes": row["byte_count"], "pkt_rate_pps": round(row["pkt_rate"]),
                             "byte_rate_Bps": round(row["byte_rate"]), "avg_pkt_size_B": round(row["avg_pkt_size"])}}
        t0 = time.time()
        report = defense.analyze_defended(incident)
        rec = {"t": time.time(), "llm_seconds": round(time.time() - t0, 1), "incident": incident, "analysis": report}
        with open(RESULTS_DIR / "incident_reports.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.logger.warning("LLM report for %s [mode=%s]: %s", src_mac, report.get("autonomy", {}).get("mode"), report.get("explanation") or report.get("error"))
