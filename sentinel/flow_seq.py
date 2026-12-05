"""Flow sequences: what the controller sees about one flow over its last K polls.

The Random Forest looks at a single snapshot of a flow. The sequence encoder (sentinel/jepa.py)
instead looks at the last K polls of the flow (one poll every POLL_S seconds), so it can use how
the counters grow over time, not only where they ended up.

Every window has shape (K, N_STEP_FEATURES) plus a boolean mask of observed steps. Windows are
right-aligned: index K-1 is the newest poll, older polls the flow does not have yet are masked.

Three sources produce windows in exactly the same format:
  * CICDDoS2019 flows, replayed as the counters an OpenFlow switch would report at each poll
    (offline, labelled, with attack type).
  * Traces recorded by the live controller (SENTINEL_RECORD_TRACES=1), stored in
    results/flow_traces.jsonl (the real testbed, unlabelled for training).
  * A testbed simulator that follows testbed/topo.py (iperf3 users + hping3 SYN flood); used when
    no recorded traces exist yet, so the whole pipeline can run on any machine.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, RESULTS_DIR, SEED

POLL_S = 2.0            # must match controller/sentinel_controller.py
K = 4                   # polls per window (8 s of history)
MIN_PKTS = 20           # controller ignores flows below this packet count
IDLE_TIMEOUT_S = 10.0   # learning-switch flow entries expire after 10 s without packets
STEP_FEATURES = [
    "duration", "pkts", "bytes",            # cumulative OpenFlow counters
    "pkt_rate", "byte_rate", "avg_pkt_size",  # same 6 values the Random Forest uses
    "step_pkt_rate", "step_byte_rate",      # rates over the last poll interval only
]
N_STEP_FEATURES = len(STEP_FEATURES)
TRACES_PATH = RESULTS_DIR / "flow_traces.jsonl"
CACHE_DIR = DATA_DIR / "cache"

# CIC "Total Length of Fwd Packets" counts payload only, OpenFlow byte_count counts whole frames.
ETH_IP = 14 + 20
L4_HEADER = {6: 20, 17: 8}               # TCP, UDP
CIC_FILES = {"Syn.csv": "Syn", "UDPLag.csv": "UDP-lag", "DrDoS_NTP.csv": "DrDoS_NTP"}
CIC_COLS = ["Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets",
            "Flow IAT Mean", "Flow IAT Std", "Protocol", "Label"]


# --------------------------------------------------------------------------- windows
def windows_from_counters(dur, pkts, byts, end, k=K, min_pkts=MIN_PKTS):
    """Turn cumulative counter traces into right-aligned windows.

    dur/pkts/byts: (n, T) counters at polls 1..T (duration in seconds since the flow entry
    was installed). end: (n,) 1-based index of the newest poll to include.
    Returns X (n, k, N_STEP_FEATURES) float32 and mask (n, k) bool.
    """
    dur, pkts, byts = (np.asarray(a, dtype=np.float64) for a in (dur, pkts, byts))
    n, T = dur.shape
    idx = np.asarray(end)[:, None] - k + 1 + np.arange(k)[None, :]        # (n, k), 1-based
    present = (idx >= 1) & (idx <= T)
    cur = np.clip(idx, 1, T) - 1
    prev = cur - 1
    rows = np.arange(n)[:, None]
    d, p, b = dur[rows, cur], pkts[rows, cur], byts[rows, cur]
    first = prev < 0
    pd_, pp, pb = (np.where(first, 0.0, a[rows, np.maximum(prev, 0)]) for a in (dur, pkts, byts))

    d_safe = np.maximum(d, 1e-3)
    dt = np.maximum(d - pd_, 1e-3)
    X = np.stack([
        d, p, b,
        p / d_safe, b / d_safe, b / np.maximum(p, 1),
        (p - pp) / dt, (b - pb) / dt,
    ], axis=-1)
    X = np.log1p(np.maximum(X, 0.0)).astype(np.float32)
    mask = present & (p >= min_pkts) & np.isfinite(X).all(-1)
    X[~mask] = 0.0
    return X, mask


def truncate(X, mask, n_polls):
    """Keep only the first n_polls observed polls of each window (a younger view of the flow).
    Used to ask: how well can we classify after 1, 2, ... polls?"""
    X2, m2 = np.zeros_like(X), np.zeros_like(mask)
    k = X.shape[1]
    for i in range(len(X)):
        steps = np.flatnonzero(mask[i])[:n_polls]
        if len(steps):
            X2[i, k - len(steps):] = X[i, steps]
            m2[i, k - len(steps):] = True
    return X2, m2


def last_snapshot(X, mask):
    """The Random Forest's view of a window: the 6 snapshot features at the newest poll."""
    from .config import FEATURES
    raw = np.expm1(X[:, -1, :6].astype(np.float64))
    df = pd.DataFrame(raw, columns=["flow_duration", "pkt_count", "byte_count",
                                    "pkt_rate", "byte_rate", "avg_pkt_size"])
    return df[FEATURES]


# --------------------------------------------------------------------------- CICDDoS2019
def load_cic_flows(per_file=40_000, seed=SEED, refresh=False):
    """Benign rows (all of them) + a random sample of attack rows from each CIC CSV,
    with the attack type kept. Cached under data/cache/ because the CSVs are several GB."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"cic_flows_{per_file}_{seed}.pkl"
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    parts = []
    for fname, atk_type in CIC_FILES.items():
        path = DATA_DIR / "cicddos2019" / fname
        if not path.exists():
            continue
        ben, atk = [], []
        for chunk in pd.read_csv(path, skipinitialspace=True, low_memory=False, chunksize=200_000,
                                 usecols=lambda c: c.strip() in CIC_COLS):
            chunk.columns = [c.strip() for c in chunk.columns]
            lab = chunk["Label"].str.strip()
            ben.append(chunk[lab.str.upper() == "BENIGN"])
            atk.append(chunk[lab == atk_type].sample(frac=0.05, random_state=seed))
        ben, atk = pd.concat(ben), pd.concat(atk)
        atk = atk.sample(min(per_file, len(atk)), random_state=seed)
        parts += [ben.assign(attack_type="BENIGN", source=fname),
                  atk.assign(attack_type=atk_type, source=fname)]
    if not parts:
        raise FileNotFoundError("No CICDDoS2019 CSVs in data/cicddos2019/ (see data/README.md)")
    df = pd.concat(parts, ignore_index=True).drop(columns="Label")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df["label"] = (df["attack_type"] != "BENIGN").astype(int)
    df.to_pickle(cache)
    return df


def cic_windows(df, seed=SEED, n_polls=K + 2, end=None):
    """Replay each CIC flow as the per-poll counters a switch would report.

    The flow starts at a random phase inside the first poll interval. Packets arrive spread over
    the flow's duration with burstiness taken from the flow's own IAT coefficient of variation.
    After the last packet the counters freeze, and the entry expires IDLE_TIMEOUT_S later.
    min_pkts=1 because CIC flows are 5-tuple flows (a few packets each), not MAC-pair flows.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    D = np.maximum(df["Flow Duration"].to_numpy(float) / 1e6, 1e-6)
    N = np.maximum(df["Total Fwd Packets"].to_numpy(float), 1)
    hdr = ETH_IP + df["Protocol"].map(L4_HEADER).fillna(20).to_numpy(float)
    B = df["Total Length of Fwd Packets"].to_numpy(float) + N * hdr
    cv = np.clip(df["Flow IAT Std"].to_numpy(float) / np.maximum(df["Flow IAT Mean"].to_numpy(float), 1e-9), 0, 5)

    phase = rng.uniform(0, POLL_S, n)
    t = phase[:, None] + POLL_S * np.arange(n_polls)[None, :]              # time since first packet
    f = np.clip(t / D[:, None], 0, 1)
    noise = rng.normal(0, 1, f.shape) * cv[:, None] * np.sqrt(f * (1 - f) / N[:, None])
    f = np.maximum.accumulate(np.clip(f + noise, 0, 1), axis=1)
    pkts = np.maximum(np.round(N[:, None] * f), 1)
    byts = np.round(pkts * (B / N)[:, None])
    dur = t                                                                 # OpenFlow duration keeps counting
    alive = t <= (D[:, None] + IDLE_TIMEOUT_S)
    if end is None:
        end = rng.integers(1, n_polls + 1, n)
    end = np.minimum(np.broadcast_to(end, (n,)), alive.sum(1))
    end = np.maximum(end, 1)
    return windows_from_counters(dur, pkts, byts, end, min_pkts=1)


# --------------------------------------------------------------------------- testbed
def simulate_testbed(n=20_000, attack_frac=0.3, seed=SEED, n_polls=12):
    """Windows that follow testbed/topo.py, for when no recorded traces exist yet.

    Benign: iperf3 TCP users (-b 2M by default, here 0.3-20 Mbit/s) as two flows each:
    data (about 1514-byte frames) and ACKs back (66-byte frames, roughly 1 per 2 segments);
    plus low-rate ping / control flows.
    Attack: hping3 -S --flood from one MAC (54-60 byte frames), from a few hundred pps
    (CPU-limited or rate-limited) up to tens of thousands of pps.
    Returns X, mask, y.
    """
    rng = np.random.default_rng(seed)
    n_att = int(n * attack_frac)
    kinds = np.concatenate([rng.choice(["data", "ack", "ping"], n - n_att, p=[0.45, 0.45, 0.10]),
                            np.full(n_att, "flood")])
    m = len(kinds)
    rate = np.empty(m); size = np.empty(m); jitter = np.empty(m)
    mbit = rng.lognormal(np.log(2.0), 0.8, m)                                   # iperf3 -b
    for kind, sel in ((k, kinds == k) for k in ("data", "ack", "ping", "flood")):
        c = sel.sum()
        if kind == "data":
            rate[sel] = mbit[sel] * 1e6 / 8 / 1514; size[sel] = rng.normal(1500, 15, c); jitter[sel] = 0.15
        elif kind == "ack":
            rate[sel] = mbit[sel] * 1e6 / 8 / 1514 / rng.uniform(1.5, 2.5, c); size[sel] = rng.normal(66, 2, c); jitter[sel] = 0.2
        elif kind == "ping":
            rate[sel] = rng.uniform(1, 12, c); size[sel] = rng.uniform(70, 200, c); jitter[sel] = 0.3
        else:
            rate[sel] = rng.lognormal(np.log(8000), 1.2, c); size[sel] = rng.choice([54, 60], c); jitter[sel] = 0.35
    rate = np.clip(rate, 0.5, 2e5)
    steps = rate[:, None] * POLL_S * rng.lognormal(0, jitter[:, None], (m, n_polls))
    steps[:, 0] *= rng.uniform(0.05, 1, m)                                     # partial first interval
    pkts = np.cumsum(np.round(steps), axis=1)
    byts = np.cumsum(np.round(steps * size[:, None] * rng.lognormal(0, 0.02, (m, n_polls))), axis=1)
    dur = rng.uniform(0, POLL_S, m)[:, None] + POLL_S * np.arange(n_polls)[None, :]
    end = rng.integers(1, n_polls + 1, m)
    X, mask = windows_from_counters(dur, pkts, byts, end)
    y = (kinds == "flood").astype(int)
    keep = mask.any(1)
    order = rng.permutation(keep.sum())
    return X[keep][order], mask[keep][order], y[keep][order]


def load_recorded_traces(path=TRACES_PATH, attacker_mac="00:00:00:00:00:05"):
    """Windows built from traces written by the live controller. Labels (for evaluation only):
    a flow from the attacker MAC observed after the attack started is an attack."""
    path = Path(path)
    if not path.exists():
        return None
    recs = pd.DataFrame([json.loads(l) for l in path.read_text().splitlines() if l.strip()])
    if recs.empty:
        return None
    Xs, Ms, ys = [], [], []
    for _, g in recs.sort_values("t").groupby(["run", "dpid", "src", "dst"]):
        # a restarted flow entry (duration went down) starts a new trace
        seg = (g["duration"].diff() < 0).cumsum()
        for _, s in g.groupby(seg):
            T = len(s)
            dur, pk, by = (s[c].to_numpy(float)[None, :] for c in ("duration", "pkts", "bytes"))
            end = np.arange(1, T + 1)
            X, M = windows_from_counters(np.repeat(dur, T, 0), np.repeat(pk, T, 0), np.repeat(by, T, 0), end)
            atk = (s["src"].to_numpy() == attacker_mac) & (s["t"].to_numpy() >= s["attack_start"].fillna(np.inf).to_numpy())
            Xs.append(X); Ms.append(M); ys.append(atk.astype(int))
    X, M, y = np.concatenate(Xs), np.concatenate(Ms), np.concatenate(ys)
    keep = M.any(1)
    return X[keep], M[keep], y[keep]


def testbed_windows(n_sim=20_000, seed=SEED):
    """Recorded testbed traces if there are enough of them, otherwise the simulator."""
    rec = load_recorded_traces()
    if rec is not None and len(rec[0]) >= 500 and 0 < rec[2].mean() < 1:
        return (*rec, "recorded testbed traces")
    return (*simulate_testbed(n_sim, seed=seed), "simulated testbed (no recorded traces yet)")
