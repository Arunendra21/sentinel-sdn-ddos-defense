"""Feature extraction shared by offline training and the live controller."""
import pandas as pd
from .config import FEATURES, LABEL

# CICDDoS2019 column -> our feature (CIC headers have a leading space in many files).
CIC_MAP = {
    "Flow Duration": "flow_duration",          # microseconds in CIC
    "Total Fwd Packets": "pkt_count",
    "Total Length of Fwd Packets": "byte_count",
}


def from_flow_stats(duration_s: float, pkt_count: int, byte_count: int) -> dict:
    """Build the feature vector from raw OpenFlow flow counters (live path)."""
    d = max(duration_s, 1e-3)
    return {
        "flow_duration": d,
        "pkt_count": pkt_count,
        "byte_count": byte_count,
        "pkt_rate": pkt_count / d,
        "byte_rate": byte_count / d,
        "avg_pkt_size": byte_count / max(pkt_count, 1),
    }


def load_cicddos(csv_path, max_rows: int = 150_000, seed: int = 42) -> pd.DataFrame:
    """Load one CICDDoS2019 CSV (chunked, randomly subsampled to max_rows: files are GBs)
    and convert to our feature schema."""
    # CICDDoS2019 is ~99% attack rows: keep EVERY benign row, subsample only the attack rows.
    parts = []
    for chunk in pd.read_csv(csv_path, skipinitialspace=True, low_memory=False, chunksize=200_000):
        chunk.columns = [c.strip() for c in chunk.columns]
        is_ben = chunk["Label"].str.strip().str.upper() == "BENIGN"
        parts.append(pd.concat([chunk[is_ben], chunk[~is_ben].sample(frac=0.05, random_state=seed)]))
    df = pd.concat(parts, ignore_index=True)
    attacks = df[df["Label"].str.strip().str.upper() != "BENIGN"]
    if len(attacks) > max_rows:
        df = pd.concat([df.drop(attacks.index), attacks.sample(max_rows, random_state=seed)])
    out = df.rename(columns=CIC_MAP)[list(CIC_MAP.values())].copy()
    out["flow_duration"] = out["flow_duration"] / 1e6
    d = out["flow_duration"].clip(lower=1e-3)
    out["pkt_rate"] = out["pkt_count"] / d
    out["byte_rate"] = out["byte_count"] / d
    out["avg_pkt_size"] = out["byte_count"] / out["pkt_count"].clip(lower=1)
    out[LABEL] = (df["Label"].str.strip().str.upper() != "BENIGN").astype(int)
    out = out.replace([float("inf"), float("-inf")], float("nan")).dropna()
    return out[FEATURES + [LABEL]]
