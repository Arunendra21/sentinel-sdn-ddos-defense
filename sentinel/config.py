"""Shared paths and constants for SENTINEL. Everything lives inside the project folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Per-flow features. They must be computable BOTH from CICDDoS2019 columns (offline
# training) and from OpenFlow flow stats (live controller), otherwise the deployed
# model would see different inputs than it was trained on.
FEATURES = [
    "flow_duration",   # seconds
    "pkt_count",
    "byte_count",
    "pkt_rate",        # packets / second
    "byte_rate",       # bytes / second
    "avg_pkt_size",    # bytes
]
LABEL = "label"        # 0 = benign, 1 = DDoS
SEED = 42
