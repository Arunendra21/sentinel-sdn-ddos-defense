"""Synthetic flow generator - STAND-IN until real CICDDoS2019 CSVs are placed in data/cicddos2019/.

Distributions overlap on purpose (low-rate attacks, bursty benign flows) and 1% labels are
flipped, so the classifier does not trivially score 100%. Results on this data are only for
pipeline validation, NOT for the report - report numbers must come from CICDDoS2019.
"""
import numpy as np
import pandas as pd
from .config import FEATURES, LABEL, SEED


def make_flows(n: int = 40000, attack_frac: float = 0.5, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_att = int(n * attack_frac)
    n_ben = n - n_att

    # Benign: moderate rates, large packets, longer flows (some bursty / small-packet like DNS)
    ben_dur = rng.lognormal(1.5, 1.0, n_ben)
    ben_rate = rng.lognormal(3.5, 1.3, n_ben)
    ben_size = np.where(rng.random(n_ben) < 0.15, rng.uniform(60, 150, n_ben), rng.uniform(300, 1400, n_ben))

    # Attack: high rate, small packets, short flows (some low-rate / stealthy)
    att_dur = rng.lognormal(0.2, 0.9, n_att)
    stealthy = rng.random(n_att) < 0.12
    att_rate = np.where(stealthy, rng.lognormal(4.0, 1.0, n_att), rng.lognormal(7.5, 1.1, n_att))
    att_size = rng.uniform(40, 200, n_att)

    def build(dur, rate, size, label):
        pkts = np.maximum((rate * dur).astype(int), 1)
        byts = (pkts * size).astype(int)
        d = np.maximum(dur, 1e-3)
        return pd.DataFrame({
            "flow_duration": d, "pkt_count": pkts, "byte_count": byts,
            "pkt_rate": pkts / d, "byte_rate": byts / d,
            "avg_pkt_size": byts / np.maximum(pkts, 1), LABEL: label,
        })

    df = pd.concat([build(ben_dur, ben_rate, ben_size, 0), build(att_dur, att_rate, att_size, 1)],
                   ignore_index=True)
    flip = rng.random(len(df)) < 0.01
    df.loc[flip, LABEL] = 1 - df.loc[flip, LABEL]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)[FEATURES + [LABEL]]
