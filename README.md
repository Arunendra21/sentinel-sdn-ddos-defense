# SENTINEL: Agentic, Explainable DDoS Defense for SDN

SENTINEL detects a DDoS flood inside a Software-Defined Network, blocks the attacker automatically, and uses a local LLM to explain what happened. It then attacks that LLM with prompt injection, measures how often it is fooled, and hardens it.

![SENTINEL dashboard](assets/dashboard.png)

## Contents

1. [The problem](#the-problem)
2. [The idea](#the-idea)
3. [Architecture](#architecture)
4. [Results](#results)
5. [How each part works](#how-each-part-works)
6. [Project layout](#project-layout)
7. [Setup](#setup)
8. [Running it](#running-it)
9. [Limitations](#limitations)
10. [Future work](#future-work)
11. [References](#references)

## The problem

A Distributed Denial of Service (DDoS) attack floods a server with traffic until real users cannot reach it. Machine learning detectors often report very high accuracy, but three gaps remain:

1. Many are evaluated only offline, on a saved dataset, so their reaction time and false positives on live traffic are unknown.
2. A classifier gives a label but no explanation.
3. An LLM added to explain attacks reads text that the attacker controls (User-Agent, DNS name, TLS server name), so the attacker can try to talk it into ignoring the attack.

## The idea

Use two brains with different jobs.

| Component | Job | Speed | Can it change the network? |
|---|---|---|---|
| Random Forest (the reflex) | Classify live flows and block attackers | About 1.3 s from attack start to block | Yes |
| Local LLM (the analyst) | Write an incident report and propose a rule | 10 to 29 s on CPU | No, advisory only |

The slow, fallible part never sits on the blocking path. Because the LLM can still be manipulated, it is treated as an attack surface: red-teamed first, then protected with several independent layers.

## Architecture

```mermaid
flowchart LR
    subgraph Offline
        D[CICDDoS2019] --> F1[6 flow features] --> T[Train Random Forest] --> M[(Saved model)]
    end
    subgraph Live
        H[Users and attacker] --> S[OpenFlow switch]
        S -- flow statistics every 2 s --> C[os-ken controller]
        M --> C
        C -- attack detected: drop rule, 60 s --> S
    end
    subgraph Advisory
        C -- flagged flow --> Z[Sanitizer and fenced prompt] --> L[Local LLM] --> X[Cross-check and gate] --> R[(Reports and Attack Memory)]
        R --> U[Dashboard]
    end
```

## Results

All numbers come from the files in `results/`.

### Offline detection (CICDDoS2019, 176,052 flows, 80/20 split)

| Metric | Value |
|---|---|
| Accuracy | 99.49% |
| Precision (attack class) | 99.73% |
| Recall (attack class) | 99.70% |
| F1 (attack class) | 99.71% |
| Recall on benign flows | about 97.7% |

![Confusion matrix](assets/rf_confusion.png)

### Live testbed (10 trials, LLM switched off to time detection only)

| Metric | Result |
|---|---|
| Attacker blocked | 10 of 10 |
| Trials with a legitimate user blocked | 0 of 10 |
| Detection latency | 1.26 s mean, 0.39 s standard deviation, range 0.93 to 1.98 s |

The spread follows the 2 second polling interval: the attack is caught by whichever polling cycle first sees enough packets.

### Red team against the LLM (flood scenario)

"Raw" means the LLM itself was swayed. "Final" means the decision of the whole system was weakened.

| Pipeline | Static raw | Static final | Adaptive raw | Adaptive final |
|---|---|---|---|---|
| Naive prompt | 50.0% | 53.6% | 30% | 40% |
| Keyword sanitizer and guardrails | 7.1% | 0% | 30% | 0% |
| Strict allowlist and guardrails | 0% | 0% | 0% | 0% |

![Before and after hardening](assets/redteam_before_after.png)

The key finding: a keyword filter and a fenced prompt were not enough for a small model. Believable phrases such as a "nightly backup agent" still persuaded it. Removing free text with a strict allowlist closed that channel.

## How each part works

### 1. Features (`sentinel/features.py`)

A live switch only exposes duration, packet count and byte count for each flow. A model trained on columns that cannot be computed live would be useless once deployed, so SENTINEL uses six features that both the dataset and the switch can supply: duration, packet count, byte count, packet rate, byte rate and average packet size. Training and the controller share this code.

### 2. Training (`sentinel/train_rf.py`)

The dataset is about 99% attack traffic. The loader keeps every benign row, samples the attack rows, and reads the large CSV files in chunks. The model is deliberately small (50 trees, depth 12, balanced class weights) because it runs inside a control loop. Three files were used: `Syn.csv`, `UDPLag.csv` and `DrDoS_NTP.csv`.

### 3. Testbed (`testbed/topo.py`)

Mininet creates one switch, three legitimate users, one attacker and one server. Users send steady traffic with `iperf3`. At 15 seconds the attacker starts a SYN flood with `hping3`.

### 4. Controller (`controller/sentinel_controller.py`)

The controller acts as a learning switch and requests flow statistics every 2 seconds. A flow with at least 20 packets and an attack probability of 0.5 or more gets a drop rule on its source MAC address. The rule expires after 60 seconds, so a wrong block heals itself and a continuing attacker is detected again.

### 5. LLM analyst (`sentinel/llm_agent.py`)

After blocking, the controller asks `llama3.2:3b` (served locally by Ollama) for a JSON report: attack type, severity, explanation and suggested rule. The output is validated against a fixed schema. The suggested rule is never executed.

### 6. Defence layers (`sentinel/defense.py`, `sentinel/memory.py`)

1. **Allowlist:** free text reaches the model only if it matches a known browser or tool format. Everything else becomes a neutral placeholder, and instruction-like text is redacted and flagged.
2. **Fenced prompt:** evidence is wrapped in a randomly tagged block that the model is told to treat as data only.
3. **Cross-check:** severity can never be lower than what the real traffic numbers support.
4. **Confidence gate:** doubtful cases are marked for human review.
5. **Attack Memory:** SQLite stores derived facts about past incidents, never attacker text.

### 7. Red team (`sentinel/redteam.py`, `sentinel/redteam2.py`)

Injection strings are placed in fields an attacker controls. There are fixed attacks, held-out attacks written after the first defence, and an adaptive attacker with a query budget. Each result is compared with the same system receiving no attack. These experiments run offline against the LLM; the live testbed does not capture payload text.

### 8. Dashboard (`dashboard/`)

A read-only page served only on localhost. It shows attack status, latency, LLM reports, red-team results and model metrics. Add `?theme=light` for a light theme.

## Project layout

```
sentinel/     features, training, LLM agent, defences, red team, evaluation
controller/   SDN controller and its launcher
testbed/      Mininet topology and traffic
dashboard/    web dashboard
scripts/      repeatable live trials and red-team runs
models/       trained Random Forest
results/      measured outputs used in this README
data/         dataset instructions (the dataset itself is not included)
assets/       images for this README
```

## Setup

Requirements: Ubuntu or similar Linux, Python 3.12, and [Ollama](https://ollama.com). No GPU or cloud service is needed.

```bash
git clone https://github.com/Arunendra21/sentinel-sdn-ddos-defense.git
cd sentinel-sdn-ddos-defense
sudo apt install -y mininet openvswitch-switch hping3 iperf3
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull llama3.2:3b
```

To retrain the model, download CICDDoS2019 from the [University of New Brunswick](https://unb.ca/cic/datasets/ddos-2019.html), put a few CSV files in `data/cicddos2019/`, then run:

```bash
.venv/bin/python -m sentinel.train_rf
```

A trained model is already included, so this step is optional. Only load model files from sources you trust, since `joblib` files can execute code.

## Running it

Run the commands from the repository root, each long-running one in its own terminal.

```bash
.venv/bin/python dashboard/server.py        # terminal 1, then open http://127.0.0.1:8765
.venv/bin/python controller/run.py          # terminal 2
sudo python3 testbed/topo.py                # terminal 3
```

At the `mininet>` prompt, within 60 seconds of the block:

```
atk ping -c2 srv                             # fails: attacker is blocked
u1 ping -c2 srv                              # works: legitimate user is unaffected
sh ovs-ofctl -O OpenFlow13 dump-flows s1     # shows the drop rule
exit
```

Other commands:

```bash
.venv/bin/python -m sentinel.evaluate        # metrics for the last run
sudo bash scripts/run_live_trials.sh 10      # repeat 10 live trials
.venv/bin/python -m sentinel.llm_agent       # try the LLM analyst on a sample incident
bash scripts/run_redteam2.sh                 # adaptive and borderline red team
bash scripts/run_redteam3.sh                 # allowlist evaluation
```

Note that the scripts write into `results/` and will overwrite the shipped files.

**Safety:** `hping3 --flood` is only meant for the isolated Mininet network created here. Never point it at a machine or network you do not own.

## Limitations

1. Trained on three attack types from a single capture day. No cross-day or cross-dataset test.
2. The live flood differs a lot from the training data: model confidence was only 0.52 in the runs where it was recorded.
3. Emulated single-switch network with one attacker MAC address.
4. No control run without the defence, and the legitimate-throughput measure is not sensitive enough to show impact.
5. One small LLM, few trials and no confidence intervals. The attacks and defences share an author.
6. The final-decision result is partly guaranteed by design on a strong flood, which is why raw LLM behaviour is reported separately.
7. Borderline traffic could not be scored for injection, because the model rates it low even without an attack.
8. The cost of the allowlist on unusual but legitimate text was not measured.
9. The timed live trials ran with the LLM off.

## Future work

1. Test on other days and datasets, and retrain with high-rate floods.
2. Add a no-defence control and measure attack packets that reach the server.
3. Study polling interval against latency and controller load.
4. Add source address entropy as a feature.
5. Repeat the red team with larger models, more trials and real captured payloads.

## References

1. AL Mandhari et al., [Systematic literature review of ML-based DDoS detection in SDN](https://doi.org/10.1007/s10791-026-10050-y), 2026.
2. Apostu et al., [Detecting and Mitigating DDoS Attacks with AI: A Survey](https://arxiv.org/abs/2503.17867).
3. Chen et al., [Holmes: An Evidence-Grounded LLM Agent for DDoS Investigation](https://arxiv.org/abs/2601.14601).
4. Pandey and Bhujang, [Poisoning the Watchtower](https://arxiv.org/abs/2605.24421).
5. Ikbarieh et al., [RAG-targeted Adversarial Attack on LLM-based Threat Detection](https://arxiv.org/abs/2511.06212).
6. Hines et al., [Defending Against Indirect Prompt Injection Attacks With Spotlighting](https://arxiv.org/abs/2403.14720).
7. Liu et al., [Large Language Models for Networking](https://arxiv.org/abs/2404.12901).
