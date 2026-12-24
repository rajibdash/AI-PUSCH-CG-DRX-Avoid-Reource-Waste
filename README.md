<div align="center">

# AI-Assisted Joint Configured Grant (CG) & DTX/DRX Uplink (PUSCH) Scheduler and Simulator for 5G NR

Reducing Configured Grant resource waste, latency and energy use with reinforcement learning.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A5)](https://gymnasium.farama.org/) [![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-4B8BBE)](https://stable-baselines3.readthedocs.io/) [![3GPP Rel-18](https://img.shields.io/badge/3GPP-Rel--18-005EB8)](#18-references) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## Focus and optimization

**Target Standards:** 3GPP Rel-17 / Rel-18 (5G-Advanced) & Rel-19/6G AI-Native RAN  
**Optimization Domain:** Uplink PUSCH Resource Allocation, Energy Efficiency, and Ultra-Reliable Low-Latency Communications/traffic (URLLC / XR / IIoT)

## Quick Start

```bash
pip install -r requirements.txt
python scripts/train_ppo.py --traffic xr --skip-ppo   # compare the baselines, no training
python scripts/evaluate.py --traffic xr               # same, plus all figures
python scripts/train_ppo.py --traffic xr              # train and benchmark the PPO agent
```

See [Installation](#10-installation) and [Usage](#11-usage) for details.

## Table of Contents

**Design**

- [1. Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
- [2. Deep Dive: Configured Grant (CG) Resource Waste](#2-deep-dive-configured-grant-cg-resource-waste)
- [3. System Architecture & 3GPP Protocol Model](#3-system-architecture--3gpp-protocol-model)
- [4. Mathematical & MDP Formulation](#4-mathematical--mdp-formulation)
- [5. Traffic Models & Simulation Scenarios](#5-traffic-models--simulation-scenarios)
- [6. AI Architecture & Baseline Algorithms](#6-ai-architecture--baseline-algorithms)
- [7. Evaluation Metrics & Expected Plots](#7-evaluation-metrics--expected-plots)

**Repository and roadmap**

- [8. GitHub Repository Structure](#8-github-repository-structure)
- [9. Step-by-Step Implementation Roadmap](#9-step-by-step-implementation-roadmap)

**Using the simulator**

- [10. Installation](#10-installation)
- [11. Usage](#11-usage)
- [12. Configuration](#12-configuration)
- [13. Environment Interface](#13-environment-interface)

**Status and results**

- [14. Implementation Status](#14-implementation-status)
- [15. Benchmark Results](#15-benchmark-results)
- [16. Testing](#16-testing)

**Reference**

- [17. Glossary](#17-glossary)
- [18. References](#18-references)
- [19. Author & License](#19-author--license)

---

## 1. Executive Summary & Problem Statement

In 5G NR and 5G-Advanced uplink scheduling, achieving deterministic sub-millisecond or few-millisecond latency alongside high energy efficiency presents a fundamental trade-off:

1. **Dynamic Grant (DG) Scheduling:** The UE must send a Scheduling Request (SR) over PUCCH, wait for the gNB to process and return an Uplink Grant via PDCCH (`DCI 0_0`/`0_1`), and then transmit on PUSCH. While spectrum-efficient, this handshake introduces **4–10 ms of signaling latency** and forces the UE to continuously monitor PDCCH.
   
2. **Configured Grant (CG) Scheduling:** The gNB pre-allocates periodic PUSCH time-frequency resources via RRC (Type 1) or RRC + DCI activation (Type 2). The UE transmits immediately upon packet arrival without an SR/PDCCH handshake. However, static CG provisioning under bursty, jittered (e.g., 60/120 fps Extended Reality), or event-driven traffic causes severe **CG Resource Waste** (allocated PRBs left unused) and **Excessive Energy Consumption** (UE waking up during C-DRX sleep to check/skip occasions, and gNB keeping RF/baseband receive chains active).
   
3. **Discontinuous Transmission/Reception (DTX/DRX) Misalignment:** Both UE-level Connected-mode DRX (C-DRX) and 3GPP Rel-18 **Cell-DTX/DRX** (network energy saving) define active and sleep windows. If CG occasions fall outside active windows—or force premature wake-ups—latency spikes or energy savings collapse.

### Project Objective
Design and simulate a **Two-Timescale AI-Assisted Uplink Scheduler** (aligned with O-RAN Near-RT RIC / MAC Scheduler architecture) that jointly optimizes:
* **Configured Grant parameters** (periodicity $P_{\text{CG}}$, PRB allocation $N_{\text{PRB}}$, MCS index $I_{\text{MCS}}$, and multi-PUSCH bundle size $K_{\text{rep}}$).
* **UE C-DRX & gNB Cell-DTX/DRX active/sleep schedules** (`drx-onDurationTimer`, `drx-InactivityTimer`, and cell-level sleep masks).

---

## 2. Deep Dive: Configured Grant (CG) Resource Waste

### 2.1 Why Static Configured Grants Cause Waste
Unlike Dynamic Grants—where the gNB allocates exact Physical Resource Blocks (PRBs) after receiving a Buffer Status Report (BSR)—a Configured Grant reserves periodic time-frequency slots **in advance**, regardless of whether the UE actually has data in its uplink buffer.

When traffic is **aperiodic**, **bursty**, or exhibits **packet arrival jitter** (such as Extended Reality video frames arriving at $16.67\text{ ms} \pm 4\text{ ms}$), static CG provisioning creates a structural mismatch between reserved capacity and instantaneous demand.

### 2.2 Taxonomy of CG Resource Waste

```
Time (Slots) ──►  [Slot 0]    [Slot 1]    [Slot 2]    [Slot 3]    [Slot 4]    [Slot 5]
CG Occasions ──►  |==CG 1==|              |==CG 2==|              |==CG 3==|
UE Buffer    ──►  (Empty)                 [ 400 B ]               [ 2500 B ]
Outcome      ──►  100% IDLE WASTE         PARTIAL WASTE           UNDER-PROVISIONING
                  (0% Utilized)           (Padding / Low Fill)    (Buffer Overflow + BSR)
```

CG resource waste manifests in four distinct physical and protocol-level mechanisms:

1. **Idle / Empty CG Occasions (Temporal Over-Provisioning):**
   * **Mechanism:** To guarantee low latency under jitter, operators configure short CG periodicities (e.g., $P_{\text{CG}} = 1\text{ ms}$ or $2\text{ ms}$). When packets arrive every $10\text{–}20\text{ ms}$, **80% to 95% of CG occasions occur while the UE buffer is empty**.
   * **3GPP Skipping Behavior (`cg-RetransmissionTimer` / Rel-16+ Autonomous Skip):** Even if the UE is configured to skip PUSCH transmission when its buffer is empty (saving UE TX power), the gNB MAC scheduler **cannot safely reassign those reserved PRBs** to other UEs unless it performs blind energy/DMRS detection on the uplink slot—which still consumes gNB RF/baseband processing power and leaves the spectrum unutilized.
   * **BSR Padding Overhead (Legacy/Non-Skip Mode):** If autonomous skipping is disabled, the UE must transmit a MAC PDU containing only a **Padding Buffer Status Report (Padding BSR)** using full transmit power and occupying all allocated PRBs with zero user payload.

2. **Partial PRB Under-Utilization (Spatial / Payload Over-Provisioning):**
   * **Mechanism:** A CG occasion is provisioned with a fixed Transport Block Size ($\text{TBS}_{\text{CG}}$) sized for peak packet bursts (e.g., I-frames in XR or emergency telemetry). When smaller packets arrive (e.g., P-frames or keep-alive messages), the MAC layer fills the remaining transport block capacity with **MAC padding bits**.
   * **Impact:** Spectrum efficiency drops sharply because every PRB in the CG allocation carries padded zeros while still generating inter-cell uplink interference across the full allocated bandwidth.

3. **Unnecessary Repetitions & Conservative MCS Waste:**
   * **Mechanism:** To meet $99.999\%$ reliability without HARQ feedback delays, CG Type 1/2 often uses **PUSCH Repetition Type A/B** ($K_{\text{rep}} \in \{2, 4, 8\}$ consecutive slots) and a low, worst-case Modulation and Coding Scheme ($I_{\text{MCS}}$).
   * **Impact:** When the UE is in good radio conditions (high SINR), transmitting 4 repetitions at QPSK consumes $4\times$ the time-frequency resources and $4\times$ the UE power amplifier energy needed for a single 64-QAM transmission.

4. **Under-Provisioning Cascading Waste (CG + Dynamic Grant Double Overhead):**
   * **Mechanism:** If the AI or static scheduler under-estimates a burst size ($\text{TBS}_{\text{CG}} < B_t$), the UE transmits what fits in the CG slot, appends a **Regular BSR** inside the MAC subheader, and must still wait for a **Dynamic Grant (PDCCH)** to clear the remaining queue.
   * **Impact:** The system suffers both the latency penalty of dynamic scheduling and the control-channel overhead of DCI signaling, negating the core benefit of CG.

### 2.3 Quantitative Metrics for CG Resource Waste

To rigorously evaluate the AI scheduler in simulation, define the following slot- and episode-level waste metrics:

* **CG Occasion Idle Ratio ($\eta_{\text{idle}}$):** Fraction of configured CG occasions where zero user payload bits were transmitted:
  $$\eta_{\text{idle}} = \frac{\sum_{t \in \mathcal{T}_{\text{CG}}} \mathbb{I}(D_t^{\text{tx}} = 0)}{|\mathcal{T}_{\text{CG}}|}$$
* **PRB Utilization Efficiency ($\eta_{\text{PRB}}$) & PRB Waste Ratio ($W_{\text{PRB}}$):** Ratio of actual payload bits sent vs. total transport block bit capacity reserved across all CG slots:
  $$\eta_{\text{PRB}} = \frac{\sum_{t \in \mathcal{T}_{\text{CG}}} D_t^{\text{tx}}}{\sum_{t \in \mathcal{T}_{\text{CG}}} \text{TBS}(N_{\text{PRB}, t}, I_{\text{MCS}, t})}, \qquad W_{\text{PRB}} = 1 - \eta_{\text{PRB}}$$
* **Effective Goodput per Allocated PRB ($\text{SE}_{\text{eff}}$):** Bits successfully decoded (ACKed) at the gNB divided by total reserved CG PRBs (penalizing both empty slots and BLER packet drops):
  $$\text{SE}_{\text{eff}} = \frac{\sum_{t \in \mathcal{T}_{\text{CG}}} D_t^{\text{tx}} \cdot \mathbb{I}(\text{ACK}_t = 1)}{\sum_{t \in \mathcal{T}_{\text{CG}}} N_{\text{PRB}, t}} \quad [\text{bits/PRB}]$$
* **Control & Padding Overhead Ratio ($O_{\text{MAC}}$):** Fraction of transmitted CG bits occupied by MAC headers, Padding BSRs, and padding zeros rather than higher-layer SDU payload.

### 2.4 How AI Solves CG Waste (Predictive Just-in-Time Provisioning)

Instead of static worst-case provisioning, the AI framework eliminates CG waste through two synergistic mechanisms:

1. **Traffic-Aware Predictive Gating:** A temporal neural predictor (GRU/TCN) forecasts exact packet arrival windows ($\hat{A}_{t+1:t+H}$) and payload sizes ($\hat{S}_{t+1:t+H}$). The DRL policy shifts CG activation (Type 2 DCI activation/deactivation) and aligns $P_{\text{CG}}$ with predicted arrival bursts, suppressing empty CG occasions during idle gaps.
   
2. **Channel- & Buffer-Matched TBS Sizing:** Using instantaneous CQI/SINR estimates and predicted queue depth, the policy dynamically selects $(N_{\text{PRB}}, I_{\text{MCS}}, K_{\text{rep}})$ so that $\text{TBS} \approx B_t$, minimizing MAC padding while avoiding buffer overflow.

---

## 3. System Architecture & 3GPP Protocol Model

### 3.1 System Architecture & AI Control Loop

The simulation models a single-cell or multi-cell 5G NR gNB serving $N$ UEs with 
heterogeneous traffic profiles (XR video/pose, IIoT deterministic telemetry, and Best-Effort background traffic).

```
+-----------------------------------------------------------------------------------+
|                                  gNB MAC / PHY                                    |
|                                                                                   |
|  +---------------------------+      +------------------------------------------+  |
|  |  Traffic & Channel State  |      |     AI-Assisted Joint Scheduler          |  |
|  |  Observer (Per-UE & Cell) |----->|  1. Traffic Predictor (GRU / Transformer)|  |
|  |  - BSR & Arrival History  |      |  2. DRL Policy Agent (PPO / SAC / MAPPO) |  |
|  |  - SINR, CQI, BLER, HARQ  |      +------------------------------------------+  |
|  |  - Empty CG Skip Rate     |                         |                          |
|  +---------------------------+                         v                          |
|                ^                        +--------------------------------------+  |
|                |                        |   Action Decoder & Config Mapper     |  |
|                |                        |   - CG Periodicity (P_CG) & Offset   |  |
|                |                        |   - PRB Allocation & MCS Index       |  |
|                |                        |   - C-DRX Cycle & OnDuration         |  |
|                |                        |   - Cell-DTX Active Mask             |  |
|                |                        +--------------------------------------+  |
|                |                                       |                          |
|  +---------------------------+                         | (CS-RNTI DCI / RRC)      |
|  |   PUSCH Receiver & PHY    |<------------------------+                          |
|  |   - SINR-to-BLER Lookup   |                                                    |
|  |   - HARQ-ACK / NACK       |                                                    |
|  +---------------------------+                                                    |
+-----------------------------------------------------------------------------------+
                 ^                                       |
                 | (PUSCH Data / DMRS / UCI-BSR)         | (PDCCH / CG Config)
                 |                                       v
+-----------------------------------------------------------------------------------+
|                              UE MAC / PHY & Battery Model                         |
|  - Packet Arrival Generator (XR / IIoT / Bursty) & RLC/MAC Queue                  |
|  - Power State Machine: Deep Sleep | Light Sleep | RX-Monitor | TX-PUSCH (P_tx)   |
+-----------------------------------------------------------------------------------+

```

### 3.2 Dual-Timescale Control Architecture (O-RAN Aligned)

To match realistic 5G-Advanced / O-RAN deployments, the simulator separates control into two timescales:

```
+-------------------------------------------------------------------+
|  Near-RT RIC / AI-RAN Controller (Slow Loop: 10 ms - 100 ms)      |
|  - Traffic Pattern & Burst Predictor (GRU / TCN)                  |
|  - DRL Policy Network (PPO / SAC)                                 |
|  - Outputs: CG Config (P_CG, N_PRB, MCS, K_rep) & DRX Cycle/Timers|
+---------------------------------+---------------------------------+
                                  | Action Vector a_k
                                  v
+-------------------------------------------------------------------+
|  gNB MAC / PHY Real-Time Engine (Fast Loop: 0.5 ms Slot Level)    |
|  - 3GPP CG Type 1/2 State Machine & Unused CG Skipping            |
|  - UE C-DRX & Rel-18 Cell-DTX/DRX Timer State Machine             |
|  - Dynamic Grant Fallback (SR -> BSR -> DCI 0_1 -> PUSCH)         |
|  - Uplink Channel (TDL/CDL Fading, SINR, BLER, HARQ Chase Comb.)  |
+-------------------------------------------------------------------+

```

### 3.3 3GPP Protocol Mechanics Modeled
1. **Configured Grant (3GPP TS 38.321 / 38.214):**
   * **CG Type 1:** RRC-configured periodicity $P_{\text{CG}} \in \{1, 2, 4, 5, 8, 10, 16, 20\}$ slots, time-domain offset $O_{\text{CG}}$, PRB allocation $N_{\text{PRB}}$, MCS index $I_{\text{MCS}}$, and repetition factor $K_{\text{rep}} \in \{1, 2, 4\}$.
   * **CG Type 2:** Semi-persistent activation/deactivation via CS-RNTI scrambled DCI, allowing the AI agent to turn CG on/off dynamically on a 10 ms boundary without RRC reconfiguration delay.
   * **Unused CG Skipping (`autonomousTx`):** If UE buffer $B_t = 0$ at a CG occasion, the UE skips PUSCH transmission (saving UE TX power), while the gNB still expends blind-detection baseband energy unless Cell-DTX/DRX suppresses the occasion.
   * **Dynamic Grant (DG) Fallback:** If $B_t > \text{TBS}_{\text{CG}}$ or no CG is active, the UE triggers an SR at the next PUCCH opportunity, incurs a configurable gNB processing delay ($T_{\text{proc}} = 4$ slots), and receives a DG.
2. **UE C-DRX & Rel-18 Cell-DTX/DRX (3GPP TS 38.321):**
   * **UE C-DRX States:** `ACTIVE` (monitoring PDCCH / transmitting PUSCH), `LIGHT_SLEEP` (short DRX cycle, fast wake-up), `DEEP_SLEEP` (long DRX cycle, minimal power, wake-up transition penalty $E_{\text{wake}}$).
   * **Timers:** `drx-onDurationTimer` ($T_{\text{on}}$), `drx-InactivityTimer` ($T_{\text{inact}}$), `drx-HARQ-RTT-TimerUL`, and `drx-RetransmissionTimerUL`.
   * **Cell-DTX/DRX (3GPP Rel-18):** Network-level periodic active/non-active pattern at the gNB. During Cell-DTX/DRX non-active periods, the gNB turns off RF power amplifiers/receive chains, prohibiting non-urgent CG transmissions unless aligned with active windows.

---

## 4. Mathematical & MDP Formulation

### 4.1 Time Discretization & Channel Model
* **Numerology:** $\mu = 1$ ($30\text{ kHz}$ subcarrier spacing), slot duration $\Delta t = 0.5\text{ ms}$.
* **Decision Step:** One RL step $k$ spans $W = 20$ slots ($10\text{ ms}$).
* **Uplink SINR & Link Adaptation:** For UE $u$ in slot $t$, instantaneous SINR $\gamma_{u,t}$ follows a correlated Rayleigh/Rician fading process with path loss $L_u$:
  $$\gamma_{u,t} = \frac{P_{\text{tx}, u, t} \cdot |h_{u,t}|^2 \cdot L_u}{N_0 \cdot N_{\text{PRB}} \cdot B_{\text{sc}} + I_{u,t}}$$
* **Transport Block Size (TBS):** Computed via simplified 3GPP TS 38.214 scaling:
  $$\text{TBS}(N_{\text{PRB}}, I_{\text{MCS}}) = \lfloor N_{\text{PRB}} \cdot N_{\text{RE}} \cdot R(I_{\text{MCS}}) \cdot Q_m(I_{\text{MCS}}) \rfloor$$
* **BLER & HARQ:** Block Error Rate $\epsilon(\gamma_{u,t}, I_{\text{MCS}}, K_{\text{rep}})$ is modeled via logistic sigmoid SINR-to-BLER lookup curves with Chase Combining gain ($+3\text{ dB}$ per retransmission/repetition).

### 4.2 Power & Energy Consumption Model
Total system energy $E_{\text{total}, k}$ over decision window $W$ combines UE and gNB energy consumption:

1. **UE Power States ($P_{\text{UE}, t}$ in mW):**
   * **PUSCH TX Active:** $P_{\text{TX}} = P_{\text{base,TX}} + \alpha_{\text{PA}} \cdot P_{\text{tx}, u, t}$ (e.g., $250\text{ mW} + \text{PA power}$ up to $23\text{ dBm}$)
   * **PDCCH Active / DRX On-Duration:** $P_{\text{ON}} = 120\text{ mW}$
   * **Light Sleep:** $P_{\text{LS}} = 15\text{ mW}$
   * **Deep Sleep:** $P_{\text{DS}} = 1.5\text{ mW}$
   * **State Transition Energy:** $E_{\text{trans}}$ incurred when transitioning from `DEEP_SLEEP` $\rightarrow$ `ACTIVE`.

2. **gNB Power States ($P_{\text{gNB}, t}$ in W):**
   * **Cell Active (PUSCH RX / Blind CG Detection):** $P_{\text{gNB,act}} = 180\text{ W}$ (plus PRB-proportional baseband processing $\beta_{\text{PRB}} \cdot N_{\text{PRB}}$)
   * **Cell-DTX/DRX Micro-Sleep:** $P_{\text{gNB,sleep}} = 45\text{ W}$

### 4.3 Markov Decision Process (MDP) Definition

#### State Space ($s_k \in \mathcal{S}$)
At decision step $k$ (every $10\text{ ms}$), the state vector $s_k$ aggregates per-UE and cell-level telemetry:
* **Queue & Traffic Features:** Normalized current buffer occupancy $B_{u,k}/B_{\max}$, head-of-line (HoL) packet delay $d^{\text{HoL}}_{u,k}/D_{\max}$, mean and variance of packet inter-arrival times over the last $50\text{ ms}$, and **AI Traffic Predictor output** (predicted arrival probability $\hat{p}_{u, k+1}$ and expected burst size $\hat{S}_{u, k+1}$).
* **Channel Features:** Filtered uplink SINR $\bar{\gamma}_{u,k}$, SINR variance $\sigma^2_{\gamma, u, k}$, and recent HARQ NACK rate.
* **Protocol & Energy State:** Current DRX sleep ratio, CG utilization rate $\eta_{\text{PRB}, k-1}$, CG idle waste ratio $\eta_{\text{idle}, k-1}$, and remaining Cell-DTX/DRX cycle phase.

#### Action Space ($a_k \in \mathcal{A}$)
Hybrid / Multi-Discrete action vector selected by the RL policy:
1. **CG Mode & Periodicity ($a_{\text{CG}}$):** `0` (Deactivate CG / DG-only), `1` ($P_{\text{CG}}=1\text{ ms}$), `2` ($P_{\text{CG}}=2\text{ ms}$), `3` ($P_{\text{CG}}=5\text{ ms}$), `4` ($P_{\text{CG}}=10\text{ ms}$).
2. **CG Resource Size ($a_{\text{PRB}}$):** Discrete PRB allocation levels $\{4, 8, 16, 32, 64\}$ PRBs.
3. **Link Adaptation & Repetition ($a_{\text{MCS}}, a_{\text{rep}}$):** Target BLER offset / MCS index and repetition count $K_{\text{rep}} \in \{1, 2, 4\}$.
4. **DRX / Cell-DTX Alignment ($a_{\text{DRX}}$):** `drx-onDurationTimer` ($\{2, 4, 8, 10\}$ slots), `drx-InactivityTimer` ($\{0, 4, 10, 20\}$ slots), and Cell-DTX active mask offset aligned to CG occasions.

#### Multi-Objective Reward Function ($r_k$)
The reward balances **latency/reliability**, **UE + gNB energy efficiency**, and **CG resource waste**:

$$r_k = - w_1 \underbrace{\left( \frac{\bar{D}_k}{D_{\text{target}}} + \lambda_{\text{viol}} \cdot \mathbb{I}(D_{99, k} > D_{\text{target}}) \right)}_{\text{Latency \& SLA Violation Penalty}} - w_2 \underbrace{\left( \frac{E_{\text{UE}, k}}{E_{\text{UE,max}}} + \alpha_{\text{gNB}} \frac{E_{\text{gNB}, k}}{E_{\text{gNB,max}}} \right)}_{\text{Joint Energy Penalty}} - w_3 \underbrace{\left( \eta_{\text{idle}, k} + W_{\text{PRB}, k} \right)}_{\text{CG Resource Waste Penalty}} - w_4 \underbrace{\frac{N_{\text{DCI}, k}}{N_{\text{DCI,max}}}}_{\text{Signaling Overhead}}$$

*Note: Weights $(w_1, w_2, w_3, w_4)$ can be varied in simulation to generate a **Pareto Frontier** comparing Latency vs. Energy vs. Spectrum Efficiency.*

---

## 5. Traffic Models & Simulation Scenarios

To validate robustness across diverse 5G-Advanced/6G workloads, implement four synthetic traffic generators in `src/env/traffic_models.py`:

| Scenario | Traffic Type | Arrival Pattern | Packet Size | Latency Budget ($D_{\text{target}}$) | Key Challenge |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Scenario A** | **XR / Cloud Gaming (60/120 fps)** | Quasi-periodic ($16.67\text{ ms}$ or $8.33\text{ ms}$) + Truncated Gaussian Jitter ($\sigma = 2\text{ ms}$) | Heavy-tailed (I-frames: $4\text{ KB}$, P-frames: $800\text{ B}$) | $10\text{ ms}$ (99% reliability) | Jitter causes CG misses or excessive wake-ups; burst size variance causes PRB waste. |
| **Scenario B** | **IIoT Deterministic Control** | Strictly periodic ($2\text{ ms}$ or $5\text{ ms}$) | Fixed small ($128\text{ B}$) | $2\text{ ms}$ (99.999% reliability) | High reliability requires repetitions/low MCS without wasting PRBs. |
| **Scenario C** | **Bursty Event-Driven / Telemetry** | Markov-Modulated Poisson Process (MMPP: Idle state vs. Burst state) | Exponential ($200\text{ B} - 2\text{ KB}$) | $20\text{ ms}$ | Static CG wastes $>85\%$ PRBs during idle phases; DG is too slow during bursts. |
| **Scenario D** | **Mixed Multi-UE Cell (8–16 UEs)** | Combination of XR + IIoT + eMBB background UEs | Mixed | Per-slice QoS | Contention for shared PRB pool and Cell-DTX/DRX synchronization across UEs. |

---

## 6. AI Architecture & Baseline Algorithms

### 6.1 Two-Stage AI Scheduler (`src/models/`)
1. **Stage 1 — Uplink Traffic & Burst Predictor (Supervised / Self-Supervised):**
   * **Architecture:** Lightweight 2-layer **GRU** or **Temporal Convolutional Network (TCN)** taking the past $L=50$ slots of binary packet arrival indicators, packet sizes, and inter-arrival deltas.
   * **Output:** Predicted probability of arrival in the next $H=20$ slots and expected byte volume $\hat{S}_{t+1:t+H}$.
2. **Stage 2 — Joint CG & DRX Policy Network (Deep Reinforcement Learning):**
   * **Primary Algorithm:** **Proximal Policy Optimization (PPO)** with Multi-Discrete action heads (via Stable-Baselines3 or custom PyTorch implementation) for stable convergence.
   * **Secondary Algorithm (Comparison):** **Soft Actor-Critic (SAC)** (Gumbel-Softmax relaxation for discrete actions) or **DQN with Action Branching**.

### 6.2 Baselines for Benchmarking (`src/baselines/`)
Every experiment must compare the AI Scheduler against four standard baselines:
1. **DG-Only + Standard C-DRX:** Pure Dynamic Grant (SR + BSR + DCI) with fixed `drx-onDuration = 4 ms`, `drx-Inactivity = 10 ms`, and no Cell-DTX.
2. **Static Aggressive CG + Short DRX:** Fixed $P_{\text{CG}} = 1\text{ ms}$, peak PRB sizing, and short DRX cycle (achieves minimum latency, worst CG waste and energy).
3. **Static Conservative CG + Long DRX:** Fixed $P_{\text{CG}} = 10\text{ ms}$, average PRB sizing, and long DRX cycle (saves energy, violates latency during jitter/bursts).
4. **Rule-Based Threshold Heuristic:** Activates CG Type 2 when queue depth $> Q_{\text{th}}$ and extends `drx-InactivityTimer` based on exponential moving average of arrivals.

---

## 7. Evaluation Metrics & Expected Plots

Your GitHub simulation repository should automatically generate the following evaluation metrics and publication-ready plots:

1. **Latency CDF & Tail Latency ($P_{50}, P_{95}, P_{99}, P_{99.9}$):** Cumulative distribution of end-to-end uplink packet delay (from packet arrival in UE buffer to successful ACK at gNB).
2. **Energy Efficiency Gains (%):**
   * UE Battery/Energy reduction (%) relative to Static Aggressive CG.
   * gNB Radio/Baseband Energy reduction (%) via Rel-18 Cell-DTX/DRX alignment.
3. **CG Resource Waste Breakdown:** Stacked bar chart comparing **Utilized Payload PRBs**, **MAC Padding Waste**, and **Empty/Skipped CG Occasion Waste** across all baselines and the AI scheduler.
4. **Pareto Frontier Plot:** 2D scatter/curve showing **99th-Percentile Latency (ms)** vs. **Total System Energy (mJ/packet)** across varying reward weightings $(w_1, w_2, w_3)$.
5. **Time-Series Trace Visualization:** A $100\text{ ms}$ slot-by-slot Gantt chart showing packet arrivals, UE C-DRX state (`ACTIVE`/`SLEEP`), Cell-DTX state, CG occasions, and PUSCH transmissions.

---

## 8. GitHub Repository Structure

```text
AI-PUSCH-CG-DRX-Avoid-Reource-Waste/
├── README.md                     # Project overview, installation, quickstart & results
├── LICENSE                       # MIT License
├── requirements.txt              # torch, gymnasium, stable-baselines3, numpy, scipy, matplotlib, pyyaml, tensorboard, pytest
├── configs/
│   ├── env_default.yaml          # 3GPP numerology, PRB grid, power model & timer parameters
│   ├── traffic_xr.yaml           # XR 60/120fps jittered traffic configuration
│   ├── traffic_iiot.yaml         # Deterministic URLLC/IIoT traffic configuration
│   ├── traffic_mmpp.yaml         # Bursty MMPP traffic configuration
│   └── train_ppo.yaml            # Hyperparameters for GRU predictor & PPO agent
├── src/                          # Each package below also has an __init__.py
│   ├── __init__.py
│   ├── env/
│   │   ├── nr_pusch_env.py       # Single UE Gymnasium environment (step, reset, state/reward calculation)
│   │   ├── mac_scheduler.py      # 3GPP CG Type 1/2, DG fallback, BSR & HARQ state machine
│   │   ├── drx_controller.py     # UE C-DRX & Rel-18 Cell-DTX/DRX timer logic
│   │   ├── phy_channel.py        # Uplink SINR fading, TBS lookup, BLER curves & power model
│   │   ├── multi_ue_env.py       # Shared carrier multi UE Gymnasium environment
│   │   └── traffic_models.py     # XR, IIoT, MMPP bursty & multi-UE traffic generators
│   ├── models/
│   │   ├── traffic_predictor.py  # PyTorch GRU/TCN arrival & burst size predictor
│   │   ├── pretraining.py        # Predictor pre-training on synthetic traces
│   │   ├── per_ue_ppo.py         # Multi-UE training view: one agent per UE, shared weights
│   │   └── ppo_agent.py          # Multi-discrete Actor-Critic network & PPO trainer
│   ├── baselines/
│   │   ├── policies.py           # Single-UE baselines (DG-Only, Static CG, CG+DRX, Heuristic)
│   │   ├── static_cg.py          # Static CG + DRX baselines
│   │   ├── dynamic_grant.py      # Pure DG baseline
│   │   ├── heuristic_sched.py    # Queue-threshold rule-based baseline
│   │   └── multi_ue.py           # Multi-UE reference policies
│   ├── utils/
│   │   ├── config.py             # YAML loading, merging & validation
│   │   ├── evaluation.py         # Policy rollouts & KPI tables
│   │   └── metrics.py            # KPI & CG waste trackers (idle ratio, PRB waste, tail latency)
│   └── visualization/
│       ├── plot_multi_ue.py      # Multi-UE CG waste, collision, QoS & heatmap visualizer
│       ├── plotting.py           # Single-UE CG waste & Pareto frontier visualizer
│       └── visualizer.py         # Latency CDF & slot-level Gantt trace plotter
├── scripts/
│   ├── train_predictor.py        # Pre-train traffic predictor on offline traces
│   ├── train_ppo.py              # Single-UE YAML-driven benchmark & PPO training runner
│   ├── train_multi_ue.py         # Multi-UE baseline benchmark & PPO training runner
│   ├── train_rl.py               # Train PPO agent in nr_pusch_env (alias of train_ppo.py)
│   └── evaluate.py               # Run benchmarks & generate comparison plots
└── tests/
    ├── __init__.py
    ├── test_drx_timers.py        # Unit tests for 3GPP C-DRX & Cell-DTX state transitions
    ├── test_cg_waste.py          # Unit tests verifying CG waste & TBS padding calculations
    ├── test_env_step.py          # Gymnasium API compliance & determinism tests
    └── test_pipeline.py          # Predictor, PPO, script & figure end-to-end tests
```

---

## 9. Step-by-Step Implementation Roadmap

> Draft: details may change during implementation. Section 14 shows the current status.

1. **Phase 1 — Core 3GPP MAC/PHY & DRX Simulator (Weeks 1–2):**
   * Implement `phy_channel.py`, `drx_controller.py`, and `mac_scheduler.py` with exact slot-level ($\Delta t = 0.5\text{ ms}$) state transitions.
   * Validate timer edge cases (`drx-onDurationTimer`, `drx-InactivityTimer`, CG skipping, and DG fallback) using `pytest`.
     
2. **Phase 2 — Traffic Generators & Baselines (Week 3):**
   * Implement XR jittered, IIoT, and MMPP traffic models. UL traffic.
   * Benchmark the 4 non-AI baselines and log baseline CG waste and latency CDFs.
     
3. **Phase 3 — Traffic Predictor & DRL Integration (Weeks 4–5):**
   * Train the GRU traffic predictor (`traffic_predictor.py`) on XR and MMPP arrival traces.
   * Wrap the simulator in `nr_pusch_env.py` (`gymnasium.Env`) and train the Multi-Discrete PPO agent (`train_rl.py`).
     
4. **Phase 4 — Ablation Studies & Documentation (Week 6):**
   * Run ablation tests: *(a) AI without Traffic Predictor*, *(b) AI without Cell-DTX/DRX control*, and *(c) Full Joint AI Scheduler*.
   * Generate final plots and publish clean documentation in `README.md`.

---

## 10. Installation

Requires Python 3.10 or newer (tested with Python 3.12 on macOS).

```bash
git clone https://github.com/rajibdash/AI-PUSCH-CG-DRX-Avoid-Reource-Waste.git
cd AI-PUSCH-CG-DRX-Avoid-Reource-Waste
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 11. Usage

Run every command from the repository root. Results go to `results/`, which git ignores.

### 11.1 Commands

| Task | Command |
| :--- | :--- |
| Compare the baselines (no training) | `python scripts/train_ppo.py --traffic xr --skip-ppo` |
| Train and benchmark PPO | `python scripts/train_ppo.py --traffic xr --timesteps 150000` |
| Same, with the traffic predictor in the loop | `python scripts/train_ppo.py --traffic xr --train-predictor --predictor-arch gru` |
| Multi-UE cell: baselines and PPO | `python scripts/train_multi_ue.py` |
| Train and score only the predictor | `python scripts/train_predictor.py --traffic iiot --arch tcn` |
| Benchmark baselines and draw all figures | `python scripts/evaluate.py --traffic xr` |
| Same, including a trained agent | `python scripts/evaluate.py --traffic xr --model-dir results/xr` |
| Redraw the figures of a benchmark | `python -m src.visualization.plotting --results results/xr/benchmark_results.json` |
| Draw the multi-UE figures | `python -m src.visualization.plot_multi_ue` |
| Follow training in TensorBoard | `tensorboard --logdir results` |

`--traffic` accepts `xr`, `iiot` or `mmpp`. `scripts/train_rl.py` is an alias of `train_ppo.py`. If an agent was trained with `--train-predictor`, also pass `--predictor results/<traffic>/traffic_predictor.pt` to `scripts/evaluate.py`.

### 11.2 Output Files

| File | Content |
| :--- | :--- |
| `results/<traffic>/benchmark_results.json` | KPIs of every policy, averaged over the evaluation episodes |
| `results/<traffic>/resolved_config.yaml` | Complete configuration of the run |
| `results/<traffic>/ppo_agent.zip`, `vec_normalize.pkl` | Trained agent and its observation normalizer (both are needed) |
| `results/<traffic>/best_model/` | Agent with the best intermediate evaluation |
| `results/<traffic>/traffic_predictor.pt` | Predictor checkpoint |
| `results/<traffic>/evaluation/figures/` | CG waste breakdown, latency/energy trade-off, KPI dashboard, latency CDF, slot trace |
| `results/multi_ue/multi_ue_benchmark_results.json` | Cell-level KPIs with a per-UE breakdown |

---

## 12. Configuration

All scripts merge the files in `configs/`, then any files passed with `--config`, then the command-line options. Later values win. A misspelled key stops the run with an error.

| File | Sections |
| :--- | :--- |
| `env_default.yaml` | `simulation`, `channel`, `scheduler`, `power`, `reward_weights`, `multi_ue` |
| `traffic_xr.yaml`, `traffic_iiot.yaml`, `traffic_mmpp.yaml` | `traffic.<profile>` generator parameters |
| `train_ppo.yaml` | `predictor`, `ppo`, `ppo_multi_ue` |

To change parameters, write a small file with only the differences:

```yaml
# my_experiment.yaml
channel: {mean_sinr_db: 8.0}
traffic:
  iiot: {pdb_ms: 2.0}
simulation: {cell_drx_control: false}
```

```bash
python scripts/train_ppo.py --traffic iiot --config my_experiment.yaml
```

The three ablations of Phase 4 (section 9) map to these settings:

| Ablation | How to run |
| :--- | :--- |
| (a) AI without Traffic Predictor | Omit `--train-predictor` |
| (b) AI without Cell-DTX/DRX control | `simulation: {cell_dtx_control: false, cell_drx_control: false}` with `--train-predictor` |
| (c) Full Joint AI Scheduler | `--train-predictor` |

---

## 13. Environment Interface

One environment step is one slow-loop decision of 20 slots (10 ms). An episode is 2000 slots (1 s), or 100 decisions.

### 13.1 Single-UE Environment (`NRPuschCgDrxEnv`)

**Action:** `MultiDiscrete([6, 5, 5, 3, 5, 2, 2])`

| Index | Parameter | Values |
| :---: | :--- | :--- |
| 0 | CG period (slots) | 0 (CG off, DG only), 2, 4, 8, 16, 32 |
| 1 | CG PRBs | 4, 8, 16, 32, 64 |
| 2 | CG MCS index | 4, 10, 16, 22, 27 |
| 3 | CG repetitions | 1, 2, 4 |
| 4 | UE DRX cycle (slots) | 0 (always active), 8, 16, 32, 64 |
| 5 | Cell DTX (gNB transmitter) | 0 = always on, 1 = follows the UE DRX cycle |
| 6 | Cell DRX (gNB receiver) | 0 = always on, 1 = follows the UE DRX cycle |

**Observation:** 15 features scaled to [0, 1]

| Index | Feature | Index | Feature |
| :---: | :--- | :---: | :--- |
| 0 | Buffer occupancy | 8 | UE active ratio, last window |
| 1 | Head-of-line delay / delay budget | 9 | gNB transmitter active ratio, last window |
| 2 | Recent arrival volume (50 ms) | 10 | Recent HARQ NACK rate |
| 3 | Inter-arrival burstiness | 11 | Arrival probability, next slot |
| 4 | Instantaneous SINR | 12 | Arrival probability, next window |
| 5 | Average SINR | 13 | Expected arrival bytes, next window |
| 6 | CG idle ratio, last window | 14 | gNB receiver active ratio, last window |
| 7 | PRB waste ratio, last window | | |

Features 11–13 are estimated from the arrival history. With `--train-predictor` they come from the GRU/TCN model, where feature 12 is the highest per-slot probability in the horizon.

**Reward:** the weighted sum below, computed per window. The weights are in `reward_weights`.

| Term | Weight | Definition |
| :--- | ---: | :--- |
| Throughput | +1.0 | Delivered bytes / 4000 |
| Latency | −1.5 | Larger of mean and head-of-line delay / delay budget, capped at 2 |
| Drops | −5.0 | Dropped / finished packets |
| UE energy | −0.8 | Relative to continuous transmission at full power |
| gNB energy | −0.4 | Relative to a fully loaded active cell |
| CG idle | −0.6 | Empty CG occasions / slots |
| PRB waste | −0.7 | Wasted CG PRBs / carrier PRBs |
| Signaling | −0.15 | DCIs / slots |

### 13.2 Multi-UE Environment (`MultiUENRPuschEnv`)

The default fleet has six UEs on a 106-PRB carrier: two XR, two IIoT and two MMPP, with priorities 1.5, 2.0 and 0.8 and mean SINRs from 9 to 16 dB. If CG reservations exceed the carrier, higher-priority UEs are served first and the shortfall counts as a **PRB collision**.

* **Action:** five indices per UE (CG period, CG PRBs, repetitions, MCS offset, DRX profile), then one Cell DTX and one Cell DRX period for the cell. The MCS is link-adapted to the average SINR, then shifted by the offset.
* **Observation:** 14 features per UE plus 7 cell features: PRB load, collision ratio, gNB transmitter active ratio, mean buffer, maximum head-of-line delay, CG-reserved PRB share, and gNB receiver active ratio.
* **Scheduler procedures:** four options, enabled in `multi_ue.scheduler` for this cell and off in the single-UE scenarios (sections 15.1–15.3):

  | Option | Effect |
  | :--- | :--- |
  | `cg_align_to_arrivals` | Starts CG occasions in the slots in which packets of the UE usually arrive, estimated from the last 50 ms |
  | `cg_retx_by_dg` | Resends a failed CG block with a Dynamic Grant after one HARQ round trip instead of waiting for the next occasion |
  | `cg_sr_delay_slots` | Lets a UE with CG send an SR after 4 slots at the latest, so alarms do not wait for a long CG period |
  | `cell_dtx_backlog_hold` | Suspends Cell DTX for a UE until its queue is empty; costs one DCI |

* **Baselines (`src/baselines/multi_ue.py`):** priority-based DG only, static CG, static CG + DRX, and a traffic-aware heuristic.
* **PPO agent (`src/models/per_ue_ppo.py`):** every UE is an agent that receives its own share of the reward (`info["ue_rewards"]`; the shares add up to the cell reward), and one more agent selects the Cell DTX and Cell DRX periods. All agents share one network. With a single reward for the whole cell, PPO switched CG on or off for all UEs alike, whatever the reward weights.
* **Reward weights:** set in `multi_ue.reward_weights` (`configs/env_default.yaml`). `w_prb_waste` steers the grant size and `w_cg_idle` the willingness to use CG: in tests with higher waste costs PPO mostly gave up CG, and with lower ones it chose oversized grants.

### 13.3 Cell DTX and Cell DRX

The simulator schedules uplink data only (PUSCH); there is no PDSCH. The two Rel-18 cell patterns are controlled independently and act on different parts of the uplink procedure:

| | Cell DTX (gNB transmitter, downlink) | Cell DRX (gNB receiver, uplink) |
| :--- | :--- | :--- |
| Held back outside the active window | Dynamic Grants for new data | Scheduling Requests |
| Still allowed | Grants answering an SR, HARQ retransmission grants, CG (de)activation | CG occasions (see below), ongoing repetitions, PUSCH scheduled by a grant |
| KPI | `gnb_cell_dtx_sleep_ratio` | `gnb_cell_drx_sleep_ratio` |
| Ablation switch | `simulation.cell_dtx_control` | `simulation.cell_drx_control` |

By default the gNB wakes its receiver for every CG occasion. With `scheduler.cell_drx_align_to_cg: false`, UEs instead skip CG occasions outside the Cell DRX window. The rules follow the RAN2 working drafts of the Rel-18 MAC changes, not a clause-by-clause check of the final TS 38.321.

### 13.4 Minimal Example

```python
from src.env.nr_pusch_env import EnvConfig, NRPuschCgDrxEnv

env = NRPuschCgDrxEnv(EnvConfig(traffic_profile="xr"))
obs, _ = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["episode_summary"]["cg_idle_ratio"])
```

---

## 14. Implementation Status

### 14.1 Roadmap Status

| Item | Status |
| :--- | :--- |
| MAC/PHY/DRX simulator, traffic models, metrics (Phases 1–2) | Done |
| Four README baselines, plus four reference policies in `src/baselines/policies.py` | Done |
| GRU/TCN predictor and single-UE PPO agent (Phase 3) | Done |
| Multi-UE PPO agent | Done; uses CG for periodic IIoT traffic only (section 15) |
| Ablation runs (Phase 4) | Configurable (section 12), results not published |
| Pareto frontier over reward weights (section 7, plot 4) | Not automated: the figure compares policies at one weighting |
| SAC / DQN comparison agents (section 6.1) | Not implemented |

### 14.2 Differences Between the Design and the Code

Sections 1–7 describe the target design. The code currently differs in these points:

| Topic | Design | Code |
| :--- | :--- | :--- |
| CG periods | 1, 2, 5, 10 ms | 1, 2, 4, 8, 16 ms; the multi-UE cell adds 5 ms |
| DRX action | On-duration and inactivity timer chosen separately | One DRX cycle; on-duration is 25% of it (at most 8 slots), inactivity timer fixed at 4 slots |
| Light sleep | Short DRX cycle | One DRX cycle; sleep is light near the next on-duration or while the HARQ RTT timer runs |
| Reward | Section 4.3 formula | Section 13.1 table: adds throughput and drops, no P99 term |
| XR frame size | I-frames 4 KB, P-frames 800 B | Truncated normal: mean 1200 B, range 200–4000 B |
| IIoT | 2 ms budget, strictly periodic | 5 ms budget, plus rare 640 B alarms with a 3 ms budget |
| MMPP packet size | 200 B – 2 KB | Exponential, mean 512 B, clipped to 64–3000 B |
| Mixed cell | 8–16 UEs with eMBB background | Six UEs by default, no eMBB; set `multi_ue.ue_profiles` to change |
| Channel | TDL/CDL, multi-cell interference | Single cell, flat Rician/Rayleigh fading correlated over time |

### 14.3 Modeling Assumptions

* Latency percentiles cover delivered packets only. Packets that exceed their delay budget are dropped, so read latency together with the drop rate.
* The gNB always recognizes a skipped CG occasion. PUSCH DTX detection errors (missed detection, false alarm) and missed DCIs are not modeled.
* Each UE has one HARQ process, and a CG transport block is built from the queue at the start of its occasion.
* `power.gnb_tx_power_share` (0.8) splits the 135 W between the active and micro-sleep states into 108 W for the transmitter and 27 W for the receiver. This split is an assumption, not a 3GPP value.
* `cg_align_to_arrivals` uses the true arrival slots. A real gNB would estimate them from received data or get them from the core network (TSC assistance information).
* `cell_dtx_backlog_hold` simplifies the Rel-18 deactivation of Cell DTX by DCI: it applies to one UE instead of the whole cell.
* The UE monitors PDCCH according to its own C-DRX cycle; it saves no extra power while Cell DTX is non-active.
* The gNB draws 180 W while active, whatever the load. With a single low-rate UE, gNB energy per MB is therefore very high and dominates total energy.
* The `Queue-Threshold` baseline activates CG above 320 buffered bytes, so 128-byte IIoT packets alone never trigger it.

---

## 15. Benchmark Results

Measured with the default configuration and seed 42: 5 evaluation episodes of 1 s per policy, with the same traffic and fading for every policy. PPO ran for 150,000 timesteps per single-UE scenario and 32,768 for the multi-UE cell, without the traffic predictor. Reproduce with `python scripts/train_ppo.py --traffic <xr|iiot|mmpp>` and `python scripts/train_multi_ue.py`.

**Summary**

* **Single UE:** PPO has the best reward in all three scenarios and drops no packets (to the table's precision). It is not the best on every KPI: for XR, for example, Static-Aggressive-CG has about half the P99 latency, and several baselines use less gNB energy.
* **CG waste:** PPO reaches this in different ways. For XR it raises PRB utilization to 37%. For MMPP it turns CG off and relies on Dynamic Grants, so it has no CG waste at all. For IIoT 78% of its CG occasions are still empty.
* **Multi-UE:** PPO has the best reward (-27.9, against -52.9 for the best baseline; -25.5 against -52.4 with seed 7). It gives CG only to the periodic IIoT UEs, with a period of 10 slots that matches their traffic, and serves XR and bursty UEs with Dynamic Grants. Fewer than 1% of the CG occasions stay empty. Compared with PriorityDGOnly, deadline violations fall from 2.2% to 1.0%, gNB energy per MB by 36%, UE energy per MB by 11% and signaling (DCIs) by 15%, while P99 latency is slightly higher (8.8 instead of 8.0 ms). The grant size still depends on the training run: PRB utilization is 28% with seed 42 and 49% with seed 7.
* **Traffic predictor:** nearly perfect for periodic IIoT traffic, but barely better than a constant forecast for XR and MMPP.

These are results of one training seed and few episodes. Repeat them with several seeds before drawing firm conclusions.

"Cell DTX %" and "Cell DRX %" are the shares of slots in which the gNB transmitter and receiver sleep. "Viol. %" counts dropped and late packets. For the predictor, skill is 1 − Brier / constant-rate Brier: 0 is no better than the average arrival rate, 1 is perfect.

### 15.1 Scenario A: XR

| Policy | Reward | Mbps | P99 ms | Drop % | CG idle % | PRB util % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DG-Only+C-DRX | -68.6 | 0.567 | 8.15 | 0.3 | 0.0 | 0.0 | 43.5 | 0.0 | 0.0 | 1553 | 2548 |
| Static-Aggressive-CG | -90.2 | 0.570 | 4.15 | 0.0 | 92.1 | 5.3 | 62.6 | 0.0 | 0.0 | 1848 | 2646 |
| Static-Conservative-CG | -216.4 | 0.447 | 10.40 | 47.7 | 42.6 | 52.6 | 68.3 | 86.9 | 82.3 | 1483 | 1153 |
| Queue-Threshold | -84.8 | 0.560 | 9.39 | 2.0 | 67.2 | 30.4 | 47.7 | 73.5 | 63.6 | 1869 | 1205 |
| DG-Only | -108.6 | 0.535 | 10.05 | 8.4 | 0.0 | 0.0 | 32.4 | 72.0 | 72.0 | 1770 | 1245 |
| Static-CG-NoDRX | -71.6 | 0.570 | 5.39 | 0.0 | 83.4 | 11.5 | 0.0 | 0.0 | 0.0 | 2074 | 2562 |
| Static-CG+DRX | -65.9 | 0.561 | 9.76 | 2.3 | 66.6 | 23.0 | 61.8 | 74.9 | 68.6 | 1533 | 1166 |
| Heuristic-Adaptive | -69.2 | 0.567 | 9.36 | 0.7 | 77.7 | 12.5 | 58.9 | 73.4 | 60.5 | 1922 | 1221 |
| PPO | -57.2 | 0.568 | 8.50 | 0.0 | 34.6 | 37.4 | 44.8 | 64.3 | 0.1 | 1680 | 1563 |

### 15.2 Scenario B: IIoT

| Policy | Reward | Mbps | P99 ms | Drop % | CG idle % | PRB util % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DG-Only+C-DRX | -161.3 | 0.216 | 3.80 | 4.4 | 0.0 | 0.0 | 6.6 | 0.0 | 0.0 | 4902 | 6687 |
| Static-Aggressive-CG | -114.8 | 0.226 | 3.37 | 0.0 | 77.2 | 2.0 | 59.0 | 0.0 | 0.0 | 4598 | 6653 |
| Static-Conservative-CG | -350.5 | 0.116 | 5.20 | 46.9 | 0.6 | 18.7 | 57.7 | 87.2 | 82.6 | 7935 | 4456 |
| Queue-Threshold | -296.8 | 0.140 | 5.20 | 36.8 | 42.7 | 17.0 | 12.3 | 69.8 | 69.0 | 6968 | 4995 |
| DG-Only | -293.8 | 0.140 | 5.30 | 35.2 | 0.0 | 0.0 | 11.3 | 68.7 | 68.7 | 6939 | 5040 |
| Static-CG-NoDRX | -131.4 | 0.219 | 5.00 | 3.5 | 52.4 | 4.3 | 0.0 | 0.0 | 0.0 | 7204 | 6677 |
| Static-CG+DRX | -172.0 | 0.197 | 5.20 | 12.9 | 17.7 | 7.5 | 55.9 | 74.6 | 68.4 | 5461 | 3342 |
| Heuristic-Adaptive | -198.5 | 0.190 | 5.24 | 15.5 | 39.7 | 10.3 | 49.3 | 72.7 | 59.5 | 5058 | 3683 |
| PPO | -77.3 | 0.226 | 2.48 | 0.0 | 78.2 | 5.5 | 64.2 | 68.6 | 18.3 | 3249 | 3633 |

### 15.3 Scenario C: Bursty MMPP

| Policy | Reward | Mbps | P99 ms | Drop % | CG idle % | PRB util % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DG-Only+C-DRX | -33.6 | 0.873 | 6.85 | 0.0 | 0.0 | 0.0 | 45.4 | 0.0 | 0.0 | 1029 | 1659 |
| Static-Aggressive-CG | -74.9 | 0.873 | 4.08 | 0.0 | 84.3 | 7.6 | 61.7 | 0.0 | 0.0 | 1436 | 1729 |
| Static-Conservative-CG | -77.2 | 0.749 | 20.19 | 14.0 | 41.3 | 47.2 | 67.3 | 86.6 | 81.9 | 963 | 694 |
| Queue-Threshold | -33.8 | 0.873 | 14.48 | 0.2 | 59.9 | 36.0 | 49.9 | 73.6 | 66.1 | 1265 | 768 |
| DG-Only | -37.9 | 0.873 | 14.89 | 0.1 | 0.0 | 0.0 | 39.3 | 72.7 | 72.7 | 1093 | 757 |
| Static-CG-NoDRX | -50.9 | 0.873 | 7.09 | 0.0 | 75.8 | 13.5 | 0.0 | 0.0 | 0.0 | 1524 | 1675 |
| Static-CG+DRX | -28.2 | 0.873 | 13.15 | 0.0 | 62.8 | 23.3 | 63.1 | 74.8 | 68.6 | 1059 | 753 |
| Heuristic-Adaptive | -36.2 | 0.870 | 11.07 | 0.1 | 68.4 | 17.4 | 59.1 | 73.5 | 63.2 | 1291 | 785 |
| PPO | -21.2 | 0.873 | 8.98 | 0.0 | 0.0 | 0.0 | 49.4 | 72.0 | 0.0 | 1000 | 944 |

### 15.4 Scenario D: Six-UE Mixed Cell

| kpi/                          |          |
|    cg_idle_ratio              | 0.611    |
|    cg_occasions_idle          | 1.03e+03 |
|    cg_occasions_padding_bsr   | 0        |
|    cg_occasions_skipped       | 1.03e+03 |
|    cg_occasions_suppressed    | 0        |
|    cg_occasions_total         | 1.69e+03 |
|    cg_occasions_used          | 658      |
|    cg_prbs_utilized           | 5.67e+03 |
|    cg_prbs_wasted_idle        | 4.52e+04 |
|    cg_prbs_wasted_partial     | 7.96e+03 |
|    cg_prbs_wasted_rep         | 1.34e+04 |
|    deadline_violation_rate    | 0.141    |
|    delivered_bytes            | 4.03e+05 |
|    dg_fallback_ratio          | 0.458    |
|    dg_prbs_allocated          | 7.72e+03 |
|    effective_bits_per_prb     | 40.4     |
|    gnb_cell_drx_sleep_ratio   | 0.0984   |
|    gnb_cell_dtx_sleep_ratio   | 0.459    |
|    gnb_energy_mj              | 1.38e+05 |
|    gnb_energy_mj_per_mb       | 3.42e+05 |
|    goodput_mbps               | 3.23     |
|    harq_nack_rate             | 0.207    |
|    latency_mean_ms            | 4.91     |
|    latency_p50_ms             | 3.62     |
|    latency_p95_ms             | 13.4     |
|    latency_p999_ms            | 20.1     |
|    latency_p99_ms             | 17.9     |
|    mac_overhead_ratio         | 0.471    |
|    packet_drop_rate           | 0.12     |
|    packets_delivered          | 885      |
|    packets_dropped            | 121      |
|    pdcch_dci_count            | 904      |
|    pdcch_dci_per_sec          | 904      |
|    prb_collision_ratio        | 0.0388   |
|    prb_utilization_efficiency | 0.0666   |
|    prb_waste_ratio            | 0.933    |
|    slots                      | 2e+03    |
|    total_cg_prbs_allocated    | 7.22e+04 |
|    total_energy_mj_per_packet | 157      |
|    ue_energy_mj               | 962      |
|    ue_energy_mj_per_mb        | 2.39e+03 |
|    ue_sleep_ratio             | 0.231    |
|    ue_tx_ratio                | 0.142    |
|    waste_share_idle           | 0.679    |
|    waste_share_partial        | 0.12     |
|    waste_share_repetition     | 0.201    |
| rollout/                      |          |
|    ep_len_mean                | 100      |
|    ep_rew_mean                | -145     |
| time/                         |          |
|    fps                        | 1309     |
|    iterations                 | 1        |
|    time_elapsed               | 2        |
|    total_timesteps            | 3584     |
| kpi/                          |             |
|    cg_idle_ratio              | 0.597       |
|    cg_occasions_idle          | 1.03e+03    |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 1.03e+03    |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.72e+03    |
|    cg_occasions_used          | 694         |
|    cg_prbs_utilized           | 5.8e+03     |
|    cg_prbs_wasted_idle        | 4.49e+04    |
|    cg_prbs_wasted_partial     | 8.15e+03    |
|    cg_prbs_wasted_rep         | 1.46e+04    |
|    deadline_violation_rate    | 0.139       |
|    delivered_bytes            | 4.18e+05    |
|    dg_fallback_ratio          | 0.433       |
|    dg_prbs_allocated          | 6.98e+03    |
|    effective_bits_per_prb     | 41.6        |
|    gnb_cell_drx_sleep_ratio   | 0.0896      |
|    gnb_cell_dtx_sleep_ratio   | 0.485       |
|    gnb_energy_mj              | 1.35e+05    |
|    gnb_energy_mj_per_mb       | 3.25e+05    |
|    goodput_mbps               | 3.35        |
|    harq_nack_rate             | 0.203       |
|    latency_mean_ms            | 4.67        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 12.8        |
|    latency_p999_ms            | 20.8        |
|    latency_p99_ms             | 18.6        |
|    mac_overhead_ratio         | 0.464       |
|    packet_drop_rate           | 0.107       |
|    packets_delivered          | 916         |
|    packets_dropped            | 109         |
|    pdcch_dci_count            | 883         |
|    pdcch_dci_per_sec          | 883         |
|    prb_collision_ratio        | 0.0388      |
|    prb_utilization_efficiency | 0.071       |
|    prb_waste_ratio            | 0.929       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 7.34e+04    |
|    total_energy_mj_per_packet | 149         |
|    ue_energy_mj               | 966         |
|    ue_energy_mj_per_mb        | 2.32e+03    |
|    ue_sleep_ratio             | 0.236       |
|    ue_tx_ratio                | 0.147       |
|    waste_share_idle           | 0.663       |
|    waste_share_partial        | 0.121       |
|    waste_share_repetition     | 0.216       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -147        |
| time/                         |             |
|    fps                        | 1192        |
|    iterations                 | 2           |
|    time_elapsed               | 6           |
|    total_timesteps            | 7168        |
| train/                        |             |
|    approx_kl                  | 0.006463385 |
|    clip_fraction              | 0.0665      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.6       |
|    explained_variance         | -0.161      |
|    learning_rate              | 0.0003      |
|    loss                       | 0.298       |
|    n_updates                  | 5           |
|    policy_gradient_loss       | -0.0121     |
|    value_loss                 | 1.13        |
| kpi/                          |              |
|    cg_idle_ratio              | 0.584        |
|    cg_occasions_idle          | 951          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 951          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.63e+03     |
|    cg_occasions_used          | 677          |
|    cg_prbs_utilized           | 5.57e+03     |
|    cg_prbs_wasted_idle        | 4.02e+04     |
|    cg_prbs_wasted_partial     | 7.58e+03     |
|    cg_prbs_wasted_rep         | 1.29e+04     |
|    deadline_violation_rate    | 0.152        |
|    delivered_bytes            | 4.47e+05     |
|    dg_fallback_ratio          | 0.518        |
|    dg_prbs_allocated          | 9.11e+03     |
|    effective_bits_per_prb     | 47.5         |
|    gnb_cell_drx_sleep_ratio   | 0.101        |
|    gnb_cell_dtx_sleep_ratio   | 0.476        |
|    gnb_energy_mj              | 1.35e+05     |
|    gnb_energy_mj_per_mb       | 3.03e+05     |
|    goodput_mbps               | 3.58         |
|    harq_nack_rate             | 0.214        |
|    latency_mean_ms            | 5.38         |
|    latency_p50_ms             | 3.88         |
|    latency_p95_ms             | 16.9         |
|    latency_p999_ms            | 20.5         |
|    latency_p99_ms             | 19.7         |
|    mac_overhead_ratio         | 0.425        |
|    packet_drop_rate           | 0.127        |
|    packets_delivered          | 946          |
|    packets_dropped            | 138          |
|    pdcch_dci_count            | 927          |
|    pdcch_dci_per_sec          | 927          |
|    prb_collision_ratio        | 0.0392       |
|    prb_utilization_efficiency | 0.0718       |
|    prb_waste_ratio            | 0.928        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 6.62e+04     |
|    total_energy_mj_per_packet | 144          |
|    ue_energy_mj               | 963          |
|    ue_energy_mj_per_mb        | 2.16e+03     |
|    ue_sleep_ratio             | 0.229        |
|    ue_tx_ratio                | 0.145        |
|    waste_share_idle           | 0.662        |
|    waste_share_partial        | 0.125        |
|    waste_share_repetition     | 0.212        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -146         |
| time/                         |              |
|    fps                        | 1169         |
|    iterations                 | 3            |
|    time_elapsed               | 9            |
|    total_timesteps            | 10752        |
| train/                        |              |
|    approx_kl                  | 0.0075401915 |
|    clip_fraction              | 0.0932       |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10.6        |
|    explained_variance         | 0.141        |
|    learning_rate              | 0.0003       |
|    loss                       | 0.0899       |
|    n_updates                  | 10           |
|    policy_gradient_loss       | -0.013       |
|    value_loss                 | 0.385        |
| kpi/                          |             |
|    cg_idle_ratio              | 0.596       |
|    cg_occasions_idle          | 900         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 900         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.51e+03    |
|    cg_occasions_used          | 610         |
|    cg_prbs_utilized           | 5.2e+03     |
|    cg_prbs_wasted_idle        | 3.63e+04    |
|    cg_prbs_wasted_partial     | 6.55e+03    |
|    cg_prbs_wasted_rep         | 1.19e+04    |
|    deadline_violation_rate    | 0.137       |
|    delivered_bytes            | 4.18e+05    |
|    dg_fallback_ratio          | 0.518       |
|    dg_prbs_allocated          | 8.55e+03    |
|    effective_bits_per_prb     | 48.8        |
|    gnb_cell_drx_sleep_ratio   | 0.108       |
|    gnb_cell_dtx_sleep_ratio   | 0.451       |
|    gnb_energy_mj              | 1.37e+05    |
|    gnb_energy_mj_per_mb       | 3.3e+05     |
|    goodput_mbps               | 3.34        |
|    harq_nack_rate             | 0.193       |
|    latency_mean_ms            | 4.78        |
|    latency_p50_ms             | 3.63        |
|    latency_p95_ms             | 13.7        |
|    latency_p999_ms            | 20.5        |
|    latency_p99_ms             | 18.9        |
|    mac_overhead_ratio         | 0.415       |
|    packet_drop_rate           | 0.114       |
|    packets_delivered          | 911         |
|    packets_dropped            | 118         |
|    pdcch_dci_count            | 928         |
|    pdcch_dci_per_sec          | 928         |
|    prb_collision_ratio        | 0.0285      |
|    prb_utilization_efficiency | 0.074       |
|    prb_waste_ratio            | 0.926       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6e+04       |
|    total_energy_mj_per_packet | 152         |
|    ue_energy_mj               | 936         |
|    ue_energy_mj_per_mb        | 2.25e+03    |
|    ue_sleep_ratio             | 0.232       |
|    ue_tx_ratio                | 0.135       |
|    waste_share_idle           | 0.664       |
|    waste_share_partial        | 0.12        |
|    waste_share_repetition     | 0.217       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -142        |
| time/                         |             |
|    fps                        | 1160        |
|    iterations                 | 4           |
|    time_elapsed               | 12          |
|    total_timesteps            | 14336       |
| train/                        |             |
|    approx_kl                  | 0.007619019 |
|    clip_fraction              | 0.123       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.6       |
|    explained_variance         | 0.494       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.0139      |
|    n_updates                  | 15          |
|    policy_gradient_loss       | -0.0163     |
|    value_loss                 | 0.203       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.614       |
|    cg_occasions_idle          | 927         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 927         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.51e+03    |
|    cg_occasions_used          | 584         |
|    cg_prbs_utilized           | 4.83e+03    |
|    cg_prbs_wasted_idle        | 3.36e+04    |
|    cg_prbs_wasted_partial     | 5.77e+03    |
|    cg_prbs_wasted_rep         | 9.52e+03    |
|    deadline_violation_rate    | 0.133       |
|    delivered_bytes            | 4.04e+05    |
|    dg_fallback_ratio          | 0.538       |
|    dg_prbs_allocated          | 8.31e+03    |
|    effective_bits_per_prb     | 52.1        |
|    gnb_cell_drx_sleep_ratio   | 0.118       |
|    gnb_cell_dtx_sleep_ratio   | 0.474       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.31e+05    |
|    goodput_mbps               | 3.23        |
|    harq_nack_rate             | 0.187       |
|    latency_mean_ms            | 4.62        |
|    latency_p50_ms             | 3.62        |
|    latency_p95_ms             | 12.4        |
|    latency_p999_ms            | 19.9        |
|    latency_p99_ms             | 16.8        |
|    mac_overhead_ratio         | 0.386       |
|    packet_drop_rate           | 0.111       |
|    packets_delivered          | 863         |
|    packets_dropped            | 108         |
|    pdcch_dci_count            | 920         |
|    pdcch_dci_per_sec          | 920         |
|    prb_collision_ratio        | 0.0236      |
|    prb_utilization_efficiency | 0.0766      |
|    prb_waste_ratio            | 0.923       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.37e+04    |
|    total_energy_mj_per_packet | 156         |
|    ue_energy_mj               | 907         |
|    ue_energy_mj_per_mb        | 2.25e+03    |
|    ue_sleep_ratio             | 0.223       |
|    ue_tx_ratio                | 0.125       |
|    waste_share_idle           | 0.688       |
|    waste_share_partial        | 0.118       |
|    waste_share_repetition     | 0.195       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -140        |
| time/                         |             |
|    fps                        | 1161        |
|    iterations                 | 5           |
|    time_elapsed               | 15          |
|    total_timesteps            | 17920       |
| train/                        |             |
|    approx_kl                  | 0.008890011 |
|    clip_fraction              | 0.149       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.5       |
|    explained_variance         | 0.723       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.0152      |
|    n_updates                  | 20          |
|    policy_gradient_loss       | -0.0178     |
|    value_loss                 | 0.153       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.597       |
|    cg_occasions_idle          | 811         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 811         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.36e+03    |
|    cg_occasions_used          | 545         |
|    cg_prbs_utilized           | 4.5e+03     |
|    cg_prbs_wasted_idle        | 3e+04       |
|    cg_prbs_wasted_partial     | 5.55e+03    |
|    cg_prbs_wasted_rep         | 9.46e+03    |
|    deadline_violation_rate    | 0.129       |
|    delivered_bytes            | 4.15e+05    |
|    dg_fallback_ratio          | 0.557       |
|    dg_prbs_allocated          | 8.68e+03    |
|    effective_bits_per_prb     | 57.1        |
|    gnb_cell_drx_sleep_ratio   | 0.138       |
|    gnb_cell_dtx_sleep_ratio   | 0.49        |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 3.17e+05    |
|    goodput_mbps               | 3.32        |
|    harq_nack_rate             | 0.168       |
|    latency_mean_ms            | 4.46        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 11.8        |
|    latency_p999_ms            | 20.1        |
|    latency_p99_ms             | 18          |
|    mac_overhead_ratio         | 0.385       |
|    packet_drop_rate           | 0.105       |
|    packets_delivered          | 898         |
|    packets_dropped            | 105         |
|    pdcch_dci_count            | 902         |
|    pdcch_dci_per_sec          | 902         |
|    prb_collision_ratio        | 0.0128      |
|    prb_utilization_efficiency | 0.0794      |
|    prb_waste_ratio            | 0.921       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 4.95e+04    |
|    total_energy_mj_per_packet | 147         |
|    ue_energy_mj               | 900         |
|    ue_energy_mj_per_mb        | 2.18e+03    |
|    ue_sleep_ratio             | 0.23        |
|    ue_tx_ratio                | 0.121       |
|    waste_share_idle           | 0.665       |
|    waste_share_partial        | 0.124       |
|    waste_share_repetition     | 0.211       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -137        |
| time/                         |             |
|    fps                        | 1164        |
|    iterations                 | 6           |
|    time_elapsed               | 18          |
|    total_timesteps            | 21504       |
| train/                        |             |
|    approx_kl                  | 0.009733675 |
|    clip_fraction              | 0.136       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.5       |
|    explained_variance         | 0.853       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0165     |
|    n_updates                  | 25          |
|    policy_gradient_loss       | -0.0169     |
|    value_loss                 | 0.103       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.6         |
|    cg_occasions_idle          | 786         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 786         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.31e+03    |
|    cg_occasions_used          | 522         |
|    cg_prbs_utilized           | 4.01e+03    |
|    cg_prbs_wasted_idle        | 2.74e+04    |
|    cg_prbs_wasted_partial     | 4.95e+03    |
|    cg_prbs_wasted_rep         | 7.88e+03    |
|    deadline_violation_rate    | 0.14        |
|    delivered_bytes            | 4.11e+05    |
|    dg_fallback_ratio          | 0.6         |
|    dg_prbs_allocated          | 9.67e+03    |
|    effective_bits_per_prb     | 61.3        |
|    gnb_cell_drx_sleep_ratio   | 0.145       |
|    gnb_cell_dtx_sleep_ratio   | 0.456       |
|    gnb_energy_mj              | 1.34e+05    |
|    gnb_energy_mj_per_mb       | 3.27e+05    |
|    goodput_mbps               | 3.29        |
|    harq_nack_rate             | 0.189       |
|    latency_mean_ms            | 4.46        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 12.1        |
|    latency_p999_ms            | 19.7        |
|    latency_p99_ms             | 17.7        |
|    mac_overhead_ratio         | 0.355       |
|    packet_drop_rate           | 0.107       |
|    packets_delivered          | 900         |
|    packets_dropped            | 107         |
|    pdcch_dci_count            | 922         |
|    pdcch_dci_per_sec          | 922         |
|    prb_collision_ratio        | 0.016       |
|    prb_utilization_efficiency | 0.0793      |
|    prb_waste_ratio            | 0.921       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 4.42e+04    |
|    total_energy_mj_per_packet | 150         |
|    ue_energy_mj               | 890         |
|    ue_energy_mj_per_mb        | 2.18e+03    |
|    ue_sleep_ratio             | 0.224       |
|    ue_tx_ratio                | 0.117       |
|    waste_share_idle           | 0.681       |
|    waste_share_partial        | 0.123       |
|    waste_share_repetition     | 0.196       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -136        |
| time/                         |             |
|    fps                        | 1166        |
|    iterations                 | 7           |
|    time_elapsed               | 21          |
|    total_timesteps            | 25088       |
| train/                        |             |
|    approx_kl                  | 0.009383185 |
|    clip_fraction              | 0.182       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.4       |
|    explained_variance         | 0.864       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00921     |
|    n_updates                  | 30          |
|    policy_gradient_loss       | -0.0206     |
|    value_loss                 | 0.116       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.623       |
|    cg_occasions_idle          | 782         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 782         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.25e+03    |
|    cg_occasions_used          | 473         |
|    cg_prbs_utilized           | 3.78e+03    |
|    cg_prbs_wasted_idle        | 2.57e+04    |
|    cg_prbs_wasted_partial     | 4.15e+03    |
|    cg_prbs_wasted_rep         | 6.5e+03     |
|    deadline_violation_rate    | 0.143       |
|    delivered_bytes            | 3.91e+05    |
|    dg_fallback_ratio          | 0.625       |
|    dg_prbs_allocated          | 9.18e+03    |
|    effective_bits_per_prb     | 64.3        |
|    gnb_cell_drx_sleep_ratio   | 0.17        |
|    gnb_cell_dtx_sleep_ratio   | 0.446       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.41e+05    |
|    goodput_mbps               | 3.13        |
|    harq_nack_rate             | 0.162       |
|    latency_mean_ms            | 4.58        |
|    latency_p50_ms             | 3.44        |
|    latency_p95_ms             | 13.5        |
|    latency_p999_ms            | 20.5        |
|    latency_p99_ms             | 18.8        |
|    mac_overhead_ratio         | 0.325       |
|    packet_drop_rate           | 0.121       |
|    packets_delivered          | 852         |
|    packets_dropped            | 117         |
|    pdcch_dci_count            | 899         |
|    pdcch_dci_per_sec          | 899         |
|    prb_collision_ratio        | 0.00699     |
|    prb_utilization_efficiency | 0.081       |
|    prb_waste_ratio            | 0.919       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 4.02e+04    |
|    total_energy_mj_per_packet | 158         |
|    ue_energy_mj               | 868         |
|    ue_energy_mj_per_mb        | 2.22e+03    |
|    ue_sleep_ratio             | 0.221       |
|    ue_tx_ratio                | 0.108       |
|    waste_share_idle           | 0.708       |
|    waste_share_partial        | 0.115       |
|    waste_share_repetition     | 0.178       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -132        |
| time/                         |             |
|    fps                        | 1165        |
|    iterations                 | 8           |
|    time_elapsed               | 24          |
|    total_timesteps            | 28672       |
| train/                        |             |
|    approx_kl                  | 0.009354352 |
|    clip_fraction              | 0.144       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.3       |
|    explained_variance         | 0.869       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00282    |
|    n_updates                  | 35          |
|    policy_gradient_loss       | -0.0167     |
|    value_loss                 | 0.108       |
| kpi/                          |              |
|    cg_idle_ratio              | 0.607        |
|    cg_occasions_idle          | 718          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 718          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.19e+03     |
|    cg_occasions_used          | 467          |
|    cg_prbs_utilized           | 3.48e+03     |
|    cg_prbs_wasted_idle        | 2.12e+04     |
|    cg_prbs_wasted_partial     | 4.21e+03     |
|    cg_prbs_wasted_rep         | 5.24e+03     |
|    deadline_violation_rate    | 0.122        |
|    delivered_bytes            | 4.15e+05     |
|    dg_fallback_ratio          | 0.671        |
|    dg_prbs_allocated          | 9.81e+03     |
|    effective_bits_per_prb     | 75.6         |
|    gnb_cell_drx_sleep_ratio   | 0.183        |
|    gnb_cell_dtx_sleep_ratio   | 0.46         |
|    gnb_energy_mj              | 1.31e+05     |
|    gnb_energy_mj_per_mb       | 3.17e+05     |
|    goodput_mbps               | 3.32         |
|    harq_nack_rate             | 0.155        |
|    latency_mean_ms            | 4.34         |
|    latency_p50_ms             | 3.62         |
|    latency_p95_ms             | 11.8         |
|    latency_p999_ms            | 19.3         |
|    latency_p99_ms             | 15.7         |
|    mac_overhead_ratio         | 0.316        |
|    packet_drop_rate           | 0.0998       |
|    packets_delivered          | 896          |
|    packets_dropped            | 99           |
|    pdcch_dci_count            | 887          |
|    pdcch_dci_per_sec          | 887          |
|    prb_collision_ratio        | 0.00427      |
|    prb_utilization_efficiency | 0.0849       |
|    prb_waste_ratio            | 0.915        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 3.41e+04     |
|    total_energy_mj_per_packet | 147          |
|    ue_energy_mj               | 857          |
|    ue_energy_mj_per_mb        | 2.08e+03     |
|    ue_sleep_ratio             | 0.219        |
|    ue_tx_ratio                | 0.104        |
|    waste_share_idle           | 0.692        |
|    waste_share_partial        | 0.137        |
|    waste_share_repetition     | 0.171        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -130         |
| time/                         |              |
|    fps                        | 1167         |
|    iterations                 | 9            |
|    time_elapsed               | 27           |
|    total_timesteps            | 32256        |
| train/                        |              |
|    approx_kl                  | 0.0069383006 |
|    clip_fraction              | 0.0879       |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10.3        |
|    explained_variance         | 0.876        |
|    learning_rate              | 0.0003       |
|    loss                       | 0.00524      |
|    n_updates                  | 40           |
|    policy_gradient_loss       | -0.0122      |
|    value_loss                 | 0.109        |
| kpi/                          |             |
|    cg_idle_ratio              | 0.605       |
|    cg_occasions_idle          | 674         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 674         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.11e+03    |
|    cg_occasions_used          | 440         |
|    cg_prbs_utilized           | 3.47e+03    |
|    cg_prbs_wasted_idle        | 1.9e+04     |
|    cg_prbs_wasted_partial     | 3.35e+03    |
|    cg_prbs_wasted_rep         | 4.35e+03    |
|    deadline_violation_rate    | 0.129       |
|    delivered_bytes            | 4.7e+05     |
|    dg_fallback_ratio          | 0.722       |
|    dg_prbs_allocated          | 1.27e+04    |
|    effective_bits_per_prb     | 88.2        |
|    gnb_cell_drx_sleep_ratio   | 0.187       |
|    gnb_cell_dtx_sleep_ratio   | 0.422       |
|    gnb_energy_mj              | 1.35e+05    |
|    gnb_energy_mj_per_mb       | 2.89e+05    |
|    goodput_mbps               | 3.76        |
|    harq_nack_rate             | 0.139       |
|    latency_mean_ms            | 4.76        |
|    latency_p50_ms             | 3.62        |
|    latency_p95_ms             | 13.6        |
|    latency_p999_ms            | 20.4        |
|    latency_p99_ms             | 18.5        |
|    mac_overhead_ratio         | 0.246       |
|    packet_drop_rate           | 0.114       |
|    packets_delivered          | 998         |
|    packets_dropped            | 129         |
|    pdcch_dci_count            | 958         |
|    pdcch_dci_per_sec          | 958         |
|    prb_collision_ratio        | 0.00371     |
|    prb_utilization_efficiency | 0.0963      |
|    prb_waste_ratio            | 0.904       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 3.01e+04    |
|    total_energy_mj_per_packet | 136         |
|    ue_energy_mj               | 871         |
|    ue_energy_mj_per_mb        | 1.86e+03    |
|    ue_sleep_ratio             | 0.203       |
|    ue_tx_ratio                | 0.105       |
|    waste_share_idle           | 0.711       |
|    waste_share_partial        | 0.126       |
|    waste_share_repetition     | 0.163       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -128        |
| time/                         |             |
|    fps                        | 1160        |
|    iterations                 | 10          |
|    time_elapsed               | 30          |
|    total_timesteps            | 35840       |
| train/                        |             |
|    approx_kl                  | 0.010800299 |
|    clip_fraction              | 0.143       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.2       |
|    explained_variance         | 0.887       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0042     |
|    n_updates                  | 45          |
|    policy_gradient_loss       | -0.0153     |
|    value_loss                 | 0.107       |
| kpi/                          |              |
|    cg_idle_ratio              | 0.604        |
|    cg_occasions_idle          | 703          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 703          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.16e+03     |
|    cg_occasions_used          | 460          |
|    cg_prbs_utilized           | 3.47e+03     |
|    cg_prbs_wasted_idle        | 1.91e+04     |
|    cg_prbs_wasted_partial     | 3.43e+03     |
|    cg_prbs_wasted_rep         | 4.33e+03     |
|    deadline_violation_rate    | 0.129        |
|    delivered_bytes            | 4.15e+05     |
|    dg_fallback_ratio          | 0.684        |
|    dg_prbs_allocated          | 1.07e+04     |
|    effective_bits_per_prb     | 81.2         |
|    gnb_cell_drx_sleep_ratio   | 0.181        |
|    gnb_cell_dtx_sleep_ratio   | 0.449        |
|    gnb_energy_mj              | 1.32e+05     |
|    gnb_energy_mj_per_mb       | 3.18e+05     |
|    goodput_mbps               | 3.32         |
|    harq_nack_rate             | 0.15         |
|    latency_mean_ms            | 4.55         |
|    latency_p50_ms             | 3.5          |
|    latency_p95_ms             | 12.9         |
|    latency_p999_ms            | 19.9         |
|    latency_p99_ms             | 17.7         |
|    mac_overhead_ratio         | 0.266        |
|    packet_drop_rate           | 0.104        |
|    packets_delivered          | 883          |
|    packets_dropped            | 103          |
|    pdcch_dci_count            | 911          |
|    pdcch_dci_per_sec          | 911          |
|    prb_collision_ratio        | 0.00628      |
|    prb_utilization_efficiency | 0.0972       |
|    prb_waste_ratio            | 0.903        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 3.03e+04     |
|    total_energy_mj_per_packet | 150          |
|    ue_energy_mj               | 854          |
|    ue_energy_mj_per_mb        | 2.06e+03     |
|    ue_sleep_ratio             | 0.214        |
|    ue_tx_ratio                | 0.105        |
|    waste_share_idle           | 0.711        |
|    waste_share_partial        | 0.128        |
|    waste_share_repetition     | 0.161        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -125         |
| time/                         |              |
|    fps                        | 1155         |
|    iterations                 | 11           |
|    time_elapsed               | 34           |
|    total_timesteps            | 39424        |
| train/                        |              |
|    approx_kl                  | 0.0074969777 |
|    clip_fraction              | 0.101        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10.1        |
|    explained_variance         | 0.883        |
|    learning_rate              | 0.0003       |
|    loss                       | 0.0189       |
|    n_updates                  | 50           |
|    policy_gradient_loss       | -0.0126      |
|    value_loss                 | 0.108        |
| kpi/                          |             |
|    cg_idle_ratio              | 0.594       |
|    cg_occasions_idle          | 622         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 622         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.04e+03    |
|    cg_occasions_used          | 423         |
|    cg_prbs_utilized           | 3e+03       |
|    cg_prbs_wasted_idle        | 1.51e+04    |
|    cg_prbs_wasted_partial     | 3.07e+03    |
|    cg_prbs_wasted_rep         | 3.7e+03     |
|    deadline_violation_rate    | 0.137       |
|    delivered_bytes            | 4.1e+05     |
|    dg_fallback_ratio          | 0.722       |
|    dg_prbs_allocated          | 1.06e+04    |
|    effective_bits_per_prb     | 92.8        |
|    gnb_cell_drx_sleep_ratio   | 0.208       |
|    gnb_cell_dtx_sleep_ratio   | 0.443       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 3.22e+05    |
|    goodput_mbps               | 3.28        |
|    harq_nack_rate             | 0.15        |
|    latency_mean_ms            | 4.59        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 12.4        |
|    latency_p999_ms            | 20.3        |
|    latency_p99_ms             | 19.1        |
|    mac_overhead_ratio         | 0.258       |
|    packet_drop_rate           | 0.113       |
|    packets_delivered          | 875         |
|    packets_dropped            | 111         |
|    pdcch_dci_count            | 886         |
|    pdcch_dci_per_sec          | 886         |
|    prb_collision_ratio        | 0.0016      |
|    prb_utilization_efficiency | 0.103       |
|    prb_waste_ratio            | 0.897       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.49e+04    |
|    total_energy_mj_per_packet | 151         |
|    ue_energy_mj               | 837         |
|    ue_energy_mj_per_mb        | 2.05e+03    |
|    ue_sleep_ratio             | 0.221       |
|    ue_tx_ratio                | 0.0981      |
|    waste_share_idle           | 0.691       |
|    waste_share_partial        | 0.141       |
|    waste_share_repetition     | 0.169       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -124        |
| time/                         |             |
|    fps                        | 1121        |
|    iterations                 | 12          |
|    time_elapsed               | 38          |
|    total_timesteps            | 43008       |
| train/                        |             |
|    approx_kl                  | 0.010622315 |
|    clip_fraction              | 0.127       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10         |
|    explained_variance         | 0.893       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.000828    |
|    n_updates                  | 55          |
|    policy_gradient_loss       | -0.0137     |
|    value_loss                 | 0.0923      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.587       |
|    cg_occasions_idle          | 624         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 624         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.06e+03    |
|    cg_occasions_used          | 438         |
|    cg_prbs_utilized           | 3.27e+03    |
|    cg_prbs_wasted_idle        | 1.42e+04    |
|    cg_prbs_wasted_partial     | 2.87e+03    |
|    cg_prbs_wasted_rep         | 3.81e+03    |
|    deadline_violation_rate    | 0.124       |
|    delivered_bytes            | 4.17e+05    |
|    dg_fallback_ratio          | 0.708       |
|    dg_prbs_allocated          | 1.13e+04    |
|    effective_bits_per_prb     | 94.7        |
|    gnb_cell_drx_sleep_ratio   | 0.193       |
|    gnb_cell_dtx_sleep_ratio   | 0.453       |
|    gnb_energy_mj              | 1.3e+05     |
|    gnb_energy_mj_per_mb       | 3.12e+05    |
|    goodput_mbps               | 3.34        |
|    harq_nack_rate             | 0.136       |
|    latency_mean_ms            | 4.44        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 12.5        |
|    latency_p999_ms            | 20.4        |
|    latency_p99_ms             | 17.9        |
|    mac_overhead_ratio         | 0.241       |
|    packet_drop_rate           | 0.108       |
|    packets_delivered          | 883         |
|    packets_dropped            | 107         |
|    pdcch_dci_count            | 897         |
|    pdcch_dci_per_sec          | 897         |
|    prb_collision_ratio        | 0.00169     |
|    prb_utilization_efficiency | 0.111       |
|    prb_waste_ratio            | 0.889       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.42e+04    |
|    total_energy_mj_per_packet | 149         |
|    ue_energy_mj               | 849         |
|    ue_energy_mj_per_mb        | 2.04e+03    |
|    ue_sleep_ratio             | 0.213       |
|    ue_tx_ratio                | 0.101       |
|    waste_share_idle           | 0.681       |
|    waste_share_partial        | 0.137       |
|    waste_share_repetition     | 0.182       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -122        |
| time/                         |             |
|    fps                        | 1111        |
|    iterations                 | 13          |
|    time_elapsed               | 41          |
|    total_timesteps            | 46592       |
| train/                        |             |
|    approx_kl                  | 0.009223104 |
|    clip_fraction              | 0.12        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.93       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.000873    |
|    n_updates                  | 60          |
|    policy_gradient_loss       | -0.0134     |
|    value_loss                 | 0.0835      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.617        |
|    cg_occasions_idle          | 618          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 618          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1e+03        |
|    cg_occasions_used          | 384          |
|    cg_prbs_utilized           | 2.52e+03     |
|    cg_prbs_wasted_idle        | 1.35e+04     |
|    cg_prbs_wasted_partial     | 2.92e+03     |
|    cg_prbs_wasted_rep         | 2.57e+03     |
|    deadline_violation_rate    | 0.121        |
|    delivered_bytes            | 3.86e+05     |
|    dg_fallback_ratio          | 0.756        |
|    dg_prbs_allocated          | 1.06e+04     |
|    effective_bits_per_prb     | 96.1         |
|    gnb_cell_drx_sleep_ratio   | 0.205        |
|    gnb_cell_dtx_sleep_ratio   | 0.46         |
|    gnb_energy_mj              | 1.29e+05     |
|    gnb_energy_mj_per_mb       | 3.4e+05      |
|    goodput_mbps               | 3.09         |
|    harq_nack_rate             | 0.137        |
|    latency_mean_ms            | 4.29         |
|    latency_p50_ms             | 3.5          |
|    latency_p95_ms             | 11.6         |
|    latency_p999_ms            | 19           |
|    latency_p99_ms             | 16.9         |
|    mac_overhead_ratio         | 0.249        |
|    packet_drop_rate           | 0.0995       |
|    packets_delivered          | 849          |
|    packets_dropped            | 94.8         |
|    pdcch_dci_count            | 861          |
|    pdcch_dci_per_sec          | 861          |
|    prb_collision_ratio        | 0.00105      |
|    prb_utilization_efficiency | 0.101        |
|    prb_waste_ratio            | 0.899        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 2.15e+04     |
|    total_energy_mj_per_packet | 154          |
|    ue_energy_mj               | 828          |
|    ue_energy_mj_per_mb        | 2.17e+03     |
|    ue_sleep_ratio             | 0.202        |
|    ue_tx_ratio                | 0.089        |
|    waste_share_idle           | 0.712        |
|    waste_share_partial        | 0.154        |
|    waste_share_repetition     | 0.134        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -120         |
| time/                         |              |
|    fps                        | 1104         |
|    iterations                 | 14           |
|    time_elapsed               | 45           |
|    total_timesteps            | 50176        |
| train/                        |              |
|    approx_kl                  | 0.0092027355 |
|    clip_fraction              | 0.122        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -9.83        |
|    explained_variance         | 0.897        |
|    learning_rate              | 0.0003       |
|    loss                       | 0.00782      |
|    n_updates                  | 65           |
|    policy_gradient_loss       | -0.0125      |
|    value_loss                 | 0.0912       |
| kpi/                          |              |
|    cg_idle_ratio              | 0.605        |
|    cg_occasions_idle          | 593          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 593          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 981          |
|    cg_occasions_used          | 388          |
|    cg_prbs_utilized           | 2.57e+03     |
|    cg_prbs_wasted_idle        | 1.26e+04     |
|    cg_prbs_wasted_partial     | 2.63e+03     |
|    cg_prbs_wasted_rep         | 2.87e+03     |
|    deadline_violation_rate    | 0.109        |
|    delivered_bytes            | 4.12e+05     |
|    dg_fallback_ratio          | 0.771        |
|    dg_prbs_allocated          | 1.08e+04     |
|    effective_bits_per_prb     | 105          |
|    gnb_cell_drx_sleep_ratio   | 0.189        |
|    gnb_cell_dtx_sleep_ratio   | 0.415        |
|    gnb_energy_mj              | 1.34e+05     |
|    gnb_energy_mj_per_mb       | 3.28e+05     |
|    goodput_mbps               | 3.29         |
|    harq_nack_rate             | 0.13         |
|    latency_mean_ms            | 4.23         |
|    latency_p50_ms             | 3.31         |
|    latency_p95_ms             | 11.1         |
|    latency_p999_ms            | 18.6         |
|    latency_p99_ms             | 16.2         |
|    mac_overhead_ratio         | 0.228        |
|    packet_drop_rate           | 0.0991       |
|    packets_delivered          | 886          |
|    packets_dropped            | 97.9         |
|    pdcch_dci_count            | 865          |
|    pdcch_dci_per_sec          | 865          |
|    prb_collision_ratio        | 0.00277      |
|    prb_utilization_efficiency | 0.103        |
|    prb_waste_ratio            | 0.897        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 2.07e+04     |
|    total_energy_mj_per_packet | 153          |
|    ue_energy_mj               | 829          |
|    ue_energy_mj_per_mb        | 2.02e+03     |
|    ue_sleep_ratio             | 0.206        |
|    ue_tx_ratio                | 0.0915       |
|    waste_share_idle           | 0.697        |
|    waste_share_partial        | 0.145        |
|    waste_share_repetition     | 0.158        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -117         |
| time/                         |              |
|    fps                        | 1100         |
|    iterations                 | 15           |
|    time_elapsed               | 48           |
|    total_timesteps            | 53760        |
| train/                        |              |
|    approx_kl                  | 0.0072874078 |
|    clip_fraction              | 0.0944       |
|    clip_range                 | 0.2          |
|    entropy_loss               | -9.74        |
|    explained_variance         | 0.909        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.02        |
|    n_updates                  | 70           |
|    policy_gradient_loss       | -0.0102      |
|    value_loss                 | 0.0743       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.592       |
|    cg_occasions_idle          | 612         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 612         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.03e+03    |
|    cg_occasions_used          | 421         |
|    cg_prbs_utilized           | 2.74e+03    |
|    cg_prbs_wasted_idle        | 1.24e+04    |
|    cg_prbs_wasted_partial     | 2.81e+03    |
|    cg_prbs_wasted_rep         | 2.21e+03    |
|    deadline_violation_rate    | 0.106       |
|    delivered_bytes            | 4.16e+05    |
|    dg_fallback_ratio          | 0.775       |
|    dg_prbs_allocated          | 1.21e+04    |
|    effective_bits_per_prb     | 104         |
|    gnb_cell_drx_sleep_ratio   | 0.184       |
|    gnb_cell_dtx_sleep_ratio   | 0.425       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.2e+05     |
|    goodput_mbps               | 3.33        |
|    harq_nack_rate             | 0.141       |
|    latency_mean_ms            | 4.29        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 11.6        |
|    latency_p999_ms            | 18.2        |
|    latency_p99_ms             | 15.9        |
|    mac_overhead_ratio         | 0.224       |
|    packet_drop_rate           | 0.0933      |
|    packets_delivered          | 918         |
|    packets_dropped            | 94.5        |
|    pdcch_dci_count            | 888         |
|    pdcch_dci_per_sec          | 888         |
|    prb_collision_ratio        | 3.14e-05    |
|    prb_utilization_efficiency | 0.111       |
|    prb_waste_ratio            | 0.889       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.02e+04    |
|    total_energy_mj_per_packet | 146         |
|    ue_energy_mj               | 835         |
|    ue_energy_mj_per_mb        | 2.01e+03    |
|    ue_sleep_ratio             | 0.205       |
|    ue_tx_ratio                | 0.0933      |
|    waste_share_idle           | 0.714       |
|    waste_share_partial        | 0.161       |
|    waste_share_repetition     | 0.125       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -116        |
| time/                         |             |
|    fps                        | 1089        |
|    iterations                 | 16          |
|    time_elapsed               | 52          |
|    total_timesteps            | 57344       |
| train/                        |             |
|    approx_kl                  | 0.010001158 |
|    clip_fraction              | 0.103       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.69       |
|    explained_variance         | 0.904       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0204     |
|    n_updates                  | 75          |
|    policy_gradient_loss       | -0.0114     |
|    value_loss                 | 0.0755      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.583       |
|    cg_occasions_idle          | 594         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 594         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.02e+03    |
|    cg_occasions_used          | 424         |
|    cg_prbs_utilized           | 2.9e+03     |
|    cg_prbs_wasted_idle        | 1.18e+04    |
|    cg_prbs_wasted_partial     | 2.49e+03    |
|    cg_prbs_wasted_rep         | 2.45e+03    |
|    deadline_violation_rate    | 0.0957      |
|    delivered_bytes            | 4.61e+05    |
|    dg_fallback_ratio          | 0.774       |
|    dg_prbs_allocated          | 1.36e+04    |
|    effective_bits_per_prb     | 111         |
|    gnb_cell_drx_sleep_ratio   | 0.154       |
|    gnb_cell_dtx_sleep_ratio   | 0.417       |
|    gnb_energy_mj              | 1.35e+05    |
|    gnb_energy_mj_per_mb       | 2.93e+05    |
|    goodput_mbps               | 3.68        |
|    harq_nack_rate             | 0.135       |
|    latency_mean_ms            | 4.43        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 12.6        |
|    latency_p999_ms            | 20.1        |
|    latency_p99_ms             | 17.6        |
|    mac_overhead_ratio         | 0.185       |
|    packet_drop_rate           | 0.0795      |
|    packets_delivered          | 986         |
|    packets_dropped            | 85.2        |
|    pdcch_dci_count            | 923         |
|    pdcch_dci_per_sec          | 923         |
|    prb_collision_ratio        | 0.000112    |
|    prb_utilization_efficiency | 0.129       |
|    prb_waste_ratio            | 0.871       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.96e+04    |
|    total_energy_mj_per_packet | 138         |
|    ue_energy_mj               | 842         |
|    ue_energy_mj_per_mb        | 1.83e+03    |
|    ue_sleep_ratio             | 0.213       |
|    ue_tx_ratio                | 0.0984      |
|    waste_share_idle           | 0.705       |
|    waste_share_partial        | 0.15        |
|    waste_share_repetition     | 0.145       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -115        |
| time/                         |             |
|    fps                        | 1092        |
|    iterations                 | 17          |
|    time_elapsed               | 55          |
|    total_timesteps            | 60928       |
| train/                        |             |
|    approx_kl                  | 0.008276787 |
|    clip_fraction              | 0.11        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.61       |
|    explained_variance         | 0.898       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0152     |
|    n_updates                  | 80          |
|    policy_gradient_loss       | -0.0109     |
|    value_loss                 | 0.0754      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.602       |
|    cg_occasions_idle          | 572         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 572         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 951         |
|    cg_occasions_used          | 379         |
|    cg_prbs_utilized           | 2.3e+03     |
|    cg_prbs_wasted_idle        | 1.1e+04     |
|    cg_prbs_wasted_partial     | 2.3e+03     |
|    cg_prbs_wasted_rep         | 2.03e+03    |
|    deadline_violation_rate    | 0.0923      |
|    delivered_bytes            | 4.18e+05    |
|    dg_fallback_ratio          | 0.803       |
|    dg_prbs_allocated          | 1.16e+04    |
|    effective_bits_per_prb     | 114         |
|    gnb_cell_drx_sleep_ratio   | 0.154       |
|    gnb_cell_dtx_sleep_ratio   | 0.45        |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 3.18e+05    |
|    goodput_mbps               | 3.34        |
|    harq_nack_rate             | 0.126       |
|    latency_mean_ms            | 4.3         |
|    latency_p50_ms             | 3.31        |
|    latency_p95_ms             | 12.5        |
|    latency_p999_ms            | 20.1        |
|    latency_p99_ms             | 18          |
|    mac_overhead_ratio         | 0.193       |
|    packet_drop_rate           | 0.0822      |
|    packets_delivered          | 907         |
|    packets_dropped            | 80.8        |
|    pdcch_dci_count            | 856         |
|    pdcch_dci_per_sec          | 856         |
|    prb_collision_ratio        | 0.00107     |
|    prb_utilization_efficiency | 0.112       |
|    prb_waste_ratio            | 0.888       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.76e+04    |
|    total_energy_mj_per_packet | 146         |
|    ue_energy_mj               | 821         |
|    ue_energy_mj_per_mb        | 1.99e+03    |
|    ue_sleep_ratio             | 0.208       |
|    ue_tx_ratio                | 0.0894      |
|    waste_share_idle           | 0.717       |
|    waste_share_partial        | 0.15        |
|    waste_share_repetition     | 0.133       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -112        |
| time/                         |             |
|    fps                        | 1093        |
|    iterations                 | 18          |
|    time_elapsed               | 59          |
|    total_timesteps            | 64512       |
| train/                        |             |
|    approx_kl                  | 0.008495232 |
|    clip_fraction              | 0.101       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.51       |
|    explained_variance         | 0.909       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0153     |
|    n_updates                  | 85          |
|    policy_gradient_loss       | -0.01       |
|    value_loss                 | 0.0628      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.613       |
|    cg_occasions_idle          | 591         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 591         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 964         |
|    cg_occasions_used          | 373         |
|    cg_prbs_utilized           | 2.17e+03    |
|    cg_prbs_wasted_idle        | 1.12e+04    |
|    cg_prbs_wasted_partial     | 2.4e+03     |
|    cg_prbs_wasted_rep         | 1.79e+03    |
|    deadline_violation_rate    | 0.0989      |
|    delivered_bytes            | 4.6e+05     |
|    dg_fallback_ratio          | 0.831       |
|    dg_prbs_allocated          | 1.38e+04    |
|    effective_bits_per_prb     | 118         |
|    gnb_cell_drx_sleep_ratio   | 0.115       |
|    gnb_cell_dtx_sleep_ratio   | 0.459       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 2.87e+05    |
|    goodput_mbps               | 3.68        |
|    harq_nack_rate             | 0.121       |
|    latency_mean_ms            | 4.56        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 12.8        |
|    latency_p999_ms            | 20.4        |
|    latency_p99_ms             | 18.8        |
|    mac_overhead_ratio         | 0.19        |
|    packet_drop_rate           | 0.0796      |
|    packets_delivered          | 983         |
|    packets_dropped            | 85          |
|    pdcch_dci_count            | 900         |
|    pdcch_dci_per_sec          | 900         |
|    prb_collision_ratio        | 0.000812    |
|    prb_utilization_efficiency | 0.106       |
|    prb_waste_ratio            | 0.894       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.76e+04    |
|    total_energy_mj_per_packet | 135         |
|    ue_energy_mj               | 832         |
|    ue_energy_mj_per_mb        | 1.82e+03    |
|    ue_sleep_ratio             | 0.207       |
|    ue_tx_ratio                | 0.092       |
|    waste_share_idle           | 0.727       |
|    waste_share_partial        | 0.157       |
|    waste_share_repetition     | 0.116       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -111        |
| time/                         |             |
|    fps                        | 1097        |
|    iterations                 | 19          |
|    time_elapsed               | 62          |
|    total_timesteps            | 68096       |
| train/                        |             |
|    approx_kl                  | 0.010932922 |
|    clip_fraction              | 0.109       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.41       |
|    explained_variance         | 0.901       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00389    |
|    n_updates                  | 90          |
|    policy_gradient_loss       | -0.0106     |
|    value_loss                 | 0.0677      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.578       |
|    cg_occasions_idle          | 538         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 538         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 929         |
|    cg_occasions_used          | 392         |
|    cg_prbs_utilized           | 2.25e+03    |
|    cg_prbs_wasted_idle        | 9.24e+03    |
|    cg_prbs_wasted_partial     | 2.36e+03    |
|    cg_prbs_wasted_rep         | 1.44e+03    |
|    deadline_violation_rate    | 0.0891      |
|    delivered_bytes            | 4.35e+05    |
|    dg_fallback_ratio          | 0.822       |
|    dg_prbs_allocated          | 1.22e+04    |
|    effective_bits_per_prb     | 127         |
|    gnb_cell_drx_sleep_ratio   | 0.112       |
|    gnb_cell_dtx_sleep_ratio   | 0.451       |
|    gnb_energy_mj              | 1.32e+05    |
|    gnb_energy_mj_per_mb       | 3.03e+05    |
|    goodput_mbps               | 3.48        |
|    harq_nack_rate             | 0.125       |
|    latency_mean_ms            | 4.28        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 12.5        |
|    latency_p999_ms            | 19.8        |
|    latency_p99_ms             | 16.9        |
|    mac_overhead_ratio         | 0.189       |
|    packet_drop_rate           | 0.0739      |
|    packets_delivered          | 949         |
|    packets_dropped            | 75.5        |
|    pdcch_dci_count            | 848         |
|    pdcch_dci_per_sec          | 848         |
|    prb_collision_ratio        | 0.000279    |
|    prb_utilization_efficiency | 0.128       |
|    prb_waste_ratio            | 0.872       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.53e+04    |
|    total_energy_mj_per_packet | 140         |
|    ue_energy_mj               | 816         |
|    ue_energy_mj_per_mb        | 1.88e+03    |
|    ue_sleep_ratio             | 0.209       |
|    ue_tx_ratio                | 0.0882      |
|    waste_share_idle           | 0.709       |
|    waste_share_partial        | 0.181       |
|    waste_share_repetition     | 0.11        |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -109        |
| time/                         |             |
|    fps                        | 1099        |
|    iterations                 | 20          |
|    time_elapsed               | 65          |
|    total_timesteps            | 71680       |
| train/                        |             |
|    approx_kl                  | 0.007874219 |
|    clip_fraction              | 0.109       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.31       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0144     |
|    n_updates                  | 95          |
|    policy_gradient_loss       | -0.0109     |
|    value_loss                 | 0.0572      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.593       |
|    cg_occasions_idle          | 526         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 526         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 886         |
|    cg_occasions_used          | 360         |
|    cg_prbs_utilized           | 1.87e+03    |
|    cg_prbs_wasted_idle        | 9.3e+03     |
|    cg_prbs_wasted_partial     | 2.49e+03    |
|    cg_prbs_wasted_rep         | 1.33e+03    |
|    deadline_violation_rate    | 0.0831      |
|    delivered_bytes            | 4.17e+05    |
|    dg_fallback_ratio          | 0.842       |
|    dg_prbs_allocated          | 1.17e+04    |
|    effective_bits_per_prb     | 125         |
|    gnb_cell_drx_sleep_ratio   | 0.119       |
|    gnb_cell_dtx_sleep_ratio   | 0.457       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 3.15e+05    |
|    goodput_mbps               | 3.34        |
|    harq_nack_rate             | 0.114       |
|    latency_mean_ms            | 4.16        |
|    latency_p50_ms             | 3.12        |
|    latency_p95_ms             | 11.1        |
|    latency_p999_ms            | 20.3        |
|    latency_p99_ms             | 18.1        |
|    mac_overhead_ratio         | 0.206       |
|    packet_drop_rate           | 0.071       |
|    packets_delivered          | 909         |
|    packets_dropped            | 69          |
|    pdcch_dci_count            | 823         |
|    pdcch_dci_per_sec          | 823         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.105       |
|    prb_waste_ratio            | 0.895       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.5e+04     |
|    total_energy_mj_per_packet | 145         |
|    ue_energy_mj               | 808         |
|    ue_energy_mj_per_mb        | 1.94e+03    |
|    ue_sleep_ratio             | 0.208       |
|    ue_tx_ratio                | 0.0834      |
|    waste_share_idle           | 0.709       |
|    waste_share_partial        | 0.19        |
|    waste_share_repetition     | 0.101       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -106        |
| time/                         |             |
|    fps                        | 1103        |
|    iterations                 | 21          |
|    time_elapsed               | 68          |
|    total_timesteps            | 75264       |
| train/                        |             |
|    approx_kl                  | 0.008864263 |
|    clip_fraction              | 0.113       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.18       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0228     |
|    n_updates                  | 100         |
|    policy_gradient_loss       | -0.0103     |
|    value_loss                 | 0.0562      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.598       |
|    cg_occasions_idle          | 561         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 561         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 938         |
|    cg_occasions_used          | 377         |
|    cg_prbs_utilized           | 2.11e+03    |
|    cg_prbs_wasted_idle        | 9.46e+03    |
|    cg_prbs_wasted_partial     | 2.41e+03    |
|    cg_prbs_wasted_rep         | 1.44e+03    |
|    deadline_violation_rate    | 0.067       |
|    delivered_bytes            | 4.02e+05    |
|    dg_fallback_ratio          | 0.82        |
|    dg_prbs_allocated          | 1.16e+04    |
|    effective_bits_per_prb     | 119         |
|    gnb_cell_drx_sleep_ratio   | 0.0907      |
|    gnb_cell_dtx_sleep_ratio   | 0.442       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.34e+05    |
|    goodput_mbps               | 3.21        |
|    harq_nack_rate             | 0.123       |
|    latency_mean_ms            | 3.98        |
|    latency_p50_ms             | 3.19        |
|    latency_p95_ms             | 11          |
|    latency_p999_ms            | 19.2        |
|    latency_p99_ms             | 15.9        |
|    mac_overhead_ratio         | 0.209       |
|    packet_drop_rate           | 0.0515      |
|    packets_delivered          | 911         |
|    packets_dropped            | 49.4        |
|    pdcch_dci_count            | 822         |
|    pdcch_dci_per_sec          | 822         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.115       |
|    prb_waste_ratio            | 0.885       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.54e+04    |
|    total_energy_mj_per_packet | 148         |
|    ue_energy_mj               | 810         |
|    ue_energy_mj_per_mb        | 2.03e+03    |
|    ue_sleep_ratio             | 0.209       |
|    ue_tx_ratio                | 0.0859      |
|    waste_share_idle           | 0.711       |
|    waste_share_partial        | 0.181       |
|    waste_share_repetition     | 0.108       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -100        |
| time/                         |             |
|    fps                        | 1106        |
|    iterations                 | 22          |
|    time_elapsed               | 71          |
|    total_timesteps            | 78848       |
| train/                        |             |
|    approx_kl                  | 0.008859851 |
|    clip_fraction              | 0.126       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.1        |
|    explained_variance         | 0.904       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00701    |
|    n_updates                  | 105         |
|    policy_gradient_loss       | -0.0108     |
|    value_loss                 | 0.0522      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.607      |
|    cg_occasions_idle          | 547        |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 547        |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 902        |
|    cg_occasions_used          | 355        |
|    cg_prbs_utilized           | 1.83e+03   |
|    cg_prbs_wasted_idle        | 9.2e+03    |
|    cg_prbs_wasted_partial     | 2.25e+03   |
|    cg_prbs_wasted_rep         | 1.17e+03   |
|    deadline_violation_rate    | 0.0577     |
|    delivered_bytes            | 4.42e+05   |
|    dg_fallback_ratio          | 0.857      |
|    dg_prbs_allocated          | 1.26e+04   |
|    effective_bits_per_prb     | 131        |
|    gnb_cell_drx_sleep_ratio   | 0.088      |
|    gnb_cell_dtx_sleep_ratio   | 0.459      |
|    gnb_energy_mj              | 1.31e+05   |
|    gnb_energy_mj_per_mb       | 2.98e+05   |
|    goodput_mbps               | 3.54       |
|    harq_nack_rate             | 0.111      |
|    latency_mean_ms            | 3.94       |
|    latency_p50_ms             | 3.12       |
|    latency_p95_ms             | 10.9       |
|    latency_p999_ms            | 20         |
|    latency_p99_ms             | 17.5       |
|    mac_overhead_ratio         | 0.183      |
|    packet_drop_rate           | 0.0475     |
|    packets_delivered          | 978        |
|    packets_dropped            | 48.5       |
|    pdcch_dci_count            | 824        |
|    pdcch_dci_per_sec          | 824        |
|    prb_collision_ratio        | 0.000408   |
|    prb_utilization_efficiency | 0.109      |
|    prb_waste_ratio            | 0.891      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 1.45e+04   |
|    total_energy_mj_per_packet | 135        |
|    ue_energy_mj               | 809        |
|    ue_energy_mj_per_mb        | 1.83e+03   |
|    ue_sleep_ratio             | 0.21       |
|    ue_tx_ratio                | 0.0845     |
|    waste_share_idle           | 0.728      |
|    waste_share_partial        | 0.179      |
|    waste_share_repetition     | 0.0935     |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -97.5      |
| time/                         |            |
|    fps                        | 1107       |
|    iterations                 | 23         |
|    time_elapsed               | 74         |
|    total_timesteps            | 82432      |
| train/                        |            |
|    approx_kl                  | 0.00753354 |
|    clip_fraction              | 0.0847     |
|    clip_range                 | 0.2        |
|    entropy_loss               | -9         |
|    explained_variance         | 0.898      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0194    |
|    n_updates                  | 110        |
|    policy_gradient_loss       | -0.00996   |
|    value_loss                 | 0.049      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.604       |
|    cg_occasions_idle          | 552         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 552         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 914         |
|    cg_occasions_used          | 361         |
|    cg_prbs_utilized           | 1.73e+03    |
|    cg_prbs_wasted_idle        | 9.08e+03    |
|    cg_prbs_wasted_partial     | 2.39e+03    |
|    cg_prbs_wasted_rep         | 1.2e+03     |
|    deadline_violation_rate    | 0.0699      |
|    delivered_bytes            | 3.9e+05     |
|    dg_fallback_ratio          | 0.848       |
|    dg_prbs_allocated          | 1.16e+04    |
|    effective_bits_per_prb     | 120         |
|    gnb_cell_drx_sleep_ratio   | 0.0794      |
|    gnb_cell_dtx_sleep_ratio   | 0.449       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.41e+05    |
|    goodput_mbps               | 3.12        |
|    harq_nack_rate             | 0.127       |
|    latency_mean_ms            | 3.8         |
|    latency_p50_ms             | 3.25        |
|    latency_p95_ms             | 9.51        |
|    latency_p999_ms            | 20.2        |
|    latency_p99_ms             | 17.4        |
|    mac_overhead_ratio         | 0.214       |
|    packet_drop_rate           | 0.0593      |
|    packets_delivered          | 883         |
|    packets_dropped            | 55.8        |
|    pdcch_dci_count            | 784         |
|    pdcch_dci_per_sec          | 784         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.1         |
|    prb_waste_ratio            | 0.9         |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.44e+04    |
|    total_energy_mj_per_packet | 152         |
|    ue_energy_mj               | 799         |
|    ue_energy_mj_per_mb        | 2.05e+03    |
|    ue_sleep_ratio             | 0.215       |
|    ue_tx_ratio                | 0.0829      |
|    waste_share_idle           | 0.718       |
|    waste_share_partial        | 0.188       |
|    waste_share_repetition     | 0.0946      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -94.8       |
| time/                         |             |
|    fps                        | 1109        |
|    iterations                 | 24          |
|    time_elapsed               | 77          |
|    total_timesteps            | 86016       |
| train/                        |             |
|    approx_kl                  | 0.010704477 |
|    clip_fraction              | 0.0994      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.9        |
|    explained_variance         | 0.914       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.02       |
|    n_updates                  | 115         |
|    policy_gradient_loss       | -0.00815    |
|    value_loss                 | 0.0388      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.599       |
|    cg_occasions_idle          | 559         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 559         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 933         |
|    cg_occasions_used          | 374         |
|    cg_prbs_utilized           | 1.85e+03    |
|    cg_prbs_wasted_idle        | 8.25e+03    |
|    cg_prbs_wasted_partial     | 2.32e+03    |
|    cg_prbs_wasted_rep         | 972         |
|    deadline_violation_rate    | 0.0541      |
|    delivered_bytes            | 4.1e+05     |
|    dg_fallback_ratio          | 0.855       |
|    dg_prbs_allocated          | 1.25e+04    |
|    effective_bits_per_prb     | 127         |
|    gnb_cell_drx_sleep_ratio   | 0.0565      |
|    gnb_cell_dtx_sleep_ratio   | 0.454       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.25e+05    |
|    goodput_mbps               | 3.28        |
|    harq_nack_rate             | 0.123       |
|    latency_mean_ms            | 3.9         |
|    latency_p50_ms             | 3.06        |
|    latency_p95_ms             | 10.7        |
|    latency_p999_ms            | 19.1        |
|    latency_p99_ms             | 16.4        |
|    mac_overhead_ratio         | 0.196       |
|    packet_drop_rate           | 0.0447      |
|    packets_delivered          | 932         |
|    packets_dropped            | 43.8        |
|    pdcch_dci_count            | 809         |
|    pdcch_dci_per_sec          | 809         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.114       |
|    prb_waste_ratio            | 0.886       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.34e+04    |
|    total_energy_mj_per_packet | 144         |
|    ue_energy_mj               | 807         |
|    ue_energy_mj_per_mb        | 1.98e+03    |
|    ue_sleep_ratio             | 0.212       |
|    ue_tx_ratio                | 0.0846      |
|    waste_share_idle           | 0.715       |
|    waste_share_partial        | 0.202       |
|    waste_share_repetition     | 0.0832      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -89.8       |
| time/                         |             |
|    fps                        | 1109        |
|    iterations                 | 25          |
|    time_elapsed               | 80          |
|    total_timesteps            | 89600       |
| train/                        |             |
|    approx_kl                  | 0.009105512 |
|    clip_fraction              | 0.116       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.8        |
|    explained_variance         | 0.902       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.029      |
|    n_updates                  | 120         |
|    policy_gradient_loss       | -0.0111     |
|    value_loss                 | 0.0432      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.612       |
|    cg_occasions_idle          | 580         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 580         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 948         |
|    cg_occasions_used          | 368         |
|    cg_prbs_utilized           | 1.76e+03    |
|    cg_prbs_wasted_idle        | 8.11e+03    |
|    cg_prbs_wasted_partial     | 2.13e+03    |
|    cg_prbs_wasted_rep         | 932         |
|    deadline_violation_rate    | 0.0444      |
|    delivered_bytes            | 4.33e+05    |
|    dg_fallback_ratio          | 0.872       |
|    dg_prbs_allocated          | 1.35e+04    |
|    effective_bits_per_prb     | 132         |
|    gnb_cell_drx_sleep_ratio   | 0.0426      |
|    gnb_cell_dtx_sleep_ratio   | 0.456       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.08e+05    |
|    goodput_mbps               | 3.47        |
|    harq_nack_rate             | 0.106       |
|    latency_mean_ms            | 3.89        |
|    latency_p50_ms             | 3.12        |
|    latency_p95_ms             | 10.9        |
|    latency_p999_ms            | 19.4        |
|    latency_p99_ms             | 16.4        |
|    mac_overhead_ratio         | 0.194       |
|    packet_drop_rate           | 0.0365      |
|    packets_delivered          | 975         |
|    packets_dropped            | 36.8        |
|    pdcch_dci_count            | 807         |
|    pdcch_dci_per_sec          | 807         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.107       |
|    prb_waste_ratio            | 0.893       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.29e+04    |
|    total_energy_mj_per_packet | 138         |
|    ue_energy_mj               | 808         |
|    ue_energy_mj_per_mb        | 1.87e+03    |
|    ue_sleep_ratio             | 0.215       |
|    ue_tx_ratio                | 0.0844      |
|    waste_share_idle           | 0.727       |
|    waste_share_partial        | 0.192       |
|    waste_share_repetition     | 0.0817      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -87.2       |
| time/                         |             |
|    fps                        | 1111        |
|    iterations                 | 26          |
|    time_elapsed               | 83          |
|    total_timesteps            | 93184       |
| train/                        |             |
|    approx_kl                  | 0.009127965 |
|    clip_fraction              | 0.106       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.68       |
|    explained_variance         | 0.894       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0202     |
|    n_updates                  | 125         |
|    policy_gradient_loss       | -0.0117     |
|    value_loss                 | 0.0418      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.618       |
|    cg_occasions_idle          | 562         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 562         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 911         |
|    cg_occasions_used          | 349         |
|    cg_prbs_utilized           | 1.72e+03    |
|    cg_prbs_wasted_idle        | 7.85e+03    |
|    cg_prbs_wasted_partial     | 2.18e+03    |
|    cg_prbs_wasted_rep         | 757         |
|    deadline_violation_rate    | 0.0509      |
|    delivered_bytes            | 4.24e+05    |
|    dg_fallback_ratio          | 0.873       |
|    dg_prbs_allocated          | 1.23e+04    |
|    effective_bits_per_prb     | 138         |
|    gnb_cell_drx_sleep_ratio   | 0.0411      |
|    gnb_cell_dtx_sleep_ratio   | 0.443       |
|    gnb_energy_mj              | 1.34e+05    |
|    gnb_energy_mj_per_mb       | 3.17e+05    |
|    goodput_mbps               | 3.39        |
|    harq_nack_rate             | 0.105       |
|    latency_mean_ms            | 3.46        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 8.71        |
|    latency_p999_ms            | 19          |
|    latency_p99_ms             | 15.1        |
|    mac_overhead_ratio         | 0.188       |
|    packet_drop_rate           | 0.0382      |
|    packets_delivered          | 970         |
|    packets_dropped            | 38.8        |
|    pdcch_dci_count            | 783         |
|    pdcch_dci_per_sec          | 783         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.109       |
|    prb_waste_ratio            | 0.891       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.25e+04    |
|    total_energy_mj_per_packet | 139         |
|    ue_energy_mj               | 799         |
|    ue_energy_mj_per_mb        | 1.88e+03    |
|    ue_sleep_ratio             | 0.216       |
|    ue_tx_ratio                | 0.0804      |
|    waste_share_idle           | 0.729       |
|    waste_share_partial        | 0.201       |
|    waste_share_repetition     | 0.0694      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -84.9       |
| time/                         |             |
|    fps                        | 1113        |
|    iterations                 | 27          |
|    time_elapsed               | 86          |
|    total_timesteps            | 96768       |
| train/                        |             |
|    approx_kl                  | 0.010415239 |
|    clip_fraction              | 0.105       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.56       |
|    explained_variance         | 0.9         |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0259     |
|    n_updates                  | 130         |
|    policy_gradient_loss       | -0.0102     |
|    value_loss                 | 0.0394      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.604       |
|    cg_occasions_idle          | 542         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 542         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 898         |
|    cg_occasions_used          | 356         |
|    cg_prbs_utilized           | 1.64e+03    |
|    cg_prbs_wasted_idle        | 7.16e+03    |
|    cg_prbs_wasted_partial     | 2.2e+03     |
|    cg_prbs_wasted_rep         | 634         |
|    deadline_violation_rate    | 0.051       |
|    delivered_bytes            | 4.24e+05    |
|    dg_fallback_ratio          | 0.873       |
|    dg_prbs_allocated          | 1.25e+04    |
|    effective_bits_per_prb     | 140         |
|    gnb_cell_drx_sleep_ratio   | 0.0325      |
|    gnb_cell_dtx_sleep_ratio   | 0.45        |
|    gnb_energy_mj              | 1.34e+05    |
|    gnb_energy_mj_per_mb       | 3.15e+05    |
|    goodput_mbps               | 3.4         |
|    harq_nack_rate             | 0.124       |
|    latency_mean_ms            | 3.85        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 10.4        |
|    latency_p999_ms            | 19.5        |
|    latency_p99_ms             | 17.6        |
|    mac_overhead_ratio         | 0.193       |
|    packet_drop_rate           | 0.0411      |
|    packets_delivered          | 948         |
|    packets_dropped            | 40.5        |
|    pdcch_dci_count            | 794         |
|    pdcch_dci_per_sec          | 794         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.119       |
|    prb_waste_ratio            | 0.881       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.16e+04    |
|    total_energy_mj_per_packet | 142         |
|    ue_energy_mj               | 796         |
|    ue_energy_mj_per_mb        | 1.88e+03    |
|    ue_sleep_ratio             | 0.221       |
|    ue_tx_ratio                | 0.0811      |
|    waste_share_idle           | 0.716       |
|    waste_share_partial        | 0.22        |
|    waste_share_repetition     | 0.0632      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -82.6       |
| time/                         |             |
|    fps                        | 1116        |
|    iterations                 | 28          |
|    time_elapsed               | 89          |
|    total_timesteps            | 100352      |
| train/                        |             |
|    approx_kl                  | 0.009542711 |
|    clip_fraction              | 0.142       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.45       |
|    explained_variance         | 0.912       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0302     |
|    n_updates                  | 135         |
|    policy_gradient_loss       | -0.0116     |
|    value_loss                 | 0.0333      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.594       |
|    cg_occasions_idle          | 539         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 539         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 906         |
|    cg_occasions_used          | 367         |
|    cg_prbs_utilized           | 1.72e+03    |
|    cg_prbs_wasted_idle        | 6.92e+03    |
|    cg_prbs_wasted_partial     | 1.99e+03    |
|    cg_prbs_wasted_rep         | 707         |
|    deadline_violation_rate    | 0.0464      |
|    delivered_bytes            | 4.27e+05    |
|    dg_fallback_ratio          | 0.873       |
|    dg_prbs_allocated          | 1.28e+04    |
|    effective_bits_per_prb     | 142         |
|    gnb_cell_drx_sleep_ratio   | 0.0367      |
|    gnb_cell_dtx_sleep_ratio   | 0.469       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 3.1e+05     |
|    goodput_mbps               | 3.42        |
|    harq_nack_rate             | 0.112       |
|    latency_mean_ms            | 4.06        |
|    latency_p50_ms             | 3.12        |
|    latency_p95_ms             | 11.6        |
|    latency_p999_ms            | 19.8        |
|    latency_p99_ms             | 17.4        |
|    mac_overhead_ratio         | 0.174       |
|    packet_drop_rate           | 0.0389      |
|    packets_delivered          | 963         |
|    packets_dropped            | 39.8        |
|    pdcch_dci_count            | 771         |
|    pdcch_dci_per_sec          | 771         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.124       |
|    prb_waste_ratio            | 0.876       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.13e+04    |
|    total_energy_mj_per_packet | 138         |
|    ue_energy_mj               | 797         |
|    ue_energy_mj_per_mb        | 1.88e+03    |
|    ue_sleep_ratio             | 0.215       |
|    ue_tx_ratio                | 0.0819      |
|    waste_share_idle           | 0.718       |
|    waste_share_partial        | 0.209       |
|    waste_share_repetition     | 0.0733      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -78.4       |
| time/                         |             |
|    fps                        | 1118        |
|    iterations                 | 29          |
|    time_elapsed               | 92          |
|    total_timesteps            | 103936      |
| train/                        |             |
|    approx_kl                  | 0.008126581 |
|    clip_fraction              | 0.0927      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.36       |
|    explained_variance         | 0.918       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0186     |
|    n_updates                  | 140         |
|    policy_gradient_loss       | -0.00969    |
|    value_loss                 | 0.0309      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.601        |
|    cg_occasions_idle          | 528          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 528          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 880          |
|    cg_occasions_used          | 352          |
|    cg_prbs_utilized           | 1.58e+03     |
|    cg_prbs_wasted_idle        | 6.7e+03      |
|    cg_prbs_wasted_partial     | 2.11e+03     |
|    cg_prbs_wasted_rep         | 684          |
|    deadline_violation_rate    | 0.0358       |
|    delivered_bytes            | 4.26e+05     |
|    dg_fallback_ratio          | 0.892        |
|    dg_prbs_allocated          | 1.22e+04     |
|    effective_bits_per_prb     | 147          |
|    gnb_cell_drx_sleep_ratio   | 0.0526       |
|    gnb_cell_dtx_sleep_ratio   | 0.462        |
|    gnb_energy_mj              | 1.32e+05     |
|    gnb_energy_mj_per_mb       | 3.09e+05     |
|    goodput_mbps               | 3.41         |
|    harq_nack_rate             | 0.104        |
|    latency_mean_ms            | 3.75         |
|    latency_p50_ms             | 3            |
|    latency_p95_ms             | 10.9         |
|    latency_p999_ms            | 19.4         |
|    latency_p99_ms             | 16.8         |
|    mac_overhead_ratio         | 0.179        |
|    packet_drop_rate           | 0.0282       |
|    packets_delivered          | 958          |
|    packets_dropped            | 27.8         |
|    pdcch_dci_count            | 742          |
|    pdcch_dci_per_sec          | 742          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.114        |
|    prb_waste_ratio            | 0.886        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 1.11e+04     |
|    total_energy_mj_per_packet | 138          |
|    ue_energy_mj               | 794          |
|    ue_energy_mj_per_mb        | 1.87e+03     |
|    ue_sleep_ratio             | 0.214        |
|    ue_tx_ratio                | 0.0796       |
|    waste_share_idle           | 0.709        |
|    waste_share_partial        | 0.221        |
|    waste_share_repetition     | 0.07         |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -76.3        |
| time/                         |              |
|    fps                        | 1120         |
|    iterations                 | 30           |
|    time_elapsed               | 95           |
|    total_timesteps            | 107520       |
| train/                        |              |
|    approx_kl                  | 0.0128629105 |
|    clip_fraction              | 0.127        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -8.29        |
|    explained_variance         | 0.904        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.0269      |
|    n_updates                  | 145          |
|    policy_gradient_loss       | -0.0102      |
|    value_loss                 | 0.0355       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.609       |
|    cg_occasions_idle          | 508         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 508         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 835         |
|    cg_occasions_used          | 327         |
|    cg_prbs_utilized           | 1.46e+03    |
|    cg_prbs_wasted_idle        | 5.76e+03    |
|    cg_prbs_wasted_partial     | 1.7e+03     |
|    cg_prbs_wasted_rep         | 455         |
|    deadline_violation_rate    | 0.0462      |
|    delivered_bytes            | 4.74e+05    |
|    dg_fallback_ratio          | 0.904       |
|    dg_prbs_allocated          | 1.43e+04    |
|    effective_bits_per_prb     | 160         |
|    gnb_cell_drx_sleep_ratio   | 0.0307      |
|    gnb_cell_dtx_sleep_ratio   | 0.449       |
|    gnb_energy_mj              | 1.34e+05    |
|    gnb_energy_mj_per_mb       | 2.82e+05    |
|    goodput_mbps               | 3.79        |
|    harq_nack_rate             | 0.103       |
|    latency_mean_ms            | 3.9         |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 11.4        |
|    latency_p999_ms            | 19.5        |
|    latency_p99_ms             | 18.3        |
|    mac_overhead_ratio         | 0.139       |
|    packet_drop_rate           | 0.0384      |
|    packets_delivered          | 1.03e+03    |
|    packets_dropped            | 41.5        |
|    pdcch_dci_count            | 818         |
|    pdcch_dci_per_sec          | 818         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.132       |
|    prb_waste_ratio            | 0.868       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.38e+03    |
|    total_energy_mj_per_packet | 130         |
|    ue_energy_mj               | 809         |
|    ue_energy_mj_per_mb        | 1.71e+03    |
|    ue_sleep_ratio             | 0.202       |
|    ue_tx_ratio                | 0.0822      |
|    waste_share_idle           | 0.728       |
|    waste_share_partial        | 0.216       |
|    waste_share_repetition     | 0.056       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -74.3       |
| time/                         |             |
|    fps                        | 1122        |
|    iterations                 | 31          |
|    time_elapsed               | 98          |
|    total_timesteps            | 111104      |
| train/                        |             |
|    approx_kl                  | 0.009124304 |
|    clip_fraction              | 0.109       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.21       |
|    explained_variance         | 0.918       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.025      |
|    n_updates                  | 150         |
|    policy_gradient_loss       | -0.00907    |
|    value_loss                 | 0.0298      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.599       |
|    cg_occasions_idle          | 489         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 489         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 817         |
|    cg_occasions_used          | 328         |
|    cg_prbs_utilized           | 1.41e+03    |
|    cg_prbs_wasted_idle        | 5.86e+03    |
|    cg_prbs_wasted_partial     | 1.79e+03    |
|    cg_prbs_wasted_rep         | 487         |
|    deadline_violation_rate    | 0.0395      |
|    delivered_bytes            | 4.12e+05    |
|    dg_fallback_ratio          | 0.889       |
|    dg_prbs_allocated          | 1.3e+04     |
|    effective_bits_per_prb     | 147         |
|    gnb_cell_drx_sleep_ratio   | 0.0289      |
|    gnb_cell_dtx_sleep_ratio   | 0.452       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.24e+05    |
|    goodput_mbps               | 3.3         |
|    harq_nack_rate             | 0.11        |
|    latency_mean_ms            | 3.95        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 10.7        |
|    latency_p999_ms            | 20          |
|    latency_p99_ms             | 17.5        |
|    mac_overhead_ratio         | 0.165       |
|    packet_drop_rate           | 0.0336      |
|    packets_delivered          | 940         |
|    packets_dropped            | 32.5        |
|    pdcch_dci_count            | 782         |
|    pdcch_dci_per_sec          | 782         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.129       |
|    prb_waste_ratio            | 0.871       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.55e+03    |
|    total_energy_mj_per_packet | 143         |
|    ue_energy_mj               | 799         |
|    ue_energy_mj_per_mb        | 1.94e+03    |
|    ue_sleep_ratio             | 0.203       |
|    ue_tx_ratio                | 0.0805      |
|    waste_share_idle           | 0.722       |
|    waste_share_partial        | 0.219       |
|    waste_share_repetition     | 0.0589      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -72.3       |
| time/                         |             |
|    fps                        | 1117        |
|    iterations                 | 32          |
|    time_elapsed               | 102         |
|    total_timesteps            | 114688      |
| train/                        |             |
|    approx_kl                  | 0.009473053 |
|    clip_fraction              | 0.116       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.13       |
|    explained_variance         | 0.918       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0248     |
|    n_updates                  | 155         |
|    policy_gradient_loss       | -0.00946    |
|    value_loss                 | 0.0258      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.609       |
|    cg_occasions_idle          | 498         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 498         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 818         |
|    cg_occasions_used          | 320         |
|    cg_prbs_utilized           | 1.4e+03     |
|    cg_prbs_wasted_idle        | 5.7e+03     |
|    cg_prbs_wasted_partial     | 1.53e+03    |
|    cg_prbs_wasted_rep         | 444         |
|    deadline_violation_rate    | 0.0371      |
|    delivered_bytes            | 4.27e+05    |
|    dg_fallback_ratio          | 0.898       |
|    dg_prbs_allocated          | 1.26e+04    |
|    effective_bits_per_prb     | 158         |
|    gnb_cell_drx_sleep_ratio   | 0.0241      |
|    gnb_cell_dtx_sleep_ratio   | 0.434       |
|    gnb_energy_mj              | 1.35e+05    |
|    gnb_energy_mj_per_mb       | 3.18e+05    |
|    goodput_mbps               | 3.42        |
|    harq_nack_rate             | 0.0982      |
|    latency_mean_ms            | 3.8         |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 10.6        |
|    latency_p999_ms            | 19.5        |
|    latency_p99_ms             | 17.4        |
|    mac_overhead_ratio         | 0.14        |
|    packet_drop_rate           | 0.0291      |
|    packets_delivered          | 957         |
|    packets_dropped            | 29          |
|    pdcch_dci_count            | 767         |
|    pdcch_dci_per_sec          | 767         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.131       |
|    prb_waste_ratio            | 0.869       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.07e+03    |
|    total_energy_mj_per_packet | 142         |
|    ue_energy_mj               | 790         |
|    ue_energy_mj_per_mb        | 1.86e+03    |
|    ue_sleep_ratio             | 0.207       |
|    ue_tx_ratio                | 0.0781      |
|    waste_share_idle           | 0.742       |
|    waste_share_partial        | 0.201       |
|    waste_share_repetition     | 0.0575      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -68.9       |
| time/                         |             |
|    fps                        | 1106        |
|    iterations                 | 33          |
|    time_elapsed               | 106         |
|    total_timesteps            | 118272      |
| train/                        |             |
|    approx_kl                  | 0.008834562 |
|    clip_fraction              | 0.0948      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.03       |
|    explained_variance         | 0.917       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0183     |
|    n_updates                  | 160         |
|    policy_gradient_loss       | -0.00778    |
|    value_loss                 | 0.0271      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.601       |
|    cg_occasions_idle          | 497         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 497         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 826         |
|    cg_occasions_used          | 329         |
|    cg_prbs_utilized           | 1.42e+03    |
|    cg_prbs_wasted_idle        | 5.24e+03    |
|    cg_prbs_wasted_partial     | 1.4e+03     |
|    cg_prbs_wasted_rep         | 350         |
|    deadline_violation_rate    | 0.0361      |
|    delivered_bytes            | 4.27e+05    |
|    dg_fallback_ratio          | 0.903       |
|    dg_prbs_allocated          | 1.32e+04    |
|    effective_bits_per_prb     | 158         |
|    gnb_cell_drx_sleep_ratio   | 0.0249      |
|    gnb_cell_dtx_sleep_ratio   | 0.452       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.13e+05    |
|    goodput_mbps               | 3.41        |
|    harq_nack_rate             | 0.108       |
|    latency_mean_ms            | 4.06        |
|    latency_p50_ms             | 3.25        |
|    latency_p95_ms             | 11.1        |
|    latency_p999_ms            | 19.8        |
|    latency_p99_ms             | 16.8        |
|    mac_overhead_ratio         | 0.128       |
|    packet_drop_rate           | 0.029       |
|    packets_delivered          | 953         |
|    packets_dropped            | 28.8        |
|    pdcch_dci_count            | 771         |
|    pdcch_dci_per_sec          | 771         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.141       |
|    prb_waste_ratio            | 0.859       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 8.41e+03    |
|    total_energy_mj_per_packet | 141         |
|    ue_energy_mj               | 793         |
|    ue_energy_mj_per_mb        | 1.86e+03    |
|    ue_sleep_ratio             | 0.213       |
|    ue_tx_ratio                | 0.0793      |
|    waste_share_idle           | 0.749       |
|    waste_share_partial        | 0.201       |
|    waste_share_repetition     | 0.0501      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -67.3       |
| time/                         |             |
|    fps                        | 1105        |
|    iterations                 | 34          |
|    time_elapsed               | 110         |
|    total_timesteps            | 121856      |
| train/                        |             |
|    approx_kl                  | 0.008002999 |
|    clip_fraction              | 0.0909      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.97       |
|    explained_variance         | 0.915       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0234     |
|    n_updates                  | 165         |
|    policy_gradient_loss       | -0.00878    |
|    value_loss                 | 0.0286      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.604      |
|    cg_occasions_idle          | 531        |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 531        |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 879        |
|    cg_occasions_used          | 348        |
|    cg_prbs_utilized           | 1.5e+03    |
|    cg_prbs_wasted_idle        | 5.74e+03   |
|    cg_prbs_wasted_partial     | 1.53e+03   |
|    cg_prbs_wasted_rep         | 413        |
|    deadline_violation_rate    | 0.0301     |
|    delivered_bytes            | 4.38e+05   |
|    dg_fallback_ratio          | 0.9        |
|    dg_prbs_allocated          | 1.34e+04   |
|    effective_bits_per_prb     | 155        |
|    gnb_cell_drx_sleep_ratio   | 0.0225     |
|    gnb_cell_dtx_sleep_ratio   | 0.472      |
|    gnb_energy_mj              | 1.31e+05   |
|    gnb_energy_mj_per_mb       | 3e+05      |
|    goodput_mbps               | 3.5        |
|    harq_nack_rate             | 0.0979     |
|    latency_mean_ms            | 3.8        |
|    latency_p50_ms             | 3          |
|    latency_p95_ms             | 10.3       |
|    latency_p999_ms            | 18.8       |
|    latency_p99_ms             | 14.4       |
|    mac_overhead_ratio         | 0.133      |
|    packet_drop_rate           | 0.0259     |
|    packets_delivered          | 972        |
|    packets_dropped            | 25.8       |
|    pdcch_dci_count            | 765        |
|    pdcch_dci_per_sec          | 765        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.137      |
|    prb_waste_ratio            | 0.863      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 9.19e+03   |
|    total_energy_mj_per_packet | 136        |
|    ue_energy_mj               | 793        |
|    ue_energy_mj_per_mb        | 1.81e+03   |
|    ue_sleep_ratio             | 0.215      |
|    ue_tx_ratio                | 0.08       |
|    waste_share_idle           | 0.747      |
|    waste_share_partial        | 0.199      |
|    waste_share_repetition     | 0.0535     |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -65.7      |
| time/                         |            |
|    fps                        | 1104       |
|    iterations                 | 35         |
|    time_elapsed               | 113        |
|    total_timesteps            | 125440     |
| train/                        |            |
|    approx_kl                  | 0.01001325 |
|    clip_fraction              | 0.096      |
|    clip_range                 | 0.2        |
|    entropy_loss               | -7.89      |
|    explained_variance         | 0.928      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0215    |
|    n_updates                  | 170        |
|    policy_gradient_loss       | -0.00764   |
|    value_loss                 | 0.0237     |
| kpi/                          |              |
|    cg_idle_ratio              | 0.624        |
|    cg_occasions_idle          | 599          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 599          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 960          |
|    cg_occasions_used          | 361          |
|    cg_prbs_utilized           | 1.55e+03     |
|    cg_prbs_wasted_idle        | 5.79e+03     |
|    cg_prbs_wasted_partial     | 1.45e+03     |
|    cg_prbs_wasted_rep         | 283          |
|    deadline_violation_rate    | 0.0331       |
|    delivered_bytes            | 4.28e+05     |
|    dg_fallback_ratio          | 0.894        |
|    dg_prbs_allocated          | 1.27e+04     |
|    effective_bits_per_prb     | 157          |
|    gnb_cell_drx_sleep_ratio   | 0.0189       |
|    gnb_cell_dtx_sleep_ratio   | 0.488        |
|    gnb_energy_mj              | 1.29e+05     |
|    gnb_energy_mj_per_mb       | 3.04e+05     |
|    goodput_mbps               | 3.42         |
|    harq_nack_rate             | 0.0922       |
|    latency_mean_ms            | 3.71         |
|    latency_p50_ms             | 3            |
|    latency_p95_ms             | 10.4         |
|    latency_p999_ms            | 19.5         |
|    latency_p99_ms             | 16.2         |
|    mac_overhead_ratio         | 0.13         |
|    packet_drop_rate           | 0.0271       |
|    packets_delivered          | 964          |
|    packets_dropped            | 26.9         |
|    pdcch_dci_count            | 748          |
|    pdcch_dci_per_sec          | 748          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.144        |
|    prb_waste_ratio            | 0.856        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 9.06e+03     |
|    total_energy_mj_per_packet | 136          |
|    ue_energy_mj               | 782          |
|    ue_energy_mj_per_mb        | 1.84e+03     |
|    ue_sleep_ratio             | 0.22         |
|    ue_tx_ratio                | 0.0783       |
|    waste_share_idle           | 0.769        |
|    waste_share_partial        | 0.193        |
|    waste_share_repetition     | 0.0379       |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -62.6        |
| time/                         |              |
|    fps                        | 1104         |
|    iterations                 | 36           |
|    time_elapsed               | 116          |
|    total_timesteps            | 129024       |
| train/                        |              |
|    approx_kl                  | 0.0077189645 |
|    clip_fraction              | 0.089        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -7.85        |
|    explained_variance         | 0.908        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.0221      |
|    n_updates                  | 175          |
|    policy_gradient_loss       | -0.00819     |
|    value_loss                 | 0.0287       |
| kpi/                          |              |
|    cg_idle_ratio              | 0.61         |
|    cg_occasions_idle          | 594          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 594          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 972          |
|    cg_occasions_used          | 378          |
|    cg_prbs_utilized           | 1.55e+03     |
|    cg_prbs_wasted_idle        | 5.96e+03     |
|    cg_prbs_wasted_partial     | 1.72e+03     |
|    cg_prbs_wasted_rep         | 354          |
|    deadline_violation_rate    | 0.0326       |
|    delivered_bytes            | 4.45e+05     |
|    dg_fallback_ratio          | 0.895        |
|    dg_prbs_allocated          | 1.34e+04     |
|    effective_bits_per_prb     | 155          |
|    gnb_cell_drx_sleep_ratio   | 0.0095       |
|    gnb_cell_dtx_sleep_ratio   | 0.499        |
|    gnb_energy_mj              | 1.29e+05     |
|    gnb_energy_mj_per_mb       | 2.93e+05     |
|    goodput_mbps               | 3.56         |
|    harq_nack_rate             | 0.0971       |
|    latency_mean_ms            | 3.87         |
|    latency_p50_ms             | 3            |
|    latency_p95_ms             | 11.1         |
|    latency_p999_ms            | 19.7         |
|    latency_p99_ms             | 16.4         |
|    mac_overhead_ratio         | 0.146        |
|    packet_drop_rate           | 0.0249       |
|    packets_delivered          | 981          |
|    packets_dropped            | 24.8         |
|    pdcch_dci_count            | 740          |
|    pdcch_dci_per_sec          | 740          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.139        |
|    prb_waste_ratio            | 0.861        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 9.58e+03     |
|    total_energy_mj_per_packet | 133          |
|    ue_energy_mj               | 784          |
|    ue_energy_mj_per_mb        | 1.78e+03     |
|    ue_sleep_ratio             | 0.23         |
|    ue_tx_ratio                | 0.0792       |
|    waste_share_idle           | 0.742        |
|    waste_share_partial        | 0.215        |
|    waste_share_repetition     | 0.0425       |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -61.3        |
| time/                         |              |
|    fps                        | 1106         |
|    iterations                 | 37           |
|    time_elapsed               | 119          |
|    total_timesteps            | 132608       |
| train/                        |              |
|    approx_kl                  | 0.0082070315 |
|    clip_fraction              | 0.116        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -7.8         |
|    explained_variance         | 0.911        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.027       |
|    n_updates                  | 180          |
|    policy_gradient_loss       | -0.0115      |
|    value_loss                 | 0.0274       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.61        |
|    cg_occasions_idle          | 599         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 599         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 983         |
|    cg_occasions_used          | 384         |
|    cg_prbs_utilized           | 1.6e+03     |
|    cg_prbs_wasted_idle        | 5.98e+03    |
|    cg_prbs_wasted_partial     | 1.71e+03    |
|    cg_prbs_wasted_rep         | 273         |
|    deadline_violation_rate    | 0.0323      |
|    delivered_bytes            | 4.75e+05    |
|    dg_fallback_ratio          | 0.9         |
|    dg_prbs_allocated          | 1.38e+04    |
|    effective_bits_per_prb     | 163         |
|    gnb_cell_drx_sleep_ratio   | 0.0121      |
|    gnb_cell_dtx_sleep_ratio   | 0.481       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 2.75e+05    |
|    goodput_mbps               | 3.8         |
|    harq_nack_rate             | 0.109       |
|    latency_mean_ms            | 3.67        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 10.2        |
|    latency_p999_ms            | 19.7        |
|    latency_p99_ms             | 16.7        |
|    mac_overhead_ratio         | 0.14        |
|    packet_drop_rate           | 0.0267      |
|    packets_delivered          | 1.05e+03    |
|    packets_dropped            | 29.2        |
|    pdcch_dci_count            | 759         |
|    pdcch_dci_per_sec          | 759         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.14        |
|    prb_waste_ratio            | 0.86        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.56e+03    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 788         |
|    ue_energy_mj_per_mb        | 1.66e+03    |
|    ue_sleep_ratio             | 0.233       |
|    ue_tx_ratio                | 0.0811      |
|    waste_share_idle           | 0.751       |
|    waste_share_partial        | 0.215       |
|    waste_share_repetition     | 0.0342      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -59.9       |
| time/                         |             |
|    fps                        | 1108        |
|    iterations                 | 38          |
|    time_elapsed               | 122         |
|    total_timesteps            | 136192      |
| train/                        |             |
|    approx_kl                  | 0.009631899 |
|    clip_fraction              | 0.119       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.72       |
|    explained_variance         | 0.909       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0285     |
|    n_updates                  | 185         |
|    policy_gradient_loss       | -0.00989    |
|    value_loss                 | 0.0301      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.595       |
|    cg_occasions_idle          | 609         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 609         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.02e+03    |
|    cg_occasions_used          | 415         |
|    cg_prbs_utilized           | 1.73e+03    |
|    cg_prbs_wasted_idle        | 6e+03       |
|    cg_prbs_wasted_partial     | 1.86e+03    |
|    cg_prbs_wasted_rep         | 295         |
|    deadline_violation_rate    | 0.0273      |
|    delivered_bytes            | 4.64e+05    |
|    dg_fallback_ratio          | 0.893       |
|    dg_prbs_allocated          | 1.46e+04    |
|    effective_bits_per_prb     | 153         |
|    gnb_cell_drx_sleep_ratio   | 0.0126      |
|    gnb_cell_dtx_sleep_ratio   | 0.485       |
|    gnb_energy_mj              | 1.3e+05     |
|    gnb_energy_mj_per_mb       | 2.82e+05    |
|    goodput_mbps               | 3.72        |
|    harq_nack_rate             | 0.105       |
|    latency_mean_ms            | 3.81        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 10.6        |
|    latency_p999_ms            | 18.9        |
|    latency_p99_ms             | 17.2        |
|    mac_overhead_ratio         | 0.145       |
|    packet_drop_rate           | 0.0207      |
|    packets_delivered          | 1.02e+03    |
|    packets_dropped            | 21.8        |
|    pdcch_dci_count            | 744         |
|    pdcch_dci_per_sec          | 744         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.147       |
|    prb_waste_ratio            | 0.853       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.88e+03    |
|    total_energy_mj_per_packet | 128         |
|    ue_energy_mj               | 795         |
|    ue_energy_mj_per_mb        | 1.72e+03    |
|    ue_sleep_ratio             | 0.228       |
|    ue_tx_ratio                | 0.0826      |
|    waste_share_idle           | 0.736       |
|    waste_share_partial        | 0.228       |
|    waste_share_repetition     | 0.0359      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -58.6       |
| time/                         |             |
|    fps                        | 1110        |
|    iterations                 | 39          |
|    time_elapsed               | 125         |
|    total_timesteps            | 139776      |
| train/                        |             |
|    approx_kl                  | 0.009287111 |
|    clip_fraction              | 0.117       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.62       |
|    explained_variance         | 0.927       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0215     |
|    n_updates                  | 190         |
|    policy_gradient_loss       | -0.00936    |
|    value_loss                 | 0.0202      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.613       |
|    cg_occasions_idle          | 608         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 608         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 992         |
|    cg_occasions_used          | 384         |
|    cg_prbs_utilized           | 1.63e+03    |
|    cg_prbs_wasted_idle        | 6.03e+03    |
|    cg_prbs_wasted_partial     | 1.74e+03    |
|    cg_prbs_wasted_rep         | 288         |
|    deadline_violation_rate    | 0.0298      |
|    delivered_bytes            | 4.48e+05    |
|    dg_fallback_ratio          | 0.894       |
|    dg_prbs_allocated          | 1.32e+04    |
|    effective_bits_per_prb     | 157         |
|    gnb_cell_drx_sleep_ratio   | 0.0117      |
|    gnb_cell_dtx_sleep_ratio   | 0.508       |
|    gnb_energy_mj              | 1.28e+05    |
|    gnb_energy_mj_per_mb       | 2.86e+05    |
|    goodput_mbps               | 3.58        |
|    harq_nack_rate             | 0.101       |
|    latency_mean_ms            | 3.68        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 10.8        |
|    latency_p999_ms            | 19.3        |
|    latency_p99_ms             | 16.5        |
|    mac_overhead_ratio         | 0.145       |
|    packet_drop_rate           | 0.0234      |
|    packets_delivered          | 994         |
|    packets_dropped            | 23.8        |
|    pdcch_dci_count            | 726         |
|    pdcch_dci_per_sec          | 726         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.14        |
|    prb_waste_ratio            | 0.86        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.69e+03    |
|    total_energy_mj_per_packet | 130         |
|    ue_energy_mj               | 784         |
|    ue_energy_mj_per_mb        | 1.76e+03    |
|    ue_sleep_ratio             | 0.227       |
|    ue_tx_ratio                | 0.0781      |
|    waste_share_idle           | 0.749       |
|    waste_share_partial        | 0.216       |
|    waste_share_repetition     | 0.0355      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -56.3       |
| time/                         |             |
|    fps                        | 1112        |
|    iterations                 | 40          |
|    time_elapsed               | 128         |
|    total_timesteps            | 143360      |
| train/                        |             |
|    approx_kl                  | 0.010849406 |
|    clip_fraction              | 0.1         |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.57       |
|    explained_variance         | 0.918       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.02       |
|    n_updates                  | 195         |
|    policy_gradient_loss       | -0.00937    |
|    value_loss                 | 0.0238      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.627       |
|    cg_occasions_idle          | 676         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 676         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.08e+03    |
|    cg_occasions_used          | 402         |
|    cg_prbs_utilized           | 1.67e+03    |
|    cg_prbs_wasted_idle        | 6.39e+03    |
|    cg_prbs_wasted_partial     | 1.86e+03    |
|    cg_prbs_wasted_rep         | 215         |
|    deadline_violation_rate    | 0.0417      |
|    delivered_bytes            | 4.41e+05    |
|    dg_fallback_ratio          | 0.885       |
|    dg_prbs_allocated          | 1.38e+04    |
|    effective_bits_per_prb     | 147         |
|    gnb_cell_drx_sleep_ratio   | 0.016       |
|    gnb_cell_dtx_sleep_ratio   | 0.521       |
|    gnb_energy_mj              | 1.26e+05    |
|    gnb_energy_mj_per_mb       | 2.89e+05    |
|    goodput_mbps               | 3.53        |
|    harq_nack_rate             | 0.0992      |
|    latency_mean_ms            | 3.76        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 11.8        |
|    latency_p999_ms            | 20.5        |
|    latency_p99_ms             | 18.2        |
|    mac_overhead_ratio         | 0.155       |
|    packet_drop_rate           | 0.031       |
|    packets_delivered          | 978         |
|    packets_dropped            | 31          |
|    pdcch_dci_count            | 722         |
|    pdcch_dci_per_sec          | 722         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.145       |
|    prb_waste_ratio            | 0.855       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.01e+04    |
|    total_energy_mj_per_packet | 131         |
|    ue_energy_mj               | 787         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.228       |
|    ue_tx_ratio                | 0.0791      |
|    waste_share_idle           | 0.755       |
|    waste_share_partial        | 0.22        |
|    waste_share_repetition     | 0.0253      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -55.4       |
| time/                         |             |
|    fps                        | 1113        |
|    iterations                 | 41          |
|    time_elapsed               | 131         |
|    total_timesteps            | 146944      |
| train/                        |             |
|    approx_kl                  | 0.009418075 |
|    clip_fraction              | 0.0897      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.48       |
|    explained_variance         | 0.924       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.027      |
|    n_updates                  | 200         |
|    policy_gradient_loss       | -0.0117     |
|    value_loss                 | 0.021       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.616       |
|    cg_occasions_idle          | 664         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 664         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.08e+03    |
|    cg_occasions_used          | 414         |
|    cg_prbs_utilized           | 1.77e+03    |
|    cg_prbs_wasted_idle        | 6.3e+03     |
|    cg_prbs_wasted_partial     | 1.83e+03    |
|    cg_prbs_wasted_rep         | 185         |
|    deadline_violation_rate    | 0.0198      |
|    delivered_bytes            | 4.28e+05    |
|    dg_fallback_ratio          | 0.88        |
|    dg_prbs_allocated          | 1.22e+04    |
|    effective_bits_per_prb     | 153         |
|    gnb_cell_drx_sleep_ratio   | 0.0107      |
|    gnb_cell_dtx_sleep_ratio   | 0.513       |
|    gnb_energy_mj              | 1.27e+05    |
|    gnb_energy_mj_per_mb       | 2.99e+05    |
|    goodput_mbps               | 3.42        |
|    harq_nack_rate             | 0.0987      |
|    latency_mean_ms            | 3.35        |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 8.88        |
|    latency_p999_ms            | 17.1        |
|    latency_p99_ms             | 13.8        |
|    mac_overhead_ratio         | 0.157       |
|    packet_drop_rate           | 0.0145      |
|    packets_delivered          | 975         |
|    packets_dropped            | 14.2        |
|    pdcch_dci_count            | 697         |
|    pdcch_dci_per_sec          | 697         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.147       |
|    prb_waste_ratio            | 0.853       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.01e+04    |
|    total_energy_mj_per_packet | 132         |
|    ue_energy_mj               | 774         |
|    ue_energy_mj_per_mb        | 1.82e+03    |
|    ue_sleep_ratio             | 0.236       |
|    ue_tx_ratio                | 0.0765      |
|    waste_share_idle           | 0.758       |
|    waste_share_partial        | 0.22        |
|    waste_share_repetition     | 0.0221      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -54.4       |
| time/                         |             |
|    fps                        | 1115        |
|    iterations                 | 42          |
|    time_elapsed               | 134         |
|    total_timesteps            | 150528      |
| train/                        |             |
|    approx_kl                  | 0.008108003 |
|    clip_fraction              | 0.0996      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.42       |
|    explained_variance         | 0.918       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0277     |
|    n_updates                  | 205         |
|    policy_gradient_loss       | -0.00891    |
|    value_loss                 | 0.0208      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.611        |
|    cg_occasions_idle          | 699          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 699          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.14e+03     |
|    cg_occasions_used          | 445          |
|    cg_prbs_utilized           | 1.9e+03      |
|    cg_prbs_wasted_idle        | 6.18e+03     |
|    cg_prbs_wasted_partial     | 1.8e+03      |
|    cg_prbs_wasted_rep         | 201          |
|    deadline_violation_rate    | 0.0329       |
|    delivered_bytes            | 4.34e+05     |
|    dg_fallback_ratio          | 0.873        |
|    dg_prbs_allocated          | 1.31e+04     |
|    effective_bits_per_prb     | 150          |
|    gnb_cell_drx_sleep_ratio   | 0.00994      |
|    gnb_cell_dtx_sleep_ratio   | 0.524        |
|    gnb_energy_mj              | 1.26e+05     |
|    gnb_energy_mj_per_mb       | 2.91e+05     |
|    goodput_mbps               | 3.47         |
|    harq_nack_rate             | 0.112        |
|    latency_mean_ms            | 3.71         |
|    latency_p50_ms             | 2.94         |
|    latency_p95_ms             | 11.5         |
|    latency_p999_ms            | 19.8         |
|    latency_p99_ms             | 17.3         |
|    mac_overhead_ratio         | 0.147        |
|    packet_drop_rate           | 0.0258       |
|    packets_delivered          | 974          |
|    packets_dropped            | 25.6         |
|    pdcch_dci_count            | 690          |
|    pdcch_dci_per_sec          | 690          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.162        |
|    prb_waste_ratio            | 0.838        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 1.01e+04     |
|    total_energy_mj_per_packet | 131          |
|    ue_energy_mj               | 779          |
|    ue_energy_mj_per_mb        | 1.8e+03      |
|    ue_sleep_ratio             | 0.233        |
|    ue_tx_ratio                | 0.0792       |
|    waste_share_idle           | 0.755        |
|    waste_share_partial        | 0.221        |
|    waste_share_repetition     | 0.0244       |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -52.7        |
| time/                         |              |
|    fps                        | 1116         |
|    iterations                 | 43           |
|    time_elapsed               | 138          |
|    total_timesteps            | 154112       |
| train/                        |              |
|    approx_kl                  | 0.0096842395 |
|    clip_fraction              | 0.0992       |
|    clip_range                 | 0.2          |
|    entropy_loss               | -7.39        |
|    explained_variance         | 0.922        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.0233      |
|    n_updates                  | 210          |
|    policy_gradient_loss       | -0.0107      |
|    value_loss                 | 0.019        |
| kpi/                          |             |
|    cg_idle_ratio              | 0.624       |
|    cg_occasions_idle          | 731         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 731         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.17e+03    |
|    cg_occasions_used          | 440         |
|    cg_prbs_utilized           | 1.87e+03    |
|    cg_prbs_wasted_idle        | 6.31e+03    |
|    cg_prbs_wasted_partial     | 1.68e+03    |
|    cg_prbs_wasted_rep         | 125         |
|    deadline_violation_rate    | 0.0261      |
|    delivered_bytes            | 4.54e+05    |
|    dg_fallback_ratio          | 0.886       |
|    dg_prbs_allocated          | 1.37e+04    |
|    effective_bits_per_prb     | 154         |
|    gnb_cell_drx_sleep_ratio   | 0.0146      |
|    gnb_cell_dtx_sleep_ratio   | 0.532       |
|    gnb_energy_mj              | 1.25e+05    |
|    gnb_energy_mj_per_mb       | 2.76e+05    |
|    goodput_mbps               | 3.64        |
|    harq_nack_rate             | 0.0941      |
|    latency_mean_ms            | 3.67        |
|    latency_p50_ms             | 2.88        |
|    latency_p95_ms             | 11.1        |
|    latency_p999_ms            | 20.2        |
|    latency_p99_ms             | 16.5        |
|    mac_overhead_ratio         | 0.134       |
|    packet_drop_rate           | 0.0211      |
|    packets_delivered          | 1.02e+03    |
|    packets_dropped            | 22.2        |
|    pdcch_dci_count            | 704         |
|    pdcch_dci_per_sec          | 704         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.16        |
|    prb_waste_ratio            | 0.84        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.98e+03    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 778         |
|    ue_energy_mj_per_mb        | 1.72e+03    |
|    ue_sleep_ratio             | 0.239       |
|    ue_tx_ratio                | 0.0792      |
|    waste_share_idle           | 0.777       |
|    waste_share_partial        | 0.207       |
|    waste_share_repetition     | 0.0154      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -51.8       |
| time/                         |             |
|    fps                        | 1117        |
|    iterations                 | 44          |
|    time_elapsed               | 141         |
|    total_timesteps            | 157696      |
| train/                        |             |
|    approx_kl                  | 0.010716672 |
|    clip_fraction              | 0.129       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.35       |
|    explained_variance         | 0.897       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0316     |
|    n_updates                  | 215         |
|    policy_gradient_loss       | -0.011      |
|    value_loss                 | 0.0249      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.615       |
|    cg_occasions_idle          | 736         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 736         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.2e+03     |
|    cg_occasions_used          | 460         |
|    cg_prbs_utilized           | 2.03e+03    |
|    cg_prbs_wasted_idle        | 6.43e+03    |
|    cg_prbs_wasted_partial     | 1.7e+03     |
|    cg_prbs_wasted_rep         | 121         |
|    deadline_violation_rate    | 0.0189      |
|    delivered_bytes            | 4.41e+05    |
|    dg_fallback_ratio          | 0.877       |
|    dg_prbs_allocated          | 1.29e+04    |
|    effective_bits_per_prb     | 153         |
|    gnb_cell_drx_sleep_ratio   | 0.0124      |
|    gnb_cell_dtx_sleep_ratio   | 0.538       |
|    gnb_energy_mj              | 1.24e+05    |
|    gnb_energy_mj_per_mb       | 2.82e+05    |
|    goodput_mbps               | 3.53        |
|    harq_nack_rate             | 0.103       |
|    latency_mean_ms            | 3.48        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 9.84        |
|    latency_p999_ms            | 17.6        |
|    latency_p99_ms             | 15.5        |
|    mac_overhead_ratio         | 0.132       |
|    packet_drop_rate           | 0.0159      |
|    packets_delivered          | 996         |
|    packets_dropped            | 16.2        |
|    pdcch_dci_count            | 671         |
|    pdcch_dci_per_sec          | 671         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.17        |
|    prb_waste_ratio            | 0.83        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.03e+04    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 778         |
|    ue_energy_mj_per_mb        | 1.77e+03    |
|    ue_sleep_ratio             | 0.232       |
|    ue_tx_ratio                | 0.0785      |
|    waste_share_idle           | 0.78        |
|    waste_share_partial        | 0.206       |
|    waste_share_repetition     | 0.0136      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -51.1       |
| time/                         |             |
|    fps                        | 1118        |
|    iterations                 | 45          |
|    time_elapsed               | 144         |
|    total_timesteps            | 161280      |
| train/                        |             |
|    approx_kl                  | 0.011203728 |
|    clip_fraction              | 0.103       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.29       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.021      |
|    n_updates                  | 220         |
|    policy_gradient_loss       | -0.00933    |
|    value_loss                 | 0.0239      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.634       |
|    cg_occasions_idle          | 794         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 794         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.25e+03    |
|    cg_occasions_used          | 457         |
|    cg_prbs_utilized           | 1.94e+03    |
|    cg_prbs_wasted_idle        | 6.8e+03     |
|    cg_prbs_wasted_partial     | 1.73e+03    |
|    cg_prbs_wasted_rep         | 109         |
|    deadline_violation_rate    | 0.0296      |
|    delivered_bytes            | 4.16e+05    |
|    dg_fallback_ratio          | 0.869       |
|    dg_prbs_allocated          | 1.23e+04    |
|    effective_bits_per_prb     | 146         |
|    gnb_cell_drx_sleep_ratio   | 0.013       |
|    gnb_cell_dtx_sleep_ratio   | 0.55        |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.97e+05    |
|    goodput_mbps               | 3.33        |
|    harq_nack_rate             | 0.107       |
|    latency_mean_ms            | 3.5         |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 10.4        |
|    latency_p999_ms            | 19.9        |
|    latency_p99_ms             | 17.7        |
|    mac_overhead_ratio         | 0.145       |
|    packet_drop_rate           | 0.0257      |
|    packets_delivered          | 922         |
|    packets_dropped            | 24.5        |
|    pdcch_dci_count            | 653         |
|    pdcch_dci_per_sec          | 653         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.159       |
|    prb_waste_ratio            | 0.841       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.06e+04    |
|    total_energy_mj_per_packet | 135         |
|    ue_energy_mj               | 766         |
|    ue_energy_mj_per_mb        | 1.84e+03    |
|    ue_sleep_ratio             | 0.243       |
|    ue_tx_ratio                | 0.0769      |
|    waste_share_idle           | 0.787       |
|    waste_share_partial        | 0.201       |
|    waste_share_repetition     | 0.0125      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -50.5       |
| time/                         |             |
|    fps                        | 1120        |
|    iterations                 | 46          |
|    time_elapsed               | 147         |
|    total_timesteps            | 164864      |
| train/                        |             |
|    approx_kl                  | 0.010881494 |
|    clip_fraction              | 0.0979      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.22       |
|    explained_variance         | 0.913       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0227     |
|    n_updates                  | 225         |
|    policy_gradient_loss       | -0.0099     |
|    value_loss                 | 0.0192      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.63        |
|    cg_occasions_idle          | 819         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 819         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.3e+03     |
|    cg_occasions_used          | 480         |
|    cg_prbs_utilized           | 2.02e+03    |
|    cg_prbs_wasted_idle        | 6.81e+03    |
|    cg_prbs_wasted_partial     | 1.83e+03    |
|    cg_prbs_wasted_rep         | 69          |
|    deadline_violation_rate    | 0.0254      |
|    delivered_bytes            | 4.38e+05    |
|    dg_fallback_ratio          | 0.868       |
|    dg_prbs_allocated          | 1.3e+04     |
|    effective_bits_per_prb     | 148         |
|    gnb_cell_drx_sleep_ratio   | 0.0122      |
|    gnb_cell_dtx_sleep_ratio   | 0.55        |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.84e+05    |
|    goodput_mbps               | 3.51        |
|    harq_nack_rate             | 0.108       |
|    latency_mean_ms            | 3.58        |
|    latency_p50_ms             | 2.69        |
|    latency_p95_ms             | 10.7        |
|    latency_p999_ms            | 19.6        |
|    latency_p99_ms             | 16.3        |
|    mac_overhead_ratio         | 0.148       |
|    packet_drop_rate           | 0.0194      |
|    packets_delivered          | 990         |
|    packets_dropped            | 19.9        |
|    pdcch_dci_count            | 652         |
|    pdcch_dci_per_sec          | 652         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.161       |
|    prb_waste_ratio            | 0.839       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.07e+04    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 776         |
|    ue_energy_mj_per_mb        | 1.79e+03    |
|    ue_sleep_ratio             | 0.232       |
|    ue_tx_ratio                | 0.0782      |
|    waste_share_idle           | 0.782       |
|    waste_share_partial        | 0.21        |
|    waste_share_repetition     | 0.00781     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -49.2       |
| time/                         |             |
|    fps                        | 1121        |
|    iterations                 | 47          |
|    time_elapsed               | 150         |
|    total_timesteps            | 168448      |
| train/                        |             |
|    approx_kl                  | 0.012440291 |
|    clip_fraction              | 0.136       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.17       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.02       |
|    n_updates                  | 230         |
|    policy_gradient_loss       | -0.011      |
|    value_loss                 | 0.023       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.628       |
|    cg_occasions_idle          | 838         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 838         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.33e+03    |
|    cg_occasions_used          | 496         |
|    cg_prbs_utilized           | 2.13e+03    |
|    cg_prbs_wasted_idle        | 6.89e+03    |
|    cg_prbs_wasted_partial     | 1.8e+03     |
|    cg_prbs_wasted_rep         | 90          |
|    deadline_violation_rate    | 0.029       |
|    delivered_bytes            | 4.65e+05    |
|    dg_fallback_ratio          | 0.872       |
|    dg_prbs_allocated          | 1.36e+04    |
|    effective_bits_per_prb     | 152         |
|    gnb_cell_drx_sleep_ratio   | 0.00475     |
|    gnb_cell_dtx_sleep_ratio   | 0.573       |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.62e+05    |
|    goodput_mbps               | 3.72        |
|    harq_nack_rate             | 0.106       |
|    latency_mean_ms            | 3.65        |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 11.4        |
|    latency_p999_ms            | 19.9        |
|    latency_p99_ms             | 17.6        |
|    mac_overhead_ratio         | 0.137       |
|    packet_drop_rate           | 0.0237      |
|    packets_delivered          | 1.03e+03    |
|    packets_dropped            | 25          |
|    pdcch_dci_count            | 650         |
|    pdcch_dci_per_sec          | 650         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.169       |
|    prb_waste_ratio            | 0.831       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.09e+04    |
|    total_energy_mj_per_packet | 119         |
|    ue_energy_mj               | 777         |
|    ue_energy_mj_per_mb        | 1.68e+03    |
|    ue_sleep_ratio             | 0.237       |
|    ue_tx_ratio                | 0.0797      |
|    waste_share_idle           | 0.785       |
|    waste_share_partial        | 0.205       |
|    waste_share_repetition     | 0.0101      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -48.7       |
| time/                         |             |
|    fps                        | 1123        |
|    iterations                 | 48          |
|    time_elapsed               | 153         |
|    total_timesteps            | 172032      |
| train/                        |             |
|    approx_kl                  | 0.009023418 |
|    clip_fraction              | 0.106       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.14       |
|    explained_variance         | 0.92        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0225     |
|    n_updates                  | 235         |
|    policy_gradient_loss       | -0.00971    |
|    value_loss                 | 0.0183      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.629       |
|    cg_occasions_idle          | 866         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 866         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.38e+03    |
|    cg_occasions_used          | 509         |
|    cg_prbs_utilized           | 2.23e+03    |
|    cg_prbs_wasted_idle        | 7.35e+03    |
|    cg_prbs_wasted_partial     | 1.91e+03    |
|    cg_prbs_wasted_rep         | 69          |
|    deadline_violation_rate    | 0.0208      |
|    delivered_bytes            | 4.07e+05    |
|    dg_fallback_ratio          | 0.859       |
|    dg_prbs_allocated          | 1.14e+04    |
|    effective_bits_per_prb     | 142         |
|    gnb_cell_drx_sleep_ratio   | 0.00762     |
|    gnb_cell_dtx_sleep_ratio   | 0.57        |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.99e+05    |
|    goodput_mbps               | 3.26        |
|    harq_nack_rate             | 0.103       |
|    latency_mean_ms            | 3.09        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 8.25        |
|    latency_p999_ms            | 19.8        |
|    latency_p99_ms             | 12.7        |
|    mac_overhead_ratio         | 0.159       |
|    packet_drop_rate           | 0.0163      |
|    packets_delivered          | 927         |
|    packets_dropped            | 15.2        |
|    pdcch_dci_count            | 612         |
|    pdcch_dci_per_sec          | 612         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.156       |
|    prb_waste_ratio            | 0.844       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.16e+04    |
|    total_energy_mj_per_packet | 132         |
|    ue_energy_mj               | 758         |
|    ue_energy_mj_per_mb        | 1.87e+03    |
|    ue_sleep_ratio             | 0.246       |
|    ue_tx_ratio                | 0.0775      |
|    waste_share_idle           | 0.787       |
|    waste_share_partial        | 0.205       |
|    waste_share_repetition     | 0.00729     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -48.1       |
| time/                         |             |
|    fps                        | 1123        |
|    iterations                 | 49          |
|    time_elapsed               | 156         |
|    total_timesteps            | 175616      |
| train/                        |             |
|    approx_kl                  | 0.012175083 |
|    clip_fraction              | 0.139       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.04       |
|    explained_variance         | 0.892       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0181     |
|    n_updates                  | 240         |
|    policy_gradient_loss       | -0.0102     |
|    value_loss                 | 0.0257      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.651       |
|    cg_occasions_idle          | 928         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 928         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.42e+03    |
|    cg_occasions_used          | 496         |
|    cg_prbs_utilized           | 2.13e+03    |
|    cg_prbs_wasted_idle        | 7.59e+03    |
|    cg_prbs_wasted_partial     | 1.81e+03    |
|    cg_prbs_wasted_rep         | 116         |
|    deadline_violation_rate    | 0.0266      |
|    delivered_bytes            | 4.32e+05    |
|    dg_fallback_ratio          | 0.861       |
|    dg_prbs_allocated          | 1.27e+04    |
|    effective_bits_per_prb     | 142         |
|    gnb_cell_drx_sleep_ratio   | 0.00625     |
|    gnb_cell_dtx_sleep_ratio   | 0.56        |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.86e+05    |
|    goodput_mbps               | 3.46        |
|    harq_nack_rate             | 0.0988      |
|    latency_mean_ms            | 3.53        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 12          |
|    latency_p999_ms            | 19.6        |
|    latency_p99_ms             | 17.4        |
|    mac_overhead_ratio         | 0.146       |
|    packet_drop_rate           | 0.0221      |
|    packets_delivered          | 977         |
|    packets_dropped            | 22          |
|    pdcch_dci_count            | 625         |
|    pdcch_dci_per_sec          | 625         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.156       |
|    prb_waste_ratio            | 0.844       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.17e+04    |
|    total_energy_mj_per_packet | 127         |
|    ue_energy_mj               | 763         |
|    ue_energy_mj_per_mb        | 1.78e+03    |
|    ue_sleep_ratio             | 0.244       |
|    ue_tx_ratio                | 0.0775      |
|    waste_share_idle           | 0.797       |
|    waste_share_partial        | 0.191       |
|    waste_share_repetition     | 0.0118      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -47         |
| time/                         |             |
|    fps                        | 1125        |
|    iterations                 | 50          |
|    time_elapsed               | 159         |
|    total_timesteps            | 179200      |
| train/                        |             |
|    approx_kl                  | 0.009614606 |
|    clip_fraction              | 0.109       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.99       |
|    explained_variance         | 0.892       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0164     |
|    n_updates                  | 245         |
|    policy_gradient_loss       | -0.00906    |
|    value_loss                 | 0.0238      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.653       |
|    cg_occasions_idle          | 915         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 915         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.4e+03     |
|    cg_occasions_used          | 485         |
|    cg_prbs_utilized           | 2.03e+03    |
|    cg_prbs_wasted_idle        | 7.45e+03    |
|    cg_prbs_wasted_partial     | 1.8e+03     |
|    cg_prbs_wasted_rep         | 47          |
|    deadline_violation_rate    | 0.0243      |
|    delivered_bytes            | 4.42e+05    |
|    dg_fallback_ratio          | 0.875       |
|    dg_prbs_allocated          | 1.3e+04     |
|    effective_bits_per_prb     | 145         |
|    gnb_cell_drx_sleep_ratio   | 0.004       |
|    gnb_cell_dtx_sleep_ratio   | 0.557       |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.78e+05    |
|    goodput_mbps               | 3.53        |
|    harq_nack_rate             | 0.0913      |
|    latency_mean_ms            | 3.68        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 11.2        |
|    latency_p999_ms            | 20          |
|    latency_p99_ms             | 17.8        |
|    mac_overhead_ratio         | 0.138       |
|    packet_drop_rate           | 0.0202      |
|    packets_delivered          | 975         |
|    packets_dropped            | 20          |
|    pdcch_dci_count            | 636         |
|    pdcch_dci_per_sec          | 636         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.155       |
|    prb_waste_ratio            | 0.845       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.13e+04    |
|    total_energy_mj_per_packet | 127         |
|    ue_energy_mj               | 759         |
|    ue_energy_mj_per_mb        | 1.72e+03    |
|    ue_sleep_ratio             | 0.251       |
|    ue_tx_ratio                | 0.0767      |
|    waste_share_idle           | 0.802       |
|    waste_share_partial        | 0.193       |
|    waste_share_repetition     | 0.00506     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -46.5       |
| time/                         |             |
|    fps                        | 1126        |
|    iterations                 | 51          |
|    time_elapsed               | 162         |
|    total_timesteps            | 182784      |
| train/                        |             |
|    approx_kl                  | 0.009791164 |
|    clip_fraction              | 0.0828      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.96       |
|    explained_variance         | 0.908       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0313     |
|    n_updates                  | 250         |
|    policy_gradient_loss       | -0.00758    |
|    value_loss                 | 0.0183      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.658       |
|    cg_occasions_idle          | 956         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 956         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.45e+03    |
|    cg_occasions_used          | 497         |
|    cg_prbs_utilized           | 2.09e+03    |
|    cg_prbs_wasted_idle        | 7.8e+03     |
|    cg_prbs_wasted_partial     | 1.8e+03     |
|    cg_prbs_wasted_rep         | 52          |
|    deadline_violation_rate    | 0.0317      |
|    delivered_bytes            | 4.4e+05     |
|    dg_fallback_ratio          | 0.868       |
|    dg_prbs_allocated          | 1.3e+04     |
|    effective_bits_per_prb     | 142         |
|    gnb_cell_drx_sleep_ratio   | 0.0035      |
|    gnb_cell_dtx_sleep_ratio   | 0.585       |
|    gnb_energy_mj              | 1.2e+05     |
|    gnb_energy_mj_per_mb       | 2.76e+05    |
|    goodput_mbps               | 3.52        |
|    harq_nack_rate             | 0.0952      |
|    latency_mean_ms            | 3.43        |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 10.2        |
|    latency_p999_ms            | 19.9        |
|    latency_p99_ms             | 17.5        |
|    mac_overhead_ratio         | 0.141       |
|    packet_drop_rate           | 0.0243      |
|    packets_delivered          | 979         |
|    packets_dropped            | 24.5        |
|    pdcch_dci_count            | 630         |
|    pdcch_dci_per_sec          | 630         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.155       |
|    prb_waste_ratio            | 0.845       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.17e+04    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 756         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.255       |
|    ue_tx_ratio                | 0.0775      |
|    waste_share_idle           | 0.808       |
|    waste_share_partial        | 0.186       |
|    waste_share_repetition     | 0.0054      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -46.1       |
| time/                         |             |
|    fps                        | 1127        |
|    iterations                 | 52          |
|    time_elapsed               | 165         |
|    total_timesteps            | 186368      |
| train/                        |             |
|    approx_kl                  | 0.010846687 |
|    clip_fraction              | 0.1         |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.94       |
|    explained_variance         | 0.906       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0179     |
|    n_updates                  | 255         |
|    policy_gradient_loss       | -0.00804    |
|    value_loss                 | 0.0193      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.655       |
|    cg_occasions_idle          | 956         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 956         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.46e+03    |
|    cg_occasions_used          | 504         |
|    cg_prbs_utilized           | 2.16e+03    |
|    cg_prbs_wasted_idle        | 7.9e+03     |
|    cg_prbs_wasted_partial     | 1.88e+03    |
|    cg_prbs_wasted_rep         | 117         |
|    deadline_violation_rate    | 0.0181      |
|    delivered_bytes            | 4.23e+05    |
|    dg_fallback_ratio          | 0.857       |
|    dg_prbs_allocated          | 1.19e+04    |
|    effective_bits_per_prb     | 142         |
|    gnb_cell_drx_sleep_ratio   | 0.00237     |
|    gnb_cell_dtx_sleep_ratio   | 0.57        |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.87e+05    |
|    goodput_mbps               | 3.38        |
|    harq_nack_rate             | 0.0965      |
|    latency_mean_ms            | 3.23        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 9.59        |
|    latency_p999_ms            | 19.4        |
|    latency_p99_ms             | 16.2        |
|    mac_overhead_ratio         | 0.152       |
|    packet_drop_rate           | 0.0137      |
|    packets_delivered          | 950         |
|    packets_dropped            | 13          |
|    pdcch_dci_count            | 603         |
|    pdcch_dci_per_sec          | 603         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.154       |
|    prb_waste_ratio            | 0.846       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.21e+04    |
|    total_energy_mj_per_packet | 129         |
|    ue_energy_mj               | 763         |
|    ue_energy_mj_per_mb        | 1.81e+03    |
|    ue_sleep_ratio             | 0.242       |
|    ue_tx_ratio                | 0.0766      |
|    waste_share_idle           | 0.798       |
|    waste_share_partial        | 0.19        |
|    waste_share_repetition     | 0.0116      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -45.5       |
| time/                         |             |
|    fps                        | 1128        |
|    iterations                 | 53          |
|    time_elapsed               | 168         |
|    total_timesteps            | 189952      |
| train/                        |             |
|    approx_kl                  | 0.010732321 |
|    clip_fraction              | 0.114       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.89       |
|    explained_variance         | 0.92        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0241     |
|    n_updates                  | 260         |
|    policy_gradient_loss       | -0.0092     |
|    value_loss                 | 0.0159      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.663       |
|    cg_occasions_idle          | 971         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 971         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.46e+03    |
|    cg_occasions_used          | 494         |
|    cg_prbs_utilized           | 2.11e+03    |
|    cg_prbs_wasted_idle        | 7.79e+03    |
|    cg_prbs_wasted_partial     | 1.83e+03    |
|    cg_prbs_wasted_rep         | 104         |
|    deadline_violation_rate    | 0.0297      |
|    delivered_bytes            | 4.42e+05    |
|    dg_fallback_ratio          | 0.864       |
|    dg_prbs_allocated          | 1.29e+04    |
|    effective_bits_per_prb     | 143         |
|    gnb_cell_drx_sleep_ratio   | 0.00525     |
|    gnb_cell_dtx_sleep_ratio   | 0.584       |
|    gnb_energy_mj              | 1.2e+05     |
|    gnb_energy_mj_per_mb       | 2.72e+05    |
|    goodput_mbps               | 3.54        |
|    harq_nack_rate             | 0.0937      |
|    latency_mean_ms            | 3.36        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 9.89        |
|    latency_p999_ms            | 19.9        |
|    latency_p99_ms             | 17.4        |
|    mac_overhead_ratio         | 0.144       |
|    packet_drop_rate           | 0.0242      |
|    packets_delivered          | 994         |
|    packets_dropped            | 24.6        |
|    pdcch_dci_count            | 624         |
|    pdcch_dci_per_sec          | 624         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.154       |
|    prb_waste_ratio            | 0.846       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.18e+04    |
|    total_energy_mj_per_packet | 122         |
|    ue_energy_mj               | 766         |
|    ue_energy_mj_per_mb        | 1.74e+03    |
|    ue_sleep_ratio             | 0.24        |
|    ue_tx_ratio                | 0.077       |
|    waste_share_idle           | 0.801       |
|    waste_share_partial        | 0.188       |
|    waste_share_repetition     | 0.0106      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -44.6       |
| time/                         |             |
|    fps                        | 1130        |
|    iterations                 | 54          |
|    time_elapsed               | 171         |
|    total_timesteps            | 193536      |
| train/                        |             |
|    approx_kl                  | 0.009813026 |
|    clip_fraction              | 0.111       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.91       |
|    explained_variance         | 0.91        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0168     |
|    n_updates                  | 265         |
|    policy_gradient_loss       | -0.00902    |
|    value_loss                 | 0.0185      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.661      |
|    cg_occasions_idle          | 976        |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 976        |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 1.48e+03   |
|    cg_occasions_used          | 500        |
|    cg_prbs_utilized           | 2.16e+03   |
|    cg_prbs_wasted_idle        | 7.92e+03   |
|    cg_prbs_wasted_partial     | 1.84e+03   |
|    cg_prbs_wasted_rep         | 24         |
|    deadline_violation_rate    | 0.0241     |
|    delivered_bytes            | 4.17e+05   |
|    dg_fallback_ratio          | 0.86       |
|    dg_prbs_allocated          | 1.18e+04   |
|    effective_bits_per_prb     | 141        |
|    gnb_cell_drx_sleep_ratio   | 0.00725    |
|    gnb_cell_dtx_sleep_ratio   | 0.583      |
|    gnb_energy_mj              | 1.2e+05    |
|    gnb_energy_mj_per_mb       | 2.88e+05   |
|    goodput_mbps               | 3.33       |
|    harq_nack_rate             | 0.094      |
|    latency_mean_ms            | 3.23       |
|    latency_p50_ms             | 2.5        |
|    latency_p95_ms             | 9.75       |
|    latency_p999_ms            | 18.6       |
|    latency_p99_ms             | 15.1       |
|    mac_overhead_ratio         | 0.147      |
|    packet_drop_rate           | 0.0197     |
|    packets_delivered          | 940        |
|    packets_dropped            | 19         |
|    pdcch_dci_count            | 598        |
|    pdcch_dci_per_sec          | 598        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.153      |
|    prb_waste_ratio            | 0.847      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 1.19e+04   |
|    total_energy_mj_per_packet | 128        |
|    ue_energy_mj               | 758        |
|    ue_energy_mj_per_mb        | 1.82e+03   |
|    ue_sleep_ratio             | 0.236      |
|    ue_tx_ratio                | 0.0751     |
|    waste_share_idle           | 0.809      |
|    waste_share_partial        | 0.188      |
|    waste_share_repetition     | 0.00248    |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -44.3      |
| time/                         |            |
|    fps                        | 1131       |
|    iterations                 | 55         |
|    time_elapsed               | 174        |
|    total_timesteps            | 197120     |
| train/                        |            |
|    approx_kl                  | 0.00907823 |
|    clip_fraction              | 0.0993     |
|    clip_range                 | 0.2        |
|    entropy_loss               | -6.91      |
|    explained_variance         | 0.911      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0267    |
|    n_updates                  | 270        |
|    policy_gradient_loss       | -0.00863   |
|    value_loss                 | 0.0182     |
| kpi/                          |             |
|    cg_idle_ratio              | 0.645       |
|    cg_occasions_idle          | 882         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 882         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.37e+03    |
|    cg_occasions_used          | 484         |
|    cg_prbs_utilized           | 2.12e+03    |
|    cg_prbs_wasted_idle        | 7.06e+03    |
|    cg_prbs_wasted_partial     | 1.71e+03    |
|    cg_prbs_wasted_rep         | 48          |
|    deadline_violation_rate    | 0.0317      |
|    delivered_bytes            | 4.49e+05    |
|    dg_fallback_ratio          | 0.872       |
|    dg_prbs_allocated          | 1.4e+04     |
|    effective_bits_per_prb     | 144         |
|    gnb_cell_drx_sleep_ratio   | 0.00575     |
|    gnb_cell_dtx_sleep_ratio   | 0.575       |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.7e+05     |
|    goodput_mbps               | 3.59        |
|    harq_nack_rate             | 0.0911      |
|    latency_mean_ms            | 3.54        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 10.9        |
|    latency_p999_ms            | 19.7        |
|    latency_p99_ms             | 18          |
|    mac_overhead_ratio         | 0.129       |
|    packet_drop_rate           | 0.0254      |
|    packets_delivered          | 1.02e+03    |
|    packets_dropped            | 26.8        |
|    pdcch_dci_count            | 643         |
|    pdcch_dci_per_sec          | 643         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.168       |
|    prb_waste_ratio            | 0.832       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.09e+04    |
|    total_energy_mj_per_packet | 119         |
|    ue_energy_mj               | 775         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.232       |
|    ue_tx_ratio                | 0.0781      |
|    waste_share_idle           | 0.801       |
|    waste_share_partial        | 0.194       |
|    waste_share_repetition     | 0.00543     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -43.8       |
| time/                         |             |
|    fps                        | 1131        |
|    iterations                 | 56          |
|    time_elapsed               | 177         |
|    total_timesteps            | 200704      |
| train/                        |             |
|    approx_kl                  | 0.010142584 |
|    clip_fraction              | 0.0925      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.82       |
|    explained_variance         | 0.899       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0255     |
|    n_updates                  | 275         |
|    policy_gradient_loss       | -0.00814    |
|    value_loss                 | 0.0214      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.651       |
|    cg_occasions_idle          | 916         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 916         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.41e+03    |
|    cg_occasions_used          | 492         |
|    cg_prbs_utilized           | 2.14e+03    |
|    cg_prbs_wasted_idle        | 7.51e+03    |
|    cg_prbs_wasted_partial     | 1.81e+03    |
|    cg_prbs_wasted_rep         | 25          |
|    deadline_violation_rate    | 0.0221      |
|    delivered_bytes            | 4.35e+05    |
|    dg_fallback_ratio          | 0.867       |
|    dg_prbs_allocated          | 1.19e+04    |
|    effective_bits_per_prb     | 149         |
|    gnb_cell_drx_sleep_ratio   | 0           |
|    gnb_cell_dtx_sleep_ratio   | 0.588       |
|    gnb_energy_mj              | 1.19e+05    |
|    gnb_energy_mj_per_mb       | 2.75e+05    |
|    goodput_mbps               | 3.48        |
|    harq_nack_rate             | 0.0812      |
|    latency_mean_ms            | 3.29        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 10.2        |
|    latency_p999_ms            | 18.5        |
|    latency_p99_ms             | 16.3        |
|    mac_overhead_ratio         | 0.14        |
|    packet_drop_rate           | 0.0184      |
|    packets_delivered          | 972         |
|    packets_dropped            | 18.5        |
|    pdcch_dci_count            | 599         |
|    pdcch_dci_per_sec          | 599         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.16        |
|    prb_waste_ratio            | 0.84        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.15e+04    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 755         |
|    ue_energy_mj_per_mb        | 1.74e+03    |
|    ue_sleep_ratio             | 0.246       |
|    ue_tx_ratio                | 0.0749      |
|    waste_share_idle           | 0.804       |
|    waste_share_partial        | 0.193       |
|    waste_share_repetition     | 0.0026      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -43.4       |
| time/                         |             |
|    fps                        | 1131        |
|    iterations                 | 57          |
|    time_elapsed               | 180         |
|    total_timesteps            | 204288      |
| train/                        |             |
|    approx_kl                  | 0.009034156 |
|    clip_fraction              | 0.108       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.76       |
|    explained_variance         | 0.907       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0178     |
|    n_updates                  | 280         |
|    policy_gradient_loss       | -0.00915    |
|    value_loss                 | 0.0188      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.666        |
|    cg_occasions_idle          | 970          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 970          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.46e+03     |
|    cg_occasions_used          | 486          |
|    cg_prbs_utilized           | 2.14e+03     |
|    cg_prbs_wasted_idle        | 7.86e+03     |
|    cg_prbs_wasted_partial     | 1.72e+03     |
|    cg_prbs_wasted_rep         | 33.5         |
|    deadline_violation_rate    | 0.021        |
|    delivered_bytes            | 4.45e+05     |
|    dg_fallback_ratio          | 0.87         |
|    dg_prbs_allocated          | 1.28e+04     |
|    effective_bits_per_prb     | 145          |
|    gnb_cell_drx_sleep_ratio   | 0.005        |
|    gnb_cell_dtx_sleep_ratio   | 0.582        |
|    gnb_energy_mj              | 1.2e+05      |
|    gnb_energy_mj_per_mb       | 2.71e+05     |
|    goodput_mbps               | 3.56         |
|    harq_nack_rate             | 0.0862       |
|    latency_mean_ms            | 3.39         |
|    latency_p50_ms             | 2.56         |
|    latency_p95_ms             | 10.7         |
|    latency_p999_ms            | 18.7         |
|    latency_p99_ms             | 16.3         |
|    mac_overhead_ratio         | 0.132        |
|    packet_drop_rate           | 0.0177       |
|    packets_delivered          | 1e+03        |
|    packets_dropped            | 18           |
|    pdcch_dci_count            | 620          |
|    pdcch_dci_per_sec          | 620          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.157        |
|    prb_waste_ratio            | 0.843        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 1.18e+04     |
|    total_energy_mj_per_packet | 121          |
|    ue_energy_mj               | 760          |
|    ue_energy_mj_per_mb        | 1.72e+03     |
|    ue_sleep_ratio             | 0.239        |
|    ue_tx_ratio                | 0.0763       |
|    waste_share_idle           | 0.817        |
|    waste_share_partial        | 0.18         |
|    waste_share_repetition     | 0.00338      |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -42.8        |
| time/                         |              |
|    fps                        | 1132         |
|    iterations                 | 58           |
|    time_elapsed               | 183          |
|    total_timesteps            | 207872       |
| train/                        |              |
|    approx_kl                  | 0.0086464565 |
|    clip_fraction              | 0.1          |
|    clip_range                 | 0.2          |
|    entropy_loss               | -6.71        |
|    explained_variance         | 0.904        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.0166      |
|    n_updates                  | 285          |
|    policy_gradient_loss       | -0.00772     |
|    value_loss                 | 0.0195       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.662       |
|    cg_occasions_idle          | 947         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 947         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.43e+03    |
|    cg_occasions_used          | 484         |
|    cg_prbs_utilized           | 2.12e+03    |
|    cg_prbs_wasted_idle        | 7.61e+03    |
|    cg_prbs_wasted_partial     | 1.76e+03    |
|    cg_prbs_wasted_rep         | 16          |
|    deadline_violation_rate    | 0.0245      |
|    delivered_bytes            | 4.37e+05    |
|    dg_fallback_ratio          | 0.866       |
|    dg_prbs_allocated          | 1.25e+04    |
|    effective_bits_per_prb     | 146         |
|    gnb_cell_drx_sleep_ratio   | 0.0102      |
|    gnb_cell_dtx_sleep_ratio   | 0.57        |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.78e+05    |
|    goodput_mbps               | 3.49        |
|    harq_nack_rate             | 0.0865      |
|    latency_mean_ms            | 3.52        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 11.1        |
|    latency_p999_ms            | 19.8        |
|    latency_p99_ms             | 18.2        |
|    mac_overhead_ratio         | 0.138       |
|    packet_drop_rate           | 0.0207      |
|    packets_delivered          | 981         |
|    packets_dropped            | 21          |
|    pdcch_dci_count            | 606         |
|    pdcch_dci_per_sec          | 606         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.159       |
|    prb_waste_ratio            | 0.841       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.15e+04    |
|    total_energy_mj_per_packet | 125         |
|    ue_energy_mj               | 753         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.24        |
|    ue_tx_ratio                | 0.075       |
|    waste_share_idle           | 0.811       |
|    waste_share_partial        | 0.188       |
|    waste_share_repetition     | 0.00169     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -42.4       |
| time/                         |             |
|    fps                        | 1129        |
|    iterations                 | 59          |
|    time_elapsed               | 187         |
|    total_timesteps            | 211456      |
| train/                        |             |
|    approx_kl                  | 0.008363185 |
|    clip_fraction              | 0.0923      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.67       |
|    explained_variance         | 0.899       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0258     |
|    n_updates                  | 290         |
|    policy_gradient_loss       | -0.00713    |
|    value_loss                 | 0.0192      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.658       |
|    cg_occasions_idle          | 929         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 929         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.41e+03    |
|    cg_occasions_used          | 483         |
|    cg_prbs_utilized           | 2.04e+03    |
|    cg_prbs_wasted_idle        | 7.42e+03    |
|    cg_prbs_wasted_partial     | 1.8e+03     |
|    cg_prbs_wasted_rep         | 40          |
|    deadline_violation_rate    | 0.0166      |
|    delivered_bytes            | 4.73e+05    |
|    dg_fallback_ratio          | 0.875       |
|    dg_prbs_allocated          | 1.33e+04    |
|    effective_bits_per_prb     | 154         |
|    gnb_cell_drx_sleep_ratio   | 0.00287     |
|    gnb_cell_dtx_sleep_ratio   | 0.605       |
|    gnb_energy_mj              | 1.18e+05    |
|    gnb_energy_mj_per_mb       | 2.51e+05    |
|    goodput_mbps               | 3.78        |
|    harq_nack_rate             | 0.0817      |
|    latency_mean_ms            | 3.45        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 10.1        |
|    latency_p999_ms            | 20.1        |
|    latency_p99_ms             | 17.3        |
|    mac_overhead_ratio         | 0.138       |
|    packet_drop_rate           | 0.0121      |
|    packets_delivered          | 1.06e+03    |
|    packets_dropped            | 13          |
|    pdcch_dci_count            | 623         |
|    pdcch_dci_per_sec          | 623         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.156       |
|    prb_waste_ratio            | 0.844       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.13e+04    |
|    total_energy_mj_per_packet | 113         |
|    ue_energy_mj               | 765         |
|    ue_energy_mj_per_mb        | 1.63e+03    |
|    ue_sleep_ratio             | 0.235       |
|    ue_tx_ratio                | 0.0764      |
|    waste_share_idle           | 0.801       |
|    waste_share_partial        | 0.195       |
|    waste_share_repetition     | 0.00438     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -42.1       |
| time/                         |             |
|    fps                        | 1089        |
|    iterations                 | 60          |
|    time_elapsed               | 197         |
|    total_timesteps            | 215040      |
| train/                        |             |
|    approx_kl                  | 0.008813445 |
|    clip_fraction              | 0.0917      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.61       |
|    explained_variance         | 0.905       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0211     |
|    n_updates                  | 295         |
|    policy_gradient_loss       | -0.00805    |
|    value_loss                 | 0.019       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.649       |
|    cg_occasions_idle          | 898         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 898         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.38e+03    |
|    cg_occasions_used          | 485         |
|    cg_prbs_utilized           | 2.12e+03    |
|    cg_prbs_wasted_idle        | 7.25e+03    |
|    cg_prbs_wasted_partial     | 1.76e+03    |
|    cg_prbs_wasted_rep         | 11.5        |
|    deadline_violation_rate    | 0.0162      |
|    delivered_bytes            | 4.43e+05    |
|    dg_fallback_ratio          | 0.869       |
|    dg_prbs_allocated          | 1.24e+04    |
|    effective_bits_per_prb     | 151         |
|    gnb_cell_drx_sleep_ratio   | 0.00312     |
|    gnb_cell_dtx_sleep_ratio   | 0.585       |
|    gnb_energy_mj              | 1.2e+05     |
|    gnb_energy_mj_per_mb       | 2.72e+05    |
|    goodput_mbps               | 3.55        |
|    harq_nack_rate             | 0.0878      |
|    latency_mean_ms            | 3.4         |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 10.4        |
|    latency_p999_ms            | 18.8        |
|    latency_p99_ms             | 15.9        |
|    mac_overhead_ratio         | 0.137       |
|    packet_drop_rate           | 0.012       |
|    packets_delivered          | 986         |
|    packets_dropped            | 12.2        |
|    pdcch_dci_count            | 603         |
|    pdcch_dci_per_sec          | 603         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.164       |
|    prb_waste_ratio            | 0.836       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.11e+04    |
|    total_energy_mj_per_packet | 123         |
|    ue_energy_mj               | 750         |
|    ue_energy_mj_per_mb        | 1.7e+03     |
|    ue_sleep_ratio             | 0.247       |
|    ue_tx_ratio                | 0.0746      |
|    waste_share_idle           | 0.804       |
|    waste_share_partial        | 0.195       |
|    waste_share_repetition     | 0.00128     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -41.5       |
| time/                         |             |
|    fps                        | 1071        |
|    iterations                 | 61          |
|    time_elapsed               | 203         |
|    total_timesteps            | 218624      |
| train/                        |             |
|    approx_kl                  | 0.010306237 |
|    clip_fraction              | 0.111       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.61       |
|    explained_variance         | 0.917       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0272     |
|    n_updates                  | 300         |
|    policy_gradient_loss       | -0.00883    |
|    value_loss                 | 0.0166      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.663      |
|    cg_occasions_idle          | 932        |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 932        |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 1.41e+03   |
|    cg_occasions_used          | 474        |
|    cg_prbs_utilized           | 2e+03      |
|    cg_prbs_wasted_idle        | 7.53e+03   |
|    cg_prbs_wasted_partial     | 1.79e+03   |
|    cg_prbs_wasted_rep         | 42         |
|    deadline_violation_rate    | 0.0308     |
|    delivered_bytes            | 4.47e+05   |
|    dg_fallback_ratio          | 0.87       |
|    dg_prbs_allocated          | 1.32e+04   |
|    effective_bits_per_prb     | 146        |
|    gnb_cell_drx_sleep_ratio   | 0.00487    |
|    gnb_cell_dtx_sleep_ratio   | 0.57       |
|    gnb_energy_mj              | 1.21e+05   |
|    gnb_energy_mj_per_mb       | 2.72e+05   |
|    goodput_mbps               | 3.58       |
|    harq_nack_rate             | 0.0852     |
|    latency_mean_ms            | 3.48       |
|    latency_p50_ms             | 2.5        |
|    latency_p95_ms             | 12.1       |
|    latency_p999_ms            | 20.1       |
|    latency_p99_ms             | 17.4       |
|    mac_overhead_ratio         | 0.144      |
|    packet_drop_rate           | 0.0236     |
|    packets_delivered          | 997        |
|    packets_dropped            | 24         |
|    pdcch_dci_count            | 619        |
|    pdcch_dci_per_sec          | 619        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.152      |
|    prb_waste_ratio            | 0.848      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 1.14e+04   |
|    total_energy_mj_per_packet | 123        |
|    ue_energy_mj               | 753        |
|    ue_energy_mj_per_mb        | 1.69e+03   |
|    ue_sleep_ratio             | 0.25       |
|    ue_tx_ratio                | 0.0754     |
|    waste_share_idle           | 0.804      |
|    waste_share_partial        | 0.191      |
|    waste_share_repetition     | 0.00459    |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -41.3      |
| time/                         |            |
|    fps                        | 1057       |
|    iterations                 | 62         |
|    time_elapsed               | 210        |
|    total_timesteps            | 222208     |
| train/                        |            |
|    approx_kl                  | 0.01071421 |
|    clip_fraction              | 0.111      |
|    clip_range                 | 0.2        |
|    entropy_loss               | -6.56      |
|    explained_variance         | 0.903      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0201    |
|    n_updates                  | 305        |
|    policy_gradient_loss       | -0.00667   |
|    value_loss                 | 0.0199     |
| kpi/                          |             |
|    cg_idle_ratio              | 0.662       |
|    cg_occasions_idle          | 920         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 920         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.39e+03    |
|    cg_occasions_used          | 469         |
|    cg_prbs_utilized           | 1.99e+03    |
|    cg_prbs_wasted_idle        | 7.35e+03    |
|    cg_prbs_wasted_partial     | 1.71e+03    |
|    cg_prbs_wasted_rep         | 10          |
|    deadline_violation_rate    | 0.0224      |
|    delivered_bytes            | 4.03e+05    |
|    dg_fallback_ratio          | 0.861       |
|    dg_prbs_allocated          | 1.08e+04    |
|    effective_bits_per_prb     | 147         |
|    gnb_cell_drx_sleep_ratio   | 0.003       |
|    gnb_cell_dtx_sleep_ratio   | 0.598       |
|    gnb_energy_mj              | 1.18e+05    |
|    gnb_energy_mj_per_mb       | 2.94e+05    |
|    goodput_mbps               | 3.22        |
|    harq_nack_rate             | 0.0861      |
|    latency_mean_ms            | 3.1         |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 9.71        |
|    latency_p999_ms            | 17.8        |
|    latency_p99_ms             | 14.6        |
|    mac_overhead_ratio         | 0.146       |
|    packet_drop_rate           | 0.019       |
|    packets_delivered          | 908         |
|    packets_dropped            | 18          |
|    pdcch_dci_count            | 562         |
|    pdcch_dci_per_sec          | 562         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.158       |
|    prb_waste_ratio            | 0.842       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.11e+04    |
|    total_energy_mj_per_packet | 131         |
|    ue_energy_mj               | 736         |
|    ue_energy_mj_per_mb        | 1.83e+03    |
|    ue_sleep_ratio             | 0.254       |
|    ue_tx_ratio                | 0.0704      |
|    waste_share_idle           | 0.811       |
|    waste_share_partial        | 0.188       |
|    waste_share_repetition     | 0.00107     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -41         |
| time/                         |             |
|    fps                        | 1055        |
|    iterations                 | 63          |
|    time_elapsed               | 213         |
|    total_timesteps            | 225792      |
| train/                        |             |
|    approx_kl                  | 0.010085409 |
|    clip_fraction              | 0.09        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.49       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0161     |
|    n_updates                  | 310         |
|    policy_gradient_loss       | -0.00634    |
|    value_loss                 | 0.0212      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.652       |
|    cg_occasions_idle          | 927         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 927         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.42e+03    |
|    cg_occasions_used          | 494         |
|    cg_prbs_utilized           | 2.21e+03    |
|    cg_prbs_wasted_idle        | 7.56e+03    |
|    cg_prbs_wasted_partial     | 1.78e+03    |
|    cg_prbs_wasted_rep         | 24          |
|    deadline_violation_rate    | 0.0261      |
|    delivered_bytes            | 4.19e+05    |
|    dg_fallback_ratio          | 0.86        |
|    dg_prbs_allocated          | 1.18e+04    |
|    effective_bits_per_prb     | 143         |
|    gnb_cell_drx_sleep_ratio   | 0.00525     |
|    gnb_cell_dtx_sleep_ratio   | 0.594       |
|    gnb_energy_mj              | 1.19e+05    |
|    gnb_energy_mj_per_mb       | 2.85e+05    |
|    goodput_mbps               | 3.35        |
|    harq_nack_rate             | 0.0933      |
|    latency_mean_ms            | 3.46        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 11.9        |
|    latency_p999_ms            | 19.8        |
|    latency_p99_ms             | 17.8        |
|    mac_overhead_ratio         | 0.143       |
|    packet_drop_rate           | 0.0231      |
|    packets_delivered          | 950         |
|    packets_dropped            | 22.2        |
|    pdcch_dci_count            | 598         |
|    pdcch_dci_per_sec          | 598         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.161       |
|    prb_waste_ratio            | 0.839       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.16e+04    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 750         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.246       |
|    ue_tx_ratio                | 0.0749      |
|    waste_share_idle           | 0.807       |
|    waste_share_partial        | 0.19        |
|    waste_share_repetition     | 0.00259     |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -40.8       |
| time/                         |             |
|    fps                        | 1052        |
|    iterations                 | 64          |
|    time_elapsed               | 217         |
|    total_timesteps            | 229376      |
| train/                        |             |
|    approx_kl                  | 0.008417861 |
|    clip_fraction              | 0.0779      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -6.45       |
|    explained_variance         | 0.907       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0224     |
|    n_updates                  | 315         |
|    policy_gradient_loss       | -0.00632    |
|    value_loss                 | 0.0201      |
| kpi/                          |          |
|    cg_idle_ratio              | 0.624    |
|    cg_occasions_idle          | 942      |
|    cg_occasions_padding_bsr   | 0        |
|    cg_occasions_skipped       | 942      |
|    cg_occasions_suppressed    | 0        |
|    cg_occasions_total         | 1.51e+03 |
|    cg_occasions_used          | 568      |
|    cg_prbs_utilized           | 4.58e+03 |
|    cg_prbs_wasted_idle        | 4.39e+04 |
|    cg_prbs_wasted_partial     | 7.36e+03 |
|    cg_prbs_wasted_rep         | 1.35e+04 |
|    deadline_violation_rate    | 0.0979   |
|    delivered_bytes            | 4.25e+05 |
|    dg_fallback_ratio          | 0.551    |
|    dg_prbs_allocated          | 1.02e+04 |
|    effective_bits_per_prb     | 42.9     |
|    gnb_cell_drx_sleep_ratio   | 0.0801   |
|    gnb_cell_dtx_sleep_ratio   | 0.429    |
|    gnb_energy_mj              | 1.41e+05 |
|    gnb_energy_mj_per_mb       | 3.33e+05 |
|    goodput_mbps               | 3.4      |
|    harq_nack_rate             | 0.203    |
|    latency_mean_ms            | 3.97     |
|    latency_p50_ms             | 3.5      |
|    latency_p95_ms             | 10.4     |
|    latency_p999_ms            | 19       |
|    latency_p99_ms             | 15.9     |
|    mac_overhead_ratio         | 0.446    |
|    packet_drop_rate           | 0.064    |
|    packets_delivered          | 943      |
|    packets_dropped            | 64.2     |
|    pdcch_dci_count            | 1.08e+03 |
|    pdcch_dci_per_sec          | 1.08e+03 |
|    prb_collision_ratio        | 0.0193   |
|    prb_utilization_efficiency | 0.0595   |
|    prb_waste_ratio            | 0.941    |
|    slots                      | 2e+03    |
|    total_cg_prbs_allocated    | 6.93e+04 |
|    total_energy_mj_per_packet | 151      |
|    ue_energy_mj               | 961      |
|    ue_energy_mj_per_mb        | 2.26e+03 |
|    ue_sleep_ratio             | 0.232    |
|    ue_tx_ratio                | 0.139    |
|    waste_share_idle           | 0.678    |
|    waste_share_partial        | 0.114    |
|    waste_share_repetition     | 0.208    |
| rollout/                      |          |
|    ep_len_mean                | 100      |
|    ep_rew_mean                | -126     |
| time/                         |          |
|    fps                        | 1358     |
|    iterations                 | 1        |
|    time_elapsed               | 2        |
|    total_timesteps            | 3584     |
| kpi/                          |              |
|    cg_idle_ratio              | 0.622        |
|    cg_occasions_idle          | 928          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 928          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.49e+03     |
|    cg_occasions_used          | 563          |
|    cg_prbs_utilized           | 4.31e+03     |
|    cg_prbs_wasted_idle        | 4.03e+04     |
|    cg_prbs_wasted_partial     | 6.61e+03     |
|    cg_prbs_wasted_rep         | 1.21e+04     |
|    deadline_violation_rate    | 0.0842       |
|    delivered_bytes            | 4.36e+05     |
|    dg_fallback_ratio          | 0.598        |
|    dg_prbs_allocated          | 1.05e+04     |
|    effective_bits_per_prb     | 47.4         |
|    gnb_cell_drx_sleep_ratio   | 0.0791       |
|    gnb_cell_dtx_sleep_ratio   | 0.436        |
|    gnb_energy_mj              | 1.4e+05      |
|    gnb_energy_mj_per_mb       | 3.23e+05     |
|    goodput_mbps               | 3.49         |
|    harq_nack_rate             | 0.188        |
|    latency_mean_ms            | 3.92         |
|    latency_p50_ms             | 3.38         |
|    latency_p95_ms             | 9.41         |
|    latency_p999_ms            | 18.2         |
|    latency_p99_ms             | 14.2         |
|    mac_overhead_ratio         | 0.42         |
|    packet_drop_rate           | 0.0579       |
|    packets_delivered          | 972          |
|    packets_dropped            | 59.5         |
|    pdcch_dci_count            | 1.1e+03      |
|    pdcch_dci_per_sec          | 1.1e+03      |
|    prb_collision_ratio        | 0.0185       |
|    prb_utilization_efficiency | 0.0581       |
|    prb_waste_ratio            | 0.942        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 6.33e+04     |
|    total_energy_mj_per_packet | 146          |
|    ue_energy_mj               | 949          |
|    ue_energy_mj_per_mb        | 2.18e+03     |
|    ue_sleep_ratio             | 0.228        |
|    ue_tx_ratio                | 0.141        |
|    waste_share_idle           | 0.682        |
|    waste_share_partial        | 0.113        |
|    waste_share_repetition     | 0.205        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -122         |
| time/                         |              |
|    fps                        | 1221         |
|    iterations                 | 2            |
|    time_elapsed               | 5            |
|    total_timesteps            | 7168         |
| train/                        |              |
|    approx_kl                  | 0.0071524405 |
|    clip_fraction              | 0.0811       |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10.8        |
|    explained_variance         | -0.139       |
|    learning_rate              | 0.0003       |
|    loss                       | 0.26         |
|    n_updates                  | 5            |
|    policy_gradient_loss       | -0.0122      |
|    value_loss                 | 0.957        |
| kpi/                          |             |
|    cg_idle_ratio              | 0.63        |
|    cg_occasions_idle          | 881         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 881         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.4e+03     |
|    cg_occasions_used          | 519         |
|    cg_prbs_utilized           | 4.21e+03    |
|    cg_prbs_wasted_idle        | 3.79e+04    |
|    cg_prbs_wasted_partial     | 6.01e+03    |
|    cg_prbs_wasted_rep         | 1.1e+04     |
|    deadline_violation_rate    | 0.0815      |
|    delivered_bytes            | 4.78e+05    |
|    dg_fallback_ratio          | 0.64        |
|    dg_prbs_allocated          | 1.2e+04     |
|    effective_bits_per_prb     | 53.9        |
|    gnb_cell_drx_sleep_ratio   | 0.0777      |
|    gnb_cell_dtx_sleep_ratio   | 0.407       |
|    gnb_energy_mj              | 1.43e+05    |
|    gnb_energy_mj_per_mb       | 3e+05       |
|    goodput_mbps               | 3.83        |
|    harq_nack_rate             | 0.179       |
|    latency_mean_ms            | 3.89        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 9.37        |
|    latency_p999_ms            | 19.5        |
|    latency_p99_ms             | 14.4        |
|    mac_overhead_ratio         | 0.374       |
|    packet_drop_rate           | 0.0528      |
|    packets_delivered          | 1.03e+03    |
|    packets_dropped            | 57.8        |
|    pdcch_dci_count            | 1.12e+03    |
|    pdcch_dci_per_sec          | 1.12e+03    |
|    prb_collision_ratio        | 0.0135      |
|    prb_utilization_efficiency | 0.06        |
|    prb_waste_ratio            | 0.94        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.91e+04    |
|    total_energy_mj_per_packet | 140         |
|    ue_energy_mj               | 943         |
|    ue_energy_mj_per_mb        | 1.98e+03    |
|    ue_sleep_ratio             | 0.228       |
|    ue_tx_ratio                | 0.135       |
|    waste_share_idle           | 0.69        |
|    waste_share_partial        | 0.11        |
|    waste_share_repetition     | 0.201       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -119        |
| time/                         |             |
|    fps                        | 1212        |
|    iterations                 | 3           |
|    time_elapsed               | 8           |
|    total_timesteps            | 10752       |
| train/                        |             |
|    approx_kl                  | 0.006049139 |
|    clip_fraction              | 0.0825      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.7       |
|    explained_variance         | 0.276       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.0382      |
|    n_updates                  | 10          |
|    policy_gradient_loss       | -0.0114     |
|    value_loss                 | 0.256       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.608       |
|    cg_occasions_idle          | 791         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 791         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.3e+03     |
|    cg_occasions_used          | 510         |
|    cg_prbs_utilized           | 3.94e+03    |
|    cg_prbs_wasted_idle        | 3.04e+04    |
|    cg_prbs_wasted_partial     | 5.39e+03    |
|    cg_prbs_wasted_rep         | 9.99e+03    |
|    deadline_violation_rate    | 0.0849      |
|    delivered_bytes            | 4.39e+05    |
|    dg_fallback_ratio          | 0.628       |
|    dg_prbs_allocated          | 1.09e+04    |
|    effective_bits_per_prb     | 58.1        |
|    gnb_cell_drx_sleep_ratio   | 0.105       |
|    gnb_cell_dtx_sleep_ratio   | 0.431       |
|    gnb_energy_mj              | 1.38e+05    |
|    gnb_energy_mj_per_mb       | 3.17e+05    |
|    goodput_mbps               | 3.51        |
|    harq_nack_rate             | 0.182       |
|    latency_mean_ms            | 3.87        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 9.07        |
|    latency_p999_ms            | 17.4        |
|    latency_p99_ms             | 14.1        |
|    mac_overhead_ratio         | 0.367       |
|    packet_drop_rate           | 0.0572      |
|    packets_delivered          | 971         |
|    packets_dropped            | 59.1        |
|    pdcch_dci_count            | 1.1e+03     |
|    pdcch_dci_per_sec          | 1.1e+03     |
|    prb_collision_ratio        | 0.0121      |
|    prb_utilization_efficiency | 0.0676      |
|    prb_waste_ratio            | 0.932       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 4.97e+04    |
|    total_energy_mj_per_packet | 144         |
|    ue_energy_mj               | 922         |
|    ue_energy_mj_per_mb        | 2.11e+03    |
|    ue_sleep_ratio             | 0.226       |
|    ue_tx_ratio                | 0.129       |
|    waste_share_idle           | 0.663       |
|    waste_share_partial        | 0.118       |
|    waste_share_repetition     | 0.219       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -115        |
| time/                         |             |
|    fps                        | 1184        |
|    iterations                 | 4           |
|    time_elapsed               | 12          |
|    total_timesteps            | 14336       |
| train/                        |             |
|    approx_kl                  | 0.007933952 |
|    clip_fraction              | 0.106       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.7       |
|    explained_variance         | 0.633       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.0134      |
|    n_updates                  | 15          |
|    policy_gradient_loss       | -0.0136     |
|    value_loss                 | 0.16        |
| kpi/                          |              |
|    cg_idle_ratio              | 0.62         |
|    cg_occasions_idle          | 777          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 777          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 1.26e+03     |
|    cg_occasions_used          | 479          |
|    cg_prbs_utilized           | 3.49e+03     |
|    cg_prbs_wasted_idle        | 2.8e+04      |
|    cg_prbs_wasted_partial     | 4.88e+03     |
|    cg_prbs_wasted_rep         | 8.38e+03     |
|    deadline_violation_rate    | 0.0879       |
|    delivered_bytes            | 4.21e+05     |
|    dg_fallback_ratio          | 0.652        |
|    dg_prbs_allocated          | 1.03e+04     |
|    effective_bits_per_prb     | 61.3         |
|    gnb_cell_drx_sleep_ratio   | 0.111        |
|    gnb_cell_dtx_sleep_ratio   | 0.431        |
|    gnb_energy_mj              | 1.37e+05     |
|    gnb_energy_mj_per_mb       | 3.27e+05     |
|    goodput_mbps               | 3.37         |
|    harq_nack_rate             | 0.168        |
|    latency_mean_ms            | 3.7          |
|    latency_p50_ms             | 3.12         |
|    latency_p95_ms             | 8.38         |
|    latency_p999_ms            | 16.6         |
|    latency_p99_ms             | 12.6         |
|    mac_overhead_ratio         | 0.352        |
|    packet_drop_rate           | 0.0645       |
|    packets_delivered          | 911          |
|    packets_dropped            | 61.8         |
|    pdcch_dci_count            | 1.07e+03     |
|    pdcch_dci_per_sec          | 1.07e+03     |
|    prb_collision_ratio        | 0.00504      |
|    prb_utilization_efficiency | 0.0692       |
|    prb_waste_ratio            | 0.931        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 4.48e+04     |
|    total_energy_mj_per_packet | 152          |
|    ue_energy_mj               | 895          |
|    ue_energy_mj_per_mb        | 2.13e+03     |
|    ue_sleep_ratio             | 0.226        |
|    ue_tx_ratio                | 0.122        |
|    waste_share_idle           | 0.68         |
|    waste_share_partial        | 0.118        |
|    waste_share_repetition     | 0.202        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -113         |
| time/                         |              |
|    fps                        | 1173         |
|    iterations                 | 5            |
|    time_elapsed               | 15           |
|    total_timesteps            | 17920        |
| train/                        |              |
|    approx_kl                  | 0.0076919296 |
|    clip_fraction              | 0.147        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10.7        |
|    explained_variance         | 0.766        |
|    learning_rate              | 0.0003       |
|    loss                       | 0.0111       |
|    n_updates                  | 20           |
|    policy_gradient_loss       | -0.0158      |
|    value_loss                 | 0.148        |
| kpi/                          |             |
|    cg_idle_ratio              | 0.599       |
|    cg_occasions_idle          | 682         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 682         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.14e+03    |
|    cg_occasions_used          | 454         |
|    cg_prbs_utilized           | 3.27e+03    |
|    cg_prbs_wasted_idle        | 2.4e+04     |
|    cg_prbs_wasted_partial     | 4.07e+03    |
|    cg_prbs_wasted_rep         | 7.8e+03     |
|    deadline_violation_rate    | 0.0929      |
|    delivered_bytes            | 4.29e+05    |
|    dg_fallback_ratio          | 0.69        |
|    dg_prbs_allocated          | 1.1e+04     |
|    effective_bits_per_prb     | 69.1        |
|    gnb_cell_drx_sleep_ratio   | 0.134       |
|    gnb_cell_dtx_sleep_ratio   | 0.43        |
|    gnb_energy_mj              | 1.36e+05    |
|    gnb_energy_mj_per_mb       | 3.18e+05    |
|    goodput_mbps               | 3.44        |
|    harq_nack_rate             | 0.151       |
|    latency_mean_ms            | 3.81        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 9           |
|    latency_p999_ms            | 17.9        |
|    latency_p99_ms             | 14          |
|    mac_overhead_ratio         | 0.312       |
|    packet_drop_rate           | 0.0695      |
|    packets_delivered          | 936         |
|    packets_dropped            | 69.2        |
|    pdcch_dci_count            | 1.09e+03    |
|    pdcch_dci_per_sec          | 1.09e+03    |
|    prb_collision_ratio        | 0.00348     |
|    prb_utilization_efficiency | 0.0702      |
|    prb_waste_ratio            | 0.93        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 3.92e+04    |
|    total_energy_mj_per_packet | 147         |
|    ue_energy_mj               | 888         |
|    ue_energy_mj_per_mb        | 2.08e+03    |
|    ue_sleep_ratio             | 0.221       |
|    ue_tx_ratio                | 0.12        |
|    waste_share_idle           | 0.669       |
|    waste_share_partial        | 0.114       |
|    waste_share_repetition     | 0.218       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -111        |
| time/                         |             |
|    fps                        | 1162        |
|    iterations                 | 6           |
|    time_elapsed               | 18          |
|    total_timesteps            | 21504       |
| train/                        |             |
|    approx_kl                  | 0.008924359 |
|    clip_fraction              | 0.148       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.6       |
|    explained_variance         | 0.838       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00639     |
|    n_updates                  | 25          |
|    policy_gradient_loss       | -0.017      |
|    value_loss                 | 0.124       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.6         |
|    cg_occasions_idle          | 651         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 651         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 1.08e+03    |
|    cg_occasions_used          | 434         |
|    cg_prbs_utilized           | 2.87e+03    |
|    cg_prbs_wasted_idle        | 1.98e+04    |
|    cg_prbs_wasted_partial     | 3.38e+03    |
|    cg_prbs_wasted_rep         | 6.29e+03    |
|    deadline_violation_rate    | 0.0975      |
|    delivered_bytes            | 4.24e+05    |
|    dg_fallback_ratio          | 0.718       |
|    dg_prbs_allocated          | 1.12e+04    |
|    effective_bits_per_prb     | 78.2        |
|    gnb_cell_drx_sleep_ratio   | 0.129       |
|    gnb_cell_dtx_sleep_ratio   | 0.403       |
|    gnb_energy_mj              | 1.38e+05    |
|    gnb_energy_mj_per_mb       | 3.29e+05    |
|    goodput_mbps               | 3.39        |
|    harq_nack_rate             | 0.148       |
|    latency_mean_ms            | 3.68        |
|    latency_p50_ms             | 3.25        |
|    latency_p95_ms             | 8.63        |
|    latency_p999_ms            | 16.5        |
|    latency_p99_ms             | 11.8        |
|    mac_overhead_ratio         | 0.281       |
|    packet_drop_rate           | 0.0629      |
|    packets_delivered          | 944         |
|    packets_dropped            | 62.7        |
|    pdcch_dci_count            | 1.07e+03    |
|    pdcch_dci_per_sec          | 1.07e+03    |
|    prb_collision_ratio        | 0.00181     |
|    prb_utilization_efficiency | 0.076       |
|    prb_waste_ratio            | 0.924       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 3.23e+04    |
|    total_energy_mj_per_packet | 148         |
|    ue_energy_mj               | 870         |
|    ue_energy_mj_per_mb        | 2.07e+03    |
|    ue_sleep_ratio             | 0.218       |
|    ue_tx_ratio                | 0.113       |
|    waste_share_idle           | 0.672       |
|    waste_share_partial        | 0.115       |
|    waste_share_repetition     | 0.213       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -110        |
| time/                         |             |
|    fps                        | 1162        |
|    iterations                 | 7           |
|    time_elapsed               | 21          |
|    total_timesteps            | 25088       |
| train/                        |             |
|    approx_kl                  | 0.009154916 |
|    clip_fraction              | 0.138       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.6       |
|    explained_variance         | 0.868       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00665     |
|    n_updates                  | 30          |
|    policy_gradient_loss       | -0.0157     |
|    value_loss                 | 0.116       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.591       |
|    cg_occasions_idle          | 575         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 575         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 972         |
|    cg_occasions_used          | 397         |
|    cg_prbs_utilized           | 2.61e+03    |
|    cg_prbs_wasted_idle        | 1.67e+04    |
|    cg_prbs_wasted_partial     | 3.14e+03    |
|    cg_prbs_wasted_rep         | 5.47e+03    |
|    deadline_violation_rate    | 0.104       |
|    delivered_bytes            | 4.04e+05    |
|    dg_fallback_ratio          | 0.725       |
|    dg_prbs_allocated          | 1.05e+04    |
|    effective_bits_per_prb     | 85          |
|    gnb_cell_drx_sleep_ratio   | 0.152       |
|    gnb_cell_dtx_sleep_ratio   | 0.439       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 3.31e+05    |
|    goodput_mbps               | 3.23        |
|    harq_nack_rate             | 0.15        |
|    latency_mean_ms            | 3.84        |
|    latency_p50_ms             | 3.44        |
|    latency_p95_ms             | 8.69        |
|    latency_p999_ms            | 17.4        |
|    latency_p99_ms             | 14.2        |
|    mac_overhead_ratio         | 0.278       |
|    packet_drop_rate           | 0.0813      |
|    packets_delivered          | 890         |
|    packets_dropped            | 78.6        |
|    pdcch_dci_count            | 1.06e+03    |
|    pdcch_dci_per_sec          | 1.06e+03    |
|    prb_collision_ratio        | 0.00372     |
|    prb_utilization_efficiency | 0.0818      |
|    prb_waste_ratio            | 0.918       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.79e+04    |
|    total_energy_mj_per_packet | 151         |
|    ue_energy_mj               | 858         |
|    ue_energy_mj_per_mb        | 2.13e+03    |
|    ue_sleep_ratio             | 0.213       |
|    ue_tx_ratio                | 0.108       |
|    waste_share_idle           | 0.661       |
|    waste_share_partial        | 0.124       |
|    waste_share_repetition     | 0.215       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -107        |
| time/                         |             |
|    fps                        | 1160        |
|    iterations                 | 8           |
|    time_elapsed               | 24          |
|    total_timesteps            | 28672       |
| train/                        |             |
|    approx_kl                  | 0.008684517 |
|    clip_fraction              | 0.129       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.5       |
|    explained_variance         | 0.879       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00244     |
|    n_updates                  | 35          |
|    policy_gradient_loss       | -0.0139     |
|    value_loss                 | 0.113       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.588       |
|    cg_occasions_idle          | 562         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 562         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 954         |
|    cg_occasions_used          | 393         |
|    cg_prbs_utilized           | 2.6e+03     |
|    cg_prbs_wasted_idle        | 1.4e+04     |
|    cg_prbs_wasted_partial     | 2.85e+03    |
|    cg_prbs_wasted_rep         | 4.01e+03    |
|    deadline_violation_rate    | 0.0963      |
|    delivered_bytes            | 4.24e+05    |
|    dg_fallback_ratio          | 0.765       |
|    dg_prbs_allocated          | 1.24e+04    |
|    effective_bits_per_prb     | 94.7        |
|    gnb_cell_drx_sleep_ratio   | 0.164       |
|    gnb_cell_dtx_sleep_ratio   | 0.417       |
|    gnb_energy_mj              | 1.35e+05    |
|    gnb_energy_mj_per_mb       | 3.2e+05     |
|    goodput_mbps               | 3.39        |
|    harq_nack_rate             | 0.131       |
|    latency_mean_ms            | 3.93        |
|    latency_p50_ms             | 3.5         |
|    latency_p95_ms             | 9.88        |
|    latency_p999_ms            | 17          |
|    latency_p99_ms             | 14.6        |
|    mac_overhead_ratio         | 0.239       |
|    packet_drop_rate           | 0.0741      |
|    packets_delivered          | 924         |
|    packets_dropped            | 73.5        |
|    pdcch_dci_count            | 1.08e+03    |
|    pdcch_dci_per_sec          | 1.08e+03    |
|    prb_collision_ratio        | 6.59e-05    |
|    prb_utilization_efficiency | 0.0918      |
|    prb_waste_ratio            | 0.908       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.35e+04    |
|    total_energy_mj_per_packet | 148         |
|    ue_energy_mj               | 849         |
|    ue_energy_mj_per_mb        | 2.01e+03    |
|    ue_sleep_ratio             | 0.221       |
|    ue_tx_ratio                | 0.104       |
|    waste_share_idle           | 0.672       |
|    waste_share_partial        | 0.136       |
|    waste_share_repetition     | 0.192       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -106        |
| time/                         |             |
|    fps                        | 1157        |
|    iterations                 | 9           |
|    time_elapsed               | 27          |
|    total_timesteps            | 32256       |
| train/                        |             |
|    approx_kl                  | 0.009240733 |
|    clip_fraction              | 0.135       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.4       |
|    explained_variance         | 0.887       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00301     |
|    n_updates                  | 40          |
|    policy_gradient_loss       | -0.0139     |
|    value_loss                 | 0.105       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.59        |
|    cg_occasions_idle          | 576         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 576         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 978         |
|    cg_occasions_used          | 401         |
|    cg_prbs_utilized           | 2.86e+03    |
|    cg_prbs_wasted_idle        | 1.39e+04    |
|    cg_prbs_wasted_partial     | 2.56e+03    |
|    cg_prbs_wasted_rep         | 4.06e+03    |
|    deadline_violation_rate    | 0.0814      |
|    delivered_bytes            | 4.89e+05    |
|    dg_fallback_ratio          | 0.759       |
|    dg_prbs_allocated          | 1.33e+04    |
|    effective_bits_per_prb     | 107         |
|    gnb_cell_drx_sleep_ratio   | 0.16        |
|    gnb_cell_dtx_sleep_ratio   | 0.43        |
|    gnb_energy_mj              | 1.34e+05    |
|    gnb_energy_mj_per_mb       | 2.76e+05    |
|    goodput_mbps               | 3.91        |
|    harq_nack_rate             | 0.131       |
|    latency_mean_ms            | 3.8         |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 8.5         |
|    latency_p999_ms            | 16.9        |
|    latency_p99_ms             | 13.5        |
|    mac_overhead_ratio         | 0.204       |
|    packet_drop_rate           | 0.0606      |
|    packets_delivered          | 1.06e+03    |
|    packets_dropped            | 68.2        |
|    pdcch_dci_count            | 1.11e+03    |
|    pdcch_dci_per_sec          | 1.11e+03    |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.102       |
|    prb_waste_ratio            | 0.898       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.34e+04    |
|    total_energy_mj_per_packet | 128         |
|    ue_energy_mj               | 864         |
|    ue_energy_mj_per_mb        | 1.78e+03    |
|    ue_sleep_ratio             | 0.207       |
|    ue_tx_ratio                | 0.108       |
|    waste_share_idle           | 0.677       |
|    waste_share_partial        | 0.125       |
|    waste_share_repetition     | 0.197       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -104        |
| time/                         |             |
|    fps                        | 1156        |
|    iterations                 | 10          |
|    time_elapsed               | 31          |
|    total_timesteps            | 35840       |
| train/                        |             |
|    approx_kl                  | 0.009344267 |
|    clip_fraction              | 0.128       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.3       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00967    |
|    n_updates                  | 45          |
|    policy_gradient_loss       | -0.0131     |
|    value_loss                 | 0.0917      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.585       |
|    cg_occasions_idle          | 564         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 564         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 964         |
|    cg_occasions_used          | 400         |
|    cg_prbs_utilized           | 2.52e+03    |
|    cg_prbs_wasted_idle        | 1.29e+04    |
|    cg_prbs_wasted_partial     | 2.51e+03    |
|    cg_prbs_wasted_rep         | 3.73e+03    |
|    deadline_violation_rate    | 0.0928      |
|    delivered_bytes            | 4.28e+05    |
|    dg_fallback_ratio          | 0.769       |
|    dg_prbs_allocated          | 1.23e+04    |
|    effective_bits_per_prb     | 101         |
|    gnb_cell_drx_sleep_ratio   | 0.155       |
|    gnb_cell_dtx_sleep_ratio   | 0.413       |
|    gnb_energy_mj              | 1.35e+05    |
|    gnb_energy_mj_per_mb       | 3.17e+05    |
|    goodput_mbps               | 3.43        |
|    harq_nack_rate             | 0.138       |
|    latency_mean_ms            | 3.88        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 9.14        |
|    latency_p999_ms            | 17.1        |
|    latency_p99_ms             | 13.6        |
|    mac_overhead_ratio         | 0.219       |
|    packet_drop_rate           | 0.0643      |
|    packets_delivered          | 923         |
|    packets_dropped            | 63.4        |
|    pdcch_dci_count            | 1.07e+03    |
|    pdcch_dci_per_sec          | 1.07e+03    |
|    prb_collision_ratio        | 0.000638    |
|    prb_utilization_efficiency | 0.0968      |
|    prb_waste_ratio            | 0.903       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 2.16e+04    |
|    total_energy_mj_per_packet | 148         |
|    ue_energy_mj               | 846         |
|    ue_energy_mj_per_mb        | 1.98e+03    |
|    ue_sleep_ratio             | 0.214       |
|    ue_tx_ratio                | 0.103       |
|    waste_share_idle           | 0.672       |
|    waste_share_partial        | 0.132       |
|    waste_share_repetition     | 0.196       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -102        |
| time/                         |             |
|    fps                        | 1149        |
|    iterations                 | 11          |
|    time_elapsed               | 34          |
|    total_timesteps            | 39424       |
| train/                        |             |
|    approx_kl                  | 0.006032785 |
|    clip_fraction              | 0.103       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.3       |
|    explained_variance         | 0.901       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.0103      |
|    n_updates                  | 50          |
|    policy_gradient_loss       | -0.00928    |
|    value_loss                 | 0.0985      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.585       |
|    cg_occasions_idle          | 534         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 534         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 911         |
|    cg_occasions_used          | 377         |
|    cg_prbs_utilized           | 2.26e+03    |
|    cg_prbs_wasted_idle        | 1.12e+04    |
|    cg_prbs_wasted_partial     | 2.06e+03    |
|    cg_prbs_wasted_rep         | 2.95e+03    |
|    deadline_violation_rate    | 0.0933      |
|    delivered_bytes            | 4.22e+05    |
|    dg_fallback_ratio          | 0.783       |
|    dg_prbs_allocated          | 1.28e+04    |
|    effective_bits_per_prb     | 108         |
|    gnb_cell_drx_sleep_ratio   | 0.172       |
|    gnb_cell_dtx_sleep_ratio   | 0.417       |
|    gnb_energy_mj              | 1.34e+05    |
|    gnb_energy_mj_per_mb       | 3.2e+05     |
|    goodput_mbps               | 3.38        |
|    harq_nack_rate             | 0.132       |
|    latency_mean_ms            | 3.85        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 9.25        |
|    latency_p999_ms            | 17          |
|    latency_p99_ms             | 13.5        |
|    mac_overhead_ratio         | 0.191       |
|    packet_drop_rate           | 0.0754      |
|    packets_delivered          | 913         |
|    packets_dropped            | 74          |
|    pdcch_dci_count            | 1.06e+03    |
|    pdcch_dci_per_sec          | 1.06e+03    |
|    prb_collision_ratio        | 0.000666    |
|    prb_utilization_efficiency | 0.105       |
|    prb_waste_ratio            | 0.895       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.85e+04    |
|    total_energy_mj_per_packet | 149         |
|    ue_energy_mj               | 831         |
|    ue_energy_mj_per_mb        | 1.98e+03    |
|    ue_sleep_ratio             | 0.224       |
|    ue_tx_ratio                | 0.0995      |
|    waste_share_idle           | 0.691       |
|    waste_share_partial        | 0.127       |
|    waste_share_repetition     | 0.182       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -101        |
| time/                         |             |
|    fps                        | 1131        |
|    iterations                 | 12          |
|    time_elapsed               | 38          |
|    total_timesteps            | 43008       |
| train/                        |             |
|    approx_kl                  | 0.008969026 |
|    clip_fraction              | 0.106       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -10.2       |
|    explained_variance         | 0.896       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00756    |
|    n_updates                  | 55          |
|    policy_gradient_loss       | -0.0122     |
|    value_loss                 | 0.0919      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.58         |
|    cg_occasions_idle          | 514          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 514          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 886          |
|    cg_occasions_used          | 372          |
|    cg_prbs_utilized           | 2.36e+03     |
|    cg_prbs_wasted_idle        | 1.16e+04     |
|    cg_prbs_wasted_partial     | 2.21e+03     |
|    cg_prbs_wasted_rep         | 3.03e+03     |
|    deadline_violation_rate    | 0.0899       |
|    delivered_bytes            | 4.31e+05     |
|    dg_fallback_ratio          | 0.794        |
|    dg_prbs_allocated          | 1.18e+04     |
|    effective_bits_per_prb     | 111          |
|    gnb_cell_drx_sleep_ratio   | 0.17         |
|    gnb_cell_dtx_sleep_ratio   | 0.439        |
|    gnb_energy_mj              | 1.32e+05     |
|    gnb_energy_mj_per_mb       | 3.07e+05     |
|    goodput_mbps               | 3.45         |
|    harq_nack_rate             | 0.13         |
|    latency_mean_ms            | 3.69         |
|    latency_p50_ms             | 3.38         |
|    latency_p95_ms             | 8.49         |
|    latency_p999_ms            | 16.2         |
|    latency_p99_ms             | 12.2         |
|    mac_overhead_ratio         | 0.187        |
|    packet_drop_rate           | 0.0645       |
|    packets_delivered          | 926          |
|    packets_dropped            | 63.8         |
|    pdcch_dci_count            | 1.05e+03     |
|    pdcch_dci_per_sec          | 1.05e+03     |
|    prb_collision_ratio        | 0.00102      |
|    prb_utilization_efficiency | 0.104        |
|    prb_waste_ratio            | 0.896        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 1.92e+04     |
|    total_energy_mj_per_packet | 143          |
|    ue_energy_mj               | 832          |
|    ue_energy_mj_per_mb        | 1.93e+03     |
|    ue_sleep_ratio             | 0.215        |
|    ue_tx_ratio                | 0.0987       |
|    waste_share_idle           | 0.688        |
|    waste_share_partial        | 0.131        |
|    waste_share_repetition     | 0.181        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -99.8        |
| time/                         |              |
|    fps                        | 1131         |
|    iterations                 | 13           |
|    time_elapsed               | 41           |
|    total_timesteps            | 46592        |
| train/                        |              |
|    approx_kl                  | 0.0077608796 |
|    clip_fraction              | 0.112        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10.1        |
|    explained_variance         | 0.901        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.00404     |
|    n_updates                  | 60           |
|    policy_gradient_loss       | -0.0111      |
|    value_loss                 | 0.0914       |
| kpi/                          |              |
|    cg_idle_ratio              | 0.573        |
|    cg_occasions_idle          | 485          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 485          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 844          |
|    cg_occasions_used          | 360          |
|    cg_prbs_utilized           | 2.08e+03     |
|    cg_prbs_wasted_idle        | 9.72e+03     |
|    cg_prbs_wasted_partial     | 2.07e+03     |
|    cg_prbs_wasted_rep         | 2.79e+03     |
|    deadline_violation_rate    | 0.0899       |
|    delivered_bytes            | 3.96e+05     |
|    dg_fallback_ratio          | 0.786        |
|    dg_prbs_allocated          | 1.13e+04     |
|    effective_bits_per_prb     | 113          |
|    gnb_cell_drx_sleep_ratio   | 0.173        |
|    gnb_cell_dtx_sleep_ratio   | 0.445        |
|    gnb_energy_mj              | 1.31e+05     |
|    gnb_energy_mj_per_mb       | 3.36e+05     |
|    goodput_mbps               | 3.17         |
|    harq_nack_rate             | 0.14         |
|    latency_mean_ms            | 3.65         |
|    latency_p50_ms             | 3.25         |
|    latency_p95_ms             | 8.34         |
|    latency_p999_ms            | 14.3         |
|    latency_p99_ms             | 11.3         |
|    mac_overhead_ratio         | 0.205        |
|    packet_drop_rate           | 0.0533       |
|    packets_delivered          | 894          |
|    packets_dropped            | 50.5         |
|    pdcch_dci_count            | 1.02e+03     |
|    pdcch_dci_per_sec          | 1.02e+03     |
|    prb_collision_ratio        | 0.00168      |
|    prb_utilization_efficiency | 0.111        |
|    prb_waste_ratio            | 0.889        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 1.67e+04     |
|    total_energy_mj_per_packet | 149          |
|    ue_energy_mj               | 820          |
|    ue_energy_mj_per_mb        | 2.1e+03      |
|    ue_sleep_ratio             | 0.22         |
|    ue_tx_ratio                | 0.095        |
|    waste_share_idle           | 0.667        |
|    waste_share_partial        | 0.143        |
|    waste_share_repetition     | 0.19         |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -98.8        |
| time/                         |              |
|    fps                        | 1123         |
|    iterations                 | 14           |
|    time_elapsed               | 44           |
|    total_timesteps            | 50176        |
| train/                        |              |
|    approx_kl                  | 0.0092047425 |
|    clip_fraction              | 0.113        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -10          |
|    explained_variance         | 0.9          |
|    learning_rate              | 0.0003       |
|    loss                       | -2.82e-05    |
|    n_updates                  | 65           |
|    policy_gradient_loss       | -0.0114      |
|    value_loss                 | 0.0913       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.563       |
|    cg_occasions_idle          | 440         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 440         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 782         |
|    cg_occasions_used          | 341         |
|    cg_prbs_utilized           | 2.09e+03    |
|    cg_prbs_wasted_idle        | 8.8e+03     |
|    cg_prbs_wasted_partial     | 2.04e+03    |
|    cg_prbs_wasted_rep         | 2.59e+03    |
|    deadline_violation_rate    | 0.0845      |
|    delivered_bytes            | 4.21e+05    |
|    dg_fallback_ratio          | 0.802       |
|    dg_prbs_allocated          | 1.24e+04    |
|    effective_bits_per_prb     | 121         |
|    gnb_cell_drx_sleep_ratio   | 0.17        |
|    gnb_cell_dtx_sleep_ratio   | 0.435       |
|    gnb_energy_mj              | 1.32e+05    |
|    gnb_energy_mj_per_mb       | 3.16e+05    |
|    goodput_mbps               | 3.37        |
|    harq_nack_rate             | 0.124       |
|    latency_mean_ms            | 3.74        |
|    latency_p50_ms             | 3.31        |
|    latency_p95_ms             | 8.66        |
|    latency_p999_ms            | 17.5        |
|    latency_p99_ms             | 13.6        |
|    mac_overhead_ratio         | 0.19        |
|    packet_drop_rate           | 0.0676      |
|    packets_delivered          | 921         |
|    packets_dropped            | 66.8        |
|    pdcch_dci_count            | 1.05e+03    |
|    pdcch_dci_per_sec          | 1.05e+03    |
|    prb_collision_ratio        | 7.86e-05    |
|    prb_utilization_efficiency | 0.117       |
|    prb_waste_ratio            | 0.883       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.55e+04    |
|    total_energy_mj_per_packet | 145         |
|    ue_energy_mj               | 818         |
|    ue_energy_mj_per_mb        | 1.95e+03    |
|    ue_sleep_ratio             | 0.228       |
|    ue_tx_ratio                | 0.0949      |
|    waste_share_idle           | 0.655       |
|    waste_share_partial        | 0.152       |
|    waste_share_repetition     | 0.193       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -97         |
| time/                         |             |
|    fps                        | 1107        |
|    iterations                 | 15          |
|    time_elapsed               | 48          |
|    total_timesteps            | 53760       |
| train/                        |             |
|    approx_kl                  | 0.008329557 |
|    clip_fraction              | 0.0948      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.96       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0066     |
|    n_updates                  | 70          |
|    policy_gradient_loss       | -0.00884    |
|    value_loss                 | 0.0871      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.536        |
|    cg_occasions_idle          | 395          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 395          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 736          |
|    cg_occasions_used          | 342          |
|    cg_prbs_utilized           | 2.1e+03      |
|    cg_prbs_wasted_idle        | 7.71e+03     |
|    cg_prbs_wasted_partial     | 2.04e+03     |
|    cg_prbs_wasted_rep         | 2.32e+03     |
|    deadline_violation_rate    | 0.0861       |
|    delivered_bytes            | 4.27e+05     |
|    dg_fallback_ratio          | 0.821        |
|    dg_prbs_allocated          | 1.31e+04     |
|    effective_bits_per_prb     | 126          |
|    gnb_cell_drx_sleep_ratio   | 0.184        |
|    gnb_cell_dtx_sleep_ratio   | 0.426        |
|    gnb_energy_mj              | 1.32e+05     |
|    gnb_energy_mj_per_mb       | 3.1e+05      |
|    goodput_mbps               | 3.42         |
|    harq_nack_rate             | 0.117        |
|    latency_mean_ms            | 3.75         |
|    latency_p50_ms             | 3.38         |
|    latency_p95_ms             | 8.25         |
|    latency_p999_ms            | 15.7         |
|    latency_p99_ms             | 12.7         |
|    mac_overhead_ratio         | 0.188        |
|    packet_drop_rate           | 0.0672       |
|    packets_delivered          | 945          |
|    packets_dropped            | 68           |
|    pdcch_dci_count            | 1.05e+03     |
|    pdcch_dci_per_sec          | 1.05e+03     |
|    prb_collision_ratio        | 0.000852     |
|    prb_utilization_efficiency | 0.118        |
|    prb_waste_ratio            | 0.882        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 1.42e+04     |
|    total_energy_mj_per_packet | 141          |
|    ue_energy_mj               | 826          |
|    ue_energy_mj_per_mb        | 1.94e+03     |
|    ue_sleep_ratio             | 0.215        |
|    ue_tx_ratio                | 0.0944       |
|    waste_share_idle           | 0.639        |
|    waste_share_partial        | 0.169        |
|    waste_share_repetition     | 0.192        |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -96.2        |
| time/                         |              |
|    fps                        | 1103         |
|    iterations                 | 16           |
|    time_elapsed               | 51           |
|    total_timesteps            | 57344        |
| train/                        |              |
|    approx_kl                  | 0.0081816595 |
|    clip_fraction              | 0.0989       |
|    clip_range                 | 0.2          |
|    entropy_loss               | -9.89        |
|    explained_variance         | 0.905        |
|    learning_rate              | 0.0003       |
|    loss                       | -0.0132      |
|    n_updates                  | 75           |
|    policy_gradient_loss       | -0.0116      |
|    value_loss                 | 0.0855       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.553       |
|    cg_occasions_idle          | 417         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 417         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 754         |
|    cg_occasions_used          | 336         |
|    cg_prbs_utilized           | 1.94e+03    |
|    cg_prbs_wasted_idle        | 7.85e+03    |
|    cg_prbs_wasted_partial     | 2.01e+03    |
|    cg_prbs_wasted_rep         | 2.28e+03    |
|    deadline_violation_rate    | 0.0722      |
|    delivered_bytes            | 4.71e+05    |
|    dg_fallback_ratio          | 0.844       |
|    dg_prbs_allocated          | 1.49e+04    |
|    effective_bits_per_prb     | 130         |
|    gnb_cell_drx_sleep_ratio   | 0.165       |
|    gnb_cell_dtx_sleep_ratio   | 0.424       |
|    gnb_energy_mj              | 1.33e+05    |
|    gnb_energy_mj_per_mb       | 2.84e+05    |
|    goodput_mbps               | 3.77        |
|    harq_nack_rate             | 0.122       |
|    latency_mean_ms            | 3.75        |
|    latency_p50_ms             | 3.38        |
|    latency_p95_ms             | 8.38        |
|    latency_p999_ms            | 17          |
|    latency_p99_ms             | 13.6        |
|    mac_overhead_ratio         | 0.172       |
|    packet_drop_rate           | 0.0535      |
|    packets_delivered          | 1.02e+03    |
|    packets_dropped            | 57.2        |
|    pdcch_dci_count            | 1.08e+03    |
|    pdcch_dci_per_sec          | 1.08e+03    |
|    prb_collision_ratio        | 0.000307    |
|    prb_utilization_efficiency | 0.119       |
|    prb_waste_ratio            | 0.881       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.41e+04    |
|    total_energy_mj_per_packet | 132         |
|    ue_energy_mj               | 833         |
|    ue_energy_mj_per_mb        | 1.77e+03    |
|    ue_sleep_ratio             | 0.219       |
|    ue_tx_ratio                | 0.0956      |
|    waste_share_idle           | 0.646       |
|    waste_share_partial        | 0.166       |
|    waste_share_repetition     | 0.189       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -95.2       |
| time/                         |             |
|    fps                        | 1098        |
|    iterations                 | 17          |
|    time_elapsed               | 55          |
|    total_timesteps            | 60928       |
| train/                        |             |
|    approx_kl                  | 0.008298917 |
|    clip_fraction              | 0.0794      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.82       |
|    explained_variance         | 0.913       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00222    |
|    n_updates                  | 80          |
|    policy_gradient_loss       | -0.0096     |
|    value_loss                 | 0.0771      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.556       |
|    cg_occasions_idle          | 433         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 433         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 776         |
|    cg_occasions_used          | 343         |
|    cg_prbs_utilized           | 1.82e+03    |
|    cg_prbs_wasted_idle        | 7.39e+03    |
|    cg_prbs_wasted_partial     | 1.9e+03     |
|    cg_prbs_wasted_rep         | 1.85e+03    |
|    deadline_violation_rate    | 0.0747      |
|    delivered_bytes            | 4.26e+05    |
|    dg_fallback_ratio          | 0.843       |
|    dg_prbs_allocated          | 1.26e+04    |
|    effective_bits_per_prb     | 133         |
|    gnb_cell_drx_sleep_ratio   | 0.168       |
|    gnb_cell_dtx_sleep_ratio   | 0.432       |
|    gnb_energy_mj              | 1.32e+05    |
|    gnb_energy_mj_per_mb       | 3.14e+05    |
|    goodput_mbps               | 3.41        |
|    harq_nack_rate             | 0.114       |
|    latency_mean_ms            | 3.56        |
|    latency_p50_ms             | 3.06        |
|    latency_p95_ms             | 8.22        |
|    latency_p999_ms            | 16.3        |
|    latency_p99_ms             | 12.3        |
|    mac_overhead_ratio         | 0.174       |
|    packet_drop_rate           | 0.0558      |
|    packets_delivered          | 934         |
|    packets_dropped            | 54.5        |
|    pdcch_dci_count            | 1.01e+03    |
|    pdcch_dci_per_sec          | 1.01e+03    |
|    prb_collision_ratio        | 6.07e-05    |
|    prb_utilization_efficiency | 0.118       |
|    prb_waste_ratio            | 0.882       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.3e+04     |
|    total_energy_mj_per_packet | 143         |
|    ue_energy_mj               | 808         |
|    ue_energy_mj_per_mb        | 1.92e+03    |
|    ue_sleep_ratio             | 0.225       |
|    ue_tx_ratio                | 0.0897      |
|    waste_share_idle           | 0.661       |
|    waste_share_partial        | 0.171       |
|    waste_share_repetition     | 0.168       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -93.4       |
| time/                         |             |
|    fps                        | 1098        |
|    iterations                 | 18          |
|    time_elapsed               | 58          |
|    total_timesteps            | 64512       |
| train/                        |             |
|    approx_kl                  | 0.008513762 |
|    clip_fraction              | 0.0942      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.77       |
|    explained_variance         | 0.9         |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00767    |
|    n_updates                  | 85          |
|    policy_gradient_loss       | -0.0116     |
|    value_loss                 | 0.0877      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.495       |
|    cg_occasions_idle          | 370         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 370         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 747         |
|    cg_occasions_used          | 376         |
|    cg_prbs_utilized           | 2.04e+03    |
|    cg_prbs_wasted_idle        | 6.24e+03    |
|    cg_prbs_wasted_partial     | 2e+03       |
|    cg_prbs_wasted_rep         | 1.91e+03    |
|    deadline_violation_rate    | 0.0709      |
|    delivered_bytes            | 4.75e+05    |
|    dg_fallback_ratio          | 0.84        |
|    dg_prbs_allocated          | 1.46e+04    |
|    effective_bits_per_prb     | 142         |
|    gnb_cell_drx_sleep_ratio   | 0.161       |
|    gnb_cell_dtx_sleep_ratio   | 0.441       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 2.78e+05    |
|    goodput_mbps               | 3.8         |
|    harq_nack_rate             | 0.119       |
|    latency_mean_ms            | 3.72        |
|    latency_p50_ms             | 3.25        |
|    latency_p95_ms             | 9.39        |
|    latency_p999_ms            | 17.1        |
|    latency_p99_ms             | 14.9        |
|    mac_overhead_ratio         | 0.165       |
|    packet_drop_rate           | 0.0514      |
|    packets_delivered          | 1.01e+03    |
|    packets_dropped            | 55.2        |
|    pdcch_dci_count            | 1.03e+03    |
|    pdcch_dci_per_sec          | 1.03e+03    |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.144       |
|    prb_waste_ratio            | 0.856       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.22e+04    |
|    total_energy_mj_per_packet | 131         |
|    ue_energy_mj               | 823         |
|    ue_energy_mj_per_mb        | 1.74e+03    |
|    ue_sleep_ratio             | 0.229       |
|    ue_tx_ratio                | 0.0958      |
|    waste_share_idle           | 0.611       |
|    waste_share_partial        | 0.2         |
|    waste_share_repetition     | 0.189       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -92.6       |
| time/                         |             |
|    fps                        | 1102        |
|    iterations                 | 19          |
|    time_elapsed               | 61          |
|    total_timesteps            | 68096       |
| train/                        |             |
|    approx_kl                  | 0.008485104 |
|    clip_fraction              | 0.0908      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.69       |
|    explained_variance         | 0.912       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00119     |
|    n_updates                  | 90          |
|    policy_gradient_loss       | -0.00946    |
|    value_loss                 | 0.0725      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.522       |
|    cg_occasions_idle          | 375         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 375         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 718         |
|    cg_occasions_used          | 342         |
|    cg_prbs_utilized           | 1.8e+03     |
|    cg_prbs_wasted_idle        | 6.35e+03    |
|    cg_prbs_wasted_partial     | 2.09e+03    |
|    cg_prbs_wasted_rep         | 1.74e+03    |
|    deadline_violation_rate    | 0.0634      |
|    delivered_bytes            | 4.44e+05    |
|    dg_fallback_ratio          | 0.85        |
|    dg_prbs_allocated          | 1.35e+04    |
|    effective_bits_per_prb     | 139         |
|    gnb_cell_drx_sleep_ratio   | 0.14        |
|    gnb_cell_dtx_sleep_ratio   | 0.457       |
|    gnb_energy_mj              | 1.3e+05     |
|    gnb_energy_mj_per_mb       | 2.93e+05    |
|    goodput_mbps               | 3.55        |
|    harq_nack_rate             | 0.111       |
|    latency_mean_ms            | 3.54        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 8.84        |
|    latency_p999_ms            | 16.4        |
|    latency_p99_ms             | 12.6        |
|    mac_overhead_ratio         | 0.166       |
|    packet_drop_rate           | 0.0434      |
|    packets_delivered          | 979         |
|    packets_dropped            | 44.5        |
|    pdcch_dci_count            | 1.02e+03    |
|    pdcch_dci_per_sec          | 1.02e+03    |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.132       |
|    prb_waste_ratio            | 0.868       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.2e+04     |
|    total_energy_mj_per_packet | 134         |
|    ue_energy_mj               | 812         |
|    ue_energy_mj_per_mb        | 1.83e+03    |
|    ue_sleep_ratio             | 0.228       |
|    ue_tx_ratio                | 0.0907      |
|    waste_share_idle           | 0.624       |
|    waste_share_partial        | 0.205       |
|    waste_share_repetition     | 0.171       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -91.6       |
| time/                         |             |
|    fps                        | 1101        |
|    iterations                 | 20          |
|    time_elapsed               | 65          |
|    total_timesteps            | 71680       |
| train/                        |             |
|    approx_kl                  | 0.010409345 |
|    clip_fraction              | 0.147       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.58       |
|    explained_variance         | 0.917       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0254     |
|    n_updates                  | 95          |
|    policy_gradient_loss       | -0.0132     |
|    value_loss                 | 0.0699      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.508       |
|    cg_occasions_idle          | 364         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 364         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 715         |
|    cg_occasions_used          | 351         |
|    cg_prbs_utilized           | 1.79e+03    |
|    cg_prbs_wasted_idle        | 5.62e+03    |
|    cg_prbs_wasted_partial     | 1.86e+03    |
|    cg_prbs_wasted_rep         | 1.4e+03     |
|    deadline_violation_rate    | 0.0599      |
|    delivered_bytes            | 4.27e+05    |
|    dg_fallback_ratio          | 0.852       |
|    dg_prbs_allocated          | 1.31e+04    |
|    effective_bits_per_prb     | 144         |
|    gnb_cell_drx_sleep_ratio   | 0.138       |
|    gnb_cell_dtx_sleep_ratio   | 0.466       |
|    gnb_energy_mj              | 1.29e+05    |
|    gnb_energy_mj_per_mb       | 3.03e+05    |
|    goodput_mbps               | 3.41        |
|    harq_nack_rate             | 0.111       |
|    latency_mean_ms            | 3.48        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 8.12        |
|    latency_p999_ms            | 15.8        |
|    latency_p99_ms             | 11.8        |
|    mac_overhead_ratio         | 0.165       |
|    packet_drop_rate           | 0.0375      |
|    packets_delivered          | 941         |
|    packets_dropped            | 37          |
|    pdcch_dci_count            | 1e+03       |
|    pdcch_dci_per_sec          | 1e+03       |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.141       |
|    prb_waste_ratio            | 0.859       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.07e+04    |
|    total_energy_mj_per_packet | 138         |
|    ue_energy_mj               | 806         |
|    ue_energy_mj_per_mb        | 1.89e+03    |
|    ue_sleep_ratio             | 0.226       |
|    ue_tx_ratio                | 0.0881      |
|    waste_share_idle           | 0.63        |
|    waste_share_partial        | 0.21        |
|    waste_share_repetition     | 0.16        |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -89.2       |
| time/                         |             |
|    fps                        | 1101        |
|    iterations                 | 21          |
|    time_elapsed               | 68          |
|    total_timesteps            | 75264       |
| train/                        |             |
|    approx_kl                  | 0.010028125 |
|    clip_fraction              | 0.114       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.46       |
|    explained_variance         | 0.899       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0124     |
|    n_updates                  | 100         |
|    policy_gradient_loss       | -0.00983    |
|    value_loss                 | 0.068       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.526       |
|    cg_occasions_idle          | 394         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 394         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 747         |
|    cg_occasions_used          | 354         |
|    cg_prbs_utilized           | 1.82e+03    |
|    cg_prbs_wasted_idle        | 5.99e+03    |
|    cg_prbs_wasted_partial     | 1.86e+03    |
|    cg_prbs_wasted_rep         | 1.5e+03     |
|    deadline_violation_rate    | 0.0614      |
|    delivered_bytes            | 4.07e+05    |
|    dg_fallback_ratio          | 0.845       |
|    dg_prbs_allocated          | 1.26e+04    |
|    effective_bits_per_prb     | 137         |
|    gnb_cell_drx_sleep_ratio   | 0.12        |
|    gnb_cell_dtx_sleep_ratio   | 0.454       |
|    gnb_energy_mj              | 1.31e+05    |
|    gnb_energy_mj_per_mb       | 3.23e+05    |
|    goodput_mbps               | 3.25        |
|    harq_nack_rate             | 0.109       |
|    latency_mean_ms            | 3.37        |
|    latency_p50_ms             | 3.06        |
|    latency_p95_ms             | 7.88        |
|    latency_p999_ms            | 16.8        |
|    latency_p99_ms             | 12.5        |
|    mac_overhead_ratio         | 0.173       |
|    packet_drop_rate           | 0.0411      |
|    packets_delivered          | 921         |
|    packets_dropped            | 39.5        |
|    pdcch_dci_count            | 981         |
|    pdcch_dci_per_sec          | 981         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.134       |
|    prb_waste_ratio            | 0.866       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.12e+04    |
|    total_energy_mj_per_packet | 143         |
|    ue_energy_mj               | 799         |
|    ue_energy_mj_per_mb        | 1.98e+03    |
|    ue_sleep_ratio             | 0.234       |
|    ue_tx_ratio                | 0.0878      |
|    waste_share_idle           | 0.641       |
|    waste_share_partial        | 0.199       |
|    waste_share_repetition     | 0.16        |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -85.3       |
| time/                         |             |
|    fps                        | 1100        |
|    iterations                 | 22          |
|    time_elapsed               | 71          |
|    total_timesteps            | 78848       |
| train/                        |             |
|    approx_kl                  | 0.011368065 |
|    clip_fraction              | 0.135       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.38       |
|    explained_variance         | 0.899       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0114     |
|    n_updates                  | 105         |
|    policy_gradient_loss       | -0.0125     |
|    value_loss                 | 0.0662      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.497       |
|    cg_occasions_idle          | 366         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 366         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 736         |
|    cg_occasions_used          | 369         |
|    cg_prbs_utilized           | 1.81e+03    |
|    cg_prbs_wasted_idle        | 4.89e+03    |
|    cg_prbs_wasted_partial     | 2.1e+03     |
|    cg_prbs_wasted_rep         | 1.28e+03    |
|    deadline_violation_rate    | 0.0548      |
|    delivered_bytes            | 4.47e+05    |
|    dg_fallback_ratio          | 0.858       |
|    dg_prbs_allocated          | 1.34e+04    |
|    effective_bits_per_prb     | 153         |
|    gnb_cell_drx_sleep_ratio   | 0.117       |
|    gnb_cell_dtx_sleep_ratio   | 0.465       |
|    gnb_energy_mj              | 1.3e+05     |
|    gnb_energy_mj_per_mb       | 2.91e+05    |
|    goodput_mbps               | 3.57        |
|    harq_nack_rate             | 0.106       |
|    latency_mean_ms            | 3.15        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 7.12        |
|    latency_p999_ms            | 15.4        |
|    latency_p99_ms             | 10.5        |
|    mac_overhead_ratio         | 0.174       |
|    packet_drop_rate           | 0.0371      |
|    packets_delivered          | 989         |
|    packets_dropped            | 38          |
|    pdcch_dci_count            | 979         |
|    pdcch_dci_per_sec          | 979         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.155       |
|    prb_waste_ratio            | 0.845       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.01e+04    |
|    total_energy_mj_per_packet | 132         |
|    ue_energy_mj               | 801         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.238       |
|    ue_tx_ratio                | 0.0889      |
|    waste_share_idle           | 0.59        |
|    waste_share_partial        | 0.255       |
|    waste_share_repetition     | 0.155       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -83.4       |
| time/                         |             |
|    fps                        | 1100        |
|    iterations                 | 23          |
|    time_elapsed               | 74          |
|    total_timesteps            | 82432       |
| train/                        |             |
|    approx_kl                  | 0.010767379 |
|    clip_fraction              | 0.12        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.26       |
|    explained_variance         | 0.903       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0123     |
|    n_updates                  | 110         |
|    policy_gradient_loss       | -0.0108     |
|    value_loss                 | 0.0583      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.503       |
|    cg_occasions_idle          | 356         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 356         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 706         |
|    cg_occasions_used          | 350         |
|    cg_prbs_utilized           | 1.63e+03    |
|    cg_prbs_wasted_idle        | 5.34e+03    |
|    cg_prbs_wasted_partial     | 2.2e+03     |
|    cg_prbs_wasted_rep         | 1.35e+03    |
|    deadline_violation_rate    | 0.053       |
|    delivered_bytes            | 4.03e+05    |
|    dg_fallback_ratio          | 0.865       |
|    dg_prbs_allocated          | 1.19e+04    |
|    effective_bits_per_prb     | 144         |
|    gnb_cell_drx_sleep_ratio   | 0.106       |
|    gnb_cell_dtx_sleep_ratio   | 0.467       |
|    gnb_energy_mj              | 1.3e+05     |
|    gnb_energy_mj_per_mb       | 3.23e+05    |
|    goodput_mbps               | 3.22        |
|    harq_nack_rate             | 0.104       |
|    latency_mean_ms            | 3.09        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 7.21        |
|    latency_p999_ms            | 13.4        |
|    latency_p99_ms             | 11.1        |
|    mac_overhead_ratio         | 0.193       |
|    packet_drop_rate           | 0.0339      |
|    packets_delivered          | 906         |
|    packets_dropped            | 31.5        |
|    pdcch_dci_count            | 911         |
|    pdcch_dci_per_sec          | 911         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.128       |
|    prb_waste_ratio            | 0.872       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.05e+04    |
|    total_energy_mj_per_packet | 144         |
|    ue_energy_mj               | 792         |
|    ue_energy_mj_per_mb        | 1.98e+03    |
|    ue_sleep_ratio             | 0.232       |
|    ue_tx_ratio                | 0.0822      |
|    waste_share_idle           | 0.599       |
|    waste_share_partial        | 0.249       |
|    waste_share_repetition     | 0.152       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -81.5       |
| time/                         |             |
|    fps                        | 1102        |
|    iterations                 | 24          |
|    time_elapsed               | 78          |
|    total_timesteps            | 86016       |
| train/                        |             |
|    approx_kl                  | 0.009247536 |
|    clip_fraction              | 0.1         |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.13       |
|    explained_variance         | 0.9         |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0109     |
|    n_updates                  | 115         |
|    policy_gradient_loss       | -0.0105     |
|    value_loss                 | 0.0643      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.467       |
|    cg_occasions_idle          | 329         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 329         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 701         |
|    cg_occasions_used          | 373         |
|    cg_prbs_utilized           | 1.75e+03    |
|    cg_prbs_wasted_idle        | 4.64e+03    |
|    cg_prbs_wasted_partial     | 2.06e+03    |
|    cg_prbs_wasted_rep         | 1.3e+03     |
|    deadline_violation_rate    | 0.0474      |
|    delivered_bytes            | 4.17e+05    |
|    dg_fallback_ratio          | 0.859       |
|    dg_prbs_allocated          | 1.24e+04    |
|    effective_bits_per_prb     | 151         |
|    gnb_cell_drx_sleep_ratio   | 0.0869      |
|    gnb_cell_dtx_sleep_ratio   | 0.483       |
|    gnb_energy_mj              | 1.28e+05    |
|    gnb_energy_mj_per_mb       | 3.09e+05    |
|    goodput_mbps               | 3.34        |
|    harq_nack_rate             | 0.103       |
|    latency_mean_ms            | 3.08        |
|    latency_p50_ms             | 2.88        |
|    latency_p95_ms             | 7.21        |
|    latency_p999_ms            | 13.2        |
|    latency_p99_ms             | 10.3        |
|    mac_overhead_ratio         | 0.175       |
|    packet_drop_rate           | 0.0314      |
|    packets_delivered          | 948         |
|    packets_dropped            | 30.6        |
|    pdcch_dci_count            | 916         |
|    pdcch_dci_per_sec          | 916         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.156       |
|    prb_waste_ratio            | 0.844       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.74e+03    |
|    total_energy_mj_per_packet | 137         |
|    ue_energy_mj               | 790         |
|    ue_energy_mj_per_mb        | 1.9e+03     |
|    ue_sleep_ratio             | 0.242       |
|    ue_tx_ratio                | 0.086       |
|    waste_share_idle           | 0.577       |
|    waste_share_partial        | 0.26        |
|    waste_share_repetition     | 0.163       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -77.9       |
| time/                         |             |
|    fps                        | 1105        |
|    iterations                 | 25          |
|    time_elapsed               | 81          |
|    total_timesteps            | 89600       |
| train/                        |             |
|    approx_kl                  | 0.010407255 |
|    clip_fraction              | 0.119       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -9.03       |
|    explained_variance         | 0.905       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.019      |
|    n_updates                  | 120         |
|    policy_gradient_loss       | -0.0103     |
|    value_loss                 | 0.0523      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.481       |
|    cg_occasions_idle          | 355         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 355         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 738         |
|    cg_occasions_used          | 383         |
|    cg_prbs_utilized           | 1.91e+03    |
|    cg_prbs_wasted_idle        | 5.23e+03    |
|    cg_prbs_wasted_partial     | 2.36e+03    |
|    cg_prbs_wasted_rep         | 1.11e+03    |
|    deadline_violation_rate    | 0.0506      |
|    delivered_bytes            | 4.39e+05    |
|    dg_fallback_ratio          | 0.857       |
|    dg_prbs_allocated          | 1.3e+04     |
|    effective_bits_per_prb     | 149         |
|    gnb_cell_drx_sleep_ratio   | 0.0852      |
|    gnb_cell_dtx_sleep_ratio   | 0.482       |
|    gnb_energy_mj              | 1.29e+05    |
|    gnb_energy_mj_per_mb       | 2.95e+05    |
|    goodput_mbps               | 3.51        |
|    harq_nack_rate             | 0.1         |
|    latency_mean_ms            | 3.14        |
|    latency_p50_ms             | 3           |
|    latency_p95_ms             | 7.12        |
|    latency_p999_ms            | 15.9        |
|    latency_p99_ms             | 11.4        |
|    mac_overhead_ratio         | 0.182       |
|    packet_drop_rate           | 0.0312      |
|    packets_delivered          | 984         |
|    packets_dropped            | 31.5        |
|    pdcch_dci_count            | 902         |
|    pdcch_dci_per_sec          | 902         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.151       |
|    prb_waste_ratio            | 0.849       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.06e+04    |
|    total_energy_mj_per_packet | 132         |
|    ue_energy_mj               | 798         |
|    ue_energy_mj_per_mb        | 1.83e+03    |
|    ue_sleep_ratio             | 0.243       |
|    ue_tx_ratio                | 0.0846      |
|    waste_share_idle           | 0.599       |
|    waste_share_partial        | 0.273       |
|    waste_share_repetition     | 0.127       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -76.3       |
| time/                         |             |
|    fps                        | 1108        |
|    iterations                 | 26          |
|    time_elapsed               | 84          |
|    total_timesteps            | 93184       |
| train/                        |             |
|    approx_kl                  | 0.008270577 |
|    clip_fraction              | 0.123       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.96       |
|    explained_variance         | 0.89        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0141     |
|    n_updates                  | 125         |
|    policy_gradient_loss       | -0.0103     |
|    value_loss                 | 0.0578      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.48        |
|    cg_occasions_idle          | 351         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 351         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 732         |
|    cg_occasions_used          | 380         |
|    cg_prbs_utilized           | 1.78e+03    |
|    cg_prbs_wasted_idle        | 5.42e+03    |
|    cg_prbs_wasted_partial     | 2.36e+03    |
|    cg_prbs_wasted_rep         | 1.2e+03     |
|    deadline_violation_rate    | 0.0445      |
|    delivered_bytes            | 4.29e+05    |
|    dg_fallback_ratio          | 0.869       |
|    dg_prbs_allocated          | 1.36e+04    |
|    effective_bits_per_prb     | 141         |
|    gnb_cell_drx_sleep_ratio   | 0.076       |
|    gnb_cell_dtx_sleep_ratio   | 0.497       |
|    gnb_energy_mj              | 1.27e+05    |
|    gnb_energy_mj_per_mb       | 2.97e+05    |
|    goodput_mbps               | 3.43        |
|    harq_nack_rate             | 0.105       |
|    latency_mean_ms            | 3.13        |
|    latency_p50_ms             | 2.88        |
|    latency_p95_ms             | 7.54        |
|    latency_p999_ms            | 17.8        |
|    latency_p99_ms             | 11.8        |
|    mac_overhead_ratio         | 0.193       |
|    packet_drop_rate           | 0.0269      |
|    packets_delivered          | 982         |
|    packets_dropped            | 27          |
|    pdcch_dci_count            | 929         |
|    pdcch_dci_per_sec          | 929         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.132       |
|    prb_waste_ratio            | 0.868       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.08e+04    |
|    total_energy_mj_per_packet | 131         |
|    ue_energy_mj               | 796         |
|    ue_energy_mj_per_mb        | 1.86e+03    |
|    ue_sleep_ratio             | 0.248       |
|    ue_tx_ratio                | 0.0862      |
|    waste_share_idle           | 0.607       |
|    waste_share_partial        | 0.262       |
|    waste_share_repetition     | 0.131       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -74.6       |
| time/                         |             |
|    fps                        | 1108        |
|    iterations                 | 27          |
|    time_elapsed               | 87          |
|    total_timesteps            | 96768       |
| train/                        |             |
|    approx_kl                  | 0.009231999 |
|    clip_fraction              | 0.124       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.86       |
|    explained_variance         | 0.887       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00767    |
|    n_updates                  | 130         |
|    policy_gradient_loss       | -0.0115     |
|    value_loss                 | 0.0606      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.475       |
|    cg_occasions_idle          | 350         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 350         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 738         |
|    cg_occasions_used          | 387         |
|    cg_prbs_utilized           | 1.9e+03     |
|    cg_prbs_wasted_idle        | 5.14e+03    |
|    cg_prbs_wasted_partial     | 2.51e+03    |
|    cg_prbs_wasted_rep         | 838         |
|    deadline_violation_rate    | 0.0372      |
|    delivered_bytes            | 4.3e+05     |
|    dg_fallback_ratio          | 0.869       |
|    dg_prbs_allocated          | 1.26e+04    |
|    effective_bits_per_prb     | 150         |
|    gnb_cell_drx_sleep_ratio   | 0.0723      |
|    gnb_cell_dtx_sleep_ratio   | 0.487       |
|    gnb_energy_mj              | 1.28e+05    |
|    gnb_energy_mj_per_mb       | 2.99e+05    |
|    goodput_mbps               | 3.44        |
|    harq_nack_rate             | 0.109       |
|    latency_mean_ms            | 2.95        |
|    latency_p50_ms             | 2.62        |
|    latency_p95_ms             | 7.25        |
|    latency_p999_ms            | 13.1        |
|    latency_p99_ms             | 9.91        |
|    mac_overhead_ratio         | 0.189       |
|    packet_drop_rate           | 0.0236      |
|    packets_delivered          | 965         |
|    packets_dropped            | 23.2        |
|    pdcch_dci_count            | 898         |
|    pdcch_dci_per_sec          | 898         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.15        |
|    prb_waste_ratio            | 0.85        |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 1.04e+04    |
|    total_energy_mj_per_packet | 134         |
|    ue_energy_mj               | 790         |
|    ue_energy_mj_per_mb        | 1.84e+03    |
|    ue_sleep_ratio             | 0.244       |
|    ue_tx_ratio                | 0.0832      |
|    waste_share_idle           | 0.605       |
|    waste_share_partial        | 0.297       |
|    waste_share_repetition     | 0.0981      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -72.9       |
| time/                         |             |
|    fps                        | 1108        |
|    iterations                 | 28          |
|    time_elapsed               | 90          |
|    total_timesteps            | 100352      |
| train/                        |             |
|    approx_kl                  | 0.010784893 |
|    clip_fraction              | 0.106       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.73       |
|    explained_variance         | 0.89        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0241     |
|    n_updates                  | 135         |
|    policy_gradient_loss       | -0.0109     |
|    value_loss                 | 0.0535      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.478      |
|    cg_occasions_idle          | 363        |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 363        |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 760        |
|    cg_occasions_used          | 396        |
|    cg_prbs_utilized           | 1.95e+03   |
|    cg_prbs_wasted_idle        | 5.39e+03   |
|    cg_prbs_wasted_partial     | 2.52e+03   |
|    cg_prbs_wasted_rep         | 1.04e+03   |
|    deadline_violation_rate    | 0.0369     |
|    delivered_bytes            | 4.34e+05   |
|    dg_fallback_ratio          | 0.85       |
|    dg_prbs_allocated          | 1.3e+04    |
|    effective_bits_per_prb     | 146        |
|    gnb_cell_drx_sleep_ratio   | 0.0613     |
|    gnb_cell_dtx_sleep_ratio   | 0.492      |
|    gnb_energy_mj              | 1.28e+05   |
|    gnb_energy_mj_per_mb       | 2.98e+05   |
|    goodput_mbps               | 3.47       |
|    harq_nack_rate             | 0.104      |
|    latency_mean_ms            | 2.96       |
|    latency_p50_ms             | 2.69       |
|    latency_p95_ms             | 7.32       |
|    latency_p999_ms            | 14.9       |
|    latency_p99_ms             | 11.4       |
|    mac_overhead_ratio         | 0.199      |
|    packet_drop_rate           | 0.0202     |
|    packets_delivered          | 982        |
|    packets_dropped            | 20.4       |
|    pdcch_dci_count            | 886        |
|    pdcch_dci_per_sec          | 886        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.155      |
|    prb_waste_ratio            | 0.845      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 1.09e+04   |
|    total_energy_mj_per_packet | 132        |
|    ue_energy_mj               | 788        |
|    ue_energy_mj_per_mb        | 1.83e+03   |
|    ue_sleep_ratio             | 0.248      |
|    ue_tx_ratio                | 0.0842     |
|    waste_share_idle           | 0.598      |
|    waste_share_partial        | 0.284      |
|    waste_share_repetition     | 0.118      |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -69.9      |
| time/                         |            |
|    fps                        | 1109       |
|    iterations                 | 29         |
|    time_elapsed               | 93         |
|    total_timesteps            | 103936     |
| train/                        |            |
|    approx_kl                  | 0.00887369 |
|    clip_fraction              | 0.0791     |
|    clip_range                 | 0.2        |
|    entropy_loss               | -8.64      |
|    explained_variance         | 0.895      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0149    |
|    n_updates                  | 140        |
|    policy_gradient_loss       | -0.00916   |
|    value_loss                 | 0.0495     |
| kpi/                          |             |
|    cg_idle_ratio              | 0.451       |
|    cg_occasions_idle          | 321         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 321         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 711         |
|    cg_occasions_used          | 390         |
|    cg_prbs_utilized           | 1.81e+03    |
|    cg_prbs_wasted_idle        | 4.4e+03     |
|    cg_prbs_wasted_partial     | 2.59e+03    |
|    cg_prbs_wasted_rep         | 870         |
|    deadline_violation_rate    | 0.0325      |
|    delivered_bytes            | 4.29e+05    |
|    dg_fallback_ratio          | 0.871       |
|    dg_prbs_allocated          | 1.29e+04    |
|    effective_bits_per_prb     | 152         |
|    gnb_cell_drx_sleep_ratio   | 0.0556      |
|    gnb_cell_dtx_sleep_ratio   | 0.505       |
|    gnb_energy_mj              | 1.27e+05    |
|    gnb_energy_mj_per_mb       | 2.96e+05    |
|    goodput_mbps               | 3.43        |
|    harq_nack_rate             | 0.0918      |
|    latency_mean_ms            | 2.99        |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 7.62        |
|    latency_p999_ms            | 13.9        |
|    latency_p99_ms             | 12          |
|    mac_overhead_ratio         | 0.198       |
|    packet_drop_rate           | 0.0153      |
|    packets_delivered          | 972         |
|    packets_dropped            | 15.2        |
|    pdcch_dci_count            | 844         |
|    pdcch_dci_per_sec          | 844         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.156       |
|    prb_waste_ratio            | 0.844       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.68e+03    |
|    total_energy_mj_per_packet | 131         |
|    ue_energy_mj               | 781         |
|    ue_energy_mj_per_mb        | 1.82e+03    |
|    ue_sleep_ratio             | 0.249       |
|    ue_tx_ratio                | 0.0807      |
|    waste_share_idle           | 0.555       |
|    waste_share_partial        | 0.332       |
|    waste_share_repetition     | 0.113       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -68.1       |
| time/                         |             |
|    fps                        | 1102        |
|    iterations                 | 30          |
|    time_elapsed               | 97          |
|    total_timesteps            | 107520      |
| train/                        |             |
|    approx_kl                  | 0.009194649 |
|    clip_fraction              | 0.116       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.52       |
|    explained_variance         | 0.895       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00777    |
|    n_updates                  | 145         |
|    policy_gradient_loss       | -0.0111     |
|    value_loss                 | 0.0405      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.43        |
|    cg_occasions_idle          | 294         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 294         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 682         |
|    cg_occasions_used          | 389         |
|    cg_prbs_utilized           | 1.8e+03     |
|    cg_prbs_wasted_idle        | 4.12e+03    |
|    cg_prbs_wasted_partial     | 2.48e+03    |
|    cg_prbs_wasted_rep         | 706         |
|    deadline_violation_rate    | 0.0268      |
|    delivered_bytes            | 4.84e+05    |
|    dg_fallback_ratio          | 0.884       |
|    dg_prbs_allocated          | 1.54e+04    |
|    effective_bits_per_prb     | 158         |
|    gnb_cell_drx_sleep_ratio   | 0.0497      |
|    gnb_cell_dtx_sleep_ratio   | 0.487       |
|    gnb_energy_mj              | 1.29e+05    |
|    gnb_energy_mj_per_mb       | 2.68e+05    |
|    goodput_mbps               | 3.87        |
|    harq_nack_rate             | 0.0971      |
|    latency_mean_ms            | 3.03        |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 7.8         |
|    latency_p999_ms            | 15.8        |
|    latency_p99_ms             | 13.2        |
|    mac_overhead_ratio         | 0.174       |
|    packet_drop_rate           | 0.0133      |
|    packets_delivered          | 1.06e+03    |
|    packets_dropped            | 14.2        |
|    pdcch_dci_count            | 907         |
|    pdcch_dci_per_sec          | 907         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.171       |
|    prb_waste_ratio            | 0.829       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.11e+03    |
|    total_energy_mj_per_packet | 123         |
|    ue_energy_mj               | 799         |
|    ue_energy_mj_per_mb        | 1.65e+03    |
|    ue_sleep_ratio             | 0.247       |
|    ue_tx_ratio                | 0.086       |
|    waste_share_idle           | 0.563       |
|    waste_share_partial        | 0.341       |
|    waste_share_repetition     | 0.0958      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -66.5       |
| time/                         |             |
|    fps                        | 1101        |
|    iterations                 | 31          |
|    time_elapsed               | 100         |
|    total_timesteps            | 111104      |
| train/                        |             |
|    approx_kl                  | 0.007927473 |
|    clip_fraction              | 0.11        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.33       |
|    explained_variance         | 0.892       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0274     |
|    n_updates                  | 150         |
|    policy_gradient_loss       | -0.0116     |
|    value_loss                 | 0.0418      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.427       |
|    cg_occasions_idle          | 290         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 290         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 680         |
|    cg_occasions_used          | 390         |
|    cg_prbs_utilized           | 1.86e+03    |
|    cg_prbs_wasted_idle        | 3.96e+03    |
|    cg_prbs_wasted_partial     | 2.72e+03    |
|    cg_prbs_wasted_rep         | 833         |
|    deadline_violation_rate    | 0.0351      |
|    delivered_bytes            | 4.2e+05     |
|    dg_fallback_ratio          | 0.867       |
|    dg_prbs_allocated          | 1.3e+04     |
|    effective_bits_per_prb     | 150         |
|    gnb_cell_drx_sleep_ratio   | 0.0745      |
|    gnb_cell_dtx_sleep_ratio   | 0.506       |
|    gnb_energy_mj              | 1.26e+05    |
|    gnb_energy_mj_per_mb       | 3e+05       |
|    goodput_mbps               | 3.36        |
|    harq_nack_rate             | 0.0939      |
|    latency_mean_ms            | 2.95        |
|    latency_p50_ms             | 2.75        |
|    latency_p95_ms             | 7.38        |
|    latency_p999_ms            | 14.7        |
|    latency_p99_ms             | 11.4        |
|    mac_overhead_ratio         | 0.204       |
|    packet_drop_rate           | 0.019       |
|    packets_delivered          | 956         |
|    packets_dropped            | 18.5        |
|    pdcch_dci_count            | 854         |
|    pdcch_dci_per_sec          | 854         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.166       |
|    prb_waste_ratio            | 0.834       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.38e+03    |
|    total_energy_mj_per_packet | 133         |
|    ue_energy_mj               | 788         |
|    ue_energy_mj_per_mb        | 1.88e+03    |
|    ue_sleep_ratio             | 0.243       |
|    ue_tx_ratio                | 0.0809      |
|    waste_share_idle           | 0.525       |
|    waste_share_partial        | 0.363       |
|    waste_share_repetition     | 0.112       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -65         |
| time/                         |             |
|    fps                        | 1102        |
|    iterations                 | 32          |
|    time_elapsed               | 103         |
|    total_timesteps            | 114688      |
| train/                        |             |
|    approx_kl                  | 0.008941837 |
|    clip_fraction              | 0.0997      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.25       |
|    explained_variance         | 0.88        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0117     |
|    n_updates                  | 155         |
|    policy_gradient_loss       | -0.0106     |
|    value_loss                 | 0.0442      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.422       |
|    cg_occasions_idle          | 290         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 290         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 686         |
|    cg_occasions_used          | 396         |
|    cg_prbs_utilized           | 1.82e+03    |
|    cg_prbs_wasted_idle        | 3.93e+03    |
|    cg_prbs_wasted_partial     | 2.58e+03    |
|    cg_prbs_wasted_rep         | 743         |
|    deadline_violation_rate    | 0.0261      |
|    delivered_bytes            | 4.34e+05    |
|    dg_fallback_ratio          | 0.875       |
|    dg_prbs_allocated          | 1.34e+04    |
|    effective_bits_per_prb     | 155         |
|    gnb_cell_drx_sleep_ratio   | 0.0548      |
|    gnb_cell_dtx_sleep_ratio   | 0.508       |
|    gnb_energy_mj              | 1.26e+05    |
|    gnb_energy_mj_per_mb       | 2.93e+05    |
|    goodput_mbps               | 3.47        |
|    harq_nack_rate             | 0.0941      |
|    latency_mean_ms            | 2.71        |
|    latency_p50_ms             | 2.56        |
|    latency_p95_ms             | 6.74        |
|    latency_p999_ms            | 13.1        |
|    latency_p99_ms             | 9.99        |
|    mac_overhead_ratio         | 0.192       |
|    packet_drop_rate           | 0.0126      |
|    packets_delivered          | 976         |
|    packets_dropped            | 12.5        |
|    pdcch_dci_count            | 825         |
|    pdcch_dci_per_sec          | 825         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.167       |
|    prb_waste_ratio            | 0.833       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 9.07e+03    |
|    total_energy_mj_per_packet | 131         |
|    ue_energy_mj               | 779         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.257       |
|    ue_tx_ratio                | 0.0801      |
|    waste_share_idle           | 0.542       |
|    waste_share_partial        | 0.356       |
|    waste_share_repetition     | 0.102       |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -61.7       |
| time/                         |             |
|    fps                        | 1104        |
|    iterations                 | 33          |
|    time_elapsed               | 107         |
|    total_timesteps            | 118272      |
| train/                        |             |
|    approx_kl                  | 0.009787484 |
|    clip_fraction              | 0.106       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.17       |
|    explained_variance         | 0.898       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0256     |
|    n_updates                  | 160         |
|    policy_gradient_loss       | -0.0119     |
|    value_loss                 | 0.0361      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.377       |
|    cg_occasions_idle          | 248         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 248         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 659         |
|    cg_occasions_used          | 410         |
|    cg_prbs_utilized           | 1.9e+03     |
|    cg_prbs_wasted_idle        | 3.15e+03    |
|    cg_prbs_wasted_partial     | 2.64e+03    |
|    cg_prbs_wasted_rep         | 523         |
|    deadline_violation_rate    | 0.0307      |
|    delivered_bytes            | 4.32e+05    |
|    dg_fallback_ratio          | 0.871       |
|    dg_prbs_allocated          | 1.31e+04    |
|    effective_bits_per_prb     | 162         |
|    gnb_cell_drx_sleep_ratio   | 0.0498      |
|    gnb_cell_dtx_sleep_ratio   | 0.518       |
|    gnb_energy_mj              | 1.25e+05    |
|    gnb_energy_mj_per_mb       | 2.91e+05    |
|    goodput_mbps               | 3.46        |
|    harq_nack_rate             | 0.0886      |
|    latency_mean_ms            | 2.87        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 7.75        |
|    latency_p999_ms            | 16          |
|    latency_p99_ms             | 12.9        |
|    mac_overhead_ratio         | 0.192       |
|    packet_drop_rate           | 0.0154      |
|    packets_delivered          | 972         |
|    packets_dropped            | 15.2        |
|    pdcch_dci_count            | 791         |
|    pdcch_dci_per_sec          | 791         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.201       |
|    prb_waste_ratio            | 0.799       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 8.21e+03    |
|    total_energy_mj_per_packet | 130         |
|    ue_energy_mj               | 778         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.259       |
|    ue_tx_ratio                | 0.0783      |
|    waste_share_idle           | 0.497       |
|    waste_share_partial        | 0.42        |
|    waste_share_repetition     | 0.0826      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -60.1       |
| time/                         |             |
|    fps                        | 1105        |
|    iterations                 | 34          |
|    time_elapsed               | 110         |
|    total_timesteps            | 121856      |
| train/                        |             |
|    approx_kl                  | 0.012327352 |
|    clip_fraction              | 0.144       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -8.02       |
|    explained_variance         | 0.88        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0327     |
|    n_updates                  | 165         |
|    policy_gradient_loss       | -0.0156     |
|    value_loss                 | 0.0299      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.351       |
|    cg_occasions_idle          | 218         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 218         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 622         |
|    cg_occasions_used          | 404         |
|    cg_prbs_utilized           | 1.89e+03    |
|    cg_prbs_wasted_idle        | 2.85e+03    |
|    cg_prbs_wasted_partial     | 2.59e+03    |
|    cg_prbs_wasted_rep         | 501         |
|    deadline_violation_rate    | 0.0255      |
|    delivered_bytes            | 4.41e+05    |
|    dg_fallback_ratio          | 0.882       |
|    dg_prbs_allocated          | 1.38e+04    |
|    effective_bits_per_prb     | 163         |
|    gnb_cell_drx_sleep_ratio   | 0.0605      |
|    gnb_cell_dtx_sleep_ratio   | 0.509       |
|    gnb_energy_mj              | 1.26e+05    |
|    gnb_energy_mj_per_mb       | 2.86e+05    |
|    goodput_mbps               | 3.53        |
|    harq_nack_rate             | 0.081       |
|    latency_mean_ms            | 2.72        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 7.25        |
|    latency_p999_ms            | 13          |
|    latency_p99_ms             | 10.8        |
|    mac_overhead_ratio         | 0.181       |
|    packet_drop_rate           | 0.014       |
|    packets_delivered          | 986         |
|    packets_dropped            | 14          |
|    pdcch_dci_count            | 815         |
|    pdcch_dci_per_sec          | 815         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.204       |
|    prb_waste_ratio            | 0.796       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 7.82e+03    |
|    total_energy_mj_per_packet | 129         |
|    ue_energy_mj               | 780         |
|    ue_energy_mj_per_mb        | 1.77e+03    |
|    ue_sleep_ratio             | 0.256       |
|    ue_tx_ratio                | 0.0796      |
|    waste_share_idle           | 0.479       |
|    waste_share_partial        | 0.437       |
|    waste_share_repetition     | 0.0838      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -58.5       |
| time/                         |             |
|    fps                        | 1107        |
|    iterations                 | 35          |
|    time_elapsed               | 113         |
|    total_timesteps            | 125440      |
| train/                        |             |
|    approx_kl                  | 0.011891178 |
|    clip_fraction              | 0.134       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.91       |
|    explained_variance         | 0.852       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0205     |
|    n_updates                  | 170         |
|    policy_gradient_loss       | -0.0147     |
|    value_loss                 | 0.0387      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.338       |
|    cg_occasions_idle          | 216         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 216         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 634         |
|    cg_occasions_used          | 419         |
|    cg_prbs_utilized           | 1.99e+03    |
|    cg_prbs_wasted_idle        | 2.88e+03    |
|    cg_prbs_wasted_partial     | 2.65e+03    |
|    cg_prbs_wasted_rep         | 452         |
|    deadline_violation_rate    | 0.0213      |
|    delivered_bytes            | 4.32e+05    |
|    dg_fallback_ratio          | 0.871       |
|    dg_prbs_allocated          | 1.29e+04    |
|    effective_bits_per_prb     | 166         |
|    gnb_cell_drx_sleep_ratio   | 0.0525      |
|    gnb_cell_dtx_sleep_ratio   | 0.525       |
|    gnb_energy_mj              | 1.25e+05    |
|    gnb_energy_mj_per_mb       | 2.9e+05     |
|    goodput_mbps               | 3.46        |
|    harq_nack_rate             | 0.083       |
|    latency_mean_ms            | 2.64        |
|    latency_p50_ms             | 2.44        |
|    latency_p95_ms             | 6.92        |
|    latency_p999_ms            | 14.1        |
|    latency_p99_ms             | 10.9        |
|    mac_overhead_ratio         | 0.188       |
|    packet_drop_rate           | 0.0111      |
|    packets_delivered          | 982         |
|    packets_dropped            | 11          |
|    pdcch_dci_count            | 778         |
|    pdcch_dci_per_sec          | 778         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.211       |
|    prb_waste_ratio            | 0.789       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 7.98e+03    |
|    total_energy_mj_per_packet | 128         |
|    ue_energy_mj               | 770         |
|    ue_energy_mj_per_mb        | 1.79e+03    |
|    ue_sleep_ratio             | 0.264       |
|    ue_tx_ratio                | 0.0774      |
|    waste_share_idle           | 0.479       |
|    waste_share_partial        | 0.444       |
|    waste_share_repetition     | 0.0761      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -55.3       |
| time/                         |             |
|    fps                        | 1109        |
|    iterations                 | 36          |
|    time_elapsed               | 116         |
|    total_timesteps            | 129024      |
| train/                        |             |
|    approx_kl                  | 0.011873594 |
|    clip_fraction              | 0.118       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.82       |
|    explained_variance         | 0.82        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0242     |
|    n_updates                  | 175         |
|    policy_gradient_loss       | -0.0113     |
|    value_loss                 | 0.0482      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.273       |
|    cg_occasions_idle          | 157         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 157         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 570         |
|    cg_occasions_used          | 413         |
|    cg_prbs_utilized           | 1.92e+03    |
|    cg_prbs_wasted_idle        | 1.94e+03    |
|    cg_prbs_wasted_partial     | 2.61e+03    |
|    cg_prbs_wasted_rep         | 363         |
|    deadline_violation_rate    | 0.0257      |
|    delivered_bytes            | 4.48e+05    |
|    dg_fallback_ratio          | 0.879       |
|    dg_prbs_allocated          | 1.27e+04    |
|    effective_bits_per_prb     | 184         |
|    gnb_cell_drx_sleep_ratio   | 0.0459      |
|    gnb_cell_dtx_sleep_ratio   | 0.534       |
|    gnb_energy_mj              | 1.24e+05    |
|    gnb_energy_mj_per_mb       | 2.79e+05    |
|    goodput_mbps               | 3.59        |
|    harq_nack_rate             | 0.0753      |
|    latency_mean_ms            | 2.58        |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 6.75        |
|    latency_p999_ms            | 14.2        |
|    latency_p99_ms             | 11          |
|    mac_overhead_ratio         | 0.183       |
|    packet_drop_rate           | 0.0137      |
|    packets_delivered          | 996         |
|    packets_dropped            | 13.8        |
|    pdcch_dci_count            | 760         |
|    pdcch_dci_per_sec          | 760         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.244       |
|    prb_waste_ratio            | 0.756       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.83e+03    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 771         |
|    ue_energy_mj_per_mb        | 1.74e+03    |
|    ue_sleep_ratio             | 0.26        |
|    ue_tx_ratio                | 0.0757      |
|    waste_share_idle           | 0.386       |
|    waste_share_partial        | 0.54        |
|    waste_share_repetition     | 0.0743      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -53.7       |
| time/                         |             |
|    fps                        | 1110        |
|    iterations                 | 37          |
|    time_elapsed               | 119         |
|    total_timesteps            | 132608      |
| train/                        |             |
|    approx_kl                  | 0.012266502 |
|    clip_fraction              | 0.126       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.73       |
|    explained_variance         | 0.83        |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0197     |
|    n_updates                  | 180         |
|    policy_gradient_loss       | -0.0118     |
|    value_loss                 | 0.0322      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.296       |
|    cg_occasions_idle          | 172         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 172         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 578         |
|    cg_occasions_used          | 406         |
|    cg_prbs_utilized           | 1.85e+03    |
|    cg_prbs_wasted_idle        | 2.1e+03     |
|    cg_prbs_wasted_partial     | 2.57e+03    |
|    cg_prbs_wasted_rep         | 423         |
|    deadline_violation_rate    | 0.0251      |
|    delivered_bytes            | 4.8e+05     |
|    dg_fallback_ratio          | 0.889       |
|    dg_prbs_allocated          | 1.39e+04    |
|    effective_bits_per_prb     | 184         |
|    gnb_cell_drx_sleep_ratio   | 0.0569      |
|    gnb_cell_dtx_sleep_ratio   | 0.517       |
|    gnb_energy_mj              | 1.25e+05    |
|    gnb_energy_mj_per_mb       | 2.62e+05    |
|    goodput_mbps               | 3.84        |
|    harq_nack_rate             | 0.0746      |
|    latency_mean_ms            | 2.58        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 6.56        |
|    latency_p999_ms            | 16          |
|    latency_p99_ms             | 10.3        |
|    mac_overhead_ratio         | 0.173       |
|    packet_drop_rate           | 0.012       |
|    packets_delivered          | 1.07e+03    |
|    packets_dropped            | 13          |
|    pdcch_dci_count            | 789         |
|    pdcch_dci_per_sec          | 789         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.228       |
|    prb_waste_ratio            | 0.772       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.94e+03    |
|    total_energy_mj_per_packet | 119         |
|    ue_energy_mj               | 782         |
|    ue_energy_mj_per_mb        | 1.63e+03    |
|    ue_sleep_ratio             | 0.246       |
|    ue_tx_ratio                | 0.0791      |
|    waste_share_idle           | 0.409       |
|    waste_share_partial        | 0.505       |
|    waste_share_repetition     | 0.0855      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -52.3       |
| time/                         |             |
|    fps                        | 1109        |
|    iterations                 | 38          |
|    time_elapsed               | 122         |
|    total_timesteps            | 136192      |
| train/                        |             |
|    approx_kl                  | 0.008904094 |
|    clip_fraction              | 0.113       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.66       |
|    explained_variance         | 0.809       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00825    |
|    n_updates                  | 185         |
|    policy_gradient_loss       | -0.00835    |
|    value_loss                 | 0.0443      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.216       |
|    cg_occasions_idle          | 114         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 114         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 525         |
|    cg_occasions_used          | 411         |
|    cg_prbs_utilized           | 1.93e+03    |
|    cg_prbs_wasted_idle        | 1.62e+03    |
|    cg_prbs_wasted_partial     | 2.77e+03    |
|    cg_prbs_wasted_rep         | 484         |
|    deadline_violation_rate    | 0.0241      |
|    delivered_bytes            | 4.69e+05    |
|    dg_fallback_ratio          | 0.886       |
|    dg_prbs_allocated          | 1.47e+04    |
|    effective_bits_per_prb     | 174         |
|    gnb_cell_drx_sleep_ratio   | 0.0611      |
|    gnb_cell_dtx_sleep_ratio   | 0.523       |
|    gnb_energy_mj              | 1.25e+05    |
|    gnb_energy_mj_per_mb       | 2.67e+05    |
|    goodput_mbps               | 3.75        |
|    harq_nack_rate             | 0.0855      |
|    latency_mean_ms            | 2.78        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 7.75        |
|    latency_p999_ms            | 17.2        |
|    latency_p99_ms             | 11.3        |
|    mac_overhead_ratio         | 0.183       |
|    packet_drop_rate           | 0.0132      |
|    packets_delivered          | 1.03e+03    |
|    packets_dropped            | 13.8        |
|    pdcch_dci_count            | 810         |
|    pdcch_dci_per_sec          | 810         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.238       |
|    prb_waste_ratio            | 0.762       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.8e+03     |
|    total_energy_mj_per_packet | 122         |
|    ue_energy_mj               | 788         |
|    ue_energy_mj_per_mb        | 1.69e+03    |
|    ue_sleep_ratio             | 0.249       |
|    ue_tx_ratio                | 0.0806      |
|    waste_share_idle           | 0.331       |
|    waste_share_partial        | 0.57        |
|    waste_share_repetition     | 0.0988      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -50.9       |
| time/                         |             |
|    fps                        | 1109        |
|    iterations                 | 39          |
|    time_elapsed               | 126         |
|    total_timesteps            | 139776      |
| train/                        |             |
|    approx_kl                  | 0.008870627 |
|    clip_fraction              | 0.0943      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.67       |
|    explained_variance         | 0.774       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00384    |
|    n_updates                  | 190         |
|    policy_gradient_loss       | -0.00921    |
|    value_loss                 | 0.0582      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.232       |
|    cg_occasions_idle          | 125         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 125         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 535         |
|    cg_occasions_used          | 410         |
|    cg_prbs_utilized           | 1.97e+03    |
|    cg_prbs_wasted_idle        | 1.65e+03    |
|    cg_prbs_wasted_partial     | 2.54e+03    |
|    cg_prbs_wasted_rep         | 450         |
|    deadline_violation_rate    | 0.0248      |
|    delivered_bytes            | 4.53e+05    |
|    dg_fallback_ratio          | 0.881       |
|    dg_prbs_allocated          | 1.37e+04    |
|    effective_bits_per_prb     | 179         |
|    gnb_cell_drx_sleep_ratio   | 0.0466      |
|    gnb_cell_dtx_sleep_ratio   | 0.513       |
|    gnb_energy_mj              | 1.26e+05    |
|    gnb_energy_mj_per_mb       | 2.78e+05    |
|    goodput_mbps               | 3.62        |
|    harq_nack_rate             | 0.0807      |
|    latency_mean_ms            | 2.61        |
|    latency_p50_ms             | 2.44        |
|    latency_p95_ms             | 6.84        |
|    latency_p999_ms            | 14          |
|    latency_p99_ms             | 10.1        |
|    mac_overhead_ratio         | 0.174       |
|    packet_drop_rate           | 0.0128      |
|    packets_delivered          | 1.01e+03    |
|    packets_dropped            | 12.9        |
|    pdcch_dci_count            | 776         |
|    pdcch_dci_per_sec          | 776         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.253       |
|    prb_waste_ratio            | 0.747       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.61e+03    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 776         |
|    ue_energy_mj_per_mb        | 1.71e+03    |
|    ue_sleep_ratio             | 0.26        |
|    ue_tx_ratio                | 0.0779      |
|    waste_share_idle           | 0.353       |
|    waste_share_partial        | 0.55        |
|    waste_share_repetition     | 0.0966      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -48.4       |
| time/                         |             |
|    fps                        | 1092        |
|    iterations                 | 40          |
|    time_elapsed               | 131         |
|    total_timesteps            | 143360      |
| train/                        |             |
|    approx_kl                  | 0.008266757 |
|    clip_fraction              | 0.08        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.61       |
|    explained_variance         | 0.831       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0127     |
|    n_updates                  | 195         |
|    policy_gradient_loss       | -0.00645    |
|    value_loss                 | 0.0341      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.228        |
|    cg_occasions_idle          | 126          |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 126          |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 548          |
|    cg_occasions_used          | 422          |
|    cg_prbs_utilized           | 2.03e+03     |
|    cg_prbs_wasted_idle        | 1.97e+03     |
|    cg_prbs_wasted_partial     | 2.54e+03     |
|    cg_prbs_wasted_rep         | 433          |
|    deadline_violation_rate    | 0.0219       |
|    delivered_bytes            | 4.49e+05     |
|    dg_fallback_ratio          | 0.874        |
|    dg_prbs_allocated          | 1.39e+04     |
|    effective_bits_per_prb     | 173          |
|    gnb_cell_drx_sleep_ratio   | 0.0609       |
|    gnb_cell_dtx_sleep_ratio   | 0.512        |
|    gnb_energy_mj              | 1.26e+05     |
|    gnb_energy_mj_per_mb       | 2.82e+05     |
|    goodput_mbps               | 3.59         |
|    harq_nack_rate             | 0.0839       |
|    latency_mean_ms            | 2.59         |
|    latency_p50_ms             | 2.5          |
|    latency_p95_ms             | 6.75         |
|    latency_p999_ms            | 12.3         |
|    latency_p99_ms             | 9.83         |
|    mac_overhead_ratio         | 0.178        |
|    packet_drop_rate           | 0.0128       |
|    packets_delivered          | 998          |
|    packets_dropped            | 13           |
|    pdcch_dci_count            | 785          |
|    pdcch_dci_per_sec          | 785          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.243        |
|    prb_waste_ratio            | 0.757        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 6.98e+03     |
|    total_energy_mj_per_packet | 127          |
|    ue_energy_mj               | 775          |
|    ue_energy_mj_per_mb        | 1.74e+03     |
|    ue_sleep_ratio             | 0.258        |
|    ue_tx_ratio                | 0.0797       |
|    waste_share_idle           | 0.397        |
|    waste_share_partial        | 0.515        |
|    waste_share_repetition     | 0.0883       |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -47.2        |
| time/                         |              |
|    fps                        | 1086         |
|    iterations                 | 41           |
|    time_elapsed               | 135          |
|    total_timesteps            | 146944       |
| train/                        |              |
|    approx_kl                  | 0.0105260415 |
|    clip_fraction              | 0.104        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -7.57        |
|    explained_variance         | 0.81         |
|    learning_rate              | 0.0003       |
|    loss                       | -0.012       |
|    n_updates                  | 200          |
|    policy_gradient_loss       | -0.00691     |
|    value_loss                 | 0.0418       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.195       |
|    cg_occasions_idle          | 102         |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 102         |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 511         |
|    cg_occasions_used          | 410         |
|    cg_prbs_utilized           | 1.81e+03    |
|    cg_prbs_wasted_idle        | 1.29e+03    |
|    cg_prbs_wasted_partial     | 2.6e+03     |
|    cg_prbs_wasted_rep         | 363         |
|    deadline_violation_rate    | 0.0163      |
|    delivered_bytes            | 4.28e+05    |
|    dg_fallback_ratio          | 0.873       |
|    dg_prbs_allocated          | 1.22e+04    |
|    effective_bits_per_prb     | 187         |
|    gnb_cell_drx_sleep_ratio   | 0.0473      |
|    gnb_cell_dtx_sleep_ratio   | 0.522       |
|    gnb_energy_mj              | 1.25e+05    |
|    gnb_energy_mj_per_mb       | 2.94e+05    |
|    goodput_mbps               | 3.42        |
|    harq_nack_rate             | 0.0785      |
|    latency_mean_ms            | 2.57        |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 7.25        |
|    latency_p999_ms            | 13.1        |
|    latency_p99_ms             | 10.6        |
|    mac_overhead_ratio         | 0.193       |
|    packet_drop_rate           | 0.00882     |
|    packets_delivered          | 981         |
|    packets_dropped            | 8.75        |
|    pdcch_dci_count            | 738         |
|    pdcch_dci_per_sec          | 738         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.256       |
|    prb_waste_ratio            | 0.744       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.06e+03    |
|    total_energy_mj_per_packet | 129         |
|    ue_energy_mj               | 765         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.261       |
|    ue_tx_ratio                | 0.0747      |
|    waste_share_idle           | 0.3         |
|    waste_share_partial        | 0.613       |
|    waste_share_repetition     | 0.0863      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -45.9       |
| time/                         |             |
|    fps                        | 1068        |
|    iterations                 | 42          |
|    time_elapsed               | 140         |
|    total_timesteps            | 150528      |
| train/                        |             |
|    approx_kl                  | 0.009831653 |
|    clip_fraction              | 0.0951      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.52       |
|    explained_variance         | 0.834       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.022      |
|    n_updates                  | 205         |
|    policy_gradient_loss       | -0.00751    |
|    value_loss                 | 0.0306      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.185       |
|    cg_occasions_idle          | 94.5        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 94.5        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 506         |
|    cg_occasions_used          | 412         |
|    cg_prbs_utilized           | 1.98e+03    |
|    cg_prbs_wasted_idle        | 1.3e+03     |
|    cg_prbs_wasted_partial     | 2.5e+03     |
|    cg_prbs_wasted_rep         | 342         |
|    deadline_violation_rate    | 0.0232      |
|    delivered_bytes            | 4.41e+05    |
|    dg_fallback_ratio          | 0.876       |
|    dg_prbs_allocated          | 1.34e+04    |
|    effective_bits_per_prb     | 181         |
|    gnb_cell_drx_sleep_ratio   | 0.0442      |
|    gnb_cell_dtx_sleep_ratio   | 0.539       |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.8e+05     |
|    goodput_mbps               | 3.52        |
|    harq_nack_rate             | 0.0805      |
|    latency_mean_ms            | 2.62        |
|    latency_p50_ms             | 2.44        |
|    latency_p95_ms             | 6.92        |
|    latency_p999_ms            | 15.2        |
|    latency_p99_ms             | 11.9        |
|    mac_overhead_ratio         | 0.178       |
|    packet_drop_rate           | 0.0127      |
|    packets_delivered          | 987         |
|    packets_dropped            | 12.8        |
|    pdcch_dci_count            | 768         |
|    pdcch_dci_per_sec          | 768         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.273       |
|    prb_waste_ratio            | 0.727       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.12e+03    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 770         |
|    ue_energy_mj_per_mb        | 1.75e+03    |
|    ue_sleep_ratio             | 0.259       |
|    ue_tx_ratio                | 0.0769      |
|    waste_share_idle           | 0.307       |
|    waste_share_partial        | 0.61        |
|    waste_share_repetition     | 0.0828      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -43.9       |
| time/                         |             |
|    fps                        | 1067        |
|    iterations                 | 43          |
|    time_elapsed               | 144         |
|    total_timesteps            | 154112      |
| train/                        |             |
|    approx_kl                  | 0.010776902 |
|    clip_fraction              | 0.0953      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.46       |
|    explained_variance         | 0.841       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0248     |
|    n_updates                  | 210         |
|    policy_gradient_loss       | -0.00797    |
|    value_loss                 | 0.0266      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.181      |
|    cg_occasions_idle          | 90.2       |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 90.2       |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 496        |
|    cg_occasions_used          | 406        |
|    cg_prbs_utilized           | 1.88e+03   |
|    cg_prbs_wasted_idle        | 1.25e+03   |
|    cg_prbs_wasted_partial     | 2.45e+03   |
|    cg_prbs_wasted_rep         | 242        |
|    deadline_violation_rate    | 0.0183     |
|    delivered_bytes            | 4.59e+05   |
|    dg_fallback_ratio          | 0.887      |
|    dg_prbs_allocated          | 1.38e+04   |
|    effective_bits_per_prb     | 187        |
|    gnb_cell_drx_sleep_ratio   | 0.0475     |
|    gnb_cell_dtx_sleep_ratio   | 0.532      |
|    gnb_energy_mj              | 1.24e+05   |
|    gnb_energy_mj_per_mb       | 2.71e+05   |
|    goodput_mbps               | 3.67       |
|    harq_nack_rate             | 0.072      |
|    latency_mean_ms            | 2.44       |
|    latency_p50_ms             | 2.38       |
|    latency_p95_ms             | 6.23       |
|    latency_p999_ms            | 14.1       |
|    latency_p99_ms             | 9.31       |
|    mac_overhead_ratio         | 0.169      |
|    packet_drop_rate           | 0.00963    |
|    packets_delivered          | 1.03e+03   |
|    packets_dropped            | 10         |
|    pdcch_dci_count            | 763        |
|    pdcch_dci_per_sec          | 763        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.277      |
|    prb_waste_ratio            | 0.723      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 5.81e+03   |
|    total_energy_mj_per_packet | 121        |
|    ue_energy_mj               | 770        |
|    ue_energy_mj_per_mb        | 1.69e+03   |
|    ue_sleep_ratio             | 0.259      |
|    ue_tx_ratio                | 0.0758     |
|    waste_share_idle           | 0.316      |
|    waste_share_partial        | 0.623      |
|    waste_share_repetition     | 0.0612     |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -42.9      |
| time/                         |            |
|    fps                        | 1068       |
|    iterations                 | 44         |
|    time_elapsed               | 147        |
|    total_timesteps            | 157696     |
| train/                        |            |
|    approx_kl                  | 0.00966814 |
|    clip_fraction              | 0.106      |
|    clip_range                 | 0.2        |
|    entropy_loss               | -7.42      |
|    explained_variance         | 0.826      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0136    |
|    n_updates                  | 215        |
|    policy_gradient_loss       | -0.0101    |
|    value_loss                 | 0.0338     |
| kpi/                          |           |
|    cg_idle_ratio              | 0.186     |
|    cg_occasions_idle          | 92.5      |
|    cg_occasions_padding_bsr   | 0         |
|    cg_occasions_skipped       | 92.5      |
|    cg_occasions_suppressed    | 0         |
|    cg_occasions_total         | 496       |
|    cg_occasions_used          | 403       |
|    cg_prbs_utilized           | 1.83e+03  |
|    cg_prbs_wasted_idle        | 1.2e+03   |
|    cg_prbs_wasted_partial     | 2.6e+03   |
|    cg_prbs_wasted_rep         | 169       |
|    deadline_violation_rate    | 0.0157    |
|    delivered_bytes            | 4.44e+05  |
|    dg_fallback_ratio          | 0.884     |
|    dg_prbs_allocated          | 1.33e+04  |
|    effective_bits_per_prb     | 186       |
|    gnb_cell_drx_sleep_ratio   | 0.0495    |
|    gnb_cell_dtx_sleep_ratio   | 0.538     |
|    gnb_energy_mj              | 1.23e+05  |
|    gnb_energy_mj_per_mb       | 2.77e+05  |
|    goodput_mbps               | 3.56      |
|    harq_nack_rate             | 0.0751    |
|    latency_mean_ms            | 2.59      |
|    latency_p50_ms             | 2.5       |
|    latency_p95_ms             | 7         |
|    latency_p999_ms            | 16.9      |
|    latency_p99_ms             | 12.7      |
|    mac_overhead_ratio         | 0.18      |
|    packet_drop_rate           | 0.00783   |
|    packets_delivered          | 1.01e+03  |
|    packets_dropped            | 8         |
|    pdcch_dci_count            | 745       |
|    pdcch_dci_per_sec          | 745       |
|    prb_collision_ratio        | 0         |
|    prb_utilization_efficiency | 0.278     |
|    prb_waste_ratio            | 0.722     |
|    slots                      | 2e+03     |
|    total_cg_prbs_allocated    | 5.8e+03   |
|    total_energy_mj_per_packet | 123       |
|    ue_energy_mj               | 769       |
|    ue_energy_mj_per_mb        | 1.73e+03  |
|    ue_sleep_ratio             | 0.26      |
|    ue_tx_ratio                | 0.0741    |
|    waste_share_idle           | 0.301     |
|    waste_share_partial        | 0.657     |
|    waste_share_repetition     | 0.0423    |
| rollout/                      |           |
|    ep_len_mean                | 100       |
|    ep_rew_mean                | -41.9     |
| time/                         |           |
|    fps                        | 1067      |
|    iterations                 | 45        |
|    time_elapsed               | 151       |
|    total_timesteps            | 161280    |
| train/                        |           |
|    approx_kl                  | 0.0086687 |
|    clip_fraction              | 0.0932    |
|    clip_range                 | 0.2       |
|    entropy_loss               | -7.37     |
|    explained_variance         | 0.809     |
|    learning_rate              | 0.0003    |
|    loss                       | -0.0103   |
|    n_updates                  | 220       |
|    policy_gradient_loss       | -0.00666  |
|    value_loss                 | 0.0334    |
| kpi/                          |             |
|    cg_idle_ratio              | 0.169       |
|    cg_occasions_idle          | 84.5        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 84.5        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 500         |
|    cg_occasions_used          | 415         |
|    cg_prbs_utilized           | 2.03e+03    |
|    cg_prbs_wasted_idle        | 1.32e+03    |
|    cg_prbs_wasted_partial     | 2.72e+03    |
|    cg_prbs_wasted_rep         | 229         |
|    deadline_violation_rate    | 0.0207      |
|    delivered_bytes            | 4.26e+05    |
|    dg_fallback_ratio          | 0.872       |
|    dg_prbs_allocated          | 1.27e+04    |
|    effective_bits_per_prb     | 180         |
|    gnb_cell_drx_sleep_ratio   | 0.041       |
|    gnb_cell_dtx_sleep_ratio   | 0.553       |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.87e+05    |
|    goodput_mbps               | 3.4         |
|    harq_nack_rate             | 0.0815      |
|    latency_mean_ms            | 2.55        |
|    latency_p50_ms             | 2.25        |
|    latency_p95_ms             | 7.12        |
|    latency_p999_ms            | 16.5        |
|    latency_p99_ms             | 13.5        |
|    mac_overhead_ratio         | 0.189       |
|    packet_drop_rate           | 0.0109      |
|    packets_delivered          | 945         |
|    packets_dropped            | 10.5        |
|    pdcch_dci_count            | 733         |
|    pdcch_dci_per_sec          | 733         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.276       |
|    prb_waste_ratio            | 0.724       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 6.29e+03    |
|    total_energy_mj_per_packet | 130         |
|    ue_energy_mj               | 765         |
|    ue_energy_mj_per_mb        | 1.8e+03     |
|    ue_sleep_ratio             | 0.263       |
|    ue_tx_ratio                | 0.0736      |
|    waste_share_idle           | 0.308       |
|    waste_share_partial        | 0.64        |
|    waste_share_repetition     | 0.0521      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -40.9       |
| time/                         |             |
|    fps                        | 1053        |
|    iterations                 | 46          |
|    time_elapsed               | 156         |
|    total_timesteps            | 164864      |
| train/                        |             |
|    approx_kl                  | 0.010912408 |
|    clip_fraction              | 0.121       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.29       |
|    explained_variance         | 0.811       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0232     |
|    n_updates                  | 225         |
|    policy_gradient_loss       | -0.00949    |
|    value_loss                 | 0.0282      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.131       |
|    cg_occasions_idle          | 63.1        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 63.1        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 480         |
|    cg_occasions_used          | 417         |
|    cg_prbs_utilized           | 2.02e+03    |
|    cg_prbs_wasted_idle        | 832         |
|    cg_prbs_wasted_partial     | 2.61e+03    |
|    cg_prbs_wasted_rep         | 218         |
|    deadline_violation_rate    | 0.0209      |
|    delivered_bytes            | 4.44e+05    |
|    dg_fallback_ratio          | 0.875       |
|    dg_prbs_allocated          | 1.41e+04    |
|    effective_bits_per_prb     | 179         |
|    gnb_cell_drx_sleep_ratio   | 0.0334      |
|    gnb_cell_dtx_sleep_ratio   | 0.541       |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.8e+05     |
|    goodput_mbps               | 3.55        |
|    harq_nack_rate             | 0.077       |
|    latency_mean_ms            | 2.54        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 6.81        |
|    latency_p999_ms            | 15.8        |
|    latency_p99_ms             | 9.83        |
|    mac_overhead_ratio         | 0.182       |
|    packet_drop_rate           | 0.0117      |
|    packets_delivered          | 1e+03       |
|    packets_dropped            | 11.8        |
|    pdcch_dci_count            | 773         |
|    pdcch_dci_per_sec          | 773         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.305       |
|    prb_waste_ratio            | 0.695       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.68e+03    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 777         |
|    ue_energy_mj_per_mb        | 1.77e+03    |
|    ue_sleep_ratio             | 0.261       |
|    ue_tx_ratio                | 0.0772      |
|    waste_share_idle           | 0.227       |
|    waste_share_partial        | 0.714       |
|    waste_share_repetition     | 0.0591      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -39.2       |
| time/                         |             |
|    fps                        | 1048        |
|    iterations                 | 47          |
|    time_elapsed               | 160         |
|    total_timesteps            | 168448      |
| train/                        |             |
|    approx_kl                  | 0.009346885 |
|    clip_fraction              | 0.101       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.21       |
|    explained_variance         | 0.795       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0139     |
|    n_updates                  | 230         |
|    policy_gradient_loss       | -0.008      |
|    value_loss                 | 0.0332      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0754      |
|    cg_occasions_idle          | 33.5        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 33.5        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 441         |
|    cg_occasions_used          | 408         |
|    cg_prbs_utilized           | 1.93e+03    |
|    cg_prbs_wasted_idle        | 419         |
|    cg_prbs_wasted_partial     | 2.53e+03    |
|    cg_prbs_wasted_rep         | 211         |
|    deadline_violation_rate    | 0.0217      |
|    delivered_bytes            | 4.71e+05    |
|    dg_fallback_ratio          | 0.886       |
|    dg_prbs_allocated          | 1.42e+04    |
|    effective_bits_per_prb     | 195         |
|    gnb_cell_drx_sleep_ratio   | 0.0281      |
|    gnb_cell_dtx_sleep_ratio   | 0.555       |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.6e+05     |
|    goodput_mbps               | 3.77        |
|    harq_nack_rate             | 0.0618      |
|    latency_mean_ms            | 2.51        |
|    latency_p50_ms             | 2.25        |
|    latency_p95_ms             | 6.38        |
|    latency_p999_ms            | 15.6        |
|    latency_p99_ms             | 12.1        |
|    mac_overhead_ratio         | 0.17        |
|    packet_drop_rate           | 0.012       |
|    packets_delivered          | 1.05e+03    |
|    packets_dropped            | 13          |
|    pdcch_dci_count            | 763         |
|    pdcch_dci_per_sec          | 763         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.324       |
|    prb_waste_ratio            | 0.676       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.09e+03    |
|    total_energy_mj_per_packet | 118         |
|    ue_energy_mj               | 779         |
|    ue_energy_mj_per_mb        | 1.66e+03    |
|    ue_sleep_ratio             | 0.253       |
|    ue_tx_ratio                | 0.076       |
|    waste_share_idle           | 0.131       |
|    waste_share_partial        | 0.804       |
|    waste_share_repetition     | 0.0658      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -38.3       |
| time/                         |             |
|    fps                        | 1050        |
|    iterations                 | 48          |
|    time_elapsed               | 163         |
|    total_timesteps            | 172032      |
| train/                        |             |
|    approx_kl                  | 0.009840064 |
|    clip_fraction              | 0.0968      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.16       |
|    explained_variance         | 0.809       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0102     |
|    n_updates                  | 235         |
|    policy_gradient_loss       | -0.00658    |
|    value_loss                 | 0.0302      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.117       |
|    cg_occasions_idle          | 54.5        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 54.5        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 461         |
|    cg_occasions_used          | 406         |
|    cg_prbs_utilized           | 1.92e+03    |
|    cg_prbs_wasted_idle        | 700         |
|    cg_prbs_wasted_partial     | 2.67e+03    |
|    cg_prbs_wasted_rep         | 97          |
|    deadline_violation_rate    | 0.0244      |
|    delivered_bytes            | 4.08e+05    |
|    dg_fallback_ratio          | 0.872       |
|    dg_prbs_allocated          | 1.31e+04    |
|    effective_bits_per_prb     | 177         |
|    gnb_cell_drx_sleep_ratio   | 0.0349      |
|    gnb_cell_dtx_sleep_ratio   | 0.528       |
|    gnb_energy_mj              | 1.24e+05    |
|    gnb_energy_mj_per_mb       | 3.07e+05    |
|    goodput_mbps               | 3.26        |
|    harq_nack_rate             | 0.0682      |
|    latency_mean_ms            | 2.51        |
|    latency_p50_ms             | 2.25        |
|    latency_p95_ms             | 6.85        |
|    latency_p999_ms            | 14.1        |
|    latency_p99_ms             | 11.6        |
|    mac_overhead_ratio         | 0.199       |
|    packet_drop_rate           | 0.0112      |
|    packets_delivered          | 934         |
|    packets_dropped            | 10.5        |
|    pdcch_dci_count            | 737         |
|    pdcch_dci_per_sec          | 737         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.303       |
|    prb_waste_ratio            | 0.697       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.38e+03    |
|    total_energy_mj_per_packet | 134         |
|    ue_energy_mj               | 765         |
|    ue_energy_mj_per_mb        | 1.89e+03    |
|    ue_sleep_ratio             | 0.264       |
|    ue_tx_ratio                | 0.0732      |
|    waste_share_idle           | 0.199       |
|    waste_share_partial        | 0.774       |
|    waste_share_repetition     | 0.0272      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -37.7       |
| time/                         |             |
|    fps                        | 1049        |
|    iterations                 | 49          |
|    time_elapsed               | 167         |
|    total_timesteps            | 175616      |
| train/                        |             |
|    approx_kl                  | 0.010328574 |
|    clip_fraction              | 0.0941      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.1        |
|    explained_variance         | 0.725       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.000454    |
|    n_updates                  | 240         |
|    policy_gradient_loss       | -0.00576    |
|    value_loss                 | 0.0559      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.106       |
|    cg_occasions_idle          | 48.2        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 48.2        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 453         |
|    cg_occasions_used          | 405         |
|    cg_prbs_utilized           | 1.95e+03    |
|    cg_prbs_wasted_idle        | 664         |
|    cg_prbs_wasted_partial     | 2.64e+03    |
|    cg_prbs_wasted_rep         | 130         |
|    deadline_violation_rate    | 0.0232      |
|    delivered_bytes            | 4.37e+05    |
|    dg_fallback_ratio          | 0.883       |
|    dg_prbs_allocated          | 1.38e+04    |
|    effective_bits_per_prb     | 182         |
|    gnb_cell_drx_sleep_ratio   | 0.0333      |
|    gnb_cell_dtx_sleep_ratio   | 0.552       |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.81e+05    |
|    goodput_mbps               | 3.5         |
|    harq_nack_rate             | 0.0711      |
|    latency_mean_ms            | 2.5         |
|    latency_p50_ms             | 2.31        |
|    latency_p95_ms             | 6.53        |
|    latency_p999_ms            | 14          |
|    latency_p99_ms             | 10.8        |
|    mac_overhead_ratio         | 0.181       |
|    packet_drop_rate           | 0.0122      |
|    packets_delivered          | 988         |
|    packets_dropped            | 12.1        |
|    pdcch_dci_count            | 753         |
|    pdcch_dci_per_sec          | 753         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.314       |
|    prb_waste_ratio            | 0.686       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.38e+03    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 769         |
|    ue_energy_mj_per_mb        | 1.77e+03    |
|    ue_sleep_ratio             | 0.268       |
|    ue_tx_ratio                | 0.0745      |
|    waste_share_idle           | 0.191       |
|    waste_share_partial        | 0.771       |
|    waste_share_repetition     | 0.0371      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -36.7       |
| time/                         |             |
|    fps                        | 1049        |
|    iterations                 | 50          |
|    time_elapsed               | 170         |
|    total_timesteps            | 179200      |
| train/                        |             |
|    approx_kl                  | 0.009090425 |
|    clip_fraction              | 0.1         |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.11       |
|    explained_variance         | 0.775       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00575    |
|    n_updates                  | 245         |
|    policy_gradient_loss       | -0.00761    |
|    value_loss                 | 0.04        |
| kpi/                          |            |
|    cg_idle_ratio              | 0.12       |
|    cg_occasions_idle          | 56.8       |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 56.8       |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 458        |
|    cg_occasions_used          | 402        |
|    cg_prbs_utilized           | 1.85e+03   |
|    cg_prbs_wasted_idle        | 764        |
|    cg_prbs_wasted_partial     | 2.78e+03   |
|    cg_prbs_wasted_rep         | 69         |
|    deadline_violation_rate    | 0.015      |
|    delivered_bytes            | 4.47e+05   |
|    dg_fallback_ratio          | 0.884      |
|    dg_prbs_allocated          | 1.32e+04   |
|    effective_bits_per_prb     | 192        |
|    gnb_cell_drx_sleep_ratio   | 0.0383     |
|    gnb_cell_dtx_sleep_ratio   | 0.525      |
|    gnb_energy_mj              | 1.25e+05   |
|    gnb_energy_mj_per_mb       | 2.8e+05    |
|    goodput_mbps               | 3.57       |
|    harq_nack_rate             | 0.0628     |
|    latency_mean_ms            | 2.54       |
|    latency_p50_ms             | 2.38       |
|    latency_p95_ms             | 6.56       |
|    latency_p999_ms            | 16.1       |
|    latency_p99_ms             | 11.9       |
|    mac_overhead_ratio         | 0.187      |
|    packet_drop_rate           | 0.00528    |
|    packets_delivered          | 990        |
|    packets_dropped            | 5.25       |
|    pdcch_dci_count            | 727        |
|    pdcch_dci_per_sec          | 727        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.298      |
|    prb_waste_ratio            | 0.702      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 5.46e+03   |
|    total_energy_mj_per_packet | 127        |
|    ue_energy_mj               | 768        |
|    ue_energy_mj_per_mb        | 1.72e+03   |
|    ue_sleep_ratio             | 0.263      |
|    ue_tx_ratio                | 0.0722     |
|    waste_share_idle           | 0.202      |
|    waste_share_partial        | 0.779      |
|    waste_share_repetition     | 0.0187     |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -35.9      |
| time/                         |            |
|    fps                        | 1050       |
|    iterations                 | 51         |
|    time_elapsed               | 173        |
|    total_timesteps            | 182784     |
| train/                        |            |
|    approx_kl                  | 0.00967542 |
|    clip_fraction              | 0.1        |
|    clip_range                 | 0.2        |
|    entropy_loss               | -7.07      |
|    explained_variance         | 0.738      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.00121   |
|    n_updates                  | 250        |
|    policy_gradient_loss       | -0.00714   |
|    value_loss                 | 0.0581     |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0715      |
|    cg_occasions_idle          | 31.5        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 31.5        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 433         |
|    cg_occasions_used          | 402         |
|    cg_prbs_utilized           | 1.87e+03    |
|    cg_prbs_wasted_idle        | 428         |
|    cg_prbs_wasted_partial     | 2.77e+03    |
|    cg_prbs_wasted_rep         | 136         |
|    deadline_violation_rate    | 0.0188      |
|    delivered_bytes            | 4.49e+05    |
|    dg_fallback_ratio          | 0.885       |
|    dg_prbs_allocated          | 1.32e+04    |
|    effective_bits_per_prb     | 194         |
|    gnb_cell_drx_sleep_ratio   | 0.0227      |
|    gnb_cell_dtx_sleep_ratio   | 0.541       |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.79e+05    |
|    goodput_mbps               | 3.59        |
|    harq_nack_rate             | 0.0678      |
|    latency_mean_ms            | 2.44        |
|    latency_p50_ms             | 2.25        |
|    latency_p95_ms             | 6.25        |
|    latency_p999_ms            | 13.6        |
|    latency_p99_ms             | 9.84        |
|    mac_overhead_ratio         | 0.189       |
|    packet_drop_rate           | 0.00986     |
|    packets_delivered          | 994         |
|    packets_dropped            | 9.75        |
|    pdcch_dci_count            | 732         |
|    pdcch_dci_per_sec          | 732         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.305       |
|    prb_waste_ratio            | 0.695       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.21e+03    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 767         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.262       |
|    ue_tx_ratio                | 0.0729      |
|    waste_share_idle           | 0.125       |
|    waste_share_partial        | 0.835       |
|    waste_share_repetition     | 0.0404      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -35.4       |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 52          |
|    time_elapsed               | 178         |
|    total_timesteps            | 186368      |
| train/                        |             |
|    approx_kl                  | 0.009212138 |
|    clip_fraction              | 0.114       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.1        |
|    explained_variance         | 0.801       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0117     |
|    n_updates                  | 255         |
|    policy_gradient_loss       | -0.00776    |
|    value_loss                 | 0.0302      |
| kpi/                          |              |
|    cg_idle_ratio              | 0.102        |
|    cg_occasions_idle          | 46.5         |
|    cg_occasions_padding_bsr   | 0            |
|    cg_occasions_skipped       | 46.5         |
|    cg_occasions_suppressed    | 0            |
|    cg_occasions_total         | 455          |
|    cg_occasions_used          | 408          |
|    cg_prbs_utilized           | 2.06e+03     |
|    cg_prbs_wasted_idle        | 616          |
|    cg_prbs_wasted_partial     | 2.79e+03     |
|    cg_prbs_wasted_rep         | 78           |
|    deadline_violation_rate    | 0.019        |
|    delivered_bytes            | 4.25e+05     |
|    dg_fallback_ratio          | 0.875        |
|    dg_prbs_allocated          | 1.25e+04     |
|    effective_bits_per_prb     | 188          |
|    gnb_cell_drx_sleep_ratio   | 0.0336       |
|    gnb_cell_dtx_sleep_ratio   | 0.551        |
|    gnb_energy_mj              | 1.22e+05     |
|    gnb_energy_mj_per_mb       | 2.87e+05     |
|    goodput_mbps               | 3.4          |
|    harq_nack_rate             | 0.074        |
|    latency_mean_ms            | 2.51         |
|    latency_p50_ms             | 2.38         |
|    latency_p95_ms             | 7            |
|    latency_p999_ms            | 14.3         |
|    latency_p99_ms             | 11.5         |
|    mac_overhead_ratio         | 0.191        |
|    packet_drop_rate           | 0.00878      |
|    packets_delivered          | 954          |
|    packets_dropped            | 8.5          |
|    pdcch_dci_count            | 728          |
|    pdcch_dci_per_sec          | 728          |
|    prb_collision_ratio        | 0            |
|    prb_utilization_efficiency | 0.322        |
|    prb_waste_ratio            | 0.678        |
|    slots                      | 2e+03        |
|    total_cg_prbs_allocated    | 5.54e+03     |
|    total_energy_mj_per_packet | 129          |
|    ue_energy_mj               | 771          |
|    ue_energy_mj_per_mb        | 1.82e+03     |
|    ue_sleep_ratio             | 0.257        |
|    ue_tx_ratio                | 0.0723       |
|    waste_share_idle           | 0.177        |
|    waste_share_partial        | 0.801        |
|    waste_share_repetition     | 0.0223       |
| rollout/                      |              |
|    ep_len_mean                | 100          |
|    ep_rew_mean                | -35.1        |
| time/                         |              |
|    fps                        | 1042         |
|    iterations                 | 53           |
|    time_elapsed               | 182          |
|    total_timesteps            | 189952       |
| train/                        |              |
|    approx_kl                  | 0.0109804915 |
|    clip_fraction              | 0.125        |
|    clip_range                 | 0.2          |
|    entropy_loss               | -6.99        |
|    explained_variance         | 0.8          |
|    learning_rate              | 0.0003       |
|    loss                       | -0.0192      |
|    n_updates                  | 260          |
|    policy_gradient_loss       | -0.00738     |
|    value_loss                 | 0.0305       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0767      |
|    cg_occasions_idle          | 33.6        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 33.6        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 437         |
|    cg_occasions_used          | 403         |
|    cg_prbs_utilized           | 2e+03       |
|    cg_prbs_wasted_idle        | 470         |
|    cg_prbs_wasted_partial     | 2.68e+03    |
|    cg_prbs_wasted_rep         | 102         |
|    deadline_violation_rate    | 0.0219      |
|    delivered_bytes            | 4.5e+05     |
|    dg_fallback_ratio          | 0.886       |
|    dg_prbs_allocated          | 1.36e+04    |
|    effective_bits_per_prb     | 191         |
|    gnb_cell_drx_sleep_ratio   | 0.0304      |
|    gnb_cell_dtx_sleep_ratio   | 0.549       |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.72e+05    |
|    goodput_mbps               | 3.6         |
|    harq_nack_rate             | 0.0716      |
|    latency_mean_ms            | 2.52        |
|    latency_p50_ms             | 2.5         |
|    latency_p95_ms             | 6.5         |
|    latency_p999_ms            | 14.9        |
|    latency_p99_ms             | 10.4        |
|    mac_overhead_ratio         | 0.173       |
|    packet_drop_rate           | 0.0108      |
|    packets_delivered          | 1.01e+03    |
|    packets_dropped            | 11          |
|    pdcch_dci_count            | 750         |
|    pdcch_dci_per_sec          | 750         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.325       |
|    prb_waste_ratio            | 0.675       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.25e+03    |
|    total_energy_mj_per_packet | 122         |
|    ue_energy_mj               | 777         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.254       |
|    ue_tx_ratio                | 0.0741      |
|    waste_share_idle           | 0.143       |
|    waste_share_partial        | 0.825       |
|    waste_share_repetition     | 0.0313      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -34.3       |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 54          |
|    time_elapsed               | 185         |
|    total_timesteps            | 193536      |
| train/                        |             |
|    approx_kl                  | 0.010240643 |
|    clip_fraction              | 0.139       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.07       |
|    explained_variance         | 0.762       |
|    learning_rate              | 0.0003      |
|    loss                       | 0.00271     |
|    n_updates                  | 265         |
|    policy_gradient_loss       | -0.00892    |
|    value_loss                 | 0.0494      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0668      |
|    cg_occasions_idle          | 29.8        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 29.8        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 432         |
|    cg_occasions_used          | 403         |
|    cg_prbs_utilized           | 1.91e+03    |
|    cg_prbs_wasted_idle        | 373         |
|    cg_prbs_wasted_partial     | 2.68e+03    |
|    cg_prbs_wasted_rep         | 79          |
|    deadline_violation_rate    | 0.0174      |
|    delivered_bytes            | 4.21e+05    |
|    dg_fallback_ratio          | 0.878       |
|    dg_prbs_allocated          | 1.25e+04    |
|    effective_bits_per_prb     | 192         |
|    gnb_cell_drx_sleep_ratio   | 0.0326      |
|    gnb_cell_dtx_sleep_ratio   | 0.56        |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.87e+05    |
|    goodput_mbps               | 3.37        |
|    harq_nack_rate             | 0.0658      |
|    latency_mean_ms            | 2.43        |
|    latency_p50_ms             | 2.25        |
|    latency_p95_ms             | 6.5         |
|    latency_p999_ms            | 12          |
|    latency_p99_ms             | 10.6        |
|    mac_overhead_ratio         | 0.187       |
|    packet_drop_rate           | 0.00674     |
|    packets_delivered          | 953         |
|    packets_dropped            | 6.5         |
|    pdcch_dci_count            | 700         |
|    pdcch_dci_per_sec          | 700         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.335       |
|    prb_waste_ratio            | 0.665       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.04e+03    |
|    total_energy_mj_per_packet | 128         |
|    ue_energy_mj               | 762         |
|    ue_energy_mj_per_mb        | 1.81e+03    |
|    ue_sleep_ratio             | 0.262       |
|    ue_tx_ratio                | 0.0707      |
|    waste_share_idle           | 0.117       |
|    waste_share_partial        | 0.857       |
|    waste_share_repetition     | 0.0258      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -34         |
| time/                         |             |
|    fps                        | 1044        |
|    iterations                 | 55          |
|    time_elapsed               | 188         |
|    total_timesteps            | 197120      |
| train/                        |             |
|    approx_kl                  | 0.009920426 |
|    clip_fraction              | 0.12        |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.06       |
|    explained_variance         | 0.763       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00469    |
|    n_updates                  | 270         |
|    policy_gradient_loss       | -0.00912    |
|    value_loss                 | 0.044       |
| kpi/                          |             |
|    cg_idle_ratio              | 0.105       |
|    cg_occasions_idle          | 47.2        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 47.2        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 449         |
|    cg_occasions_used          | 402         |
|    cg_prbs_utilized           | 1.94e+03    |
|    cg_prbs_wasted_idle        | 560         |
|    cg_prbs_wasted_partial     | 2.69e+03    |
|    cg_prbs_wasted_rep         | 119         |
|    deadline_violation_rate    | 0.0166      |
|    delivered_bytes            | 4.57e+05    |
|    dg_fallback_ratio          | 0.889       |
|    dg_prbs_allocated          | 1.41e+04    |
|    effective_bits_per_prb     | 188         |
|    gnb_cell_drx_sleep_ratio   | 0.0204      |
|    gnb_cell_dtx_sleep_ratio   | 0.538       |
|    gnb_energy_mj              | 1.24e+05    |
|    gnb_energy_mj_per_mb       | 2.72e+05    |
|    goodput_mbps               | 3.66        |
|    harq_nack_rate             | 0.0666      |
|    latency_mean_ms            | 2.47        |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 6.5         |
|    latency_p999_ms            | 14.7        |
|    latency_p99_ms             | 10.6        |
|    mac_overhead_ratio         | 0.173       |
|    packet_drop_rate           | 0.00893     |
|    packets_delivered          | 1.04e+03    |
|    packets_dropped            | 9.25        |
|    pdcch_dci_count            | 750         |
|    pdcch_dci_per_sec          | 750         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.323       |
|    prb_waste_ratio            | 0.677       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.3e+03     |
|    total_energy_mj_per_packet | 120         |
|    ue_energy_mj               | 782         |
|    ue_energy_mj_per_mb        | 1.72e+03    |
|    ue_sleep_ratio             | 0.255       |
|    ue_tx_ratio                | 0.0749      |
|    waste_share_idle           | 0.166       |
|    waste_share_partial        | 0.798       |
|    waste_share_repetition     | 0.0358      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -33.8       |
| time/                         |             |
|    fps                        | 1042        |
|    iterations                 | 56          |
|    time_elapsed               | 192         |
|    total_timesteps            | 200704      |
| train/                        |             |
|    approx_kl                  | 0.008579926 |
|    clip_fraction              | 0.0982      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.06       |
|    explained_variance         | 0.787       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0196     |
|    n_updates                  | 275         |
|    policy_gradient_loss       | -0.00747    |
|    value_loss                 | 0.0334      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.14        |
|    cg_occasions_idle          | 67.2        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 67.2        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 473         |
|    cg_occasions_used          | 406         |
|    cg_prbs_utilized           | 1.97e+03    |
|    cg_prbs_wasted_idle        | 917         |
|    cg_prbs_wasted_partial     | 2.7e+03     |
|    cg_prbs_wasted_rep         | 81          |
|    deadline_violation_rate    | 0.0199      |
|    delivered_bytes            | 4.37e+05    |
|    dg_fallback_ratio          | 0.882       |
|    dg_prbs_allocated          | 1.34e+04    |
|    effective_bits_per_prb     | 184         |
|    gnb_cell_drx_sleep_ratio   | 0.0251      |
|    gnb_cell_dtx_sleep_ratio   | 0.55        |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.81e+05    |
|    goodput_mbps               | 3.49        |
|    harq_nack_rate             | 0.067       |
|    latency_mean_ms            | 2.52        |
|    latency_p50_ms             | 2.19        |
|    latency_p95_ms             | 6.79        |
|    latency_p999_ms            | 17          |
|    latency_p99_ms             | 11.9        |
|    mac_overhead_ratio         | 0.183       |
|    packet_drop_rate           | 0.0101      |
|    packets_delivered          | 982         |
|    packets_dropped            | 10          |
|    pdcch_dci_count            | 747         |
|    pdcch_dci_per_sec          | 747         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.303       |
|    prb_waste_ratio            | 0.697       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.66e+03    |
|    total_energy_mj_per_packet | 126         |
|    ue_energy_mj               | 770         |
|    ue_energy_mj_per_mb        | 1.77e+03    |
|    ue_sleep_ratio             | 0.263       |
|    ue_tx_ratio                | 0.0738      |
|    waste_share_idle           | 0.239       |
|    waste_share_partial        | 0.739       |
|    waste_share_repetition     | 0.0217      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -33.5       |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 57          |
|    time_elapsed               | 195         |
|    total_timesteps            | 204288      |
| train/                        |             |
|    approx_kl                  | 0.007521847 |
|    clip_fraction              | 0.0711      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.08       |
|    explained_variance         | 0.812       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0194     |
|    n_updates                  | 280         |
|    policy_gradient_loss       | -0.00578    |
|    value_loss                 | 0.0314      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0788      |
|    cg_occasions_idle          | 34.8        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 34.8        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 437         |
|    cg_occasions_used          | 402         |
|    cg_prbs_utilized           | 1.92e+03    |
|    cg_prbs_wasted_idle        | 568         |
|    cg_prbs_wasted_partial     | 2.76e+03    |
|    cg_prbs_wasted_rep         | 92.5        |
|    deadline_violation_rate    | 0.0187      |
|    delivered_bytes            | 4.49e+05    |
|    dg_fallback_ratio          | 0.886       |
|    dg_prbs_allocated          | 1.34e+04    |
|    effective_bits_per_prb     | 192         |
|    gnb_cell_drx_sleep_ratio   | 0.0257      |
|    gnb_cell_dtx_sleep_ratio   | 0.557       |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.72e+05    |
|    goodput_mbps               | 3.59        |
|    harq_nack_rate             | 0.0645      |
|    latency_mean_ms            | 2.5         |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 6.66        |
|    latency_p999_ms            | 15.9        |
|    latency_p99_ms             | 10.3        |
|    mac_overhead_ratio         | 0.182       |
|    packet_drop_rate           | 0.0078      |
|    packets_delivered          | 1.01e+03    |
|    packets_dropped            | 8           |
|    pdcch_dci_count            | 742         |
|    pdcch_dci_per_sec          | 742         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.308       |
|    prb_waste_ratio            | 0.692       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.34e+03    |
|    total_energy_mj_per_packet | 121         |
|    ue_energy_mj               | 772         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.264       |
|    ue_tx_ratio                | 0.0736      |
|    waste_share_idle           | 0.162       |
|    waste_share_partial        | 0.811       |
|    waste_share_repetition     | 0.0271      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -33         |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 58          |
|    time_elapsed               | 199         |
|    total_timesteps            | 207872      |
| train/                        |             |
|    approx_kl                  | 0.007391587 |
|    clip_fraction              | 0.0927      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.06       |
|    explained_variance         | 0.798       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0209     |
|    n_updates                  | 285         |
|    policy_gradient_loss       | -0.00554    |
|    value_loss                 | 0.0319      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0976      |
|    cg_occasions_idle          | 44          |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 44          |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 446         |
|    cg_occasions_used          | 402         |
|    cg_prbs_utilized           | 1.94e+03    |
|    cg_prbs_wasted_idle        | 466         |
|    cg_prbs_wasted_partial     | 2.78e+03    |
|    cg_prbs_wasted_rep         | 92          |
|    deadline_violation_rate    | 0.0208      |
|    delivered_bytes            | 4.42e+05    |
|    dg_fallback_ratio          | 0.885       |
|    dg_prbs_allocated          | 1.36e+04    |
|    effective_bits_per_prb     | 188         |
|    gnb_cell_drx_sleep_ratio   | 0.0325      |
|    gnb_cell_dtx_sleep_ratio   | 0.555       |
|    gnb_energy_mj              | 1.22e+05    |
|    gnb_energy_mj_per_mb       | 2.75e+05    |
|    goodput_mbps               | 3.54        |
|    harq_nack_rate             | 0.0648      |
|    latency_mean_ms            | 2.58        |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 7.25        |
|    latency_p999_ms            | 15.8        |
|    latency_p99_ms             | 12.8        |
|    mac_overhead_ratio         | 0.181       |
|    packet_drop_rate           | 0.0124      |
|    packets_delivered          | 990         |
|    packets_dropped            | 12.5        |
|    pdcch_dci_count            | 735         |
|    pdcch_dci_per_sec          | 735         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.325       |
|    prb_waste_ratio            | 0.675       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.28e+03    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 776         |
|    ue_energy_mj_per_mb        | 1.76e+03    |
|    ue_sleep_ratio             | 0.258       |
|    ue_tx_ratio                | 0.0738      |
|    waste_share_idle           | 0.137       |
|    waste_share_partial        | 0.836       |
|    waste_share_repetition     | 0.0265      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -32.9       |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 59          |
|    time_elapsed               | 202         |
|    total_timesteps            | 211456      |
| train/                        |             |
|    approx_kl                  | 0.010089801 |
|    clip_fraction              | 0.116       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.03       |
|    explained_variance         | 0.795       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.021      |
|    n_updates                  | 290         |
|    policy_gradient_loss       | -0.00847    |
|    value_loss                 | 0.0371      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0824      |
|    cg_occasions_idle          | 36.8        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 36.8        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 436         |
|    cg_occasions_used          | 399         |
|    cg_prbs_utilized           | 1.9e+03     |
|    cg_prbs_wasted_idle        | 525         |
|    cg_prbs_wasted_partial     | 2.86e+03    |
|    cg_prbs_wasted_rep         | 122         |
|    deadline_violation_rate    | 0.0199      |
|    delivered_bytes            | 4.74e+05    |
|    dg_fallback_ratio          | 0.894       |
|    dg_prbs_allocated          | 1.46e+04    |
|    effective_bits_per_prb     | 191         |
|    gnb_cell_drx_sleep_ratio   | 0.0265      |
|    gnb_cell_dtx_sleep_ratio   | 0.536       |
|    gnb_energy_mj              | 1.24e+05    |
|    gnb_energy_mj_per_mb       | 2.64e+05    |
|    goodput_mbps               | 3.79        |
|    harq_nack_rate             | 0.0679      |
|    latency_mean_ms            | 2.49        |
|    latency_p50_ms             | 2.38        |
|    latency_p95_ms             | 6.75        |
|    latency_p999_ms            | 11.2        |
|    latency_p99_ms             | 8.88        |
|    mac_overhead_ratio         | 0.181       |
|    packet_drop_rate           | 0.0119      |
|    packets_delivered          | 1.06e+03    |
|    packets_dropped            | 13          |
|    pdcch_dci_count            | 759         |
|    pdcch_dci_per_sec          | 759         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.293       |
|    prb_waste_ratio            | 0.707       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.41e+03    |
|    total_energy_mj_per_packet | 118         |
|    ue_energy_mj               | 782         |
|    ue_energy_mj_per_mb        | 1.66e+03    |
|    ue_sleep_ratio             | 0.26        |
|    ue_tx_ratio                | 0.0753      |
|    waste_share_idle           | 0.144       |
|    waste_share_partial        | 0.821       |
|    waste_share_repetition     | 0.0348      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -32.7       |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 60          |
|    time_elapsed               | 206         |
|    total_timesteps            | 215040      |
| train/                        |             |
|    approx_kl                  | 0.008927333 |
|    clip_fraction              | 0.0695      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.06       |
|    explained_variance         | 0.804       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0148     |
|    n_updates                  | 295         |
|    policy_gradient_loss       | -0.00593    |
|    value_loss                 | 0.0349      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0951      |
|    cg_occasions_idle          | 43          |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 43          |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 441         |
|    cg_occasions_used          | 398         |
|    cg_prbs_utilized           | 1.95e+03    |
|    cg_prbs_wasted_idle        | 530         |
|    cg_prbs_wasted_partial     | 2.82e+03    |
|    cg_prbs_wasted_rep         | 132         |
|    deadline_violation_rate    | 0.02        |
|    delivered_bytes            | 4.45e+05    |
|    dg_fallback_ratio          | 0.886       |
|    dg_prbs_allocated          | 1.29e+04    |
|    effective_bits_per_prb     | 194         |
|    gnb_cell_drx_sleep_ratio   | 0.0261      |
|    gnb_cell_dtx_sleep_ratio   | 0.56        |
|    gnb_energy_mj              | 1.21e+05    |
|    gnb_energy_mj_per_mb       | 2.74e+05    |
|    goodput_mbps               | 3.56        |
|    harq_nack_rate             | 0.063       |
|    latency_mean_ms            | 2.51        |
|    latency_p50_ms             | 2.31        |
|    latency_p95_ms             | 6.82        |
|    latency_p999_ms            | 14.1        |
|    latency_p99_ms             | 10.7        |
|    mac_overhead_ratio         | 0.186       |
|    packet_drop_rate           | 0.00863     |
|    packets_delivered          | 991         |
|    packets_dropped            | 8.75        |
|    pdcch_dci_count            | 722         |
|    pdcch_dci_per_sec          | 722         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.307       |
|    prb_waste_ratio            | 0.693       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.43e+03    |
|    total_energy_mj_per_packet | 124         |
|    ue_energy_mj               | 763         |
|    ue_energy_mj_per_mb        | 1.73e+03    |
|    ue_sleep_ratio             | 0.273       |
|    ue_tx_ratio                | 0.0723      |
|    waste_share_idle           | 0.147       |
|    waste_share_partial        | 0.815       |
|    waste_share_repetition     | 0.0379      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -32.5       |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 61          |
|    time_elapsed               | 209         |
|    total_timesteps            | 218624      |
| train/                        |             |
|    approx_kl                  | 0.008334304 |
|    clip_fraction              | 0.118       |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.02       |
|    explained_variance         | 0.769       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.00453    |
|    n_updates                  | 300         |
|    policy_gradient_loss       | -0.00801    |
|    value_loss                 | 0.0471      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0719      |
|    cg_occasions_idle          | 31.2        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 31.2        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 431         |
|    cg_occasions_used          | 400         |
|    cg_prbs_utilized           | 1.82e+03    |
|    cg_prbs_wasted_idle        | 359         |
|    cg_prbs_wasted_partial     | 3.12e+03    |
|    cg_prbs_wasted_rep         | 84          |
|    deadline_violation_rate    | 0.014       |
|    delivered_bytes            | 4.56e+05    |
|    dg_fallback_ratio          | 0.89        |
|    dg_prbs_allocated          | 1.48e+04    |
|    effective_bits_per_prb     | 181         |
|    gnb_cell_drx_sleep_ratio   | 0.0212      |
|    gnb_cell_dtx_sleep_ratio   | 0.544       |
|    gnb_energy_mj              | 1.23e+05    |
|    gnb_energy_mj_per_mb       | 2.71e+05    |
|    goodput_mbps               | 3.65        |
|    harq_nack_rate             | 0.0657      |
|    latency_mean_ms            | 2.51        |
|    latency_p50_ms             | 2.25        |
|    latency_p95_ms             | 7           |
|    latency_p999_ms            | 17.5        |
|    latency_p99_ms             | 12.3        |
|    mac_overhead_ratio         | 0.198       |
|    packet_drop_rate           | 0.00904     |
|    packets_delivered          | 1.01e+03    |
|    packets_dropped            | 9.25        |
|    pdcch_dci_count            | 762         |
|    pdcch_dci_per_sec          | 762         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.3         |
|    prb_waste_ratio            | 0.7         |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.38e+03    |
|    total_energy_mj_per_packet | 123         |
|    ue_energy_mj               | 779         |
|    ue_energy_mj_per_mb        | 1.71e+03    |
|    ue_sleep_ratio             | 0.267       |
|    ue_tx_ratio                | 0.0751      |
|    waste_share_idle           | 0.0997      |
|    waste_share_partial        | 0.877       |
|    waste_share_repetition     | 0.0231      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -32.3       |
| time/                         |             |
|    fps                        | 1044        |
|    iterations                 | 62          |
|    time_elapsed               | 212         |
|    total_timesteps            | 222208      |
| train/                        |             |
|    approx_kl                  | 0.009317289 |
|    clip_fraction              | 0.0954      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.04       |
|    explained_variance         | 0.778       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0112     |
|    n_updates                  | 305         |
|    policy_gradient_loss       | -0.00795    |
|    value_loss                 | 0.0492      |
| kpi/                          |             |
|    cg_idle_ratio              | 0.0469      |
|    cg_occasions_idle          | 19.8        |
|    cg_occasions_padding_bsr   | 0           |
|    cg_occasions_skipped       | 19.8        |
|    cg_occasions_suppressed    | 0           |
|    cg_occasions_total         | 416         |
|    cg_occasions_used          | 396         |
|    cg_prbs_utilized           | 1.86e+03    |
|    cg_prbs_wasted_idle        | 302         |
|    cg_prbs_wasted_partial     | 3.13e+03    |
|    cg_prbs_wasted_rep         | 133         |
|    deadline_violation_rate    | 0.0188      |
|    delivered_bytes            | 4.07e+05    |
|    dg_fallback_ratio          | 0.877       |
|    dg_prbs_allocated          | 1.13e+04    |
|    effective_bits_per_prb     | 195         |
|    gnb_cell_drx_sleep_ratio   | 0.0251      |
|    gnb_cell_dtx_sleep_ratio   | 0.57        |
|    gnb_energy_mj              | 1.2e+05     |
|    gnb_energy_mj_per_mb       | 2.96e+05    |
|    goodput_mbps               | 3.25        |
|    harq_nack_rate             | 0.062       |
|    latency_mean_ms            | 2.25        |
|    latency_p50_ms             | 1.88        |
|    latency_p95_ms             | 5.77        |
|    latency_p999_ms            | 10.4        |
|    latency_p99_ms             | 8.03        |
|    mac_overhead_ratio         | 0.213       |
|    packet_drop_rate           | 0.0108      |
|    packets_delivered          | 916         |
|    packets_dropped            | 10          |
|    pdcch_dci_count            | 672         |
|    pdcch_dci_per_sec          | 672         |
|    prb_collision_ratio        | 0           |
|    prb_utilization_efficiency | 0.303       |
|    prb_waste_ratio            | 0.697       |
|    slots                      | 2e+03       |
|    total_cg_prbs_allocated    | 5.43e+03    |
|    total_energy_mj_per_packet | 132         |
|    ue_energy_mj               | 757         |
|    ue_energy_mj_per_mb        | 1.87e+03    |
|    ue_sleep_ratio             | 0.268       |
|    ue_tx_ratio                | 0.0684      |
|    waste_share_idle           | 0.08        |
|    waste_share_partial        | 0.884       |
|    waste_share_repetition     | 0.0362      |
| rollout/                      |             |
|    ep_len_mean                | 100         |
|    ep_rew_mean                | -32         |
| time/                         |             |
|    fps                        | 1043        |
|    iterations                 | 63          |
|    time_elapsed               | 216         |
|    total_timesteps            | 225792      |
| train/                        |             |
|    approx_kl                  | 0.008246568 |
|    clip_fraction              | 0.0667      |
|    clip_range                 | 0.2         |
|    entropy_loss               | -7.01       |
|    explained_variance         | 0.802       |
|    learning_rate              | 0.0003      |
|    loss                       | -0.0204     |
|    n_updates                  | 310         |
|    policy_gradient_loss       | -0.00545    |
|    value_loss                 | 0.0279      |
| kpi/                          |            |
|    cg_idle_ratio              | 0.0435     |
|    cg_occasions_idle          | 18.2       |
|    cg_occasions_padding_bsr   | 0          |
|    cg_occasions_skipped       | 18.2       |
|    cg_occasions_suppressed    | 0          |
|    cg_occasions_total         | 417        |
|    cg_occasions_used          | 399        |
|    cg_prbs_utilized           | 1.89e+03   |
|    cg_prbs_wasted_idle        | 254        |
|    cg_prbs_wasted_partial     | 3.11e+03   |
|    cg_prbs_wasted_rep         | 123        |
|    deadline_violation_rate    | 0.0124     |
|    delivered_bytes            | 4.27e+05   |
|    dg_fallback_ratio          | 0.882      |
|    dg_prbs_allocated          | 1.3e+04    |
|    effective_bits_per_prb     | 186        |
|    gnb_cell_drx_sleep_ratio   | 0.0226     |
|    gnb_cell_dtx_sleep_ratio   | 0.545      |
|    gnb_energy_mj              | 1.23e+05   |
|    gnb_energy_mj_per_mb       | 2.89e+05   |
|    goodput_mbps               | 3.42       |
|    harq_nack_rate             | 0.0634     |
|    latency_mean_ms            | 2.48       |
|    latency_p50_ms             | 2.25       |
|    latency_p95_ms             | 6.88       |
|    latency_p999_ms            | 13.5       |
|    latency_p99_ms             | 10.9       |
|    mac_overhead_ratio         | 0.2        |
|    packet_drop_rate           | 0.00727    |
|    packets_delivered          | 966        |
|    packets_dropped            | 7          |
|    pdcch_dci_count            | 718        |
|    pdcch_dci_per_sec          | 718        |
|    prb_collision_ratio        | 0          |
|    prb_utilization_efficiency | 0.309      |
|    prb_waste_ratio            | 0.691      |
|    slots                      | 2e+03      |
|    total_cg_prbs_allocated    | 5.37e+03   |
|    total_energy_mj_per_packet | 128        |
|    ue_energy_mj               | 775        |
|    ue_energy_mj_per_mb        | 1.82e+03   |
|    ue_sleep_ratio             | 0.256      |
|    ue_tx_ratio                | 0.0721     |
|    waste_share_idle           | 0.0735     |
|    waste_share_partial        | 0.892      |
|    waste_share_repetition     | 0.0348     |
| rollout/                      |            |
|    ep_len_mean                | 100        |
|    ep_rew_mean                | -31.9      |
| time/                         |            |
|    fps                        | 1044       |
|    iterations                 | 64         |
|    time_elapsed               | 219        |
|    total_timesteps            | 229376     |
| train/                        |            |
|    approx_kl                  | 0.00964938 |
|    clip_fraction              | 0.104      |
|    clip_range                 | 0.2        |
|    entropy_loss               | -7         |
|    explained_variance         | 0.819      |
|    learning_rate              | 0.0003     |
|    loss                       | -0.0224    |
|    n_updates                  | 315        |
|    policy_gradient_loss       | -0.00917   |
|    value_loss                 | 0.0274     |
| Policy | Reward | CG idle % | PRB util % | Collis. % | P99 ms | Viol. % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PriorityDGOnly | -52.9 | 0.0 | 0.0 | 0.0 | 8.03 | 2.2 | 0.0 | 0.0 | 0.0 | 1993 | 420 |
| StaticMultiUECG | -72.4 | 67.3 | 16.6 | 0.0 | 10.06 | 1.1 | 0.0 | 0.0 | 0.0 | 2203 | 429 |
| StaticMultiUECG+DRX | -62.4 | 64.3 | 18.5 | 0.0 | 12.20 | 0.9 | 39.0 | 68.3 | 27.9 | 1844 | 242 |
| TrafficAwareMultiUE | -66.1 | 60.8 | 26.0 | 0.0 | 9.25 | 2.3 | 35.2 | 0.5 | 0.5 | 1694 | 424 |
| PPO-MultiUE-CG-DRX | -27.9 | 0.4 | 28.4 | 0.0 | 8.80 | 1.0 | 19.7 | 60.5 | 0.0 | 1783 | 270 |

### 15.5 Traffic Predictor (GRU)

| Traffic | Brier score | Constant-rate forecast | Skill |
| :--- | ---: | ---: | ---: |
| XR | 0.0276 | 0.0291 | 0.049 |
| IIOT | 0.0010 | 0.0908 | 0.989 |
| MMPP | 0.0744 | 0.0787 | 0.054 |

---

## 16. Testing

```bash
python -m pytest
```

| File | Covers |
| :--- | :--- |
| `test_drx_timers.py` | C-DRX timers, sleep states, cell pattern |
| `test_cg_waste.py` | TBS, idle/padding/repetition waste, collisions, DG fallback, Cell DTX and Cell DRX |
| `test_env_step.py` | Gymnasium API, seeding, traffic models, baselines, configuration |
| `test_pipeline.py` | Predictor, PPO training, command-line scripts, figures |

---

## 17. Glossary

| Term | Meaning | Term | Meaning |
| :--- | :--- | :--- | :--- |
| BLER | Block Error Rate | MCS | Modulation and Coding Scheme |
| BSR | Buffer Status Report | MMPP | Markov-Modulated Poisson Process |
| CG / DG | Configured / Dynamic Grant | PDB | Packet Delay Budget |
| C-DRX | Connected-mode Discontinuous Reception | PRB | Physical Resource Block |
| DCI | Downlink Control Information | PUSCH | Physical Uplink Shared Channel |
| DTX | Discontinuous Transmission | SR | Scheduling Request |
| HARQ | Hybrid Automatic Repeat Request | TBS | Transport Block Size |

---

## 18. References

* **3GPP TS 38.214:** physical layer procedures for data (MCS table, TBS)
* **3GPP TS 38.321:** MAC protocol (Configured Grant, DRX, SR, BSR)
* **3GPP TR 38.838:** XR evaluations for NR (basis of the XR traffic model)
* **3GPP TS 22.104:** cyber-physical control applications (basis of the IIoT traffic model)

---

## 19. Author & License

**Author:** Rajib Dash

Released under the [MIT License](LICENSE).
