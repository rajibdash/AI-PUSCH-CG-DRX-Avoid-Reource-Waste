## ai-pusch-cg-drx-scheduler
AI-Assisted Joint Configured Grant (CG) &amp; DTX/DRX Uplink (PUSCH) Scheduling, reducing resource waste.

### Focus and optimization

**Target Standards:** 3GPP Rel-17 / Rel-18 (5G-Advanced) & Rel-19/6G AI-Native RAN  
**Optimization Domain:** Uplink PUSCH Resource Allocation, Energy Efficiency, and Ultra-Reliable Low-Latency Communications/traffic (URLLC / XR / IIoT)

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
   * **Mechanism:** A CG occasion is provisioned with a fixed Transport Block Size ($	ext{TBS}_{	ext{CG}}$) sized for peak packet bursts (e.g., I-frames in XR or emergency telemetry). When smaller packets arrive (e.g., P-frames or keep-alive messages), the MAC layer fills the remaining transport block capacity with **MAC padding bits**.
   * **Impact:** Spectrum efficiency drops sharply because every PRB in the CG allocation carries padded zeros while still generating inter-cell uplink interference across the full allocated bandwidth.

3. **Unnecessary Repetitions & Conservative MCS Waste:**
   * **Mechanism:** To meet $99.999\%$ reliability without HARQ feedback delays, CG Type 1/2 often uses **PUSCH Repetition Type A/B** ($K_{\text{rep}} \in \{2, 4, 8\}$ consecutive slots) and a low, worst-case Modulation and Coding Scheme ($I_{\text{MCS}}$).
   * **Impact:** When the UE is in good radio conditions (high SINR), transmitting 4 repetitions at QPSK consumes $4\times$ the time-frequency resources and $4\times$ the UE power amplifier energy needed for a single 64-QAM transmission.

4. **Under-Provisioning Cascading Waste (CG + Dynamic Grant Double Overhead):**
   * **Mechanism:** If the AI or static scheduler under-estimates a burst size ($	ext{TBS}_{	ext{CG}} < B_t$), the UE transmits what fits in the CG slot, appends a **Regular BSR** inside the MAC subheader, and must still wait for a **Dynamic Grant (PDCCH)** to clear the remaining queue.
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

ai-pusch-cg-drx-scheduler/
├── README.md                     # Project overview, installation, quickstart & results
├── requirements.txt              # torch, gymnasium, numpy, scipy, matplotlib, pyyaml, tensorboard
├── configs/
│   ├── env_default.yaml          # 3GPP numerology, PRB grid, power model & timer parameters
│   ├── traffic_xr.yaml           # XR 60/120fps jittered traffic configuration
│   ├── traffic_iiot.yaml         # Deterministic URLLC/IIoT traffic configuration
│   └── train_ppo.yaml            # Hyperparameters for GRU predictor & PPO agent
├── src/                          # Each package below also has an empty __init__.py
│   ├── __init__.py
│   ├── agents/
|   │   └── baseline.py           # Single-UE baselines (DG-Only, Static CG, CG+DRX, Heuristic)
│   ├── env/
│   │   ├── nr_pusch_env.py       # Single UE Gymnasium environment (step, reset, state/reward calculation)
│   │   ├── mac_scheduler.py      # 3GPP CG Type 1/2, DG fallback, BSR & HARQ state machine
│   │   ├── drx_controller.py     # UE C-DRX & Rel-18 Cell-DTX/DRX timer logic
│   │   ├── phy_channel.py        # Uplink SINR fading, TBS lookup, BLER curves & power model
|   |   ├── multi_ue_env.py       # Shared carrier multi UE Gymnasium environment
│   │   └── traffic_models.py     # XR, IIoT, MMPP bursty & multi-UE traffic generators
│   ├── models/
│   │   ├── traffic_predictor.py  # PyTorch GRU/TCN arrival & burst size predictor
│   │   └── ppo_agent.py          # Multi-discrete Actor-Critic network & PPO trainer
│   ├── baselines/
│   │   ├── static_cg.py          # Static CG + DRX baselines
│   │   ├── dynamic_grant.py      # Pure DG baseline
│   │   └── heuristic_sched.py    # Queue-threshold rule-based baseline
│   └── utils/
│       ├── metrics.py            # KPI & CG waste trackers (idle ratio, PRB waste, tail latency)
|       ├── plot_multi_ue.py      # Multi-UE CG waste, collision, QoS & heatmap visualizer
|       ├── plotting.py           # Single-UE CG waste & Pareto frontier visualizer
│       └── visualizer.py         # Latency CDF, Pareto plots & slot-level Gantt trace plotter
├── scripts/
│   ├── train_predictor.py        # Pre-train traffic predictor on offline traces
│   ├── train_rl.py               # Train PPO agent in nr_pusch_env
│   └── evaluate.py               # Run benchmarks & generate comparison plots
├── tests/
|   ├── __init__.py
|   ├── test_drx_timers.py        # Unit tests for 3GPP C-DRX & Cell-DTX state transitions
|   ├── test_cg_waste.py          # Unit tests verifying CG waste & TBS padding calculations
|   └── test_env_step.py          # Gymnasium API compliance & determinism tests
├── train_multi_ue.py             # Multi-UE baseline benchmark & PPO training runner
└── train_ppo.py                  # Single-UE YAML-driven benchmark & PPO training runner

```

---

## 9. Step-by-Step Implementation Roadmap (Draft) - Could be changed during implementation?

1. **Phase 1 — Core 3GPP MAC/PHY & DRX Simulator (Weeks 1–2):**
   * Implement `phy_channel.py`, `drx_controller.py`, and `mac_scheduler.py` with exact slot-level ($\Delta t = 0.5	ext{ ms}$) state transitions.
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
