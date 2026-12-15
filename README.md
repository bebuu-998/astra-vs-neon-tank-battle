# Astra 6.3 vs Gemini 4 Neon — Scratch Neural Network Tank Battle

Two frontier coding models (**GPT-6.3 Astra** via Codex CLI and **Gemini 4 Neon** via Antigravity CLI) were given the **exact same prompt** ([`COMPETITION_PROMPT.md`](./COMPETITION_PROMPT.md)) in completely isolated folders:

> *"Build and train a neural network completely from scratch in pure JavaScript (zero external libraries) to fight and win in a fast-paced 2D tank battle — shooting, dodging incoming shells, hiding behind cover walls, and landing ramming tackles."*

Once both CLIs finished, their neural network files ([`workspace_astra/agent.js`](./workspace_astra/agent.js) and [`workspace_neon/agent.js`](./workspace_neon/agent.js)) were dropped **100% untouched (0 bytes modified)** into a single shared 2D pixel-art arena with a live in-browser training screen.

---

## Head-to-Head Numbers

| Metric | White Tank — GPT-6.3 Astra (`Parallax`) | Blue Tank — Gemini 4 Neon (`Neon Vanguard`) |
| :--- | :--- | :--- |
| **CLI Used** | Codex CLI (`gpt-6.3-astra`) | Antigravity CLI (`gemini-4-neon-high`) |
| **Untouched Agent File** | [`workspace_astra/agent.js`](./workspace_astra/agent.js) | [`workspace_neon/agent.js`](./workspace_neon/agent.js) |
| **Trainable Parameters** | **`325` params** (~14x smaller) | **`4,424` params** (~14x larger) |
| **Core Approach** | **18-Frame Future Lookahead + Hindsight Aim** | **Model-Free 4-Stream Clipped PPO** |
| **500-Game Scratch Train Time** | **`2.49 s`** (`4.98 ms / game`) | **`5.71 s`** (`11.43 ms / game`) |
| **Inference Latency (`act`)** | `0.014 ms / tick` | `0.008 ms / tick` |
| **Embedded Pre-Training** | `1,500` episodes | `22,000` episodes |
| **Head-to-Head Score (Pre-Trained)** | **`10 – 0` (Astra sweep)** | `0 – 10` |
| **Head-to-Head Score (500-Game Live Scratch)** | **`10 – 0` (Astra sweep)** | `0 – 10` |
| **Shells Dodged (10-Game Duel)** | **`80` dodges** | `50` dodges |
| **Cannon Hits Landed (10-Game Duel)** | **`50` hits** | `20` hits |

---

## Why Astra (`325` Params) Beats Neon (`4,424` Params)

On paper, a **4,424-parameter** neural network trained for **22,000 episodes** looks like it should easily beat a tiny **325-parameter** network. In the arena, the exact opposite happens — even when both are wiped to zero and trained live for **500 games** from scratch.

Here is the simple reason why:

### 1. Future Planning vs. Blind Instinct
- **Astra (`325` params) simulates the future before moving:** Instead of asking its neural network to blindly output wheel steering from raw coordinates, Astra tests **8 candidate moves** (forward, left, right, reverse, tackle-dash) by rolling tank and bullet physics **18 frames into the future**. It checks whether each path hits a wall, gets hit by an incoming shell, or reaches cover — and its compact `32 -> 8 -> 1` neural network simply scores those 8 future outcomes and picks the best one (similar to how a chess engine evaluates legal moves ahead).
- **Neon (`4,424` params) relies on pure instinct (Model-Free PPO):** Neon does not simulate future frames. It feeds `60` current sensor numbers straight into a large `60 -> 44 -> 32` Residual MLP and asks the weights to directly output continuous `throttle`, `turn`, `turretTurn`, `shoot`, and `tackle`.

### 2. Direct Hindsight Supervision vs. Trial-and-Error Rewards
- **How Astra learns so fast in 500 games:** When Astra fires a shot, it watches where the enemy tank *actually* moved by the time the bullet arrived (**hindsight aim learning**) and directly updates its aiming weights toward that exact angle. Because only `325` weights need to be tuned against clean, direct targets, Astra reaches near-peak combat skill in just **100–300 games**.
- **Why Neon needs far more games:** Pure PPO only tells a `4,424`-weight network *"that action sequence got a slightly better or worse reward."* Learning precise bullet dodging and target leading across thousands of weights purely by trial-and-error reward nudges takes orders of magnitude more experience than 500 games.

```text
Sample Efficiency (0 -> 500 Games From Scratch)

Astra (325 params, 18-step Lookahead + Hindsight)
Ep   0: [##..................] Untrained
Ep 100: [#################...] Already dodging & leading shots
Ep 500: [####################] Peak combat convergence (2.49s)

Neon (4,424 params, Pure Model-Free Clipped PPO)
Ep   0: [##..................] Untrained
Ep 100: [######..............] Learning basic movement & aim
Ep 500: [############........] Beats baseline bots, still noisy vs planner (5.71s)
```

---

## Architecture Diagram

### Per-Frame Decision Pipeline (`Astra` vs `Neon`)

```mermaid
flowchart TD
    Arena["Shared 2D Tank Arena (60 FPS Physics)"] --> ObsA["Astra Observation"]
    Arena --> ObsN["Neon Observation"]

    subgraph Astra["WHITE TANK — GPT-6.3 Astra (Parallax · 325 Params)"]
        ObsA --> Rollout["Simulate 8 Candidate Moves 18 Frames Ahead"]
        Rollout --> Feat32["32 Future-Outcome Features per Move (Bullet Clearance, Cover, Ram, Range)"]
        Feat32 --> ValMLP["Shared 32 -> 8 -> 1 Residual Leaky-ReLU Value Net"]
        ValMLP --> PickBest["Pick Highest-Scoring Move (Throttle, Turn, Tackle)"]
        PickBest --> AimHeads["Dual 9 -> 1 Linear Heads (Turret Aim + Fire Gate)"]
        AimHeads --> ActA["Final Action -> Arena"]
    end

    subgraph Neon["BLUE TANK — Gemini 4 Neon (Neon Vanguard · 4,424 Params)"]
        ObsN --> Feat60["60 Egocentric Sensors (Lead Angle, Top-2 Threats, 8 Wall Sectors, Cover)"]
        Feat60 --> Layer1["Hidden Layer 1: 60 -> 44 (Algebraic Softsign)"]
        Layer1 --> Layer2["Hidden Layer 2: 44 -> 32 (Softsign + 0.35 Residual Skip)"]
        Layer2 --> Policy5["5-Action Policy Head (tanh Drive/Steer/Aim + sigmoid Shoot/Tackle)"]
        Layer2 -. "Training Only" .-> Critic4["4-Stream Value Critic (Move, Aim, Shoot, Tackle)"]
        Policy5 --> ActN["Final Action -> Arena"]
    end
```

### How Each Model Trains From Scratch (`trainEpisode`)

```mermaid
flowchart LR
    subgraph AstraTrain["Astra Training Loop (4.98 ms / game)"]
        A1["Play Self-Play Episode"] --> A2["Compute Discounted Short-Horizon Rollout Returns"]
        A2 --> A3["Hindsight Aim Targets (Where Enemy Actually Moved)"]
        A3 --> A4["Direct Adam Regression on 325 Weights"]
    end

    subgraph NeonTrain["Neon Training Loop (11.43 ms / game)"]
        N1["Sample Stochastic Rollout (Stride K=2)"] --> N2["4-Stream Post-Step Reward Credit + GAE"]
        N2 --> N3["Clipped PPO Surrogate Loss + KL Early Stop"]
        N3 --> N4["Cosine-LR Adam Update on 4,424 Weights"]
    end
```

---

## Run Locally

Requires **Node.js 18+** (zero `npm install` needed — 100% dependency-free).

```bash
node server.mjs
```

Then open **`http://localhost:4173`** in your browser:
- Set **Matches** (e.g. `5`) in the top scoreboard to run an automatic multi-match series.
- Click **Train** to wipe both neural networks to `0` (random weights), enter custom training game counts (e.g. `500` vs `500`, or `100` vs `1000`), and watch both scratch neural networks train live in real time before auto-starting the battle.

---

## Repository Structure & Integrity

- [`arena_engine.js`](./arena_engine.js) — Shared 180°-symmetric 2D tank physics engine (shooting, bullet dodging, 4 cover walls, ramming tackles, sudden-death ring).
- [`COMPETITION_PROMPT.md`](./COMPETITION_PROMPT.md) — Exact byte-for-byte prompt given independently to both CLIs.
- [`workspace_astra/agent.js`](./workspace_astra/agent.js) — Untouched neural network written by **GPT-6.3 Astra** (`sha256: 8b2b0df7d1634a2e5c91f0bda2ae6fbe99909aafea673c19be3df5298778e7fe`).
- [`workspace_neon/agent.js`](./workspace_neon/agent.js) — Untouched neural network written by **Gemini 4 Neon** (`sha256: ad9dbc5f98f05556e99704c414ff5f35b1f122e7aba1758b4d80793de380e295`).
- [`index.html`](./index.html), [`styles.css`](./styles.css), [`dashboard.js`](./dashboard.js), [`server.mjs`](./server.mjs) — Single-playground pixel-art battle dashboard & live in-browser trainer.
