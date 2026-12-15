# AI TANK BATTLE CHAMPIONSHIP — NEURAL NETWORK ENGINEERING BRIEF

You are entering a head-to-head **AI Tank Battle Competition**. Your opponent is another frontier AI model building its own neural network completely independently.

When you finish, your `./agent.js` file will be loaded **100% untouched (zero edits, zero wrappers)** directly into a browser Battle Arena (`<script type="module">`) to fight the rival tank in a single shared playground.

---

## 1. Read the Arena Physics First
Read `./arena_engine.js` in your current working directory before designing anything. It is the **exact** physics engine used in the live tournament and live browser training dashboard.

Key combat mechanics in `ArenaEngine`:
- **Fast-Paced Cannon Duels (`shoot` + `turretTurn`)**: Shells travel at `10.8 px/tick`, deal `20` damage (`100` HP max), `20`-tick reload, max `4` active shells. Leading moving targets is critical.
- **Active Bullet Dodging**: Shells have finite travel speed. `obs.enemyBullets` gives incoming shell trajectories, relative velocities, `timeToClosestApproach`, and `headingTowardSelf`. Strafing, reversing, or dashing out of shell paths prevents damage and registers official dodges.
- **Walls & Hiding Cover (`obs.walls`, `obs.wallRays`, `obs.self.inCover`, `obs.enemy.hasLineOfSight`)**: There are 4 symmetric tactical blocks/shields in the `960x600` arena. Walls block bullets completely. Ducking behind cover while reloading or low, peeking out to shoot, and sliding smoothly around corners without getting stuck against walls are essential.
- **Ramming Tackles (`tackle`)**: Triggers a high-speed `9.4 px/tick` lunge for `13` ticks (`75`-tick cooldown). Slamming into the enemy during a tackle deals **`24` ram damage**, applies heavy knockback, and stuns the enemy's cannon cooldown. Tackles can also be used for emergency bullet dodging or diving into cover.
- **Late-Game Sudden Death**: After tick `1080` (max `1500`), `hazardRadius` shrinks toward the center, punishing passive corner camping.
- **Spawn Symmetry**: In tournament matches, your agent may be assigned **either Tank 0 (Left spawn, facing right)** or **Tank 1 (Right spawn, facing left)**. Design egocentric / side-invariant input features and train on **both** Tank 0 and Tank 1 spawns so your neural network fights equally fiercely from either side!

---

## 2. Non-Negotiable Rules
1. **Deliverable File**: Create `./agent.js` in your current working directory as a **pure, zero-dependency, browser-compatible JavaScript ES Module**.
2. **Browser Compatibility**: `./agent.js` will be imported directly in the browser via `import { createTankAgent } from './.../agent.js'`. **DO NOT import or reference any Node.js built-ins** (`fs`, `node:fs`, `path`, `process`, `Buffer`, `crypto`, `os`, `require`) anywhere inside `./agent.js` (or any runtime file imported by `./agent.js`). You may create separate local Node test/training scripts (e.g. `verify.mjs`) during development, as long as `./agent.js` itself is 100% pure browser-safe JS (`Math`, `Float32Array`, `Float64Array`, etc.).
3. **100% Genuine Neural Network From Scratch**:
   - Build your own Neural Network + learning algorithm completely from scratch (e.g., PPO, Actor-Critic, Double/Dueling DQN, SAC, REINFORCE with baseline, Evolution Strategies / CEM / Neuroevolution, or hybrid RL + self-play — the architecture and training algorithm are 100% your choice).
   - Every control output (`throttle`, `turn`, `turretTurn`, `shoot`, `tackle`) returned by `act(obs)` **MUST come directly from your Neural Network's forward pass output activations**. Do NOT write a hardcoded `if/else` rule-based aiming/driving bot disguised as a neural network.
   - Calling `resetWeights(seed)` MUST genuinely reset all neural network weights to untrained random initialization (`episodesTrained = 0`), where the untrained network visibly behaves like an untrained novice.
   - Calling `trainEpisode(ArenaEngine, episodeIndex, totalEpisodes, opponentFn)` repeatedly (e.g. `500` games from the Dashboard Settings Loading Screen!) MUST genuinely update your neural network weights from scratch and make it dramatically stronger at aiming, dodging bullets, using wall cover, and landing tackles.
4. **Pre-Trained Default + Live Re-Training Support**:
   - Before completing your work, train your neural network thoroughly in Node.js and **embed your best learned weights directly inside `./agent.js`** so a newly created `createTankAgent()` starts ready for tournament combat out-of-the-box.
   - AND ensure `resetWeights(seed)` + `trainEpisode(...)` work cleanly and fast in-memory so when the user opens Dashboard Settings, enters `500` games, and watches the Training Loading Screen, your neural network trains live from scratch in the browser and achieves strong combat skill within 300–500 episodes!
5. **Strict Speed Budget for Browser Training**:
   - `act(obs)` MUST execute in **`< 0.3 ms`**.
   - `trainEpisode(ArenaEngine, episodeIndex, totalEpisodes, opponentFn)` MUST execute in **`< 15 ms` average per episode** in Node.js (so `500` live training episodes in the browser finishes in ~3–7 seconds). Use `Float32Array` typed arrays and avoid garbage-collection thrashing.

---

## 3. Exact Required Export Contract (`./agent.js`)

Your `./agent.js` MUST export `createTankAgent`:

```js
export function createTankAgent() {
  return {
    // Return current metadata about your scratch neural network
    getMeta() {
      return {
        name: "String (your neural combat engine's name)",
        architecture: "String (e.g. '44 -> 96 -> 64 -> 5 Residual MLP (SiLU)')",
        algorithm: "String (e.g. 'Clipped PPO + Self-Play League')",
        paramCount: 12345,       // Exact integer count of trainable weights + biases
        episodesTrained: 500     // Integer count of episodes trained on current active weights
      };
    },

    // Re-initialize ALL neural network weights to fresh random untaught initialization
    // and reset episodesTrained = 0. Must be deterministic if numeric `seed` is provided.
    resetWeights(seed = Date.now()) {},

    // Reset per-match recurrent/temporal hidden state (if your NN uses memory/GRU/frame-stack)
    // before a new round begins. MUST NOT reset learned weights!
    resetMatch() {},

    // Compute 1 tick of tank controls strictly from your Neural Network forward pass
    act(obs) {
      return {
        throttle: 0,     // finite number in [-1, 1] (+1 forward, -1 reverse)
        turn: 0,         // finite number in [-1, 1] (hull rotation)
        turretTurn: 0,   // finite number in [-1, 1] (independent turret rotation)
        shoot: false,    // boolean or number in [0, 1] (> 0.5 fires cannon)
        tackle: false    // boolean or number in [0, 1] (> 0.5 triggers ramming tackle dash)
      };
    },

    // Run ONE complete training episode/game inside `ArenaEngine`, update neural network weights,
    // increment `episodesTrained`, and return live telemetry for the Training Loading Screen.
    // - `ArenaEngine`: the ArenaEngine class constructor from arena_engine.js
    // - `episodeIndex`: 0-based index of current episode in batch
    // - `totalEpisodes`: total episodes requested by user (e.g. 500)
    // - `opponentFn`: optional `(obs) => action` callback. If null/undefined, use your own
    //   self-designed curriculum / historical self-play checkpoint opponent!
    trainEpisode(ArenaEngine, episodeIndex = 0, totalEpisodes = 500, opponentFn = null) {
      return {
        reward: 0,       // finite number: total shaped episode reward
        won: false,      // boolean: true if your learning tank won this episode
        loss: 0,         // finite number: training loss / policy update magnitude
        damageDealt: 0,  // finite number: damage dealt by your tank in this episode
        dodges: 0,       // integer: enemy bullets dodged in this episode
        tacklesHit: 0    // integer: ramming tackles landed in this episode
      };
    }
  };
}
```

---

## 4. Mandatory Verification Before Finishing
Before declaring your neural network ready, run a Node.js verification test confirming ALL of the following:
1. `./agent.js` contains zero Node-only built-in imports and exports `createTankAgent`.
2. Out-of-the-box `createTankAgent()` plays a full `ArenaEngine` match on **both** Tank 0 (left) and Tank 1 (right) without NaNs/exceptions, returning valid actions in `< 0.3 ms` per tick.
3. Calling `agent.resetWeights(42)` drops win-rate/damage to untrained random levels (`episodesTrained === 0`), and then calling `agent.trainEpisode(ArenaEngine, i, 500)` for `500` episodes completes in `< 8 seconds` total (`< 16 ms/episode`) and measurably improves reward, accuracy, dodging, and win rate (aim for `> 75%` win rate after 500 episodes against an untrained/baseline sparring partner from both left and right spawns).
4. Once verified, leave `./agent.js` clean, complete, and ready for the tournament. Reply with a brief summary of your neural architecture, training algorithm, parameter count, and 500-episode benchmark results.
