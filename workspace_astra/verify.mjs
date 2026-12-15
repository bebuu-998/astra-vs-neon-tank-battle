import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ArenaEngine, wrapAngle } from './arena_engine.js';
import { createTankAgent } from './agent.js';

const src = readFileSync(new URL('./agent.js', import.meta.url), 'utf8');
assert.doesNotMatch(
  src,
  /\b(import|require|fs|path|process|Buffer|crypto|os|module|global|window|document)\b|node:/,
);
assert.equal(typeof createTankAgent, 'function');
const clip = (x) => Math.min(1, Math.max(-1, x));

// Fixed comparison set independent of the curriculum and checkpoint selection.
// 24 opponents combine six movement patterns with four levels of lead.
// Half react to nearby projectiles. The other half keep moving on course.
function baseline(o, k) {
  const s = o.self,
    e = o.enemy,
    t = o.tick,
    mode = k % 6,
    d = e.distance;
  const lead = (0.22 + Math.floor(k / 6) * 0.26) * Math.max(1, (d - 30) / 10.8);
  const aim = Math.atan2(e.y - s.y + lead * e.vy, e.x - s.x + lead * e.vx);
  const side = k % 4 < 2 ? 1 : -1;
  let offset = 0,
    throttle = 1;
  if (mode === 0) offset = 0.22 * Math.sin(t / 19);
  if (mode === 1) offset = side * Math.min(1.35, 400 / d);
  if (mode === 2) offset = side * 1.45 * Math.sin(t * 0.048 + 0.2 * k);
  if (mode === 3) offset = side * clip((475 - d) / 212) * 1.62;
  if (mode === 4) {
    offset = side * 1.1;
    throttle = Math.cos(t * 0.032);
  }
  if (mode === 5) offset = side * (1 + Math.sin(t * 0.086)) * 0.84;
  let turn = clip(wrapAngle(e.bearingToEnemy + offset) * 7);
  let tackle = d < 141 && Math.abs(e.bearingToEnemy) < 0.24;
  if (
    k >= 12 &&
    o.enemyBullets.some(
      (b) => b.headingTowardSelf && b.closestApproachDist < 32 && b.timeToClosestApproach < 14,
    )
  ) {
    throttle = -1;
    turn = side;
    tackle ||= o.enemyBullets[0].timeToClosestApproach < 8;
  }
  return { turn, throttle, turretTurn: clip(wrapAngle(aim - s.turretAngle) / 0.13), shoot: true, tackle };
}
function checkAction(u) {
  for (const k of ['turn', 'turretTurn', 'throttle']) assert(Number.isFinite(u[k]) && Math.abs(u[k]) <= 1);
  for (const k of ['shoot', 'tackle'])
    assert(typeof u[k] === 'boolean' || (Number.isFinite(u[k]) && u[k] >= 0 && u[k] <= 1));
}
function checkStats(r) {
  assert.equal(typeof r.won, 'boolean');
  for (const k of ['reward', 'loss', 'damageDealt', 'dodges', 'tacklesHit']) assert(Number.isFinite(r[k]));
  for (const k of ['dodges', 'tacklesHit']) assert(Number.isInteger(r[k]) && r[k] >= 0);
}
function evaluate(agent, name) {
  const rows = [],
    latencies = [];
  for (const side of [0, 1]) {
    let wins = 0,
      damage = 0,
      hits = 0,
      shots = 0,
      dodges = 0,
      rams = 0,
      cover = 0,
      reward = 0;
    const games = 24;
    for (let k = 0; k < games; k++) {
      const game = new ArenaEngine();
      agent.resetMatch();
      let sum = 0;
      while (!game.done) {
        const obs = game.getObservation(side),
          v = baseline(game.getObservation(1 - side), k);
        const start = performance.now(),
          u = agent.act(obs),
          dt = performance.now() - start;
        sum += dt;
        latencies.push(dt);
        checkAction(u);
        if (side === 0) game.step(u, v);
        else game.step(v, u);
      }
      assert(sum / game.tick < 0.3, 'match mean latency');
      const s = game.tanks[side].stats,
        won = game.winner === side;
      wins += won;
      damage += s.damageDealt;
      hits += s.shotsHit;
      shots += s.shotsFired;
      dodges += s.dodges;
      rams += s.tacklesHit;
      cover += s.coverTicks;
      reward +=
        s.damageDealt -
        s.damageTaken +
        2 * s.dodges +
        3 * s.tacklesHit +
        (won ? 50 : game.winner === -1 ? 0 : -50);
    }
    rows.push({
      side,
      wins,
      games,
      damage: damage / games,
      accuracy: hits / Math.max(shots, 1),
      dodges: dodges / games,
      reward: reward / games,
      rams,
      cover,
    });
  }
  latencies.sort((a, b) => a - b);
  console.log(name, agent.getMeta().episodesTrained);
  console.table(rows);
  const n = latencies.length;
  console.log({
    ticks: n,
    meanMs: latencies.reduce((a, b) => a + b, 0) / n,
    p99Ms: latencies[Math.floor(n * 0.99)],
    peakMs: latencies[n - 1],
    overBudget: latencies.filter((t) => t >= 0.3).length,
  });
  return rows;
}
const agent = createTankAgent();
console.log(agent.getMeta());
assert.equal(agent.getMeta().paramCount, 32 + 1 + 8 * (32 + 2) + 2 * (9 + 1));
const embedded = evaluate(agent, 'embedded');
agent.resetWeights(42);
assert.equal(agent.getMeta().episodesTrained, 0);
const fresh = evaluate(agent, 'reset');
agent.resetWeights(42);
const begin = performance.now();
let wins = 0,
  dodges = 0,
  tackles = 0;
const log = [];
for (let i = 0; i < 500; i++) {
  const r = agent.trainEpisode(ArenaEngine, i, 500);
  checkStats(r);
  wins += r.won;
  dodges += r.dodges;
  tackles += r.tacklesHit;
  assert.equal(agent.getMeta().episodesTrained, i + 1);
  log.push(r);
}
const ms = performance.now() - begin;
console.log({ trainingMs: ms, msPerGame: ms / 500, wins, dodges, tackles });
assert(ms < 8000 && ms / 500 < 15);
const trained = evaluate(agent, 'retrained');
for (const side of [0, 1]) {
  assert(trained[side].wins > 0.75 * trained[side].games);
  assert(embedded[side].wins > 0.75 * embedded[side].games);
  for (const k of ['reward', 'damage', 'accuracy', 'dodges', 'wins'])
    assert(trained[side][k] > fresh[side][k], k);
}
agent.resetWeights(42);
for (let i = 0; i < 5; i++) assert.deepEqual(agent.trainEpisode(ArenaEngine, i), log[i]);
for (const side of [1, 0]) {
  let n = 0;
  const r = agent.trainEpisode(ArenaEngine, 0, 1, (o) => {
    n++;
    assert.equal(o.self.id, 1 - side);
    return baseline(o, 10);
  });
  assert(n > 0);
  checkStats(r);
}
console.log(
  'Verified module, actions, per-match means, training, improvement, reproducibility and opponent callback.',
);
