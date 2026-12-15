// Mandatory Final Verification Suite for ./agent.js
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import { ArenaEngine, wrapAngle } from './arena_engine.js';
import { createTankAgent } from './agent.js';

let passed = 0;
let failed = 0;
function assert(cond, msg) {
  if (cond) {
    console.log('  [PASS]', msg);
    passed++;
  } else {
    console.error('  [FAIL]', msg);
    failed++;
  }
}

console.log('=== 1. Browser Compatibility & Static Inspection ===');
const src = fs.readFileSync('./agent.js', 'utf8');
const forbidden = /\b(require\s*\(|from\s+['"]node:|from\s+['"](fs|path|os|crypto|child_process|http|https|net|stream|util|perf_hooks)['"]|process\.|Buffer\.|__dirname|__filename)\b/;
assert(!forbidden.test(src), 'Zero Node.js built-ins or Node globals in ./agent.js');
assert(typeof createTankAgent === 'function', 'Exports createTankAgent function');
assert(src.includes('export function createTankAgent'), 'Named ES module export createTankAgent present');

console.log('\n=== 2. Out-of-the-Box Pre-Trained Agent Contract, Speed & Spawn Symmetry ===');
const pretrained = createTankAgent();
const meta0 = pretrained.getMeta();
console.log('  Pre-trained Meta:', meta0);
assert(typeof meta0.name === 'string' && meta0.name.length > 0, 'meta.name valid');
assert(typeof meta0.architecture === 'string' && meta0.architecture.length > 0, 'meta.architecture valid');
assert(typeof meta0.algorithm === 'string' && meta0.algorithm.length > 0, 'meta.algorithm valid');
assert(Number.isInteger(meta0.paramCount) && meta0.paramCount === 4424, `meta.paramCount exact integer (${meta0.paramCount})`);
assert(Number.isInteger(meta0.episodesTrained) && meta0.episodesTrained >= 1000, `meta.episodesTrained pre-trained (${meta0.episodesTrained})`);

// Helper baseline sparring bot
function makeBaseline(seed) {
  let s = seed >>> 0, dir = 1, t = 0;
  const r = () => { s = (s + 0x6d2b79f5) >>> 0; let x = Math.imul(s ^ (s >>> 15), 1 | s); x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x; return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
  return (obs) => {
    t++; if (t % 50 === 0 && r() < 0.5) dir = -dir;
    const e = obs.enemy, self = obs.self;
    const tl = Math.min(45, Math.max(0, (e.distance - 27) / 10.8));
    const err = wrapAngle(Math.atan2(e.y + e.vy * tl * 0.7 - self.y, e.x + e.vx * tl * 0.7 - self.x) - self.turretAngle);
    let th = 0.75, tu = Math.max(-1, Math.min(1, wrapAngle(e.bearingToEnemy + 0.9 * dir) * 2.2));
    if (obs.wallRays[0] < 0.16) { th = -0.7; tu = obs.wallRays[2] > obs.wallRays[14] ? 1 : -1; }
    return { throttle: th, turn: tu, turretTurn: Math.max(-1, Math.min(1, err / 0.13)), shoot: e.hasLineOfSight && Math.abs(err) < 0.16, tackle: e.distance < 130 && e.hasLineOfSight && Math.abs(e.bearingToEnemy) < 0.3 };
  };
}

function makeStrong(seed) {
  let s = seed >>> 0, dir = 1, t = 0;
  const r = () => { s = (s + 0x6d2b79f5) >>> 0; let x = Math.imul(s ^ (s >>> 15), 1 | s); x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x; return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
  return (obs) => {
    t++; if (t % 42 === 0 && r() < 0.5) dir = -dir;
    const e = obs.enemy, self = obs.self;
    const tl = Math.min(50, Math.max(0, (e.distance - 27) / 10.8));
    const err = wrapAngle(Math.atan2(e.y + e.vy * tl - self.y, e.x + e.vx * tl - self.x) - self.turretAngle);
    let th = 0.85, tu = Math.max(-1, Math.min(1, wrapAngle(e.bearingToEnemy + 1.15 * dir) * 2.5)), tkl = false;
    for (const b of obs.enemyBullets) {
      if (b.headingTowardSelf && b.timeToClosestApproach < 22) {
        const perp = Math.atan2(b.vy, b.vx) + Math.PI * 0.5 * dir;
        const de = wrapAngle(perp - self.hullAngle);
        tu = Math.max(-1, Math.min(1, de * 3));
        th = Math.abs(de) > Math.PI * 0.5 ? -1 : 1;
        if (b.timeToClosestApproach < 9 && b.closestApproachDist < 22) tkl = true;
        break;
      }
    }
    if (obs.wallRays[0] < 0.14) { th = -0.8; tu = obs.wallRays[2] > obs.wallRays[14] ? 1 : -1; }
    if (!tkl && e.distance < 155 && e.hasLineOfSight && Math.abs(e.bearingToEnemy) < 0.28) tkl = true;
    return { throttle: th, turn: tu, turretTurn: Math.max(-1, Math.min(1, err / 0.13)), shoot: e.hasLineOfSight && Math.abs(err) < 0.11, tackle: tkl };
  };
}

function validateAction(a) {
  return (
    a &&
    Number.isFinite(a.throttle) && a.throttle >= -1 && a.throttle <= 1 &&
    Number.isFinite(a.turn) && a.turn >= -1 && a.turn <= 1 &&
    Number.isFinite(a.turretTurn) && a.turretTurn >= -1 && a.turretTurn <= 1 &&
    (typeof a.shoot === 'boolean' || (Number.isFinite(a.shoot) && a.shoot >= 0 && a.shoot <= 1)) &&
    (typeof a.tackle === 'boolean' || (Number.isFinite(a.tackle) && a.tackle >= 0 && a.tackle <= 1))
  );
}

// Play full matches on BOTH Tank 0 and Tank 1 + check all action outputs finite/valid
let allValid = true;
let wLBase = 0, wRBase = 0, wLStrong = 0, wRStrong = 0, dmgBase = 0, dodgBase = 0, tklStrong = 0, dodgStrong = 0;
for (let g = 0; g < 40; g++) {
  const side = g % 2;
  const eng = new ArenaEngine({ seed: 5000 + g * 13 });
  const opp = makeBaseline(8000 + g * 29);
  pretrained.resetMatch();
  while (!eng.done) {
    const aSelf = pretrained.act(eng.getObservation(side));
    if (!validateAction(aSelf)) allValid = false;
    const aOpp = opp(eng.getObservation(1 - side));
    if (side === 0) eng.step(aSelf, aOpp); else eng.step(aOpp, aSelf);
  }
  if (eng.winner === side) { if (side === 0) wLBase++; else wRBase++; }
  dmgBase += eng.tanks[side].stats.damageDealt;
  dodgBase += eng.tanks[side].stats.dodges;
}
for (let g = 0; g < 40; g++) {
  const side = g % 2;
  const eng = new ArenaEngine({ seed: 6000 + g * 17 });
  const opp = makeStrong(9000 + g * 31);
  pretrained.resetMatch();
  while (!eng.done) {
    const aSelf = pretrained.act(eng.getObservation(side));
    if (!validateAction(aSelf)) allValid = false;
    const aOpp = opp(eng.getObservation(1 - side));
    if (side === 0) eng.step(aSelf, aOpp); else eng.step(aOpp, aSelf);
  }
  if (eng.winner === side) { if (side === 0) wLStrong++; else wRStrong++; }
  dodgStrong += eng.tanks[side].stats.dodges;
  tklStrong += eng.tanks[side].stats.tacklesHit;
}
assert(allValid, 'All act(obs) outputs valid and finite across 80 full Tank 0 & Tank 1 matches');
assert((wLBase + wRBase) / 40 >= 0.90, `Pre-trained vs baseline: ${((wLBase + wRBase) * 2.5).toFixed(1)}% (L:${wLBase * 5}% R:${wRBase * 5}%, avgDmg=${(dmgBase / 40).toFixed(1)}, avgDodg=${(dodgBase / 40).toFixed(1)})`);
assert((wLStrong + wRStrong) / 40 >= 0.80, `Pre-trained vs strong: ${((wLStrong + wRStrong) * 2.5).toFixed(1)}% (L:${wLStrong * 5}% R:${wRStrong * 5}%, avgDodg=${(dodgStrong / 40).toFixed(1)}, avgTkl=${(tklStrong / 40).toFixed(2)})`);

// Check exact 180-deg spawn symmetry on tick 0
const symEng = new ArenaEngine({ seed: 1 });
const aSym0 = createTankAgent();
const aSym1 = createTankAgent();
aSym0.resetMatch();
aSym1.resetMatch();
const act0 = aSym0.act(symEng.getObservation(0));
const act1 = aSym1.act(symEng.getObservation(1));
const symDiff = Math.abs(act0.throttle - act1.throttle) + Math.abs(act0.turn - act1.turn) + Math.abs(act0.turretTurn - act1.turretTurn);
assert(symDiff < 1e-5 && act0.shoot === act1.shoot && act0.tackle === act1.tackle, `Exact Tank 0 / Tank 1 rotational spawn symmetry (diff=${symDiff.toExponential(2)})`);

// Benchmark act(obs) speed
const benchEng = new ArenaEngine({ seed: 99 });
const benchObs = benchEng.getObservation(0);
for (let i = 0; i < 1000; i++) pretrained.act(benchObs);
const tAct0 = performance.now();
for (let i = 0; i < 10000; i++) pretrained.act(benchObs);
const actMs = (performance.now() - tAct0) / 10000;
assert(actMs < 0.3, `act(obs) latency: ${actMs.toFixed(4)} ms/tick (< 0.3 ms required)`);

console.log('\n=== 3. Deterministic resetWeights(42) & 500-Episode Live Re-Training ===');
const live = createTankAgent();
live.resetWeights(42);
assert(live.getMeta().episodesTrained === 0, 'resetWeights(42) resets episodesTrained to 0');

// Determinism check for resetWeights(42)
const live2 = createTankAgent();
live2.resetWeights(42);
const rA = live.act(benchObs);
const rB = live2.act(benchObs);
assert(rA.throttle === rB.throttle && rA.turn === rB.turn && rA.turretTurn === rB.turretTurn, 'resetWeights(42) is 100% deterministic');

// Measure untrained performance
let unWins = 0, unDmg = 0;
for (let g = 0; g < 20; g++) {
  const side = g % 2;
  const eng = new ArenaEngine({ seed: 1100 + g });
  const opp = makeBaseline(2100 + g);
  live.resetMatch();
  while (!eng.done) {
    const aS = live.act(eng.getObservation(side));
    const aO = opp(eng.getObservation(1 - side));
    if (side === 0) eng.step(aS, aO); else eng.step(aO, aS);
  }
  if (eng.winner === side) unWins++;
  unDmg += eng.tanks[side].stats.damageDealt;
}
assert(unWins / 20 <= 0.25, `Untrained novice drops to low win rate: ${(unWins * 5).toFixed(0)}% (avgDmg=${(unDmg / 20).toFixed(1)})`);

// Run 500 live training episodes and verify speed + telemetry + massive improvement
let telemetryOk = true;
const tTrain0 = performance.now();
let earlyRew = 0, lateRew = 0;
for (let i = 0; i < 500; i++) {
  const tel = live.trainEpisode(ArenaEngine, i, 500, null);
  if (
    !tel ||
    !Number.isFinite(tel.reward) ||
    typeof tel.won !== 'boolean' ||
    !Number.isFinite(tel.loss) ||
    !Number.isFinite(tel.damageDealt) ||
    !Number.isInteger(tel.dodges) ||
    !Number.isInteger(tel.tacklesHit)
  ) {
    telemetryOk = false;
  }
  if (i < 50) earlyRew += tel.reward;
  if (i >= 450) lateRew += tel.reward;
}
const trainTotalMs = performance.now() - tTrain0;
const msPerEp = trainTotalMs / 500;
assert(telemetryOk, 'All 500 trainEpisode telemetry objects valid');
assert(live.getMeta().episodesTrained === 500, `episodesTrained === 500 (got ${live.getMeta().episodesTrained})`);
assert(trainTotalMs < 8000 && msPerEp < 15, `500-ep training speed: ${(trainTotalMs / 1000).toFixed(2)}s total (${msPerEp.toFixed(2)} ms/ep, < 15 ms/ep required)`);
assert(lateRew / 50 > earlyRew / 50, `Shaped reward improved: ${(earlyRew / 50).toFixed(1)} -> ${(lateRew / 50).toFixed(1)}`);

// Post-500 evaluation from BOTH Tank 0 and Tank 1 spawns
let pWL = 0, pWR = 0, pDmg = 0, pDodg = 0;
for (let g = 0; g < 40; g++) {
  const side = g % 2;
  const eng = new ArenaEngine({ seed: 3100 + g * 11 });
  const opp = makeBaseline(4100 + g * 19);
  live.resetMatch();
  while (!eng.done) {
    const aS = live.act(eng.getObservation(side));
    const aO = opp(eng.getObservation(1 - side));
    if (side === 0) eng.step(aS, aO); else eng.step(aO, aS);
  }
  if (eng.winner === side) { if (side === 0) pWL++; else pWR++; }
  pDmg += eng.tanks[side].stats.damageDealt;
  pDodg += eng.tanks[side].stats.dodges;
}
const postWr = ((pWL + pWR) / 40) * 100;
assert(postWr >= 75, `Post-500 live-trained vs baseline: ${postWr.toFixed(1)}% (L:${pWL * 5}% R:${pWR * 5}%, avgDmg=${(pDmg / 40).toFixed(1)}, avgDodg=${(pDodg / 40).toFixed(1)})`);

// Check resetMatch does NOT reset learned weights
const preResetEp = live.getMeta().episodesTrained;
live.resetMatch();
assert(live.getMeta().episodesTrained === preResetEp, 'resetMatch() preserves episodesTrained and weights');

// Verify pre-trained beats freshly-500-trained agent head-to-head
let champVs500 = 0;
for (let g = 0; g < 20; g++) {
  const side = g % 2;
  const eng = new ArenaEngine({ seed: 9900 + g * 7 });
  pretrained.resetMatch();
  live.resetMatch();
  while (!eng.done) {
    const aP = pretrained.act(eng.getObservation(side));
    const aL = live.act(eng.getObservation(1 - side));
    if (side === 0) eng.step(aP, aL); else eng.step(aL, aP);
  }
  if (eng.winner === side) champVs500 += 1;
  else if (eng.winner === -1) champVs500 += 0.5;
}
console.log(`  [INFO] Pre-trained Champion vs 500-ep Live-Trained H2H: ${(champVs500 * 5).toFixed(1)}%`);

console.log(`\n=== SUMMARY: ${passed} passed, ${failed} failed ===`);
if (failed > 0) process.exit(1);
