import { ArenaEngine, ARENA_CONFIG } from './arena_engine.js';

// ============================================================================
// Single-Playground Pixel Tank Arena & Live Scratch Neural Network Trainer
// Loads ./workspace_astra/agent.js and ./workspace_neon/agent.js 100% UNTOUCHED.
// ============================================================================

const canvas = document.getElementById('arena-canvas');
const ctx = canvas.getContext('2d');
ctx.imageSmoothingEnabled = false;

const vizCanvas = document.getElementById('training-viz-canvas');
const vizCtx = vizCanvas.getContext('2d');

const floorBuffer = document.createElement('canvas');
floorBuffer.width = ARENA_CONFIG.WIDTH;
floorBuffer.height = ARENA_CONFIG.HEIGHT;
const floorCtx = floorBuffer.getContext('2d');
floorCtx.imageSmoothingEnabled = false;

const state = {
  arena: new ArenaEngine({ enableSpawnVariety: true }),
  astraAgent: null,
  neonAgent: null,
  astraFactory: null,
  neonFactory: null,
  astraSha: null,
  neonSha: null,
  astraReady: false,
  neonReady: false,
  running: false,
  trainingActive: false,
  cancelTraining: false,
  simSpeed: 1,
  speedAccumulator: 0,
  currentMatch: 1,
  totalMatches: 5,
  astraWins: 0,
  neonWins: 0,
  nextMatchTimer: null,
  seriesDone: false,
  lastActions: [
    { throttle: 0, turn: 0, turretTurn: 0, shoot: false, tackle: false },
    { throttle: 0, turn: 0, turretTurn: 0, shoot: false, tackle: false }
  ],
  treadMarks: [],
  muzzleFlashes: [],
  particles: [],
  floatTexts: [],
  dashGhosts: [],
  screenShake: 0,
  treadTick: 0
};

function buildConcreteArenaFloor(walls) {
  const W = ARENA_CONFIG.WIDTH;
  const H = ARENA_CONFIG.HEIGHT;

  floorCtx.fillStyle = '#d2d4d7';
  floorCtx.fillRect(0, 0, W, H);

  let s = 9001;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
  for (let i = 0; i < 420; i++) {
    const px = Math.floor(rnd() * (W / 4)) * 4;
    const py = Math.floor(rnd() * (H / 4)) * 4;
    floorCtx.fillStyle = rnd() > 0.5 ? '#c4c7cc' : '#dcdfe3';
    floorCtx.fillRect(px, py, 4, 4);
  }

  const tile = 120;
  floorCtx.fillStyle = '#b1b5bc';
  for (let x = tile; x < W; x += tile) {
    floorCtx.fillRect(x, 0, 2, H);
    floorCtx.fillStyle = '#dfe2e6';
    floorCtx.fillRect(x + 2, 0, 2, H);
    floorCtx.fillStyle = '#b1b5bc';
  }
  for (let y = tile; y < H; y += tile) {
    floorCtx.fillRect(0, y, W, 2);
    floorCtx.fillStyle = '#dfe2e6';
    floorCtx.fillRect(0, y + 2, W, 2);
    floorCtx.fillStyle = '#b1b5bc';
  }

  floorCtx.fillStyle = '#9ea3ac';
  floorCtx.fillRect(0, 0, W, 6);
  floorCtx.fillRect(0, H - 6, W, 6);
  floorCtx.fillRect(0, 0, 6, H);
  floorCtx.fillRect(W - 6, 0, 6, H);

  for (const w of walls) {
    floorCtx.fillStyle = 'rgba(25, 28, 34, 0.19)';
    floorCtx.fillRect(w.x + 8, w.y + 10, w.w, w.h);

    floorCtx.fillStyle = '#1b1d21';
    floorCtx.fillRect(w.x, w.y, w.w, w.h);

    floorCtx.fillStyle = '#6c7179';
    floorCtx.fillRect(w.x + 3, w.y + 3, w.w - 6, 6);

    floorCtx.fillStyle = '#4a4e55';
    floorCtx.fillRect(w.x + 3, w.y + 9, w.w - 6, w.h - 24);

    floorCtx.fillStyle = '#303339';
    floorCtx.fillRect(w.x + 3, w.y + w.h - 15, w.w - 6, 12);

    floorCtx.fillStyle = '#23262b';
    floorCtx.fillRect(w.x + 3, w.y + w.h - 17, w.w - 6, 2);

    floorCtx.fillStyle = '#8a9099';
    floorCtx.fillRect(w.x + 7, w.y + 7, 6, 3);
    floorCtx.fillRect(w.x + 7, w.y + 10, 3, 3);
    floorCtx.fillRect(w.x + w.w - 13, w.y + w.h - 23, 4, 4);
  }
}

buildConcreteArenaFloor(state.arena.walls);

// ============================================================================
// Untouched Agent Module Loader
// ============================================================================
function logEvent(msg) {
  const el = document.getElementById('event-log');
  if (el) el.textContent = msg;
}

function fallbackUntrainedStub(label) {
  let eps = 0;
  return {
    getMeta: () => ({
      name: label,
      architecture: 'Pending',
      algorithm: 'Pending',
      paramCount: 0,
      episodesTrained: eps
    }),
    resetWeights: () => { eps = 0; },
    resetMatch: () => {},
    act: () => ({ throttle: 0, turn: 0, turretTurn: 0, shoot: false, tackle: false }),
    trainEpisode: () => ({ reward: 0, won: false, loss: 0, damageDealt: 0, dodges: 0, tacklesHit: 0 })
  };
}

async function loadAgentsFromDisk(showNotice = true) {
  try {
    const res = await fetch('/api/status', { cache: 'no-store' });
    const status = await res.json();

    if (status.astra?.exists) {
      try {
        const mod = await import(`./workspace_astra/agent.js?v=${status.astra.mtimeMs}_${Date.now()}`);
        const factory = mod.createTankAgent || mod.createBrain || mod.default;
        if (typeof factory === 'function') {
          state.astraFactory = factory;
          state.astraAgent = factory();
          state.astraReady = true;
          state.astraSha = status.astra.shortSha;
          document.getElementById('astra-sha').textContent = `sha256:${status.astra.shortSha}`;
        }
      } catch (err) {
        console.warn('Astra load error:', err);
        if (!state.astraAgent) state.astraAgent = fallbackUntrainedStub('Astra');
      }
    } else if (!state.astraAgent) {
      state.astraAgent = fallbackUntrainedStub('Astra');
    }

    if (status.neon?.exists) {
      try {
        const mod = await import(`./workspace_neon/agent.js?v=${status.neon.mtimeMs}_${Date.now()}`);
        const factory = mod.createTankAgent || mod.createBrain || mod.default;
        if (typeof factory === 'function') {
          state.neonFactory = factory;
          state.neonAgent = factory();
          state.neonReady = true;
          state.neonSha = status.neon.shortSha;
          document.getElementById('neon-sha').textContent = `sha256:${status.neon.shortSha}`;
        }
      } catch (err) {
        console.warn('Neon load error:', err);
        if (!state.neonAgent) state.neonAgent = fallbackUntrainedStub('Neon');
      }
    } else if (!state.neonAgent) {
      state.neonAgent = fallbackUntrainedStub('Neon');
    }

    refreshAgentMetaUI();
    if (showNotice && state.astraReady && state.neonReady) {
      logEvent('Astra vs Neon ready');
    }
  } catch (err) {
    console.error('Status check failed:', err);
  }
}

function refreshAgentMetaUI() {
  if (state.astraAgent?.getMeta) {
    const m = state.astraAgent.getMeta() || {};
    const params = Number(m.paramCount || 0).toLocaleString();
    const eps = Number(m.episodesTrained || 0);
    document.getElementById('astra-ep-pill').textContent = `${eps} EP`;
    document.getElementById('astra-arch-title').textContent = `Astra · ${params} params`;
    document.getElementById('modal-astra-info').textContent =
      `${m.architecture || '--'} · ${params} params · ${eps} EP`;
  }

  if (state.neonAgent?.getMeta) {
    const m = state.neonAgent.getMeta() || {};
    const params = Number(m.paramCount || 0).toLocaleString();
    const eps = Number(m.episodesTrained || 0);
    document.getElementById('neon-ep-pill').textContent = `${eps} EP`;
    document.getElementById('neon-arch-title').textContent = `Neon · ${params} params`;
    document.getElementById('modal-neon-info').textContent =
      `${m.architecture || '--'} · ${params} params · ${eps} EP`;
  }
}

// ============================================================================
// Pixel-Art Tank & FX Renderer
// ============================================================================
function pxRect(c, x, y, w, h, color) {
  c.fillStyle = color;
  c.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
}

function drawPixelTank(c, tank, palette, treadPhase) {
  c.save();
  c.translate(Math.round(tank.x), Math.round(tank.y));

  c.save();
  c.rotate(tank.hullAngle);
  pxRect(c, -21, -17, 44, 38, 'rgba(15, 18, 24, 0.22)');

  pxRect(c, -22, -20, 44, 7, '#16181c');
  pxRect(c, -20, -18, 40, 4, '#3e434c');
  pxRect(c, -22, 13, 44, 7, '#16181c');
  pxRect(c, -20, 14, 40, 4, '#3e434c');

  const offset = ((Math.floor(treadPhase) % 6) + 6) % 6;
  for (let rx = -18 + offset; rx <= 16; rx += 6) {
    pxRect(c, rx, -18, 3, 3, '#7b828f');
    pxRect(c, rx, 15, 3, 3, '#7b828f');
  }

  pxRect(c, -20, -14, 40, 28, '#15181d');
  pxRect(c, -18, -12, 36, 24, palette.mid);
  pxRect(c, -16, -11, 32, 8, palette.light);
  pxRect(c, -16, 4, 32, 7, palette.dark);

  pxRect(c, -16, -8, 6, 16, '#1b1f26');
  for (let vy = -6; vy <= 6; vy += 4) {
    pxRect(c, -15, vy, 4, 2, palette.dark);
  }

  pxRect(c, 13, -8, 3, 16, palette.highlight);

  if (tank.tackleTicksLeft > 0) {
    c.strokeStyle = palette.glow;
    c.lineWidth = 2;
    c.strokeRect(-23, -21, 46, 42);
  }
  c.restore();

  c.save();
  c.rotate(tank.turretAngle);

  pxRect(c, 8, -4, 22, 8, '#15181d');
  pxRect(c, 9, -2, 19, 4, palette.barrel);
  pxRect(c, 9, -2, 19, 2, palette.highlight);
  pxRect(c, 26, -5, 7, 10, '#15181d');
  pxRect(c, 27, -3, 5, 6, palette.light);

  pxRect(c, -11, -12, 22, 24, '#15181d');
  pxRect(c, -13, -10, 26, 20, '#15181d');
  pxRect(c, -9, -10, 18, 20, palette.mid);
  pxRect(c, -11, -8, 22, 16, palette.mid);
  pxRect(c, -8, -8, 15, 7, palette.highlight);
  pxRect(c, -8, 3, 15, 5, palette.dark);

  pxRect(c, -5, -5, 9, 10, '#15181d');
  pxRect(c, -3, -3, 5, 6, palette.light);

  c.restore();

  const barW = 42;
  const hpRatio = Math.max(0, Math.min(1, tank.hp / tank.maxHp));
  pxRect(c, -barW / 2 - 1, -33, barW + 2, 7, '#14171c');
  pxRect(c, -barW / 2, -32, barW, 5, '#2b303a');
  pxRect(
    c,
    -barW / 2,
    -32,
    Math.round(barW * hpRatio),
    5,
    tank.id === 0 ? '#f8fafc' : '#388bfd'
  );

  c.restore();
}

function drawPixelMuzzleFlash(c, f) {
  c.save();
  c.translate(Math.round(f.x), Math.round(f.y));
  c.rotate(f.angle);
  pxRect(c, -2, -10, 14, 20, '#e85319');
  pxRect(c, 2, -14, 8, 28, '#e85319');
  pxRect(c, 0, -7, 16, 14, '#ffae22');
  pxRect(c, 2, -4, 11, 8, '#fff8bf');
  pxRect(c, 16, -2, 6, 4, '#ffae22');
  c.restore();
}

function drawPixelCrosshair(c, x, y, color) {
  const rx = Math.round(x);
  const ry = Math.round(y);
  const s = 11;
  c.fillStyle = '#181b20';
  c.fillRect(rx - s - 1, ry - s - 1, 7, 3);
  c.fillRect(rx - s - 1, ry - s - 1, 3, 7);
  c.fillRect(rx + s - 5, ry - s - 1, 7, 3);
  c.fillRect(rx + s - 1, ry - s - 1, 3, 7);
  c.fillRect(rx - s - 1, ry + s - 1, 7, 3);
  c.fillRect(rx - s - 1, ry + s - 5, 3, 7);
  c.fillRect(rx + s - 5, ry + s - 1, 7, 3);
  c.fillRect(rx + s - 1, ry + s - 5, 3, 7);

  c.fillStyle = color;
  c.fillRect(rx - s, ry - s, 6, 2);
  c.fillRect(rx - s, ry - s, 2, 6);
  c.fillRect(rx + s - 4, ry - s, 6, 2);
  c.fillRect(rx + s, ry - s, 2, 6);
  c.fillRect(rx - s, ry + s, 6, 2);
  c.fillRect(rx - s, ry + s - 4, 2, 6);
  c.fillRect(rx + s - 4, ry + s, 6, 2);
  c.fillRect(rx + s, ry + s - 4, 2, 6);
  c.fillRect(rx - 1, ry - 1, 3, 3);
}

const WHITE_PALETTE = {
  highlight: '#ffffff',
  light: '#f3f6fa',
  mid: '#dce1e9',
  dark: '#aeb6c3',
  barrel: '#e4e8ef',
  glow: '#ffffff'
};

const BLUE_PALETTE = {
  highlight: '#68a8ff',
  light: '#2979ff',
  mid: '#1562e6',
  dark: '#0b41a6',
  barrel: '#2979ff',
  glow: '#68a8ff'
};

function spawnParticles(x, y, color, count = 10, speed = 3.5) {
  for (let i = 0; i < count; i++) {
    const ang = Math.random() * Math.PI * 2;
    const sp = (0.35 + Math.random() * 0.85) * speed;
    state.particles.push({
      x,
      y,
      vx: Math.cos(ang) * sp,
      vy: Math.sin(ang) * sp,
      ttl: 16 + Math.floor(Math.random() * 14),
      size: Math.random() > 0.4 ? 4 : 3,
      color
    });
  }
}

function spawnFloatText(x, y, text, color) {
  state.floatTexts.push({ x, y, text, color, ttl: 34 });
}

function processArenaEvents(events) {
  for (const ev of events) {
    if (ev.type === 'shoot') {
      state.muzzleFlashes.push({ x: ev.x, y: ev.y, angle: ev.angle, ttl: 5 });
    } else if (ev.type === 'bullet_hit') {
      const who = ev.attackerId === 0 ? 'Astra' : 'Neon';
      spawnParticles(ev.x, ev.y, ev.attackerId === 0 ? '#fff3c4' : '#68a8ff', 14, 4.2);
      spawnParticles(ev.x, ev.y, '#ff8c24', 8, 2.8);
      spawnFloatText(ev.x, ev.y - 18, '-20', '#ffbe3b');
      state.screenShake = Math.max(state.screenShake, 4);
      logEvent(`${who} hit (-20)`);
    } else if (ev.type === 'wall_hit') {
      spawnParticles(ev.x, ev.y, '#8d939e', 6, 2.2);
    } else if (ev.type === 'tackle_start') {
      spawnParticles(ev.x, ev.y, ev.tankId === 0 ? '#ffffff' : '#4d97ff', 8, 3.0);
    } else if (ev.type === 'tackle_hit') {
      const who = ev.attackerId === 0 ? 'Astra' : 'Neon';
      spawnParticles(ev.x, ev.y, '#ef4444', 20, 5.5);
      spawnParticles(ev.x, ev.y, '#ffffff', 10, 4.0);
      spawnFloatText(ev.x, ev.y - 24, '-24', '#ff5555');
      state.screenShake = Math.max(state.screenShake, 9);
      logEvent(`${who} tackle (-24)`);
    } else if (ev.type === 'tackle_clash') {
      spawnParticles(ev.x, ev.y, '#fbbf24', 22, 5.5);
      state.screenShake = Math.max(state.screenShake, 8);
    } else if (ev.type === 'dodge') {
      spawnFloatText(ev.x, ev.y - 28, 'DODGE', ev.tankId === 0 ? '#ffffff' : '#68a8ff');
    } else if (ev.type === 'ko') {
      spawnParticles(ev.x, ev.y, '#ff6b1a', 34, 6.0);
      spawnParticles(ev.x, ev.y, '#ffe58f', 20, 4.2);
      state.screenShake = 11;
    }
  }
}

function recordTreadMarks() {
  state.treadTick++;
  if (state.treadTick % 3 !== 0) return;

  for (let i = 0; i < 2; i++) {
    const t = state.arena.tanks[i];
    const sp = Math.hypot(t.vx, t.vy);
    if (sp < 0.4) continue;

    const nx = -Math.sin(t.hullAngle);
    const ny = Math.cos(t.hullAngle);
    const bx = t.x - Math.cos(t.hullAngle) * 14;
    const by = t.y - Math.sin(t.hullAngle) * 14;

    state.treadMarks.push(
      { x: bx + nx * 15, y: by + ny * 15, phase: state.treadTick & 1, ttl: 340 },
      { x: bx - nx * 15, y: by - ny * 15, phase: state.treadTick & 1, ttl: 340 }
    );

    if (t.tackleTicksLeft > 0) {
      state.dashGhosts.push({
        x: t.x,
        y: t.y,
        angle: t.hullAngle,
        tankId: i,
        ttl: 9
      });
    }
  }

  if (state.treadMarks.length > 900) {
    state.treadMarks.splice(0, state.treadMarks.length - 900);
  }
}

function renderArena() {
  ctx.save();
  if (state.screenShake > 0.2) {
    const sx = Math.round((Math.random() - 0.5) * state.screenShake * 2);
    const sy = Math.round((Math.random() - 0.5) * state.screenShake * 2);
    ctx.translate(sx, sy);
    state.screenShake *= 0.82;
  } else {
    state.screenShake = 0;
  }

  ctx.drawImage(floorBuffer, 0, 0);

  if (state.arena.tick > ARENA_CONFIG.SUDDEN_DEATH_TICK) {
    ctx.save();
    ctx.strokeStyle = '#dc2626';
    ctx.lineWidth = 3;
    ctx.setLineDash([10, 8]);
    ctx.beginPath();
    ctx.arc(ARENA_CONFIG.WIDTH * 0.5, ARENA_CONFIG.HEIGHT * 0.5, state.arena.hazardRadius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  for (let i = state.treadMarks.length - 1; i >= 0; i--) {
    const m = state.treadMarks[i];
    m.ttl--;
    if (m.ttl <= 0) {
      state.treadMarks.splice(i, 1);
      continue;
    }
    const alpha = Math.min(0.45, m.ttl / 450);
    ctx.fillStyle = `rgba(110, 116, 126, ${alpha.toFixed(3)})`;
    const ox = m.phase ? 3 : 0;
    ctx.fillRect(Math.round(m.x - 3 + ox), Math.round(m.y - 3), 3, 3);
    ctx.fillRect(Math.round(m.x - ox), Math.round(m.y), 3, 3);
  }

  for (let i = state.dashGhosts.length - 1; i >= 0; i--) {
    const g = state.dashGhosts[i];
    g.ttl--;
    if (g.ttl <= 0) {
      state.dashGhosts.splice(i, 1);
      continue;
    }
    ctx.save();
    ctx.translate(Math.round(g.x), Math.round(g.y));
    ctx.rotate(g.angle);
    ctx.fillStyle = g.tankId === 0 ? 'rgba(255,255,255,0.24)' : 'rgba(41,121,255,0.28)';
    ctx.fillRect(-19, -15, 38, 30);
    ctx.restore();
  }

  const t0 = state.arena.tanks[0];
  const t1 = state.arena.tanks[1];
  const aimDist = Math.min(135, Math.max(70, Math.hypot(t1.x - t0.x, t1.y - t0.y) * 0.45));
  if (t0.hp > 0) {
    drawPixelCrosshair(
      ctx,
      t0.x + Math.cos(t0.turretAngle) * aimDist,
      t0.y + Math.sin(t0.turretAngle) * aimDist,
      '#ffffff'
    );
  }
  if (t1.hp > 0) {
    drawPixelCrosshair(
      ctx,
      t1.x + Math.cos(t1.turretAngle) * aimDist,
      t1.y + Math.sin(t1.turretAngle) * aimDist,
      '#4d97ff'
    );
  }

  if (t0.hp > 0) {
    drawPixelTank(ctx, t0, WHITE_PALETTE, state.arena.tick * 0.6);
  }
  if (t1.hp > 0) {
    drawPixelTank(ctx, t1, BLUE_PALETTE, state.arena.tick * 0.6);
  }

  for (const b of state.arena.bullets) {
    const bx = Math.round(b.x);
    const by = Math.round(b.y);
    pxRect(ctx, bx - b.vx * 0.45 - 2, by - b.vy * 0.45 - 2, 4, 4, 'rgba(255, 190, 60, 0.45)');
    pxRect(ctx, bx - 5, by - 5, 10, 10, '#181a1f');
    pxRect(ctx, bx - 3, by - 3, 6, 6, b.ownerId === 0 ? '#fff7d6' : '#6cb2ff');
    pxRect(ctx, bx - 2, by - 2, 4, 4, '#ffffff');
  }

  for (let i = state.muzzleFlashes.length - 1; i >= 0; i--) {
    const f = state.muzzleFlashes[i];
    drawPixelMuzzleFlash(ctx, f);
    f.ttl--;
    if (f.ttl <= 0) state.muzzleFlashes.splice(i, 1);
  }

  for (let i = state.particles.length - 1; i >= 0; i--) {
    const p = state.particles[i];
    p.x += p.vx;
    p.y += p.vy;
    p.vx *= 0.92;
    p.vy *= 0.92;
    p.ttl--;
    if (p.ttl <= 0) {
      state.particles.splice(i, 1);
      continue;
    }
    pxRect(ctx, p.x - p.size * 0.5, p.y - p.size * 0.5, p.size, p.size, p.color);
  }

  ctx.font = 'bold 12px Consolas, monospace';
  ctx.textAlign = 'center';
  for (let i = state.floatTexts.length - 1; i >= 0; i--) {
    const ft = state.floatTexts[i];
    ft.y -= 0.65;
    ft.ttl--;
    if (ft.ttl <= 0) {
      state.floatTexts.splice(i, 1);
      continue;
    }
    ctx.fillStyle = '#111318';
    ctx.fillText(ft.text, Math.round(ft.x) + 1, Math.round(ft.y) + 1);
    ctx.fillStyle = ft.color;
    ctx.fillText(ft.text, Math.round(ft.x), Math.round(ft.y));
  }

  ctx.restore();
}

// ============================================================================
// Minimal Scoreboard & Multi-Match Auto-Series Controller
// ============================================================================
function setSignedBar(elId, val) {
  const el = document.getElementById(elId);
  const v = Math.max(-1, Math.min(1, Number(val) || 0));
  if (v >= 0) {
    el.style.left = '50%';
    el.style.width = `${(v * 50).toFixed(1)}%`;
  } else {
    el.style.left = `${(50 + v * 50).toFixed(1)}%`;
    el.style.width = `${(-v * 50).toFixed(1)}%`;
  }
}

function syncScoreboardHeader() {
  document.getElementById('astra-wins').textContent = String(state.astraWins);
  document.getElementById('neon-wins').textContent = String(state.neonWins);
  document.getElementById('round-chip').textContent = `${state.currentMatch} / ${state.totalMatches}`;

  const topLabel = document.getElementById('top-winner-label');
  topLabel.classList.remove('win-astra', 'win-neon', 'win-draw');

  if (state.seriesDone) {
    if (state.astraWins > state.neonWins) {
      topLabel.textContent = 'Astra';
      topLabel.classList.add('win-astra');
    } else if (state.neonWins > state.astraWins) {
      topLabel.textContent = 'Neon';
      topLabel.classList.add('win-neon');
    } else {
      topLabel.textContent = 'Draw';
      topLabel.classList.add('win-draw');
    }
  } else {
    topLabel.textContent = 'Who wins?';
  }
}

function updateHud() {
  const t0 = state.arena.tanks[0];
  const t1 = state.arena.tanks[1];

  const hp0 = Math.max(0, Math.ceil(t0.hp));
  const hp1 = Math.max(0, Math.ceil(t1.hp));
  document.getElementById('astra-hp-fill').style.width = `${hp0}%`;
  document.getElementById('neon-hp-fill').style.width = `${hp1}%`;

  const secLeft = Math.max(0, (state.arena.maxTicks - state.arena.tick) / 60);
  document.getElementById('clock-readout').textContent = `${secLeft.toFixed(1)}s`;

  const a0 = state.lastActions[0] || {};
  const a1 = state.lastActions[1] || {};
  setSignedBar('a-m-thr', a0.throttle);
  setSignedBar('a-m-trn', a0.turn);
  setSignedBar('a-m-aim', a0.turretTurn);
  document.getElementById('a-f-fire').classList.toggle('on-fire', a0.shoot === true || Number(a0.shoot) > 0.5);
  document.getElementById('a-f-tackle').classList.toggle('on-tackle', t0.tackleTicksLeft > 0 || a0.tackle === true || Number(a0.tackle) > 0.5);

  setSignedBar('n-m-thr', a1.throttle);
  setSignedBar('n-m-trn', a1.turn);
  setSignedBar('n-m-aim', a1.turretTurn);
  document.getElementById('n-f-fire').classList.toggle('on-fire', a1.shoot === true || Number(a1.shoot) > 0.5);
  document.getElementById('n-f-tackle').classList.toggle('on-tackle', t1.tackleTicksLeft > 0 || a1.tackle === true || Number(a1.tackle) > 0.5);
}

function clearPendingAutoTimer() {
  if (state.nextMatchTimer) {
    clearTimeout(state.nextMatchTimer);
    state.nextMatchTimer = null;
  }
}

function readTotalMatchesInput() {
  const raw = parseInt(document.getElementById('input-total-matches').value, 10);
  const clamped = Math.max(1, Math.min(99, Number.isFinite(raw) ? raw : 5));
  document.getElementById('input-total-matches').value = String(clamped);
  state.totalMatches = clamped;
  return clamped;
}

function resetSingleMatchArena() {
  // Distinct deterministic seed per match so every round in a 5-match series plays out fresh
  const seed = ((Date.now() & 0x7fffff) ^ (state.currentMatch * 2654435761)) >>> 0;
  state.arena.enableSpawnVariety = state.currentMatch > 1;
  state.arena.reset(seed || 1337);

  state.treadMarks = [];
  state.muzzleFlashes = [];
  state.particles = [];
  state.floatTexts = [];
  state.dashGhosts = [];
  state.screenShake = 0;

  try { state.astraAgent?.resetMatch?.(); } catch (e) { console.error(e); }
  try { state.neonAgent?.resetMatch?.(); } catch (e) { console.error(e); }

  document.getElementById('round-toast').classList.add('hidden');
  document.getElementById('winner-banner').classList.add('hidden');
  syncScoreboardHeader();
  updateHud();
  renderArena();
}

function startNewSeries(autoRun = true) {
  clearPendingAutoTimer();
  readTotalMatchesInput();
  state.astraWins = 0;
  state.neonWins = 0;
  state.currentMatch = 1;
  state.seriesDone = false;
  resetSingleMatchArena();
  state.running = autoRun;
  document.getElementById('btn-start-battle').textContent = autoRun ? 'Pause' : 'Start';
  logEvent(`Match 1 / ${state.totalMatches}`);
}

function stepSingleTick() {
  if (state.arena.done) return;

  const obs0 = state.arena.getObservation(0);
  const obs1 = state.arena.getObservation(1);

  let act0 = {};
  let act1 = {};
  try { act0 = state.astraAgent ? state.astraAgent.act(obs0) : {}; } catch (e) { console.error(e); }
  try { act1 = state.neonAgent ? state.neonAgent.act(obs1) : {}; } catch (e) { console.error(e); }

  state.lastActions[0] = act0 || {};
  state.lastActions[1] = act1 || {};

  const res = state.arena.step(act0, act1);
  recordTreadMarks();
  processArenaEvents(res.events);

  if (res.done) {
    handleMatchEnd(res.winner);
  }
}

function handleMatchEnd(winner) {
  state.running = false;
  clearPendingAutoTimer();

  if (winner === 0) state.astraWins++;
  else if (winner === 1) state.neonWins++;

  const scoreStr = `${state.astraWins} – ${state.neonWins}`;
  const roundWinnerName = winner === 0 ? 'Astra' : winner === 1 ? 'Neon' : 'Draw';
  const roundWinnerColor = winner === 0 ? '#f8fafc' : winner === 1 ? '#5ea2ff' : '#fbbf24';

  // More matches remaining in the series -> brief minimal pill & rapid auto-start!
  if (state.currentMatch < state.totalMatches) {
    syncScoreboardHeader();

    const toast = document.getElementById('round-toast');
    const toastName = document.getElementById('round-toast-name');
    toastName.textContent = roundWinnerName;
    toastName.style.color = roundWinnerColor;
    document.getElementById('round-toast-score').textContent = scoreStr;
    toast.classList.remove('hidden');

    logEvent(`${roundWinnerName} (${scoreStr}) — next match starting...`);

    state.nextMatchTimer = setTimeout(() => {
      state.nextMatchTimer = null;
      if (state.trainingActive) return;
      state.currentMatch++;
      resetSingleMatchArena();
      state.running = true;
      document.getElementById('btn-start-battle').textContent = 'Pause';
      logEvent(`Match ${state.currentMatch} / ${state.totalMatches}`);
    }, 620);
    return;
  }

  // Final match of the series finished -> show minimal final winner + score
  state.seriesDone = true;
  syncScoreboardHeader();
  document.getElementById('btn-start-battle').textContent = 'Start';

  const headline = document.getElementById('winner-headline');
  if (state.astraWins > state.neonWins) {
    headline.textContent = 'Astra';
    headline.style.color = '#f8fafc';
  } else if (state.neonWins > state.astraWins) {
    headline.textContent = 'Neon';
    headline.style.color = '#5ea2ff';
  } else {
    headline.textContent = 'Draw';
    headline.style.color = '#fbbf24';
  }

  document.getElementById('winner-score').textContent = scoreStr;
  document.getElementById('winner-banner').classList.remove('hidden');
  logEvent(`Final: ${headline.textContent} (${scoreStr})`);
}

function animationLoop() {
  if (state.running && !state.trainingActive) {
    state.speedAccumulator += state.simSpeed;
    while (state.speedAccumulator >= 1 && state.running) {
      stepSingleTick();
      state.speedAccumulator -= 1;
    }
    updateHud();
  }
  if (!state.trainingActive) {
    renderArena();
  }
  requestAnimationFrame(animationLoop);
}

// ============================================================================
// Live Scratch Neural Network Training Loading Screen
// ============================================================================
function renderTrainingVisualizer(astraHist, neonHist, phase) {
  const W = vizCanvas.width;
  const H = vizCanvas.height;
  vizCtx.fillStyle = '#0d0f14';
  vizCtx.fillRect(0, 0, W, H);

  const netW = 255;
  vizCtx.strokeStyle = '#1f2430';
  vizCtx.strokeRect(10, 10, netW, H - 20);

  const layers = [6, 8, 7, 5];
  const lx = [34, 98, 166, 232];
  const nodes = [];

  for (let l = 0; l < layers.length; l++) {
    const col = [];
    const cnt = layers[l];
    for (let j = 0; j < cnt; j++) {
      const ny = 28 + ((H - 56) * j) / Math.max(1, cnt - 1);
      col.push({ x: lx[l], y: ny });
    }
    nodes.push(col);
  }

  for (let l = 0; l < layers.length - 1; l++) {
    for (let i = 0; i < nodes[l].length; i++) {
      for (let j = 0; j < nodes[l + 1].length; j++) {
        const wave = Math.sin(phase * 0.18 + i * 1.7 + j * 2.3 + l * 1.1);
        if (wave > 0.15) {
          const isBlue = (i + j + l) % 2 === 0;
          vizCtx.strokeStyle = isBlue
            ? `rgba(59, 137, 255, ${(wave * 0.48).toFixed(2)})`
            : `rgba(245, 247, 250, ${(wave * 0.42).toFixed(2)})`;
          vizCtx.lineWidth = wave > 0.75 ? 1.6 : 0.8;
          vizCtx.beginPath();
          vizCtx.moveTo(nodes[l][i].x, nodes[l][i].y);
          vizCtx.lineTo(nodes[l + 1][j].x, nodes[l + 1][j].y);
          vizCtx.stroke();
        }
      }
    }
  }

  for (let l = 0; l < layers.length; l++) {
    for (let i = 0; i < nodes[l].length; i++) {
      const pulse = 0.5 + 0.5 * Math.sin(phase * 0.22 + i + l * 2);
      vizCtx.fillStyle = i % 2 === 0
        ? `rgba(248, 250, 252, ${(0.45 + pulse * 0.55).toFixed(2)})`
        : `rgba(77, 151, 255, ${(0.45 + pulse * 0.55).toFixed(2)})`;
      vizCtx.beginPath();
      vizCtx.arc(nodes[l][i].x, nodes[l][i].y, 3.6, 0, Math.PI * 2);
      vizCtx.fill();
    }
  }

  const gx = 282;
  const gy = 14;
  const gw = W - gx - 14;
  const gh = H - 28;

  vizCtx.fillStyle = '#11141c';
  vizCtx.fillRect(gx, gy, gw, gh);
  vizCtx.strokeStyle = '#232936';
  vizCtx.strokeRect(gx, gy, gw, gh);

  vizCtx.strokeStyle = '#1c212c';
  vizCtx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    const y = gy + gh * (1 - frac);
    vizCtx.beginPath();
    vizCtx.moveTo(gx, y);
    vizCtx.lineTo(gx + gw, y);
    vizCtx.stroke();
  }

  vizCtx.fillStyle = '#8b93a5';
  vizCtx.font = 'bold 11px Consolas, monospace';
  vizCtx.fillText('WIN-RATE LEARNING CURVE (0% - 100%)', gx + 10, gy + 16);

  const drawCurve = (arr, color) => {
    if (arr.length < 2) return;
    vizCtx.strokeStyle = color;
    vizCtx.lineWidth = 2.2;
    vizCtx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const px = gx + 8 + ((gw - 16) * i) / Math.max(1, arr.length - 1);
      const val = Math.max(0, Math.min(1, arr[i]));
      const py = gy + gh - 10 - (gh - 34) * val;
      if (i === 0) vizCtx.moveTo(px, py);
      else vizCtx.lineTo(px, py);
    }
    vizCtx.stroke();
  };

  drawCurve(astraHist, '#f8fafc');
  drawCurve(neonHist, '#3b89ff');
}

async function runInteractiveTraining() {
  clearPendingAutoTimer();
  await loadAgentsFromDisk(false);

  const astraTarget = Math.max(0, Math.min(10000, parseInt(document.getElementById('input-astra-games').value, 10) || 0));
  const neonTarget = Math.max(0, Math.min(10000, parseInt(document.getElementById('input-neon-games').value, 10) || 0));
  const weightMode = document.getElementById('select-weight-mode').value;
  const sparringMode = document.getElementById('select-sparring-mode').value;

  state.running = false;
  document.getElementById('settings-modal').classList.add('hidden');
  document.getElementById('training-overlay').classList.remove('hidden');
  document.getElementById('btn-finish-to-battle').classList.add('hidden');
  document.getElementById('btn-cancel-training').classList.remove('hidden');
  document.getElementById('train-status-badge').textContent = 'NEURAL TRAINING';
  document.getElementById('train-headline').textContent =
    weightMode === 'scratch' ? 'Training from scratch...' : 'Continuing training...';

  if (weightMode === 'scratch') {
    try { state.astraAgent?.resetWeights?.(101 + (Date.now() % 10000)); } catch (e) { console.error(e); }
    try { state.neonAgent?.resetWeights?.(202 + (Date.now() % 10000)); } catch (e) { console.error(e); }
  }

  state.trainingActive = true;
  state.cancelTraining = false;

  let aDone = 0;
  let nDone = 0;
  const aWinsWindow = [];
  const nWinsWindow = [];
  const aRewWindow = [];
  const nRewWindow = [];
  let aDodgesTotal = 0;
  let aTacklesTotal = 0;
  let nDodgesTotal = 0;
  let nTacklesTotal = 0;
  const aCurve = [];
  const nCurve = [];

  const startMs = performance.now();
  let phase = 0;

  const updateOverlayStats = () => {
    const elapsedSec = Math.max(0.05, (performance.now() - startMs) / 1000);
    const totalDone = aDone + nDone;
    document.getElementById('train-eps-sec').textContent = String(Math.round(totalDone / elapsedSec));

    document.getElementById('train-astra-count').textContent = `${aDone} / ${astraTarget}`;
    document.getElementById('train-neon-count').textContent = `${nDone} / ${neonTarget}`;
    document.getElementById('train-astra-bar').style.width =
      `${astraTarget === 0 ? 100 : ((aDone / astraTarget) * 100).toFixed(1)}%`;
    document.getElementById('train-neon-bar').style.width =
      `${neonTarget === 0 ? 100 : ((nDone / neonTarget) * 100).toFixed(1)}%`;

    const avg = (arr) => (arr.length ? arr.reduce((s, x) => s + x, 0) / arr.length : 0);
    document.getElementById('t-a-win').textContent = `${Math.round(avg(aWinsWindow) * 100)}%`;
    document.getElementById('t-a-rew').textContent = avg(aRewWindow).toFixed(1);
    document.getElementById('t-a-dod').textContent = String(aDodgesTotal);
    document.getElementById('t-a-tac').textContent = String(aTacklesTotal);

    document.getElementById('t-n-win').textContent = `${Math.round(avg(nWinsWindow) * 100)}%`;
    document.getElementById('t-n-rew').textContent = avg(nRewWindow).toFixed(1);
    document.getElementById('t-n-dod').textContent = String(nDodgesTotal);
    document.getElementById('t-n-tac').textContent = String(nTacklesTotal);

    renderTrainingVisualizer(aCurve, nCurve, phase);
  };

  updateOverlayStats();

  await new Promise((resolve) => {
    function stepBatch() {
      if (state.cancelTraining || (aDone >= astraTarget && nDone >= neonTarget)) {
        resolve();
        return;
      }

      const frameBudgetStart = performance.now();
      while (performance.now() - frameBudgetStart < 14) {
        let progressed = false;

        if (aDone < astraTarget) {
          const oppFn =
            sparringMode === 'head2head' && state.neonAgent
              ? (obs) => state.neonAgent.act(obs)
              : null;
          try {
            const r = state.astraAgent.trainEpisode(ArenaEngine, aDone, astraTarget, oppFn) || {};
            aWinsWindow.push(r.won ? 1 : 0);
            if (aWinsWindow.length > 40) aWinsWindow.shift();
            aRewWindow.push(Number(r.reward) || 0);
            if (aRewWindow.length > 40) aRewWindow.shift();
            aDodgesTotal += Number(r.dodges) || 0;
            aTacklesTotal += Number(r.tacklesHit) || 0;
            if (aDone % Math.max(1, Math.floor(astraTarget / 60)) === 0) {
              aCurve.push(aWinsWindow.reduce((s, x) => s + x, 0) / aWinsWindow.length);
            }
          } catch (err) {
            console.error('Astra trainEpisode error:', err);
          }
          aDone++;
          progressed = true;
        }

        if (nDone < neonTarget) {
          const oppFn =
            sparringMode === 'head2head' && state.astraAgent
              ? (obs) => state.astraAgent.act(obs)
              : null;
          try {
            const r = state.neonAgent.trainEpisode(ArenaEngine, nDone, neonTarget, oppFn) || {};
            nWinsWindow.push(r.won ? 1 : 0);
            if (nWinsWindow.length > 40) nWinsWindow.shift();
            nRewWindow.push(Number(r.reward) || 0);
            if (nRewWindow.length > 40) nRewWindow.shift();
            nDodgesTotal += Number(r.dodges) || 0;
            nTacklesTotal += Number(r.tacklesHit) || 0;
            if (nDone % Math.max(1, Math.floor(neonTarget / 60)) === 0) {
              nCurve.push(nWinsWindow.reduce((s, x) => s + x, 0) / nWinsWindow.length);
            }
          } catch (err) {
            console.error('Neon trainEpisode error:', err);
          }
          nDone++;
          progressed = true;
        }

        if (!progressed) break;
      }

      phase += 1.4;
      updateOverlayStats();
      refreshAgentMetaUI();
      requestAnimationFrame(stepBatch);
    }

    requestAnimationFrame(stepBatch);
  });

  state.trainingActive = false;
  refreshAgentMetaUI();
  document.getElementById('train-status-badge').textContent = 'READY';
  document.getElementById('train-headline').textContent = 'Starting battle...';
  document.getElementById('btn-cancel-training').classList.add('hidden');
  document.getElementById('btn-finish-to-battle').classList.remove('hidden');

  // Auto-start the match series quickly after training finishes
  setTimeout(() => {
    if (!document.getElementById('training-overlay').classList.contains('hidden')) {
      document.getElementById('training-overlay').classList.add('hidden');
      startNewSeries(true);
    }
  }, 450);
}

// ============================================================================
// Wire Controls
// ============================================================================
document.getElementById('btn-start-battle').addEventListener('click', () => {
  if (state.seriesDone) {
    startNewSeries(true);
    return;
  }
  if (state.nextMatchTimer) {
    clearPendingAutoTimer();
    state.currentMatch++;
    resetSingleMatchArena();
    state.running = true;
    document.getElementById('btn-start-battle').textContent = 'Pause';
    return;
  }
  state.running = !state.running;
  document.getElementById('btn-start-battle').textContent = state.running ? 'Pause' : 'Start';
});

document.getElementById('btn-reset-round').addEventListener('click', () => {
  startNewSeries(true);
});

document.getElementById('input-total-matches').addEventListener('change', () => {
  startNewSeries(true);
});

document.getElementById('btn-next-round').addEventListener('click', () => {
  startNewSeries(true);
});

document.getElementById('btn-open-settings').addEventListener('click', () => {
  clearPendingAutoTimer();
  state.running = false;
  document.getElementById('btn-start-battle').textContent = 'Start';
  refreshAgentMetaUI();
  document.getElementById('settings-modal').classList.remove('hidden');
});

document.getElementById('btn-banner-train').addEventListener('click', () => {
  document.getElementById('winner-banner').classList.add('hidden');
  refreshAgentMetaUI();
  document.getElementById('settings-modal').classList.remove('hidden');
});

document.getElementById('btn-close-settings').addEventListener('click', () => {
  document.getElementById('settings-modal').classList.add('hidden');
});

for (const btn of document.querySelectorAll('.preset-btn')) {
  btn.addEventListener('click', () => {
    const target = document.getElementById(btn.dataset.target);
    if (target) target.value = btn.dataset.val;
  });
}

for (const btn of document.querySelectorAll('.speed-btn[data-speed]')) {
  btn.addEventListener('click', () => {
    for (const b of document.querySelectorAll('.speed-btn[data-speed]')) b.classList.remove('active');
    btn.classList.add('active');
    state.simSpeed = Number(btn.dataset.speed) || 1;
  });
}

document.getElementById('btn-reload-agents').addEventListener('click', async () => {
  await loadAgentsFromDisk(true);
  startNewSeries(true);
});

document.getElementById('btn-restore-pretrained').addEventListener('click', async () => {
  await loadAgentsFromDisk(false);
  document.getElementById('settings-modal').classList.add('hidden');
  startNewSeries(true);
});

document.getElementById('btn-untrained-zero').addEventListener('click', () => {
  try { state.astraAgent?.resetWeights?.(111); } catch (e) { console.error(e); }
  try { state.neonAgent?.resetWeights?.(222); } catch (e) { console.error(e); }
  refreshAgentMetaUI();
  document.getElementById('settings-modal').classList.add('hidden');
  startNewSeries(true);
});

document.getElementById('btn-run-training').addEventListener('click', () => {
  runInteractiveTraining();
});

document.getElementById('btn-cancel-training').addEventListener('click', () => {
  state.cancelTraining = true;
});

document.getElementById('btn-finish-to-battle').addEventListener('click', () => {
  document.getElementById('training-overlay').classList.add('hidden');
  startNewSeries(true);
});

// Boot & auto-start match series immediately
await loadAgentsFromDisk(true);
startNewSeries(true);
requestAnimationFrame(animationLoop);
