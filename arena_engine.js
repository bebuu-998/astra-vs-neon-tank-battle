// Shared 2D Tank Battle Physics Engine (Pure ES Module — Browser & Node.js compatible)
// Zero external dependencies. 100% 180-degree symmetric arena for fair head-to-head AI combat.

export const ARENA_CONFIG = Object.freeze({
  WIDTH: 960,
  HEIGHT: 600,
  TANK_RADIUS: 20,
  MAX_HP: 100,
  MOVE_SPEED: 4.2,
  REVERSE_SPEED: 3.0,
  VEL_LERP: 0.38,
  HULL_TURN_SPEED: 0.085,
  TURRET_TURN_SPEED: 0.13,
  BULLET_SPEED: 10.8,
  BULLET_RADIUS: 4.5,
  BULLET_DAMAGE: 20,
  BULLET_TTL: 110,
  SHOOT_COOLDOWN: 20,
  MAX_ACTIVE_BULLETS: 4,
  TACKLE_SPEED: 9.4,
  TACKLE_DURATION: 13,
  TACKLE_COOLDOWN: 75,
  TACKLE_DAMAGE: 24,
  TACKLE_CLASH_DAMAGE: 12,
  TACKLE_KNOCKBACK: 11.5,
  MAX_TICKS: 1500,
  SUDDEN_DEATH_TICK: 1080,
  MIN_SAFE_RADIUS: 170,
  ZONE_DPS_PER_TICK: 0.35,
  RAY_COUNT: 16,
  RAY_MAX_DIST: 420
});

// 180-degree rotationally symmetric walls around (480, 300):
// - 2 horizontal bunkers (matching the pixel-art arena blocks)
// - 2 vertical side hiding shields ("chhupne ki jagah" cover pockets)
export const DEFAULT_WALLS = Object.freeze([
  Object.freeze({ x: 255, y: 120, w: 195, h: 64, cx: 352.5, cy: 152 }),
  Object.freeze({ x: 510, y: 416, w: 195, h: 64, cx: 607.5, cy: 448 }),
  Object.freeze({ x: 170, y: 375, w: 56, h: 115, cx: 198, cy: 432.5 }),
  Object.freeze({ x: 734, y: 110, w: 56, h: 115, cx: 762, cy: 167.5 })
]);

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return 0;
  return v < lo ? lo : v > hi ? hi : v;
}

export function wrapAngle(a) {
  if (!Number.isFinite(a)) return 0;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

// Exact slab intersection distance in [0, maxDist], or maxDist if no hit
export function rayRectDistance(ox, oy, dx, dy, rect, maxDist) {
  let tmin = 0;
  let tmax = maxDist;

  if (Math.abs(dx) < 1e-9) {
    if (ox < rect.x || ox > rect.x + rect.w) return maxDist;
  } else {
    const invD = 1 / dx;
    let t1 = (rect.x - ox) * invD;
    let t2 = (rect.x + rect.w - ox) * invD;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return maxDist;
  }

  if (Math.abs(dy) < 1e-9) {
    if (oy < rect.y || oy > rect.y + rect.h) return maxDist;
  } else {
    const invD = 1 / dy;
    let t1 = (rect.y - oy) * invD;
    let t2 = (rect.y + rect.h - oy) * invD;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return maxDist;
  }

  return tmin >= 0 && tmin <= maxDist ? tmin : maxDist;
}

export function segmentIntersectsWalls(x1, y1, x2, y2, walls) {
  const vx = x2 - x1;
  const vy = y2 - y1;
  const len = Math.hypot(vx, vy);
  if (len < 1e-6) return false;
  const dx = vx / len;
  const dy = vy / len;
  for (let i = 0; i < walls.length; i++) {
    if (rayRectDistance(x1, y1, dx, dy, walls[i], len) < len) {
      return true;
    }
  }
  return false;
}

export class ArenaEngine {
  constructor(options = {}) {
    this.width = ARENA_CONFIG.WIDTH;
    this.height = ARENA_CONFIG.HEIGHT;
    this.maxTicks = options.maxTicks || ARENA_CONFIG.MAX_TICKS;
    this.enableSpawnVariety = Boolean(options.enableSpawnVariety);
    this.walls = DEFAULT_WALLS;
    this.seed = (options.seed >>> 0) || 1337;
    this.reset(options.seed);
  }

  _rand() {
    // Deterministic xorshift32 for slight optional spawn jitter if requested
    let x = this.seed || 1337;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.seed = x >>> 0;
    return (this.seed & 0xfffffff) / 0x10000000;
  }

  reset(seed) {
    if (seed !== undefined) {
      this.seed = (seed >>> 0) || 1337;
    }
    const jitterY = this.enableSpawnVariety ? (this._rand() * 2 - 1) * 175 : 0;
    const jitterAngle = this.enableSpawnVariety ? (this._rand() * 2 - 1) * 0.24 : 0;
    this.tick = 0;
    this.done = false;
    this.winner = null; // 0, 1, or -1 (draw)
    this.winReason = '';
    this.hazardRadius = Math.hypot(this.width * 0.5, this.height * 0.5) + 40;
    this.bullets = [];
    this.nextBulletId = 1;
    this.events = [];

    this.tanks = [
      this._createTank(0, 115, 300 + jitterY, jitterAngle),
      this._createTank(1, 845, 300 - jitterY, wrapAngle(Math.PI + jitterAngle))
    ];
    return this;
  }

  _createTank(id, x, y, angle) {
    return {
      id,
      x,
      y,
      vx: 0,
      vy: 0,
      knockVx: 0,
      knockVy: 0,
      hullAngle: angle,
      turretAngle: angle,
      hp: ARENA_CONFIG.MAX_HP,
      maxHp: ARENA_CONFIG.MAX_HP,
      shootCooldown: 0,
      tackleCooldown: 0,
      tackleTicksLeft: 0,
      tackleDirX: Math.cos(angle),
      tackleDirY: Math.sin(angle),
      tackleHitThisDash: false,
      activeBullets: 0,
      inCover: false,
      stats: {
        shotsFired: 0,
        shotsHit: 0,
        damageDealt: 0,
        damageTaken: 0,
        dodges: 0,
        tacklesUsed: 0,
        tacklesHit: 0,
        coverTicks: 0
      }
    };
  }

  step(action0 = {}, action1 = {}) {
    if (this.done) {
      return { done: true, winner: this.winner, events: [] };
    }

    this.tick++;
    this.events = [];
    const actions = [action0 || {}, action1 || {}];

    // Sudden-death zone shrink after SUDDEN_DEATH_TICK
    if (this.tick > ARENA_CONFIG.SUDDEN_DEATH_TICK) {
      const progress = Math.min(
        1,
        (this.tick - ARENA_CONFIG.SUDDEN_DEATH_TICK) /
          Math.max(1, this.maxTicks - ARENA_CONFIG.SUDDEN_DEATH_TICK)
      );
      const startR = 520;
      this.hazardRadius = startR - (startR - ARENA_CONFIG.MIN_SAFE_RADIUS) * progress;
    }

    // 1. Apply controls & move tanks
    for (let i = 0; i < 2; i++) {
      const t = this.tanks[i];
      const act = actions[i];

      if (t.shootCooldown > 0) t.shootCooldown--;
      if (t.tackleCooldown > 0) t.tackleCooldown--;

      const turn = clamp(Number(act.turn) || 0, -1, 1);
      const turretTurn = clamp(Number(act.turretTurn) || 0, -1, 1);
      const throttle = clamp(Number(act.throttle) || 0, -1, 1);
      const wantShoot = act.shoot === true || Number(act.shoot) > 0.5;
      const wantTackle = act.tackle === true || Number(act.tackle) > 0.5;

      // Trigger Tackle Dash
      if (wantTackle && t.tackleCooldown === 0 && t.tackleTicksLeft === 0) {
        t.tackleTicksLeft = ARENA_CONFIG.TACKLE_DURATION;
        t.tackleCooldown = ARENA_CONFIG.TACKLE_COOLDOWN;
        const moveSign = throttle < -0.35 ? -1 : 1;
        t.tackleDirX = Math.cos(t.hullAngle) * moveSign;
        t.tackleDirY = Math.sin(t.hullAngle) * moveSign;
        t.tackleHitThisDash = false;
        t.stats.tacklesUsed++;
        this.events.push({
          type: 'tackle_start',
          tankId: i,
          x: t.x,
          y: t.y,
          dx: t.tackleDirX,
          dy: t.tackleDirY
        });
      }

      // Rotate hull & turret
      const hullTurnScale = t.tackleTicksLeft > 0 ? 0.35 : 1.0;
      const dHull = turn * ARENA_CONFIG.HULL_TURN_SPEED * hullTurnScale;
      t.hullAngle = wrapAngle(t.hullAngle + dHull);
      t.turretAngle = wrapAngle(t.turretAngle + turretTurn * ARENA_CONFIG.TURRET_TURN_SPEED);

      // Velocity update
      if (t.tackleTicksLeft > 0) {
        t.tackleTicksLeft--;
        t.vx = t.tackleDirX * ARENA_CONFIG.TACKLE_SPEED;
        t.vy = t.tackleDirY * ARENA_CONFIG.TACKLE_SPEED;
      } else {
        const speedCap = throttle >= 0 ? ARENA_CONFIG.MOVE_SPEED : ARENA_CONFIG.REVERSE_SPEED;
        const targetVx = Math.cos(t.hullAngle) * throttle * speedCap;
        const targetVy = Math.sin(t.hullAngle) * throttle * speedCap;
        t.vx += (targetVx - t.vx) * ARENA_CONFIG.VEL_LERP;
        t.vy += (targetVy - t.vy) * ARENA_CONFIG.VEL_LERP;
      }

      // Apply decaying knockback
      t.x += t.vx + t.knockVx;
      t.y += t.vy + t.knockVy;
      t.knockVx *= 0.78;
      t.knockVy *= 0.78;
      if (Math.abs(t.knockVx) < 0.05) t.knockVx = 0;
      if (Math.abs(t.knockVy) < 0.05) t.knockVy = 0;

      this._resolveTankWallsAndBounds(t);

      // Shoot cannon
      if (
        wantShoot &&
        t.shootCooldown === 0 &&
        t.activeBullets < ARENA_CONFIG.MAX_ACTIVE_BULLETS
      ) {
        t.shootCooldown = ARENA_CONFIG.SHOOT_COOLDOWN;
        t.activeBullets++;
        t.stats.shotsFired++;
        const muzzleDist = ARENA_CONFIG.TANK_RADIUS + 7;
        const bx = t.x + Math.cos(t.turretAngle) * muzzleDist;
        const by = t.y + Math.sin(t.turretAngle) * muzzleDist;
        const bvx = Math.cos(t.turretAngle) * ARENA_CONFIG.BULLET_SPEED;
        const bvy = Math.sin(t.turretAngle) * ARENA_CONFIG.BULLET_SPEED;

        this.bullets.push({
          id: this.nextBulletId++,
          ownerId: i,
          x: bx,
          y: by,
          vx: bvx,
          vy: bvy,
          ttl: ARENA_CONFIG.BULLET_TTL,
          enteredThreatZone: false,
          dodgeCounted: false
        });

        this.events.push({
          type: 'shoot',
          tankId: i,
          x: bx,
          y: by,
          angle: t.turretAngle
        });
      }
    }

    // 2. Tank-vs-Tank Collision & Tackle Impact
    this._resolveTankVsTank();

    // 3. Update Bullets (2 sub-steps to prevent tunneling)
    this._updateBullets();

    // 4. Update Cover status & Sudden-death hazard damage
    const t0 = this.tanks[0];
    const t1 = this.tanks[1];
    const blocked = segmentIntersectsWalls(t0.x, t0.y, t1.x, t1.y, this.walls);
    for (let i = 0; i < 2; i++) {
      const t = this.tanks[i];
      t.inCover = blocked && this._distToNearestWall(t.x, t.y) < ARENA_CONFIG.TANK_RADIUS + 48;
      if (t.inCover) t.stats.coverTicks++;

      if (this.tick > ARENA_CONFIG.SUDDEN_DEATH_TICK) {
        const distCenter = Math.hypot(t.x - this.width * 0.5, t.y - this.height * 0.5);
        if (distCenter > this.hazardRadius) {
          t.hp = Math.max(0, t.hp - ARENA_CONFIG.ZONE_DPS_PER_TICK);
          t.stats.damageTaken += ARENA_CONFIG.ZONE_DPS_PER_TICK;
        }
      }
    }

    // 5. Check match termination
    this._checkTermination();

    return {
      done: this.done,
      winner: this.winner,
      winReason: this.winReason,
      events: this.events
    };
  }

  _distToNearestWall(x, y) {
    let best = Infinity;
    for (let i = 0; i < this.walls.length; i++) {
      const w = this.walls[i];
      const cx = clamp(x, w.x, w.x + w.w);
      const cy = clamp(y, w.y, w.y + w.h);
      const d = Math.hypot(x - cx, y - cy);
      if (d < best) best = d;
    }
    return best;
  }

  _resolveTankWallsAndBounds(t) {
    const r = ARENA_CONFIG.TANK_RADIUS;

    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < this.walls.length; i++) {
        const w = this.walls[i];
        const cx = clamp(t.x, w.x, w.x + w.w);
        const cy = clamp(t.y, w.y, w.y + w.h);
        const dx = t.x - cx;
        const dy = t.y - cy;
        const dSq = dx * dx + dy * dy;

        if (dSq < r * r) {
          if (dSq > 1e-8) {
            const d = Math.sqrt(dSq);
            const nx = dx / d;
            const ny = dy / d;
            const push = r - d;
            t.x += nx * push;
            t.y += ny * push;
            const vn = t.vx * nx + t.vy * ny;
            if (vn < 0) {
              t.vx -= vn * nx;
              t.vy -= vn * ny;
            }
          } else {
            // Center inside rectangle: eject along shortest edge
            const dl = Math.abs(t.x - w.x);
            const dr = Math.abs(w.x + w.w - t.x);
            const dt = Math.abs(t.y - w.y);
            const db = Math.abs(w.y + w.h - t.y);
            const m = Math.min(dl, dr, dt, db);
            if (m === dl) t.x = w.x - r;
            else if (m === dr) t.x = w.x + w.w + r;
            else if (m === dt) t.y = w.y - r;
            else t.y = w.y + w.h + r;
          }
        }
      }

      if (t.x < r) { t.x = r; if (t.vx < 0) t.vx = 0; }
      if (t.x > this.width - r) { t.x = this.width - r; if (t.vx > 0) t.vx = 0; }
      if (t.y < r) { t.y = r; if (t.vy < 0) t.vy = 0; }
      if (t.y > this.height - r) { t.y = this.height - r; if (t.vy > 0) t.vy = 0; }
    }
  }

  _resolveTankVsTank() {
    const t0 = this.tanks[0];
    const t1 = this.tanks[1];
    const minDist = ARENA_CONFIG.TANK_RADIUS * 2;
    let dx = t1.x - t0.x;
    let dy = t1.y - t0.y;
    let dist = Math.hypot(dx, dy);

    if (dist < minDist) {
      if (dist < 1e-5) {
        dx = 1;
        dy = 0;
        dist = 1;
      }
      const nx = dx / dist;
      const ny = dy / dist;
      const overlap = (minDist - dist) * 0.5;

      t0.x -= nx * overlap;
      t0.y -= ny * overlap;
      t1.x += nx * overlap;
      t1.y += ny * overlap;

      const t0Tackling = t0.tackleTicksLeft > 0 && !t0.tackleHitThisDash;
      const t1Tackling = t1.tackleTicksLeft > 0 && !t1.tackleHitThisDash;

      if (t0Tackling && t1Tackling) {
        t0.tackleHitThisDash = true;
        t1.tackleHitThisDash = true;
        this._applyDamage(t0, t1, ARENA_CONFIG.TACKLE_CLASH_DAMAGE);
        this._applyDamage(t1, t0, ARENA_CONFIG.TACKLE_CLASH_DAMAGE);
        t0.knockVx -= nx * ARENA_CONFIG.TACKLE_KNOCKBACK * 0.8;
        t0.knockVy -= ny * ARENA_CONFIG.TACKLE_KNOCKBACK * 0.8;
        t1.knockVx += nx * ARENA_CONFIG.TACKLE_KNOCKBACK * 0.8;
        t1.knockVy += ny * ARENA_CONFIG.TACKLE_KNOCKBACK * 0.8;
        t0.stats.tacklesHit++;
        t1.stats.tacklesHit++;
        this.events.push({
          type: 'tackle_clash',
          x: (t0.x + t1.x) * 0.5,
          y: (t0.y + t1.y) * 0.5
        });
      } else if (t0Tackling) {
        t0.tackleHitThisDash = true;
        t0.tackleTicksLeft = Math.min(t0.tackleTicksLeft, 2);
        this._applyDamage(t0, t1, ARENA_CONFIG.TACKLE_DAMAGE);
        t1.knockVx += nx * ARENA_CONFIG.TACKLE_KNOCKBACK;
        t1.knockVy += ny * ARENA_CONFIG.TACKLE_KNOCKBACK;
        t1.shootCooldown = Math.max(t1.shootCooldown, 12);
        t0.stats.tacklesHit++;
        this.events.push({
          type: 'tackle_hit',
          attackerId: 0,
          victimId: 1,
          x: (t0.x + t1.x) * 0.5,
          y: (t0.y + t1.y) * 0.5
        });
      } else if (t1Tackling) {
        t1.tackleHitThisDash = true;
        t1.tackleTicksLeft = Math.min(t1.tackleTicksLeft, 2);
        this._applyDamage(t1, t0, ARENA_CONFIG.TACKLE_DAMAGE);
        t0.knockVx -= nx * ARENA_CONFIG.TACKLE_KNOCKBACK;
        t0.knockVy -= ny * ARENA_CONFIG.TACKLE_KNOCKBACK;
        t0.shootCooldown = Math.max(t0.shootCooldown, 12);
        t1.stats.tacklesHit++;
        this.events.push({
          type: 'tackle_hit',
          attackerId: 1,
          victimId: 0,
          x: (t0.x + t1.x) * 0.5,
          y: (t0.y + t1.y) * 0.5
        });
      }

      this._resolveTankWallsAndBounds(t0);
      this._resolveTankWallsAndBounds(t1);
    }
  }

  _applyDamage(attacker, victim, rawDmg) {
    const actual = Math.min(victim.hp, rawDmg);
    victim.hp = Math.max(0, victim.hp - rawDmg);
    victim.stats.damageTaken += actual;
    if (attacker) {
      attacker.stats.damageDealt += actual;
    }
    return actual;
  }

  _updateBullets() {
    const hitRadiusSq =
      (ARENA_CONFIG.TANK_RADIUS + ARENA_CONFIG.BULLET_RADIUS) *
      (ARENA_CONFIG.TANK_RADIUS + ARENA_CONFIG.BULLET_RADIUS);
    const threatRadiusSq =
      (ARENA_CONFIG.TANK_RADIUS + 46) * (ARENA_CONFIG.TANK_RADIUS + 46);

    for (let i = this.bullets.length - 1; i >= 0; i--) {
      const b = this.bullets[i];
      b.ttl--;
      let remove = b.ttl <= 0;
      const target = this.tanks[1 - b.ownerId];
      const owner = this.tanks[b.ownerId];

      for (let sub = 0; sub < 2 && !remove; sub++) {
        b.x += b.vx * 0.5;
        b.y += b.vy * 0.5;

        // Arena boundary check
        if (
          b.x < ARENA_CONFIG.BULLET_RADIUS ||
          b.x > this.width - ARENA_CONFIG.BULLET_RADIUS ||
          b.y < ARENA_CONFIG.BULLET_RADIUS ||
          b.y > this.height - ARENA_CONFIG.BULLET_RADIUS
        ) {
          remove = true;
          this.events.push({ type: 'wall_hit', x: b.x, y: b.y });
          break;
        }

        // Wall collision check
        for (let wIdx = 0; wIdx < this.walls.length; wIdx++) {
          const w = this.walls[wIdx];
          if (
            b.x + ARENA_CONFIG.BULLET_RADIUS >= w.x &&
            b.x - ARENA_CONFIG.BULLET_RADIUS <= w.x + w.w &&
            b.y + ARENA_CONFIG.BULLET_RADIUS >= w.y &&
            b.y - ARENA_CONFIG.BULLET_RADIUS <= w.y + w.h
          ) {
            remove = true;
            this.events.push({ type: 'wall_hit', x: b.x, y: b.y });
            break;
          }
        }
        if (remove) break;

        // Target tank collision check
        const dx = target.x - b.x;
        const dy = target.y - b.y;
        const dSq = dx * dx + dy * dy;

        if (dSq <= hitRadiusSq) {
          remove = true;
          owner.stats.shotsHit++;
          this._applyDamage(owner, target, ARENA_CONFIG.BULLET_DAMAGE);
          this.events.push({
            type: 'bullet_hit',
            attackerId: b.ownerId,
            victimId: target.id,
            x: b.x,
            y: b.y
          });
          break;
        }

        // Track near-miss bullet dodging
        if (dSq <= threatRadiusSq) {
          b.enteredThreatZone = true;
        } else if (b.enteredThreatZone && !b.dodgeCounted) {
          const movingAway = (b.x - target.x) * b.vx + (b.y - target.y) * b.vy > 0;
          const targetSpeed = Math.hypot(target.vx, target.vy);
          if (movingAway && (targetSpeed > 1.1 || target.tackleTicksLeft > 0)) {
            b.dodgeCounted = true;
            target.stats.dodges++;
            this.events.push({
              type: 'dodge',
              tankId: target.id,
              x: target.x,
              y: target.y
            });
          }
        }
      }

      if (remove) {
        if (b.enteredThreatZone && !b.dodgeCounted && target.hp > 0) {
          // Dodged into cover/wall right in front of tank
          const dSq = (target.x - b.x) ** 2 + (target.y - b.y) ** 2;
          if (dSq > hitRadiusSq && Math.hypot(target.vx, target.vy) > 0.8) {
            target.stats.dodges++;
          }
        }
        owner.activeBullets = Math.max(0, owner.activeBullets - 1);
        this.bullets.splice(i, 1);
      }
    }
  }

  _checkTermination() {
    const hp0 = this.tanks[0].hp;
    const hp1 = this.tanks[1].hp;

    if (hp0 <= 0 && hp1 <= 0) {
      this.done = true;
      this.winner = -1;
      this.winReason = 'double_ko';
      this.events.push({ type: 'ko', tankId: 0, x: this.tanks[0].x, y: this.tanks[0].y });
      this.events.push({ type: 'ko', tankId: 1, x: this.tanks[1].x, y: this.tanks[1].y });
    } else if (hp1 <= 0) {
      this.done = true;
      this.winner = 0;
      this.winReason = 'ko';
      this.events.push({ type: 'ko', tankId: 1, x: this.tanks[1].x, y: this.tanks[1].y });
    } else if (hp0 <= 0) {
      this.done = true;
      this.winner = 1;
      this.winReason = 'ko';
      this.events.push({ type: 'ko', tankId: 0, x: this.tanks[0].x, y: this.tanks[0].y });
    } else if (this.tick >= this.maxTicks) {
      this.done = true;
      if (Math.abs(hp0 - hp1) > 0.5) {
        this.winner = hp0 > hp1 ? 0 : 1;
        this.winReason = 'timeout_hp';
      } else {
        const dmg0 = this.tanks[0].stats.damageDealt;
        const dmg1 = this.tanks[1].stats.damageDealt;
        if (Math.abs(dmg0 - dmg1) > 0.5) {
          this.winner = dmg0 > dmg1 ? 0 : 1;
          this.winReason = 'timeout_damage';
        } else {
          this.winner = -1;
          this.winReason = 'draw';
        }
      }
    }
  }

  _computeWallRays(tank) {
    const count = ARENA_CONFIG.RAY_COUNT;
    const maxD = ARENA_CONFIG.RAY_MAX_DIST;
    const rays = new Float32Array(count);
    const stepAngle = (Math.PI * 2) / count;

    for (let r = 0; r < count; r++) {
      const ang = tank.hullAngle + r * stepAngle;
      const dx = Math.cos(ang);
      const dy = Math.sin(ang);
      let minDist = maxD;

      // Arena borders
      if (dx > 1e-6) minDist = Math.min(minDist, (this.width - tank.x) / dx);
      else if (dx < -1e-6) minDist = Math.min(minDist, -tank.x / dx);

      if (dy > 1e-6) minDist = Math.min(minDist, (this.height - tank.y) / dy);
      else if (dy < -1e-6) minDist = Math.min(minDist, -tank.y / dy);

      // Obstacles
      for (let w = 0; w < this.walls.length; w++) {
        const d = rayRectDistance(tank.x, tank.y, dx, dy, this.walls[w], minDist);
        if (d < minDist) minDist = d;
      }

      rays[r] = clamp(minDist / maxD, 0, 1);
    }
    return rays;
  }

  getObservation(tankId) {
    const self = this.tanks[tankId];
    const enemy = this.tanks[1 - tankId];

    const dx = enemy.x - self.x;
    const dy = enemy.y - self.y;
    const distance = Math.hypot(dx, dy);
    const worldAngleToEnemy = Math.atan2(dy, dx);
    const bearingToEnemy = wrapAngle(worldAngleToEnemy - self.hullAngle);
    const turretAngleToEnemy = wrapAngle(worldAngleToEnemy - self.turretAngle);
    const hasLineOfSight = !segmentIntersectsWalls(self.x, self.y, enemy.x, enemy.y, this.walls);

    const cosH = Math.cos(-self.hullAngle);
    const sinH = Math.sin(-self.hullAngle);

    const enemyBullets = [];
    const ownBullets = [];

    for (let i = 0; i < this.bullets.length; i++) {
      const b = this.bullets[i];
      if (b.ownerId !== tankId) {
        const bx = b.x - self.x;
        const by = b.y - self.y;
        const dist = Math.hypot(bx, by);
        const relVx = b.vx - self.vx;
        const relVy = b.vy - self.vy;
        const relSpeedSq = relVx * relVx + relVy * relVy;
        // Time (in ticks) until bullet's closest point of approach to self
        const tca = relSpeedSq > 1e-6 ? clamp(-(bx * relVx + by * relVy) / relSpeedSq, 0, 80) : 0;
        const closestX = bx + relVx * tca;
        const closestY = by + relVy * tca;
        const closestDist = Math.hypot(closestX, closestY);
        const headingTowardSelf = tca > 0 && closestDist < ARENA_CONFIG.TANK_RADIUS + 28;

        enemyBullets.push({
          x: b.x,
          y: b.y,
          vx: b.vx,
          vy: b.vy,
          dist,
          // Egocentric coordinates in self hull frame
          relX: bx * cosH - by * sinH,
          relY: bx * sinH + by * cosH,
          relVx: b.vx * cosH - b.vy * sinH,
          relVy: b.vx * sinH + b.vy * cosH,
          timeToClosestApproach: tca,
          closestApproachDist: closestDist,
          headingTowardSelf
        });
      } else {
        ownBullets.push({
          x: b.x,
          y: b.y,
          vx: b.vx,
          vy: b.vy,
          distToEnemy: Math.hypot(enemy.x - b.x, enemy.y - b.y)
        });
      }
    }

    enemyBullets.sort((a, b) => a.dist - b.dist);

    return {
      tick: this.tick,
      maxTicks: this.maxTicks,
      arena: {
        width: this.width,
        height: this.height,
        hazardRadius: this.hazardRadius,
        suddenDeathActive: this.tick > ARENA_CONFIG.SUDDEN_DEATH_TICK
      },
      self: {
        id: self.id,
        x: self.x,
        y: self.y,
        vx: self.vx,
        vy: self.vy,
        speed: Math.hypot(self.vx, self.vy),
        hullAngle: self.hullAngle,
        turretAngle: self.turretAngle,
        hp: self.hp,
        maxHp: self.maxHp,
        shootCooldown: self.shootCooldown,
        maxShootCooldown: ARENA_CONFIG.SHOOT_COOLDOWN,
        tackleCooldown: self.tackleCooldown,
        maxTackleCooldown: ARENA_CONFIG.TACKLE_COOLDOWN,
        tackleTicksLeft: self.tackleTicksLeft,
        activeBullets: self.activeBullets,
        maxActiveBullets: ARENA_CONFIG.MAX_ACTIVE_BULLETS,
        inCover: self.inCover
      },
      enemy: {
        id: enemy.id,
        x: enemy.x,
        y: enemy.y,
        vx: enemy.vx,
        vy: enemy.vy,
        speed: Math.hypot(enemy.vx, enemy.vy),
        hullAngle: enemy.hullAngle,
        turretAngle: enemy.turretAngle,
        hp: enemy.hp,
        maxHp: enemy.maxHp,
        shootCooldown: enemy.shootCooldown,
        maxShootCooldown: ARENA_CONFIG.SHOOT_COOLDOWN,
        tackleCooldown: enemy.tackleCooldown,
        maxTackleCooldown: ARENA_CONFIG.TACKLE_COOLDOWN,
        tackleTicksLeft: enemy.tackleTicksLeft,
        inCover: enemy.inCover,
        distance,
        bearingToEnemy,
        turretAngleToEnemy,
        hasLineOfSight
      },
      enemyBullets,
      ownBullets,
      walls: this.walls,
      wallRays: this._computeWallRays(self)
    };
  }
}
