/*
 * Parallax | neural afterstate policy
 *
 * The movement head shares its weights across eight trajectories. A competitive
 * (one-hot) output layer encodes throttle, steering and dash jointly. The
 * aiming head uses the displacement of the selected trajectory's first step.
 * Only training computes rewards or gradients.
 */
// Seed 20261215, selected by evaluation at 250-game intervals.
// prettier-ignore
const snapshot = { episodes: 1500, weights: [
  -1.03984892, -0.750386298, -0.12315318, -0.45372951, 0.79500109, -1.20596457, -0.461371511, -0.195031077,
  -0.219704285, 0.113681555, 0.264915019, 0.0810191035, -0.210495859, 0.108133525, -1.68575525, 0.0396535657,
  0.0270450264, 0.0274736173, -0.054270722, 0.0297288932, 0.0479200482, 0.00798627362, 0.0209492445, -0.0139057338,
  -0.0903773531, 0.117889784, 0.0218332354, 0.149178565, 0.0726873875, 0.245946199, 1.0020467, -0.662111282,
  -0.0332198814, -0.487885624, -0.869818389, 0.0725397319, 0.0524233505, 0.263031274, -0.995389223, 0.0583128892,
  0.123068027, -0.619577646, -0.432619274, -0.19964388, -0.240415305, -0.0789707676, -0.0230279658, -0.476905078,
  0.447917342, 0.246290833, 0.165136725, -0.0934239104, 0.265188754, 0.336297661, -0.178642347, 0.0532528199,
  -0.0532112941, -0.253465027, 0.03998252, -0.403984785, 0.109677374, 0.894547939, -0.229458109, 0.763180375,
  -1.15554023, -0.52054745, 0.0908057094, 0.0549384467, 0.180792779, -0.046221599, -0.187506542, -0.413781077,
  0.773945391, 0.0483994782, 0.71170181, 0.477376848, 0.644494593, -0.0366096832, 0.0723247901, 0.0354206301,
  -0.0475149415, 0.0738649219, -0.138522655, 0.232828617, 0.0956623331, -0.42570287, -0.725750208, 0.859290063,
  -0.333268255, 0.00375287398, 0.0117088929, 0.241720155, -0.197941348, 0.216261938, -0.184536532, 0.241158307,
  0.0243757274, -0.416461825, 0.212754875, -0.508957267, -0.134140089, -0.843115747, -0.834456563, 0.820332766,
  0.680768669, 0.812439203, -1.4452765, -0.382075995, -0.154179752, -0.122918665, -0.114911355, 0.0113563379,
  -0.110568367, -0.224928081, 0.02226937, -0.820692062, -0.299581885, 0.00977562182, -0.454599887, 0.25623855,
  0.143615976, -0.322988629, 0.172057122, 0.0226274449, -0.344356656, 0.174644575, 0.268652499, -0.279675186,
  0.23521769, 0.415797621, 0.0662400126, 0.772252083, -0.68756187, 0.285914391, 0.0398821905, 0.0930809602,
  0.175020471, -0.0401660502, -0.321981817, -0.38829568, 0.722063959, 0.307137817, 0.270914584, -0.224004626,
  -0.293632776, -0.0303095672, -0.213237986, 0.0151892863, 0.0540697537, -0.0537837408, 1.04917991, -0.394559085,
  -0.532692313, 0.322898507, -0.330466986, -0.751375377, 0.14742133, 0.0339696817, -0.0126426984, 0.0968195647,
  0.0799172148, -0.27687639, -0.161237851, -0.106356777, 0.107648112, -0.284622163, 0.694745719, 0.0354996175,
  -0.118446045, -0.0447012894, -0.0317573883, 0.00657819677, 0.0838654488, 0.265516758, -0.708502054, -0.00605811458,
  0.264203846, 0.681862235, 0.274370164, 0.233385846, -0.00835783314, 0.0514996797, -0.0114742927, -0.00938384701,
  -0.596540213, -0.336448252, -0.041177582, 0.662281513, 0.474620253, -0.622024298, -0.925596178, 0.00201973203,
  -0.0231546797, 0.0805351287, -0.0814270824, -0.288512975, 0.0384187624, 0.191479087, -0.0472406521, 0.0453388765,
  -0.406521171, -0.114631467, 0.165699497, 0.429826498, 0.120841742, -0.123547792, -0.535106421, -0.752599299,
  0.958460987, -0.0540551171, -0.684420645, -0.512248456, 0.1314307, 0.0682049394, -0.0197075158, 0.0651167333,
  0.0127665065, 0.629018009, 0.611345828, -0.0112031531, -0.52041769, 0.254318118, 0.844009697, -0.0593504943,
  -0.071986571, -0.0379358716, -0.0101887742, -0.037512105, -0.00603960874, 0.180607781, 0.0577395707, -0.238998666,
  -0.180174544, -0.784315705, 0.418498129, -0.0521378294, -0.0899249837, 0.203127593, -0.255485862, -0.0331562236,
  0.0749807507, 0.366364002, -0.49363324, -0.218717277, -0.171793729, -0.187639222, -0.0382511728, 0.289688706,
  -0.214629337, 0.168883398, -0.0694077164, -0.406537473, 0.207018733, -0.258872002, 0.0631449595, 0.0194250681,
  0.0810093582, -0.0463135689, 0.206439242, -0.000781202631, 0.201575741, 0.168148533, 0.328917474, -0.307139754,
  -0.101335421, 0.337144434, -0.122543916, 0.237453893, -0.252644807, -0.286076903, 0.0585298203, 0.634881616,
  0.397751302, -0.262815893, 0.223145828, -0.333099842, 1.4788754, 0.0879987851, 0.202138886, 0.52982986,
  0.332720906, -0.0156493299, 0.0348341353, 0.152167469, 0.102603018, 1.4575485, -0.555654347, 0.0320093408,
  0.350475848, -0.283118248, -0.253742963, 0.177655175, -0.033447776, -0.0815103501, 0.100053929, -0.0662248805,
  0.0613891296, 0.119707391, -0.309161931, -0.392643332, -0.0384001806, -0.351522535, 0.762148619, -0.240680203,
  -0.0566467978, 1.11698508, 0.931559324, 1.00867307, 0.107474677, -0.0645522997, 0.0808344781, 0.0170664527,
  0.115414523, -0.593564391, -0.00867193099, -0.0228855126, -2.02955747, -1.2508738, -0.00130003016, 0.00510431826,
  0.00428861752, 0.00105397822, 0.000505648437, -0.0284412503, 0.999402761
] };

const clip = (x) => (x < -1 ? -1 : x > 1 ? 1 : x);
const unit = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const wrap = (a) => (a > Math.PI ? a - 2 * Math.PI : a < -Math.PI ? a + 2 * Math.PI : a);
const F = (n) => new Float32Array(n);
const TURN = 0.085,
  CT = Math.cos(TURN),
  ST = Math.sin(TURN);
const HORIZON = 18,
  M = 32,
  H = 8,
  A = 9;
// Residual value = linear skip + output bias + sum of H leaky ReLUs.
// The two independent affine aim readouts each include a bias.
const STRIDE = M + 2,
  AIM = M + 1 + H * STRIDE,
  N = AIM + 2 * (A + 1);
const actions = [
  [1, 0, false],
  [1, 1, false],
  [1, -1, false],
  [-1, 0, false],
  [-1, 1, false],
  [-1, -1, false],
  [1, 0, true],
  [-1, 0, true],
];

function randomStream(seed) {
  let x = seed >>> 0;
  return () => {
    x = (x + 0x6d2b79f5) | 0;
    let z = Math.imul(x ^ (x >>> 15), 1 | x);
    z ^= z + Math.imul(z ^ (z >>> 7), 61 | z);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}
function initialize(w, rng) {
  for (let i = 0; i < N; ++i) w[i] = (rng() * 2 - 1) * (i < AIM ? 0.32 : 0.55);
}
function value(w, f, hidden) {
  let v = w[M];
  for (let j = 0; j < M; j++) v += w[j] * f[j];
  for (let i = 0, k = M + 1; i < H; i++, k += STRIDE) {
    let u = w[k + M];
    for (let j = 0; j < M; j++) u += w[k + j] * f[j];
    hidden[i] = u < 0 ? 0.08 * u : u;
    v += hidden[i] * w[k + M + 1];
  }
  return v;
}
function readout(w, k, f) {
  let u = w[k + A];
  for (let j = 0; j < A; j++) u += w[k + j] * f[j];
  return u;
}

// Geometry shared by the two heads. Directions stay in world coordinates
// until projected onto relative axes. No absolute spawn or tank ID inputs.
function blocked(x, y, bx, by, walls, pad = 4) {
  const dx = bx - x,
    dy = by - y,
    ix = 1 / (dx || 1e-12),
    iy = 1 / (dy || 1e-12);
  for (let j = 0; j < walls.length; j++) {
    const r = walls[j];
    const a = (r.x - pad - x) * ix,
      b = (r.x + r.w + pad - x) * ix;
    const c = (r.y - pad - y) * iy,
      d = (r.y + r.h + pad - y) * iy;
    if (Math.max(0, Math.min(a, b), Math.min(c, d)) <= Math.min(1, Math.max(a, b), Math.max(c, d)))
      return true;
  }
  return false;
}
function memory() {
  return {
    tick: -1,
    heading: 0,
    omega: 0,
    kx: 0,
    ky: 0,
    dry: 0,
    hp: 0,
    x: 0,
    y: 0,
    dist: 0,
    cx: 0,
    cy: 0,
    los: false,
    fx: 0,
    fy: 0,
    range: 0,
    center: 0,
    choice: 0,
    choices: 0,
    u: 0,
    z: 0,
    self: {},
    enemy: {},
    local: [],
    geometry: [],
    f: actions.map(() => F(M)),
    h: actions.map(() => F(H)),
    scores: F(8),
    firstX: F(8),
    firstY: F(8),
    aim: F(A),
    fire: F(A),
    bx: F(4),
    by: F(4),
    bvx: F(4),
    bvy: F(4),
    life: F(4),
    count: 0,
    ex: F(HORIZON + 1),
    ey: F(HORIZON + 1),
  };
}

// Keep the inner loops monomorphic across training, live observations and
// browser warm-up. Copy only the physical state the encoders consume.
function copyBody(dst, src) {
  dst.id = src.id;
  dst.x = +src.x;
  dst.y = +src.y;
  dst.vx = +src.vx;
  dst.vy = +src.vy;
  dst.hullAngle = src.hullAngle;
  dst.turretAngle = src.turretAngle;
  dst.hp = src.hp;
  dst.shootCooldown = src.shootCooldown;
  dst.tackleCooldown = src.tackleCooldown;
  dst.tackleTicksLeft = src.tackleTicksLeft;
  return dst;
}
function geometry(m, walls, s) {
  let n = 0;
  for (let j = 0; j < walls.length; j++) {
    const src = walls[j],
      r = m.geometry[j] || (m.geometry[j] = {});
    r.x = src.x;
    r.y = src.y;
    r.w = src.w;
    r.h = src.h;
    // Conservative broad phase for 18 ticks including dash and knockback.
    if (s.x >= r.x - 240 && s.x <= r.x + r.w + 240 && s.y >= r.y - 240 && s.y <= r.y + r.h + 240)
      m.local[n++] = r;
  }
  m.local.length = n;
  m.geometry.length = walls.length;
  return m.geometry;
}

// Integrate a constant-turn velocity estimate, with bounded extrapolation
// after a dash. Clip predicted motion at the faces of adjacent obstacles.
function forecast(m, e, t, walls) {
  const dash = Math.min(e.tackleTicksLeft, t);
  const v = Math.sqrt(e.vx * e.vx + e.vy * e.vy);
  const n = t - dash;
  const speedScale = Math.min(1, 4.2 / (v + 1e-6));
  const theta = m.omega * Math.min(n, 26) * 0.5;
  const scale = (n * speedScale * (1 - 0.15 * theta * theta)) / (1 + Math.max(0, n - 16) * 0.018);
  const along = dash + scale * Math.cos(theta),
    across = scale * Math.sin(theta);
  let x = e.x + along * e.vx - across * e.vy,
    y = e.y + along * e.vy + across * e.vx;
  for (let j = 0; j < walls.length; j++) {
    const r = walls[j];
    if (y > r.y - 16 && y < r.y + r.h + 16) {
      if (e.x <= r.x - 19 && x > r.x - 20) x = r.x - 20;
      if (e.x >= r.x + r.w + 19 && x < r.x + r.w + 20) x = r.x + r.w + 20;
    }
    if (x > r.x - 16 && x < r.x + r.w + 16) {
      if (e.y <= r.y - 19 && y > r.y - 20) y = r.y - 20;
      if (e.y >= r.y + r.h + 19 && y < r.y + r.h + 20) y = r.y + r.h + 20;
    }
  }
  m.fx = Math.max(20, Math.min(940, x));
  m.fy = Math.max(20, Math.min(580, y));
}
function prepare(m, s, e, bullets, walls, tick) {
  const cont = tick > 0 && m.tick === tick - 1;
  m.dry = cont && e.hp >= m.hp ? m.dry + 1 : 0;
  m.hp = e.hp;
  m.omega = cont ? 0.52 * m.omega + 0.48 * clip(wrap(e.hullAngle - m.heading) / TURN) * TURN : 0;
  m.kx = cont ? clip((s.x - m.x - s.vx) / 12) * 9.36 : 0;
  m.ky = cont ? clip((s.y - m.y - s.vy) / 12) * 9.36 : 0;
  m.tick = tick;
  m.heading = e.hullAngle;
  m.x = s.x;
  m.y = s.y;
  const dx = e.x - s.x,
    dy = e.y - s.y;
  m.dist = Math.sqrt(dx * dx + dy * dy);
  m.cx = Math.cos(s.hullAngle);
  m.cy = Math.sin(s.hullAngle);
  m.los = !blocked(s.x, s.y, e.x, e.y, walls);
  let count = 0;
  for (let i = 0; i < bullets.length && count < 4; i++) {
    const b = bullets[i];
    if (b.ownerId === s.id) continue;
    const x = b.x - s.x,
      y = b.y - s.y;
    if (x * x + y * y > 410 * 410) continue;
    let life = HORIZON;
    if (blocked(b.x, b.y, b.x + b.vx * life, b.y + b.vy * life, walls, 4.5)) {
      for (let t = 1; t <= HORIZON; t++) {
        if (blocked(b.x, b.y, b.x + b.vx * t, b.y + b.vy * t, walls, 4.5)) {
          life = t - 1;
          break;
        }
      }
    }
    m.bx[count] = b.x;
    m.by[count] = b.y;
    m.bvx[count] = b.vx;
    m.bvy[count] = b.vy;
    m.life[count] = life;
    count++;
  }
  m.count = count;
  forecast(m, e, HORIZON, walls);
  const ux = (m.fx - e.x) / HORIZON,
    uy = (m.fy - e.y) / HORIZON;
  for (let t = 1; t <= HORIZON; t++) {
    m.ex[t] = e.x + t * ux;
    m.ey[t] = e.y + t * uy;
  }
  m.range = Math.hypot(m.fx - s.x, m.fy - s.y);
  m.center = Math.hypot(s.x - 480, s.y - 300);
}

// Encode short counterfactual paths. The 32 inputs cover shot clearance
// (0-3), impacts and range (4-10), orientation and cover (11-16), reloads
// and motion (17-25), then engagement pressure and dash geometry (26-31).
function trajectory(m, s, e, walls, radius, a) {
  const f = m.f[a],
    act = actions[a];
  const sign = act[0],
    turn = act[1],
    speed = sign > 0 ? 4.2 : -3;
  let x = s.x,
    y = s.y,
    vx = s.vx,
    vy = s.vy,
    ux = m.cx,
    uy = m.cy,
    kx = m.kx,
    ky = m.ky;
  const dash = act[2] ? 13 : s.tackleTicksLeft;
  const dvx = act[2] ? sign * 9.4 * ux : vx,
    dvy = act[2] ? sign * 9.4 * uy : vy;
  let minB = 1e6,
    when = 0,
    ram = 0,
    rammed = 0,
    contact = 0,
    wall = 0,
    minD = 1e6,
    dashD = 1e6;
  for (let t = 1; t <= HORIZON; t++) {
    if (t <= dash) {
      vx = dvx;
      vy = dvy;
    } else {
      if (turn && t <= 12) {
        const u = ux * CT - uy * ST * turn;
        uy = uy * CT + ux * ST * turn;
        ux = u;
      }
      vx += 0.38 * (ux * speed - vx);
      vy += 0.38 * (uy * speed - vy);
    }
    x += vx + kx;
    y += vy + ky;
    kx *= 0.78;
    ky *= 0.78;
    if (x < 20 || x > 940) {
      x = x < 20 ? 20 : 940;
      vx = 0;
      wall++;
    }
    if (y < 20 || y > 580) {
      y = y < 20 ? 20 : 580;
      vy = 0;
      wall++;
    }
    for (let j = 0; j < m.local.length; j++) {
      const r = m.local[j];
      if (x <= r.x - 20 || x >= r.x + r.w + 20 || y <= r.y - 20 || y >= r.y + r.h + 20) continue;
      const dx = x - Math.max(r.x, Math.min(x, r.x + r.w)),
        dy = y - Math.max(r.y, Math.min(y, r.y + r.h));
      const q = dx * dx + dy * dy;
      if (q > 0 && q < 400) {
        const k = 20 / Math.sqrt(q) - 1,
          vn = Math.min(0, vx * dx + vy * dy) / q;
        x += dx * k;
        y += dy * k;
        vx -= vn * dx;
        vy -= vn * dy;
        wall++;
      }
    }
    if (t === 1) {
      m.firstX[a] = x;
      m.firstY[a] = y;
    }
    const dx = x - m.ex[t],
      dy = y - m.ey[t],
      d = dx * dx + dy * dy;
    if (d < minD) minD = d;
    if (t < dash && d < dashD) dashD = d;
    if (d < 1600) {
      contact = 1;
      if (t < dash) ram = 1;
      if (t < e.tackleTicksLeft) rammed = 1;
    }
    for (let j = 0; j < m.count; j++) {
      if (t > m.life[j]) continue;
      const bx = m.bx[j] + t * m.bvx[j] - x,
        by = m.by[j] + t * m.bvy[j] - y;
      const hx = bx - 0.5 * m.bvx[j],
        hy = by - 0.5 * m.bvy[j];
      const q = Math.min(bx * bx + by * by, hx * hx + hy * hy);
      if (q < minB) {
        minB = q;
        when = t;
      }
    }
  }
  const dx = m.ex[HORIZON] - x,
    dy = m.ey[HORIZON] - y;
  const dist = Math.sqrt(dx * dx + dy * dy) + 0.001,
    near = Math.sqrt(minD);
  const clearance = Math.sqrt(minB),
    center = Math.hypot(x - 480, y - 300);
  const occult = blocked(x, y, m.ex[HORIZON], m.ey[HORIZON], walls);
  const cross = (ux * dy - uy * dx) / dist;
  const relative = clip((s.hp - e.hp) / 20);
  f[0] = +(clearance < 25.5);
  f[1] = unit((32 - clearance) / 7);
  f[2] = unit((55 - clearance) / 30);
  f[3] = f[1] * (1 - when / HORIZON);
  f[4] = ram;
  f[5] = rammed;
  f[6] = +act[2];
  f[7] = unit((148 - near) / 100);
  f[8] = unit((162 - dist) / 112);
  f[9] = clip((m.range - dist) / 100);
  f[10] = clip((Math.max(195, m.range) - Math.max(195, dist)) / 100);
  f[11] = Math.abs(cross);
  f[12] = unit(wall / 10);
  f[13] = clip((m.center - center) / 100);
  f[14] = unit((center - radius + 65) / 80);
  f[15] = +occult;
  f[16] = +m.los;
  f[17] = s.shootCooldown / 20;
  f[18] = e.shootCooldown / 20;
  f[19] = unit(e.tackleCooldown / 40);
  f[20] = relative;
  f[21] = unit(dist / 500);
  f[22] = sign;
  f[23] = turn * turn;
  f[24] = contact;
  f[25] = unit((340 - dist) / 150) * Math.abs(cross);
  const urgency = unit((m.dry - 110) / 130 - relative);
  f[26] = urgency;
  f[27] = urgency * f[9];
  f[28] = urgency * f[8];
  f[29] = urgency * unit((330 - dist) / 170) * (1 - Math.abs(cross)) * unit((30 - s.tackleCooldown) / 25);
  f[30] = unit((47 - Math.sqrt(dashD)) / 24);
  f[31] = ram * unit((14 - e.shootCooldown) / 9) * unit((m.dist - 65) / 55);
  return f;
}

// Angular decomposition in turret-rate units. Solve the flight time twice
// because the target can be moving along the line of sight as well as across it.
function aimFeatures(m, s, e, walls, a) {
  const x = m.firstX[a],
    y = m.firstY[a];
  const b = Math.atan2(e.y - s.y, e.x - s.x);
  const c = Math.atan2(e.y - y, e.x - x);
  let t = Math.max(1, (m.dist - 29) / 10.8);
  forecast(m, e, t, walls);
  t = Math.max(1, (Math.hypot(m.fx - x, m.fy - y) - 29) / 10.8);
  forecast(m, e, t, walls);
  const p = Math.atan2(m.fy - y, m.fx - x);
  const f = m.aim,
    g = m.fire;
  f[0] = clip(wrap(b - s.turretAngle) / 0.91) * 7;
  f[1] = wrap(c - b) / 0.13;
  f[2] = wrap(p - c) / 0.13;
  f[3] = clip((e.vy * Math.cos(c) - e.vx * Math.sin(c)) / 4.2);
  f[4] = m.omega / TURN;
  f[5] = unit(t / 30);
  f[6] = e.tackleTicksLeft / 13;
  f[7] = unit((200 - m.dist) / 150);
  f[8] = f[2] * unit((m.dry - 115) / 85) * unit((30 - t) / 12) * (1 - f[6]);
  const angle = Math.abs(wrap(p - s.turretAngle));
  g[0] = unit(angle / 0.65);
  g[1] = unit((Math.max(0, angle - 0.13) * m.dist) / 40);
  g[2] = +blocked(x, y, m.fx, m.fy, walls);
  g[3] = +m.los;
  g[4] = f[5];
  g[5] = f[7];
  g[6] = Math.abs(f[2]) / 4;
  g[7] = e.tackleTicksLeft / 13;
  g[8] = unit((m.dry - 115) / 85);
}
function forward(w, m, self, enemy, bullets, rects, tick, radius) {
  const s = copyBody(m.self, self),
    e = copyBody(m.enemy, enemy);
  const walls = geometry(m, rects, s);
  prepare(m, s, e, bullets, walls, tick);
  const count = s.tackleCooldown <= 1 && !s.tackleTicksLeft ? 8 : 6;
  let best = 0;
  for (let i = 0; i < count; i++) {
    const f = trajectory(m, s, e, walls, radius, i);
    m.scores[i] = value(w, f, m.h[i]);
    if (m.scores[i] > m.scores[best]) best = i;
  }
  m.choice = best;
  m.choices = count;
  aimFeatures(m, s, e, walls, best);
  const out = actions[best];
  m.u = readout(w, AIM, m.aim);
  m.z = readout(w, AIM + A + 1, m.fire);
  return { throttle: out[0], turn: out[1], tackle: out[2], turretTurn: clip(m.u), shoot: m.z > 0 };
}

// Training only. Fit the action values to discounted short rollout returns.
// The costs of losing cover and of entering close range depend on reloads,
// health advantage and the availability of the other tank's dash.
function rolloutReturn(f) {
  const hit = 1.1 * f[0] + 0.81 * f[1] + 0.09 * f[2] + 0.42 * f[3];
  const impact = 0.94 * f[4] + 1.12 * f[30] - 0.84 * f[31] - 1.54 * f[5] - 0.49 * f[6];
  const exposure = (0.32 - 0.23 * f[19]) * f[7] + (0.21 + 0.15 * f[20] - 0.16 * f[18]) * f[8];
  const progress = (0.1 - 0.09 * f[20] + 0.13 * (1 - f[16])) * f[9] + 0.27 * f[10];
  const cover = f[15] * (0.25 * f[17] - 0.13 * f[18] - 0.14 + 0.12 * f[20]);
  return (
    -hit +
    impact -
    exposure +
    progress +
    cover +
    0.08 * f[11] +
    0.12 * f[25] +
    0.15 * f[27] +
    0.11 * f[28] +
    0.26 * f[29] -
    0.22 * f[12] +
    0.105 * f[13] -
    1.8 * f[14] +
    0.022 * f[22] -
    0.024 * f[23] -
    0.1 * f[24]
  );
}
function optimizer() {
  return {
    g: F(N),
    mu: F(N),
    nu: F(N),
    step: 0,
    n: 0,
    loss: 0,
    samples: 0,
    ring: Array.from({ length: 32 }, () => ({ f: F(A), due: -1 })),
  };
}
function gradients(w, m, opt, i) {
  const g = opt.g,
    f = m.f[i],
    h = m.h[i];
  const d = m.scores[i] - rolloutReturn(f);
  opt.loss += d * d;
  opt.samples++;
  for (let j = 0; j < M; j++) g[j] += d * f[j];
  g[M] += d;
  for (let j = 0, k = M + 1; j < H; j++, k += STRIDE) {
    const du = d * w[k + M + 1] * (h[j] < 0 ? 0.08 : 1);
    for (let l = 0; l < M; l++) g[k + l] += du * f[l];
    g[k + M] += du;
    g[k + M + 1] += d * h[j];
  }
}
// Balance the rare close-range and shrinking-zone samples. Re-simulate
// one trajectory from the same hull pose against a nearby counterfactual target.
// This changes neither the live match nor its recorded result.
function augment(w, m, opt, rng, s, e, walls) {
  const sign = rng() < 0.5 ? 1 : -1;
  const a = rng() < 0.5 ? (sign > 0 ? 6 : 7) : Math.floor(rng() * 6);
  const d = 50 + rng() * 140,
    lateral = (rng() - 0.5) * 100;
  const closing = rng() < 0.25,
    v = closing ? 9.4 : rng() * 8 - 4;
  const vx = rng() * 5 - 2.5;
  const tx = s.x + sign * m.cx * d - m.cy * lateral,
    ty = s.y + sign * m.cy * d + m.cx * lateral;
  const enemy = {
    x: tx,
    y: ty,
    hp: e.hp,
    tackleCooldown: closing ? 70 : e.tackleCooldown,
    shootCooldown: e.shootCooldown,
    tackleTicksLeft: closing ? 12 : 0,
  };
  for (let t = 1; t <= HORIZON; t++) {
    m.ex[t] = tx - t * (sign * m.cx * v + m.cy * vx);
    m.ey[t] = ty - t * (sign * m.cy * v - m.cx * vx);
  }
  m.range = Math.hypot(m.ex[HORIZON] - s.x, m.ey[HORIZON] - s.y);
  m.dist = Math.hypot(tx - s.x, ty - s.y);
  const radius = 170 + rng() * 435;
  const f = trajectory(m, s, enemy, walls, radius, a);
  m.scores[a] = value(w, f, m.h[a]);
  gradients(w, m, opt, a);
}
function leadGradient(w, opt, f, error, scale) {
  const d = (scale * error) / (1 + f[0] * f[0]);
  for (let j = 0; j < A; j++) opt.g[AIM + j] += d * f[j];
  opt.g[AIM + A] += d;
  opt.loss += d * d;
  opt.samples++;
}
// Delayed supervision. At the predicted time of arrival, the observed
// target position supplies an angle label even if we never fired.
function hindsight(w, opt, e, tick) {
  for (let i = 0; i < 32; i++) {
    const row = opt.ring[i];
    if (row.due !== tick) continue;
    const label = wrap(Math.atan2(e.y - row.y, e.x - row.x) - row.angle) / 0.13;
    const err = readout(w, AIM, row.f) - label;
    leadGradient(w, opt, row.f, clip(err / 1.8) * 1.8, 0.38);
  }
}
function learn(w, m, opt, rng, s, e, walls) {
  const g = opt.g;
  gradients(w, m, opt, m.choice);
  gradients(w, m, opt, Math.floor(rng() * m.choices));
  gradients(w, m, opt, m.choices - 1 - Math.floor(rng() * 2));
  if (rng() < 0.45) augment(w, m, opt, rng, s, e, walls);
  // Predict the angular correction and the reachable firing aperture.
  // Normalized squared error keeps large off-axis samples stable.
  const f = m.aim,
    b = m.fire;
  const row = opt.ring[(m.tick >> 2) & 31];
  row.x = m.firstX[m.choice];
  row.y = m.firstY[m.choice];
  row.angle = s.turretAngle;
  row.f.set(f);
  row.due = m.tick + Math.max(1, Math.round((Math.hypot(m.fx - row.x, m.fy - row.y) - 29) / 10.8));
  const target = f[0] + f[1] + f[2] - 0.6 * f[8];
  leadGradient(w, opt, f, m.u - target, 0.85);
  const dz = m.z - (1 - 2 * b[1] - 1.25 * b[2]);
  opt.loss += dz * dz;
  opt.samples++;
  for (let j = 0; j < A; j++) g[AIM + A + 1 + j] += dz * b[j];
  g[N - 1] += dz;
  opt.n++;
}
function update(w, opt) {
  if (!opt.n) return;
  const step = ++opt.step;
  const rate = 0.013 / Math.sqrt(1 + step / 390);
  const factor = (rate * Math.sqrt(1 - Math.pow(0.995, step))) / (1 - Math.pow(0.9, step));
  for (let j = 0; j < N; j++) {
    const d = opt.g[j] / opt.n;
    const mu = (opt.mu[j] = 0.9 * opt.mu[j] + 0.1 * d);
    const nu = (opt.nu[j] = 0.995 * opt.nu[j] + 0.005 * d * d);
    w[j] -= (factor * mu) / (Math.sqrt(nu) + 1e-6);
    opt.g[j] = 0;
  }
  opt.n = 0;
}

// Training sparring partners vary their curvature, aggressiveness and lead.
// They never provide actions or weights to the learner.
function partner(s, e, tick, style, phase) {
  const dx = e.x - s.x,
    dy = e.y - s.y,
    d = Math.hypot(dx, dy);
  const flight = Math.max(0, (d - 28) / 10.8) * (style % 3) * 0.47;
  const aim = Math.atan2(dy + e.vy * flight, dx + e.vx * flight);
  const bearing = Math.atan2(dy, dx),
    side = phase > 0.5 ? 1 : -1;
  const offset =
    style === 0 || style === 4
      ? 0
      : style === 1
        ? Math.sin(tick * 0.055) * 1.25
        : side * Math.max(0, Math.min(2.1, 1.55 + (220 - d) / 165));
  return {
    throttle: style === 3 ? Math.sin(tick * 0.07 + phase * 6) : 1,
    turn: clip(wrap(wrap(bearing + offset) - s.hullAngle) * 8),
    turretTurn: clip(wrap(aim - s.turretAngle) / 0.13),
    shoot: true,
    tackle: d < (style === 4 ? 190 : 136) && Math.abs(wrap(bearing - s.hullAngle)) < 0.26,
  };
}

// Compile the trajectory loop once at factory initialization, outside the
// frame budget. This scratch state is discarded without any learning.
let ready = false;
function warmUp(w) {
  const m = memory();
  const s = {
    id: 0,
    x: 300.1,
    y: 260.2,
    vx: 2.1,
    vy: 1.2,
    hullAngle: 0.3,
    turretAngle: 0.2,
    hp: 100,
    shootCooldown: 3,
    tackleCooldown: 0,
    tackleTicksLeft: 0,
  };
  const e = { ...s, id: 1, x: 640.5, y: 355.2 };
  const walls = [
    { x: 250, y: 150, w: 195, h: 64 },
    { x: 540, y: 360, w: 195, h: 64 },
  ];
  const shots = [{ x: 470.3, y: 262.1, vx: -10.8, vy: 0.1 }];
  for (let t = 0; t < 192; t++) {
    s.hullAngle += 0.14;
    s.x = 22.1 + ((t * 83) % 916);
    s.y = 23.2 + ((t * 61) % 553);
    s.shootCooldown = t % 20;
    s.tackleTicksLeft = t % 14;
    s.tackleCooldown = t % 5 ? t % 75 : 0;
    e.x = s.x + 40 + (t % 50) + (t % 2) * 260;
    e.y = s.y + 5;
    e.tackleTicksLeft = t % 13;
    e.hp = 100 - Math.floor(t / 20) * 0.1;
    e.shootCooldown = t % 20;
    e.tackleCooldown = t % 75;
    shots[0].x = s.x + 110;
    shots[0].y = s.y + 3;
    forward(w, m, s, e, shots, walls, t, 500);
  }
  ready = true;
}

export function createTankAgent() {
  const w = F(N),
    live = memory(),
    rival = memory();
  let episodes = snapshot.episodes,
    rng = randomStream(7321),
    opt = optimizer();
  let frozen = null;
  w.set(snapshot.weights);
  if (!ready) warmUp(w);
  function resetMatch() {
    live.tick = -1;
  }
  function resetWeights(seed = Date.now()) {
    rng = randomStream(seed);
    initialize(w, rng);
    episodes = 0;
    opt = optimizer();
    frozen = null;
    resetMatch();
  }
  function act(obs) {
    return forward(
      w,
      live,
      obs.self,
      obs.enemy,
      obs.enemyBullets,
      obs.walls,
      obs.tick,
      obs.arena.hazardRadius,
    );
  }
  function trainEpisode(ArenaEngine, episodeIndex = 0, totalEpisodes = 500, opponentFn = null) {
    const game = new ArenaEngine({ seed: Math.floor(rng() * 4294967296) });
    const side = episodes % 2,
      s = game.tanks[side],
      e = game.tanks[1 - side];
    resetMatch();
    rival.tick = -1;
    const phase = rng(),
      style = Math.floor(rng() * 5);
    if (episodes >= 40 && (!frozen || episodes % 32 === 0)) frozen = w.slice();
    const duel = frozen && episodes % 11 === 7;
    opt.loss = 0;
    opt.samples = 0;
    for (const row of opt.ring) row.due = -1;
    while (!game.done) {
      // The engine already stores the fields we need. Skip building unused
      // wall rays and allocating full observations in the inner training loop.
      const a = forward(w, live, s, e, game.bullets, game.walls, game.tick, game.hazardRadius);
      const b = opponentFn
        ? opponentFn(game.getObservation(1 - side))
        : duel
          ? forward(frozen, rival, e, s, game.bullets, game.walls, game.tick, game.hazardRadius)
          : partner(e, s, game.tick, style, phase);
      if (game.tick % 4 === 0) learn(w, live, opt, rng, s, e, game.walls);
      if (side === 0) game.step(a, b);
      else game.step(b, a);
      hindsight(w, opt, e, game.tick);
      if (opt.n >= 10 && (game.tick % 4 === 0 || game.done)) update(w, opt);
    }
    update(w, opt);
    episodes++;
    resetMatch();
    const { damageDealt, damageTaken, dodges, tacklesHit } = s.stats;
    const won = game.winner === side;
    const reward =
      damageDealt - damageTaken + 2 * dodges + 3 * tacklesHit + (won ? 50 : game.winner === -1 ? 0 : -50);
    return { reward, won, loss: opt.loss / Math.max(1, opt.samples), damageDealt, dodges, tacklesHit };
  }
  function getMeta() {
    return {
      name: 'Parallax',
      architecture: '8-way shared 32-8-1 residual leaky ReLU + dual 9-1 aim heads',
      algorithm: 'Rollout regression + hindsight aim learning + Adam + historical self-play',
      paramCount: N,
      episodesTrained: episodes,
    };
  }
  return { getMeta, resetWeights, resetMatch, act, trainEpisode };
}
