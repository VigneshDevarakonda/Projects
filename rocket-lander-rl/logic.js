/* Rocket Lander RL — pure logic (physics, reward, neuroevolution).
   Original code. Works in browser (window.RocketLogic) and Node (module.exports). */
(function (root) {
  'use strict';
  var W = 1000, H = 600, PAD_X = 500, PAD_HALF = 70, PAD_Y = 520;
  var GRAVITY = 55, MAIN_THRUST = 125, SIDE_TORQUE = 1.9, SIDE_PUSH = 14;
  var DT = 1 / 30, MAX_STEPS = 900;

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function terrainY(x) {
    if (x >= PAD_X - PAD_HALF && x <= PAD_X + PAD_HALF) return PAD_Y;
    var d = Math.min(Math.abs(x - (PAD_X - PAD_HALF)), Math.abs(x - (PAD_X + PAD_HALF)));
    var blend = clamp(d / 90, 0, 1);
    var hills = 505 + Math.sin(x * 0.011) * 34 + Math.sin(x * 0.0043 + 1.7) * 46 + Math.sin(x * 0.027) * 10;
    return PAD_Y + (hills - PAD_Y) * blend;
  }

  function createState(rng) {
    rng = rng || Math.random;
    return {
      x: 330 + rng() * 340, y: 70 + rng() * 40,
      vx: (rng() - 0.5) * 36, vy: rng() * 8,
      angle: (rng() - 0.5) * 0.16, angVel: 0,
      fuel: 100, steps: 0, done: false, landed: false, crashed: false,
      leftLeg: 0, rightLeg: 0, lastAction: 0
    };
  }

  // actions: 0 nothing, 1 left engine, 2 main engine, 3 right engine
  function stepPhysics(s, action) {
    if (s.done) return s;
    var fuelUsed = 0;
    s.lastAction = action;
    if (action === 2 && s.fuel > 0) {
      s.vx += Math.sin(s.angle) * MAIN_THRUST * DT;
      s.vy -= Math.cos(s.angle) * MAIN_THRUST * DT;
      fuelUsed = 0.55;
    } else if (action === 1 && s.fuel > 0) { // left engine: rotates clockwise-ish, pushes right
      s.angVel += SIDE_TORQUE * DT; s.vx += SIDE_PUSH * DT; fuelUsed = 0.22;
    } else if (action === 3 && s.fuel > 0) { // right engine
      s.angVel -= SIDE_TORQUE * DT; s.vx -= SIDE_PUSH * DT; fuelUsed = 0.22;
    }
    s.fuel = Math.max(0, s.fuel - fuelUsed);
    s.vy += GRAVITY * DT;
    s.vx *= 0.999; s.angVel *= 0.985;
    s.x += s.vx * DT; s.y += s.vy * DT;
    s.angle += s.angVel * DT;
    while (s.angle > Math.PI) s.angle -= 2 * Math.PI;
    while (s.angle < -Math.PI) s.angle += 2 * Math.PI;
    s.steps++;
    var groundL = terrainY(s.x - 16), groundR = terrainY(s.x + 16);
    s.leftLeg = (s.y + 16 >= groundL - 2) ? 1 : 0;
    s.rightLeg = (s.y + 16 >= groundR - 2) ? 1 : 0;
    if (s.x < 8 || s.x > W - 8 || s.y < -40) { s.done = true; s.crashed = true; }
    else if (s.y + 16 >= Math.min(groundL, groundR)) {
      s.y = Math.min(groundL, groundR) - 16;
      s.done = true;
      var onPad = Math.abs(s.x - PAD_X) <= PAD_HALF - 6;
      s.landed = onPad && Math.abs(s.vx) < 38 && s.vy < 48 && Math.abs(s.angle) < 0.28;
      s.crashed = !s.landed;
    } else if (s.steps >= MAX_STEPS) { s.done = true; s.crashed = true; }
    s._fuelUsed = fuelUsed;
    return s;
  }

  function observation(s) {
    return [
      (s.x - PAD_X) / 500,
      (PAD_Y - s.y) / 600,
      s.vx / 100,
      s.vy / 100,
      s.angle / Math.PI,
      s.angVel,
      s.leftLeg,
      s.rightLeg
    ];
  }

  var DEFAULT_WEIGHTS = { distance: 1, speed: 1, tilt: 1, fuel: 1, hover: 0, time: 0.2 };

  function rewardBreakdown(prev, s, action, w) {
    w = w || DEFAULT_WEIGHTS;
    var tx = PAD_X, ty = PAD_Y - 16;
    var prevDist = Math.hypot(prev.x - tx, prev.y - ty);
    var dist = Math.hypot(s.x - tx, s.y - ty);
    var speed = Math.hypot(s.vx, s.vy);
    var b = {
      distance: w.distance * (prevDist - dist) * 0.18,
      speed: -w.speed * speed / 900,
      tilt: -w.tilt * Math.abs(s.angle) * 0.06,
      fuel: -w.fuel * (s._fuelUsed || 0) * 0.06,
      hover: (w.hover > 0 && Math.abs(s.vy) < 12 && s.y < PAD_Y - 60) ? w.hover : 0,
      time: -w.time * 0.05,
      terminal: 0
    };
    if (s.done && s.landed) b.terminal = 200 + s.fuel * 0.4;
    else if (s.done && s.crashed) b.terminal = -120;
    b.total = b.distance + b.speed + b.tilt + b.fuel + b.hover + b.time + b.terminal;
    return b;
  }

  /* ---- Neural net genome: 8 -> 16 (tanh) -> 4 ---- */
  var N_IN = 8, N_HID = 16, N_OUT = 4;
  var GENOME_LEN = N_IN * N_HID + N_HID + N_HID * N_OUT + N_OUT;
  function randomGenome(rng) {
    var g = new Float32Array(GENOME_LEN);
    for (var i = 0; i < GENOME_LEN; i++) g[i] = (rng() * 2 - 1) * 0.9;
    return g;
  }
  function forward(g, obs) {
    var hid = new Float32Array(N_HID), out = new Float32Array(N_OUT), i, j, k = 0;
    for (j = 0; j < N_HID; j++) {
      var sum = 0;
      for (i = 0; i < N_IN; i++) sum += obs[i] * g[k++];
      hid[j] = Math.tanh(sum + g[N_IN * N_HID + j]);
    }
    k = N_IN * N_HID + N_HID;
    for (j = 0; j < N_OUT; j++) {
      var s2 = 0;
      for (i = 0; i < N_HID; i++) s2 += hid[i] * g[k++];
      out[j] = s2;
    }
    // add output biases (last N_OUT genes)
    for (j = 0; j < N_OUT; j++) out[j] += g[GENOME_LEN - N_OUT + j];
    return out;
  }
  function act(g, obs) {
    var out = forward(g, obs), best = 0;
    for (var i = 1; i < N_OUT; i++) if (out[i] > out[best]) best = i;
    return best;
  }

  function evaluateGenome(g, weights, rng, episodes) {
    var total = 0, landings = 0, crashes = 0, e;
    for (e = 0; e < (episodes || 1); e++) {
      var s = createState(rng), ep = 0;
      while (!s.done) {
        var prev = { x: s.x, y: s.y };
        var a = act(g, observation(s));
        stepPhysics(s, a);
        ep += rewardBreakdown(prev, s, a, weights).total;
      }
      total += ep; if (s.landed) landings++; else crashes++;
    }
    return { reward: total / (episodes || 1), landings: landings, crashes: crashes };
  }

  function evolve(pop, fitness, rng, opts) {
    opts = opts || {};
    var eliteN = opts.elite || 8, mutRate = opts.mutationRate || 0.09, mutScale = opts.mutationScale || 0.22;
    var order = pop.map(function (_, i) { return i; }).sort(function (a, b) { return fitness[b] - fitness[a]; });
    var next = [];
    for (var e = 0; e < Math.min(eliteN, pop.length); e++) next.push(new Float32Array(pop[order[e]]));
    function tournament() {
      var best = Math.floor(rng() * pop.length);
      for (var t = 0; t < 3; t++) {
        var c = Math.floor(rng() * pop.length);
        if (fitness[c] > fitness[best]) best = c;
      }
      return pop[best];
    }
    while (next.length < pop.length) {
      var p1 = tournament(), p2 = tournament(), child = new Float32Array(GENOME_LEN);
      for (var i = 0; i < GENOME_LEN; i++) {
        child[i] = rng() < 0.5 ? p1[i] : p2[i];
        if (rng() < mutRate) child[i] += (rng() * 2 - 1) * mutScale;
        child[i] = clamp(child[i], -4, 4);
      }
      next.push(child);
    }
    return { population: next, bestIndex: order[0] };
  }


  /* ---- Mission mode: Earth -> Mars -> Earth (pure, headless-testable) ---- */
  var MISSION_PHASES = ['countdown','launch','cruiseMars','marsDescent','marsSurface',
    'marsLaunch','cruiseEarth','reentry','earthLanding','complete','crashed'];
  var M_GRAVITY = { earth: 55, mars: 32, space: 0 };
  function marsTerrainY(x) {
    if (x >= PAD_X - PAD_HALF && x <= PAD_X + PAD_HALF) return PAD_Y;
    var d = Math.min(Math.abs(x - (PAD_X - PAD_HALF)), Math.abs(x - (PAD_X + PAD_HALF)));
    var blend = clamp(d / 90, 0, 1);
    var hills = 498 + Math.sin(x * 0.009 + 2.1) * 30 + Math.sin(x * 0.005) * 52 + Math.sin(x * 0.031) * 8;
    return PAD_Y + (hills - PAD_Y) * blend;
  }
  function createMission(opts) {
    opts = opts || {};
    return {
      phase: 'countdown', phaseT: 0, t: 0, auto: opts.auto !== false,
      x: PAD_X, y: PAD_Y - 16, vx: 0, vy: 0, angle: 0, angVel: 0,
      fuel: 100, thrusting: false, throttle: 0, rotateInput: 0,
      countdown: 3.2, progress: 0, env: 'earth', gravity: M_GRAVITY.earth,
      landed: false, crashed: false, done: false, reason: '',
      events: [], stats: { maxAltKm: 0, marsTouchdown: null, earthTouchdown: null, fuelUsed: 0 },
      _from: null, _lifted: false
    };
  }
  function setPhase(m, phase) {
    m.phase = phase; m.phaseT = 0; m.progress = 0;
    m.events.push('phase:' + phase);
    if (phase === 'launch' || phase === 'marsLaunch') { m._lifted = false; }
    if (phase === 'cruiseMars' || phase === 'cruiseEarth') {
      m.env = 'space'; m.gravity = 0;
      m._from = { x: m.x, y: m.y, angle: m.angle };
    }
    if (phase === 'marsDescent') {
      m.env = 'mars'; m.gravity = M_GRAVITY.mars;
      m.x = 250; m.y = 70; m.vx = 58; m.vy = 16; m.angle = 0.22; m.angVel = 0; m.landed = false;
    }
    if (phase === 'reentry') {
      m.env = 'earth'; m.gravity = M_GRAVITY.earth;
      m.x = 170; m.y = 40; m.vx = 155; m.vy = 62; m.angle = -0.95; m.angVel = 0; m.landed = false;
    }
  }
  function angleLerp(a, b, t) {
    var d = b - a;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return a + d * t;
  }
  function easeInOut(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }
  // PD guidance: returns {thrust:0..1, rotate:-1..1} to land on pad / fly profile
  function missionAutopilot(m) {
    var targetAngle = 0, thrust = 0;
    if (m.phase === 'launch' || m.phase === 'marsLaunch') {
      var alt = (PAD_Y - 16) - m.y;
      targetAngle = clamp(alt / 900, 0, 1) * 0.42; // gravity turn
      thrust = 1;
    } else if (m.phase === 'reentry') {
      var sp = Math.hypot(m.vx, m.vy);
      targetAngle = Math.atan2(-m.vx, Math.max(m.vy, 1)); // retrograde burn
      thrust = sp > 82 ? 0.9 : 0;
    } else { // descent / landing
      var alt2 = (PAD_Y - 16) - m.y;
      var desVx = clamp((PAD_X - m.x) * 0.38, -58, 58);
      var desVy = clamp(alt2 * 0.42, 7, 68);
      var ax = (desVx - m.vx) * 1.35;
      var ay = (desVy - m.vy) * 1.35;
      var tx = ax, ty = m.gravity - ay; // required thrust vector components
      targetAngle = clamp(Math.atan2(tx, Math.max(ty, 12)), -0.85, 0.85);
      thrust = clamp(Math.hypot(tx, Math.max(ty, 0)) / 130, 0, 1);
      if (alt2 < 26 && Math.abs(m.x - PAD_X) < 40) { targetAngle *= 0.4; }
    }
    var err = targetAngle - m.angle;
    while (err > Math.PI) err -= 2 * Math.PI;
    while (err < -Math.PI) err += 2 * Math.PI;
    var rotate = clamp(err * 3.2 - m.angVel * 1.15, -1, 1);
    return { thrust: thrust, rotate: rotate };
  }
  function missionCrash(m, reason) {
    m.phase = 'crashed'; m.crashed = true; m.done = true; m.reason = reason;
    m.thrusting = false; m.events.push('crashed');
  }
  function stepMission(m, input, dt) {
    if (m.done) return m;
    dt = Math.min(dt || DT, 0.05);
    m.t += dt; m.phaseT += dt;
    input = input || { thrust: 0, rotate: 0 };
    var ctl = m.auto ? missionAutopilot(m) : input;
    m.rotateInput = ctl.rotate || 0;
    var throttle = clamp(ctl.thrust || 0, 0, 1);
    if (m.fuel <= 0) throttle = 0;
    m.throttle = throttle; m.thrusting = throttle > 0.03;

    if (m.phase === 'countdown') {
      m.countdown -= dt; m.thrusting = false; m.throttle = 0;
      if (m.countdown <= 0) { setPhase(m, 'launch'); m.events.push('liftoff'); }
      return m;
    }
    if (m.phase === 'marsSurface') {
      m.thrusting = false; m.throttle = 0;
      m.fuel = Math.min(100, m.fuel + dt * 14); // ISRU refuel on Mars
      if (m.phaseT > 4.2) { setPhase(m, 'marsLaunch'); m.events.push('marsLiftoff'); }
      return m;
    }
    if (m.phase === 'cruiseMars' || m.phase === 'cruiseEarth') {
      var dur = 9, p = clamp(m.phaseT / dur, 0, 1), e = easeInOut(p);
      m.progress = p;
      var dir = m.phase === 'cruiseMars' ? 1 : -1;
      var nx = 500 + dir * (e - 0.5) * 560;
      var ny = 300 - Math.sin(e * Math.PI) * 150;
      m.vx = (nx - m.x) / dt; m.vy = (ny - m.y) / dt;
      m.x = nx; m.y = ny;
      m.angle = angleLerp(m.angle, dir * 1.25, Math.min(1, dt * 1.6));
      m.thrusting = p < 0.12 || p > 0.88; m.throttle = m.thrusting ? 0.7 : 0;
      if (p >= 1) setPhase(m, m.phase === 'cruiseMars' ? 'marsDescent' : 'reentry');
      return m;
    }

    // powered / ballistic flight phases
    var burn = throttle * dt * 2.0;
    m.fuel = Math.max(0, m.fuel - burn); m.stats.fuelUsed += burn;
    m.angVel += m.rotateInput * 2.3 * dt;
    m.angVel *= Math.pow(0.12, dt); // angular damping
    m.angle += m.angVel * dt;
    var thrustAccel = 132 * throttle;
    m.vx += Math.sin(m.angle) * thrustAccel * dt;
    m.vy += (m.gravity - Math.cos(m.angle) * thrustAccel) * dt;
    // atmospheric drag (stronger low + fast: re-entry braking)
    var altNow = (PAD_Y - 16) - m.y;
    var drag = m.env === 'space' ? 0 : clamp(0.55 - altNow / 1600, 0.02, 0.55) * (m.phase === 'reentry' ? 1.9 : 0.35);
    var sp2 = Math.hypot(m.vx, m.vy);
    if (sp2 > 0) { var k = Math.max(0, 1 - drag * sp2 * dt / 260); m.vx *= k; m.vy *= k; }
    m.x += m.vx * dt; m.y += m.vy * dt;
    if (m.x < 24) { m.x = 24; m.vx = Math.abs(m.vx) * 0.4; }
    if (m.x > W - 24) { m.x = W - 24; m.vx = -Math.abs(m.vx) * 0.4; }
    var altKm = Math.max(0, altNow) * 0.14;
    if (altKm > m.stats.maxAltKm) m.stats.maxAltKm = altKm;

    if (m.phase === 'launch' || m.phase === 'marsLaunch') {
      if (m.y < PAD_Y - 60) m._lifted = true;
      var targetAlt = m.phase === 'launch' ? 1250 : 950;
      if (altNow > targetAlt) setPhase(m, m.phase === 'launch' ? 'cruiseMars' : 'cruiseEarth');
      else if (m._lifted && m.y >= PAD_Y - 16 && m.vy > 55) missionCrash(m, 'Fell back to the pad');
      else if (m.y > PAD_Y - 16) { m.y = PAD_Y - 16; if (m.vy > 0) m.vy = 0; }
      return m;
    }
    if (m.phase === 'reentry') {
      if (sp2 < 88 && m.y > 150) setPhase(m, 'earthLanding');
      // fall through to ground check below if it reaches ground fast
      if (m.y + 16 < PAD_Y - 4) return m;
    }
    // descent / landing ground contact
    var groundFn = m.env === 'mars' ? marsTerrainY : terrainY;
    var ground = Math.min(groundFn(m.x - 16), groundFn(m.x + 16));
    if (m.y + 16 >= ground) {
      m.y = ground - 16;
      var onPad = Math.abs(m.x - PAD_X) <= PAD_HALF - 4;
      var gentle = Math.abs(m.vx) < 40 && m.vy < 50 && Math.abs(m.angle) < 0.3;
      var touchSpeed = Math.hypot(m.vx, m.vy);
      if (onPad && gentle) {
        m.landed = true; m.vx = 0; m.vy = 0; m.angVel = 0; m.angle *= 0.25;
        m.thrusting = false; m.throttle = 0;
        if (m.phase === 'marsDescent') {
          m.stats.marsTouchdown = touchSpeed; m.events.push('marsTouchdown');
          setPhase(m, 'marsSurface');
        } else {
          m.stats.earthTouchdown = touchSpeed; m.events.push('earthTouchdown');
          m.phase = 'complete'; m.done = true; m.events.push('complete');
        }
      } else {
        missionCrash(m, !onPad ? 'Missed the landing pad' :
          (Math.abs(m.angle) >= 0.3 ? 'Touched down tilted' : 'Came in too fast'));
      }
    }
    return m;
  }

  var api = {
    W: W, H: H, PAD_X: PAD_X, PAD_HALF: PAD_HALF, PAD_Y: PAD_Y, DT: DT, MAX_STEPS: MAX_STEPS,
    GENOME_LEN: GENOME_LEN, DEFAULT_WEIGHTS: DEFAULT_WEIGHTS,
    mulberry32: mulberry32, clamp: clamp, terrainY: terrainY, createState: createState,
    stepPhysics: stepPhysics, observation: observation, rewardBreakdown: rewardBreakdown,
    randomGenome: randomGenome, forward: forward, act: act,
    evaluateGenome: evaluateGenome, evolve: evolve,
    MISSION_PHASES: MISSION_PHASES, marsTerrainY: marsTerrainY,
    createMission: createMission, stepMission: stepMission, missionAutopilot: missionAutopilot
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.RocketLogic = api;
})(typeof window !== 'undefined' ? window : globalThis);
