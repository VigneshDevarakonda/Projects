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

  var api = {
    W: W, H: H, PAD_X: PAD_X, PAD_HALF: PAD_HALF, PAD_Y: PAD_Y, DT: DT, MAX_STEPS: MAX_STEPS,
    GENOME_LEN: GENOME_LEN, DEFAULT_WEIGHTS: DEFAULT_WEIGHTS,
    mulberry32: mulberry32, clamp: clamp, terrainY: terrainY, createState: createState,
    stepPhysics: stepPhysics, observation: observation, rewardBreakdown: rewardBreakdown,
    randomGenome: randomGenome, forward: forward, act: act,
    evaluateGenome: evaluateGenome, evolve: evolve
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.RocketLogic = api;
})(typeof window !== 'undefined' ? window : globalThis);
