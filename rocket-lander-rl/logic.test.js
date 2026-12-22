const test = require('node:test');
const assert = require('node:assert');
const L = require('./logic.js');

test('observation has 8 numbers', () => {
  const s = L.createState(L.mulberry32(1));
  const o = L.observation(s);
  assert.strictEqual(o.length, 8);
  o.forEach(v => assert.ok(Number.isFinite(v)));
});

test('terrain pad is flat', () => {
  assert.strictEqual(L.terrainY(L.PAD_X), L.PAD_Y);
  assert.strictEqual(L.terrainY(L.PAD_X - L.PAD_HALF), L.PAD_Y);
  assert.strictEqual(L.terrainY(L.PAD_X + L.PAD_HALF), L.PAD_Y);
});

test('gravity pulls down, main engine pushes up', () => {
  const a = L.createState(L.mulberry32(2)); a.angle = 0; a.vy = 0;
  L.stepPhysics(a, 0); assert.ok(a.vy > 0);
  const b = L.createState(L.mulberry32(2)); b.angle = 0; b.vy = 0;
  L.stepPhysics(b, 2); assert.ok(b.vy < a.vy);
  assert.ok(b.fuel < 100);
});

test('gentle pad touchdown lands, fast touchdown crashes', () => {
  const s = L.createState(L.mulberry32(3));
  Object.assign(s, {x: L.PAD_X, y: L.PAD_Y - 16.5, vx: 0, vy: 20, angle: 0});
  L.stepPhysics(s, 0);
  assert.ok(s.done && s.landed);
  const f = L.createState(L.mulberry32(3));
  Object.assign(f, {x: L.PAD_X, y: L.PAD_Y - 16.5, vx: 0, vy: 160, angle: 0});
  L.stepPhysics(f, 0);
  assert.ok(f.done && f.crashed);
});

test('reward: landing beats crashing, hover bonus pays', () => {
  const prev = {x: L.PAD_X, y: L.PAD_Y - 40};
  const landed = Object.assign(L.createState(L.mulberry32(4)),
    {x: L.PAD_X, y: L.PAD_Y - 16, done: true, landed: true, crashed: false, _fuelUsed: 0});
  const crashed = Object.assign({}, landed, {landed: false, crashed: true});
  assert.ok(L.rewardBreakdown(prev, landed, 0).total > L.rewardBreakdown(prev, crashed, 0).total);
  const hover = Object.assign(L.createState(L.mulberry32(4)), {vy: 0, y: 200, _fuelUsed: 0});
  const w = Object.assign({}, L.DEFAULT_WEIGHTS, {hover: 1});
  assert.strictEqual(L.rewardBreakdown({x: hover.x, y: hover.y}, hover, 0, w).hover, 1);
});

test('random agent episodes terminate', () => {
  const rng = L.mulberry32(9);
  for (let e = 0; e < 25; e++) {
    const s = L.createState(rng);
    while (!s.done) L.stepPhysics(s, Math.floor(rng() * 4));
    assert.ok(s.steps <= L.MAX_STEPS);
  }
});

test('neuroevolution improves and learns to land', () => {
  const rng = L.mulberry32(42);
  let pop = Array.from({length: 60}, () => L.randomGenome(rng));
  let firstAvg = null, best = -Infinity, landings = 0;
  for (let gen = 0; gen < 30; gen++) {
    const fits = []; landings = 0;
    for (const g of pop) {
      const r = L.evaluateGenome(g, L.DEFAULT_WEIGHTS, L.mulberry32(777), 3);
      fits.push(r.reward); landings += r.landings;
    }
    const avg = fits.reduce((a, b) => a + b, 0) / fits.length;
    if (gen === 0) firstAvg = avg;
    best = Math.max(...fits);
    pop = L.evolve(pop, fits, rng).population;
    if (gen === 29) assert.ok(avg > firstAvg + 80, `avg ${firstAvg} -> ${avg}`);
  }
  assert.ok(best > 150, 'best genome should land: ' + best);
  assert.ok(landings > 20, 'population should land often: ' + landings);
});
