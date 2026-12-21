"use strict";
/* Unit tests for the pure game logic. Run with: node --test */
const test = require("node:test");
const assert = require("node:assert/strict");
const L = require("../logic.js");

test("clamp bounds values", () => {
  assert.equal(L.clamp(5, 0, 10), 5);
  assert.equal(L.clamp(-3, 0, 10), 0);
  assert.equal(L.clamp(99, 0, 10), 10);
});

test("wave 1 is the gentle baseline", () => {
  const c = L.waveConfig(1);
  assert.equal(c.enemyCount, 5);
  assert.equal(c.enemyHealth, 30);
  assert.equal(c.bruteEvery, 0);
  assert.equal(c.scoreMultiplier, 1);
});

test("waves scale count, health, speed and damage", () => {
  const a = L.waveConfig(1);
  const b = L.waveConfig(6);
  assert.ok(b.enemyCount > a.enemyCount);
  assert.ok(b.enemyHealth > a.enemyHealth);
  assert.ok(b.enemySpeed > a.enemySpeed);
  assert.ok(b.enemyDamage > a.enemyDamage);
  assert.ok(b.spawnIntervalMs < a.spawnIntervalMs);
});

test("scaling is capped so late waves stay survivable", () => {
  const c = L.waveConfig(100);
  assert.ok(c.enemySpeed <= 150);
  assert.ok(c.spawnIntervalMs >= 420);
});

test("every 5th wave is a brute surge wave", () => {
  assert.equal(L.waveConfig(4).bruteEvery, 0);
  assert.ok(L.waveConfig(5).bruteEvery > 0);
  assert.ok(L.waveConfig(10).bruteEvery > 0);
});

test("invalid wave numbers fall back to wave 1", () => {
  assert.equal(L.waveConfig(0).wave, 1);
  assert.equal(L.waveConfig(NaN).wave, 1);
  assert.equal(L.waveConfig(-7).enemyCount, 5);
});

test("damage reduces health but never below zero", () => {
  assert.equal(L.applyDamage(100, 30), 70);
  assert.equal(L.applyDamage(20, 999), 0);
  assert.equal(L.applyDamage(50, -10), 50); // negative damage ignored
});

test("healing caps at max health", () => {
  assert.equal(L.applyHeal(40, 25), 65);
  assert.equal(L.applyHeal(90, 50), 100);
});

test("oxygen drains over time and faster on later waves", () => {
  assert.ok(L.drainOxygen(100, 10, 1) < 100);
  assert.ok(L.drainOxygen(100, 10, 8) < L.drainOxygen(100, 10, 1));
  assert.equal(L.drainOxygen(5, 9999, 1), 0); // floors at zero
  assert.equal(L.drainOxygen(80, 0, 3), 80); // no time, no drain
});

test("oxygen refill caps at max", () => {
  assert.equal(L.refillOxygen(30, 40), 70);
  assert.equal(L.refillOxygen(90, 40), 100);
});

test("brutes and later waves score more", () => {
  assert.ok(L.scoreForKill(true, 1) > L.scoreForKill(false, 1));
  assert.ok(L.scoreForKill(false, 5) > L.scoreForKill(false, 1));
  assert.equal(L.scoreForKill(false, 1), 100);
});

test("wave clear bonus rewards remaining health and oxygen", () => {
  assert.ok(L.waveClearBonus(2, 100, 100) > L.waveClearBonus(2, 10, 10));
  assert.ok(L.waveClearBonus(3, 50, 50) > L.waveClearBonus(1, 50, 50));
});

test("game over when health or oxygen runs out", () => {
  assert.equal(L.isGameOver(0, 50), true);
  assert.equal(L.isGameOver(50, 0), true);
  assert.equal(L.isGameOver(50, 50), false);
});

test("distance and circle collision", () => {
  assert.equal(L.distance(0, 0, 3, 4), 5);
  assert.equal(L.circlesCollide(0, 0, 10, 15, 0, 10), true);
  assert.equal(L.circlesCollide(0, 0, 10, 25, 0, 10), false);
});
