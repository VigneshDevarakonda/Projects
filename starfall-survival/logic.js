/*
 * Starfall Survival — pure game logic.
 *
 * Everything in this file is deterministic and side-effect free so it can be
 * unit-tested in Node (`node --test`) and reused unchanged in the browser.
 * The rendering / input layer (script.js) owns all mutable game state and
 * calls into these helpers for balancing decisions.
 */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api; // Node / tests
  } else {
    root.StarfallLogic = api; // browser
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var MAX_HEALTH = 100;
  var MAX_OXYGEN = 100;

  /** Clamp `value` into the inclusive range [min, max]. */
  function clamp(value, min, max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
  }

  /**
   * Difficulty curve for a wave (1-based).
   * Enemy count, speed, health and spawn rate all scale up, with caps so
   * late waves stay challenging rather than impossible.
   */
  function waveConfig(wave) {
    var w = Math.max(1, Math.floor(wave) || 1);
    return {
      wave: w,
      enemyCount: 5 + (w - 1) * 3, // 5, 8, 11, 14, ...
      enemyHealth: 30 + (w - 1) * 12, // hits to kill grow slowly
      enemySpeed: Math.min(52 + (w - 1) * 7, 150), // px/sec, capped
      enemyDamage: 6 + Math.floor((w - 1) * 1.5), // per contact hit
      spawnIntervalMs: Math.max(1400 - (w - 1) * 130, 420),
      // Every 5th wave is a "surge": fewer, much tougher brutes mixed in.
      bruteEvery: w % 5 === 0 ? 4 : 0, // every Nth spawn is a brute (0 = none)
      bruteHealthMultiplier: 4,
      bruteDamageMultiplier: 2.5,
      scoreMultiplier: 1 + (w - 1) * 0.25,
    };
  }

  /** Apply damage to a health pool; never drops below 0. Returns new health. */
  function applyDamage(health, damage) {
    return clamp(health - Math.max(0, damage), 0, MAX_HEALTH);
  }

  /** Heal a health pool; never exceeds the maximum. Returns new health. */
  function applyHeal(health, amount) {
    return clamp(health + Math.max(0, amount), 0, MAX_HEALTH);
  }

  /**
   * Oxygen drains at a steady rate (per second). Sprinting / firing is free;
   * the pressure comes from having to break off and grab canisters.
   * Drain speeds up slightly each wave.
   */
  function oxygenDrainPerSecond(wave) {
    var w = Math.max(1, Math.floor(wave) || 1);
    return Math.min(1.15 + (w - 1) * 0.08, 2.4);
  }

  /** Oxygen after `dtSeconds` of drain. Returns new oxygen (0..100). */
  function drainOxygen(oxygen, dtSeconds, wave) {
    return clamp(oxygen - oxygenDrainPerSecond(wave) * Math.max(0, dtSeconds), 0, MAX_OXYGEN);
  }

  /** Refill oxygen from a canister. Returns new oxygen (0..100). */
  function refillOxygen(oxygen, amount) {
    return clamp(oxygen + Math.max(0, amount), 0, MAX_OXYGEN);
  }

  /**
   * Score for a kill. Brutes are worth more; later waves multiply score so
   * surviving deep into a run is rewarded.
   */
  function scoreForKill(isBrute, wave) {
    var base = isBrute ? 250 : 100;
    return Math.round(base * waveConfig(wave).scoreMultiplier);
  }

  /** Bonus awarded for clearing a wave, scaled by remaining health/oxygen. */
  function waveClearBonus(wave, health, oxygen) {
    var w = Math.max(1, Math.floor(wave) || 1);
    return Math.round(150 * w + clamp(health, 0, MAX_HEALTH) + clamp(oxygen, 0, MAX_OXYGEN));
  }

  /** True when the run is over (health or oxygen exhausted). */
  function isGameOver(health, oxygen) {
    return health <= 0 || oxygen <= 0;
  }

  /** Euclidean distance between two points (used for collisions / aiming). */
  function distance(x1, y1, x2, y2) {
    var dx = x2 - x1;
    var dy = y2 - y1;
    return Math.sqrt(dx * dx + dy * dy);
  }

  /** Circle-vs-circle collision test. */
  function circlesCollide(x1, y1, r1, x2, y2, r2) {
    return distance(x1, y1, x2, y2) < r1 + r2;
  }

  return {
    MAX_HEALTH: MAX_HEALTH,
    MAX_OXYGEN: MAX_OXYGEN,
    clamp: clamp,
    waveConfig: waveConfig,
    applyDamage: applyDamage,
    applyHeal: applyHeal,
    oxygenDrainPerSecond: oxygenDrainPerSecond,
    drainOxygen: drainOxygen,
    refillOxygen: refillOxygen,
    scoreForKill: scoreForKill,
    waveClearBonus: waveClearBonus,
    isGameOver: isGameOver,
    distance: distance,
    circlesCollide: circlesCollide,
  };
});
