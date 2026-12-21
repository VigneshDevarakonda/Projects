/*
 * Starfall Survival — rendering, input and game loop.
 *
 * All balancing maths lives in logic.js (pure + unit-tested). This file owns
 * the mutable state, draws everything with Canvas 2D (no image assets), and
 * handles keyboard / mouse / touch input.
 */
(function () {
  "use strict";

  var L = window.StarfallLogic;
  var W = 960;
  var H = 540;
  var GROUND_Y = 452; // horizon line; playfield is the whole arena

  var canvas = document.getElementById("game");
  var ctx = canvas.getContext("2d");
  var stage = document.getElementById("stage");

  var el = {
    hud: document.getElementById("hud"),
    healthFill: document.getElementById("healthFill"),
    oxygenFill: document.getElementById("oxygenFill"),
    waveLabel: document.getElementById("waveLabel"),
    scoreLabel: document.getElementById("scoreLabel"),
    enemiesLabel: document.getElementById("enemiesLabel"),
    banner: document.getElementById("banner"),
    startScreen: document.getElementById("startScreen"),
    pauseScreen: document.getElementById("pauseScreen"),
    gameOverScreen: document.getElementById("gameOverScreen"),
    gameOverReason: document.getElementById("gameOverReason"),
    finalStats: document.getElementById("finalStats"),
    bestLabel: document.getElementById("bestLabel"),
  };

  /* ---------------- State ---------------- */
  var state = "menu"; // menu | playing | paused | gameover
  var player, enemies, bullets, particles, canisters, floaters;
  var wave, score, kills, toSpawn, spawnTimer, waveDelay, shake, flashRed, time;
  var keys = {};
  var mouse = { x: W / 2 + 120, y: H / 2, down: false };
  var touchMove = null; // {id, ox, oy, dx, dy}
  var touchFire = false;
  var best = Number(localStorage.getItem("starfall-best") || 0);

  function resetRun() {
    player = {
      x: W / 2, y: H / 2 + 60, r: 17, speed: 235,
      health: L.MAX_HEALTH, oxygen: L.MAX_OXYGEN,
      aim: 0, fireCooldown: 0, hurtCooldown: 0, walkPhase: 0, moving: false,
    };
    enemies = []; bullets = []; particles = []; canisters = []; floaters = [];
    wave = 0; score = 0; kills = 0; toSpawn = 0;
    spawnTimer = 0; waveDelay = 0.6; shake = 0; flashRed = 0; time = 0;
    nextWave();
  }

  function nextWave() {
    wave += 1;
    var cfg = L.waveConfig(wave);
    toSpawn = cfg.enemyCount;
    spawnTimer = 0.4;
    showBanner(cfg.bruteEvery ? "⚠ WAVE " + wave + " — SURGE ⚠" : "WAVE " + wave);
    spawnCanister(); // one guaranteed canister per wave, plus drops
  }

  var bannerTimer = null;
  function showBanner(text) {
    el.banner.textContent = text;
    el.banner.hidden = false;
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(function () { el.banner.hidden = true; }, 1700);
  }

  /* ---------------- Spawning ---------------- */
  function spawnEnemy() {
    var cfg = L.waveConfig(wave);
    var spawnedThisWave = cfg.enemyCount - toSpawn;
    var isBrute = cfg.bruteEvery > 0 && (spawnedThisWave + 1) % cfg.bruteEvery === 0;
    // Spawn at a random edge, away from the player.
    var edge = Math.floor(Math.random() * 4);
    var x, y;
    if (edge === 0) { x = Math.random() * W; y = -30; }
    else if (edge === 1) { x = Math.random() * W; y = H + 30; }
    else if (edge === 2) { x = -30; y = Math.random() * H; }
    else { x = W + 30; y = Math.random() * H; }
    var hp = cfg.enemyHealth * (isBrute ? cfg.bruteHealthMultiplier : 1);
    enemies.push({
      x: x, y: y,
      r: isBrute ? 30 : 17,
      hp: hp, maxHp: hp,
      speed: cfg.enemySpeed * (isBrute ? 0.55 : 0.85 + Math.random() * 0.3),
      damage: cfg.enemyDamage * (isBrute ? cfg.bruteDamageMultiplier : 1),
      isBrute: isBrute,
      wobble: Math.random() * Math.PI * 2,
      hitFlash: 0,
      touchCooldown: 0,
    });
  }

  function spawnCanister(x, y) {
    canisters.push({
      x: x != null ? x : 70 + Math.random() * (W - 140),
      y: y != null ? y : 90 + Math.random() * (H - 170),
      r: 13, bob: Math.random() * Math.PI * 2, life: 14,
    });
  }

  function burst(x, y, color, count, speed) {
    for (var i = 0; i < count; i++) {
      var a = Math.random() * Math.PI * 2;
      var s = (0.3 + Math.random() * 0.7) * (speed || 190);
      particles.push({
        x: x, y: y, vx: Math.cos(a) * s, vy: Math.sin(a) * s,
        life: 0.45 + Math.random() * 0.5, maxLife: 0.95,
        r: 1.6 + Math.random() * 2.6, color: color,
      });
    }
  }

  function floater(x, y, text, color) {
    floaters.push({ x: x, y: y, text: text, color: color || "#64ffda", life: 1.1 });
  }

  /* ---------------- Update ---------------- */
  function update(dt) {
    time += dt;
    var cfg = L.waveConfig(wave);

    /* Player movement */
    var mx = (keys.d || keys.arrowright ? 1 : 0) - (keys.a || keys.arrowleft ? 1 : 0);
    var my = (keys.s || keys.arrowdown ? 1 : 0) - (keys.w || keys.arrowup ? 1 : 0);
    if (touchMove) { mx = touchMove.dx; my = touchMove.dy; }
    var mag = Math.sqrt(mx * mx + my * my);
    player.moving = mag > 0.08;
    if (player.moving) {
      var inv = Math.min(1, mag) / (mag || 1);
      player.x = L.clamp(player.x + mx * inv * player.speed * dt, player.r, W - player.r);
      player.y = L.clamp(player.y + my * inv * player.speed * dt, player.r + 26, H - player.r);
      player.walkPhase += dt * 11;
    }

    /* Aim: mouse, or nearest enemy while touch-firing */
    if (touchFire && enemies.length) {
      var nearest = null, nd = Infinity;
      enemies.forEach(function (e) {
        var d = L.distance(player.x, player.y, e.x, e.y);
        if (d < nd) { nd = d; nearest = e; }
      });
      if (nearest) player.aim = Math.atan2(nearest.y - player.y, nearest.x - player.x);
    } else {
      player.aim = Math.atan2(mouse.y - player.y, mouse.x - player.x);
    }

    /* Shooting */
    player.fireCooldown -= dt;
    player.hurtCooldown -= dt;
    var firing = mouse.down || keys[" "] || touchFire;
    if (firing && player.fireCooldown <= 0) {
      player.fireCooldown = 0.16;
      var spread = (Math.random() - 0.5) * 0.045;
      bullets.push({
        x: player.x + Math.cos(player.aim) * 24,
        y: player.y + Math.sin(player.aim) * 24,
        vx: Math.cos(player.aim + spread) * 640,
        vy: Math.sin(player.aim + spread) * 640,
        r: 4, life: 0.9,
      });
      burst(player.x + Math.cos(player.aim) * 28, player.y + Math.sin(player.aim) * 28, "#ffe66d", 2, 90);
    }

    /* Oxygen */
    player.oxygen = L.drainOxygen(player.oxygen, dt, wave);

    /* Spawning */
    if (toSpawn > 0) {
      spawnTimer -= dt;
      if (spawnTimer <= 0) {
        spawnEnemy();
        toSpawn -= 1;
        spawnTimer = cfg.spawnIntervalMs / 1000;
      }
    } else if (enemies.length === 0) {
      waveDelay -= dt;
      if (waveDelay <= 0) {
        var bonus = L.waveClearBonus(wave, player.health, player.oxygen);
        score += bonus;
        floater(player.x, player.y - 44, "Wave clear +" + bonus, "#ffe66d");
        player.health = L.applyHeal(player.health, 12); // small breather heal
        waveDelay = 2.2;
        nextWave();
      }
    }

    /* Enemies chase the player */
    enemies.forEach(function (e) {
      var a = Math.atan2(player.y - e.y, player.x - e.x);
      e.wobble += dt * 6;
      var wob = Math.sin(e.wobble) * 0.35;
      e.x += Math.cos(a + wob * 0.4) * e.speed * dt;
      e.y += Math.sin(a + wob * 0.4) * e.speed * dt;
      e.hitFlash = Math.max(0, e.hitFlash - dt * 6);
      e.touchCooldown -= dt;
      if (e.touchCooldown <= 0 && L.circlesCollide(e.x, e.y, e.r, player.x, player.y, player.r)) {
        e.touchCooldown = 0.7;
        if (player.hurtCooldown <= 0) {
          player.hurtCooldown = 0.35;
          player.health = L.applyDamage(player.health, e.damage);
          flashRed = 0.55; shake = Math.min(shake + 7, 12);
          burst(player.x, player.y, "#ff6b9d", 10, 170);
          floater(player.x, player.y - 34, "-" + Math.round(e.damage) + " HP", "#ff6b9d");
        }
        // Knock the alien back so contact is not a permanent drain.
        e.x -= Math.cos(a) * 26;
        e.y -= Math.sin(a) * 26;
      }
    });

    /* Bullets */
    bullets = bullets.filter(function (b) {
      b.x += b.vx * dt; b.y += b.vy * dt; b.life -= dt;
      if (b.life <= 0 || b.x < -20 || b.x > W + 20 || b.y < -20 || b.y > H + 20) return false;
      for (var i = 0; i < enemies.length; i++) {
        var e = enemies[i];
        if (L.circlesCollide(b.x, b.y, b.r, e.x, e.y, e.r)) {
          e.hp -= 16;
          e.hitFlash = 1;
          burst(b.x, b.y, e.isBrute ? "#c77dff" : "#7bf1a8", 5, 150);
          if (e.hp <= 0) killEnemy(i);
          return false;
        }
      }
      return true;
    });

    /* Canisters */
    canisters = canisters.filter(function (c) {
      c.life -= dt; c.bob += dt * 3;
      if (c.life <= 0) return false;
      if (L.circlesCollide(c.x, c.y, c.r + 4, player.x, player.y, player.r)) {
        player.oxygen = L.refillOxygen(player.oxygen, 38);
        floater(c.x, c.y - 22, "+O₂", "#4cc9f0");
        burst(c.x, c.y, "#4cc9f0", 12, 140);
        return false;
      }
      return true;
    });
    // Keep oxygen pressure fair: guarantee a canister if none is on field.
    if (canisters.length === 0 && Math.random() < dt * 0.25) spawnCanister();

    /* Particles + floaters */
    particles = particles.filter(function (p) {
      p.x += p.vx * dt; p.y += p.vy * dt;
      p.vx *= 0.92; p.vy *= 0.92; p.life -= dt;
      return p.life > 0;
    });
    floaters = floaters.filter(function (f) {
      f.y -= 34 * dt; f.life -= dt;
      return f.life > 0;
    });

    shake = Math.max(0, shake - dt * 26);
    flashRed = Math.max(0, flashRed - dt * 1.8);

    if (L.isGameOver(player.health, player.oxygen)) gameOver();
    syncHud();
  }

  function killEnemy(index) {
    var e = enemies[index];
    enemies.splice(index, 1);
    kills += 1;
    var gained = L.scoreForKill(e.isBrute, wave);
    score += gained;
    floater(e.x, e.y - 20, "+" + gained, e.isBrute ? "#c77dff" : "#64ffda");
    burst(e.x, e.y, e.isBrute ? "#c77dff" : "#7bf1a8", e.isBrute ? 34 : 18, 230);
    if (e.isBrute) shake = Math.min(shake + 6, 12);
    // Aliens sometimes drop oxygen — risk/reward for pushing forward.
    if (Math.random() < (e.isBrute ? 0.9 : 0.16)) spawnCanister(e.x, e.y);
  }

  function syncHud() {
    el.healthFill.style.width = player.health + "%";
    el.oxygenFill.style.width = player.oxygen + "%";
    el.healthFill.classList.toggle("low", player.health <= 30);
    el.oxygenFill.classList.toggle("low", player.oxygen <= 30);
    el.waveLabel.textContent = "Wave " + wave;
    el.scoreLabel.textContent = "Score " + score;
    el.enemiesLabel.textContent = "Aliens " + (enemies.length + toSpawn);
  }

  /* ---------------- Drawing (all procedural, no assets) ---------------- */
  // Fixed starfield + mountain silhouettes, generated once.
  var stars = [];
  for (var si = 0; si < 150; si++) {
    stars.push({ x: Math.random() * W, y: Math.random() * 330, r: Math.random() * 1.7 + 0.4, tw: Math.random() * Math.PI * 2 });
  }
  var rocks = [];
  for (var ri = 0; ri < 46; ri++) {
    rocks.push({ x: Math.random() * W, y: GROUND_Y + 14 + Math.random() * (H - GROUND_Y - 24), s: 3 + Math.random() * 9 });
  }

  function drawBackground(t) {
    var sky = ctx.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, "#160b38");
    sky.addColorStop(0.45, "#3b1470");
    sky.addColorStop(0.78, "#6d28a8");
    sky.addColorStop(1, "#1b2a52");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H);

    // Ringed planet + moon
    ctx.save();
    ctx.globalAlpha = 0.9;
    var planet = ctx.createRadialGradient(792, 96, 8, 806, 112, 62);
    planet.addColorStop(0, "#e0aaff");
    planet.addColorStop(0.6, "#9d4edd");
    planet.addColorStop(1, "#5a189a");
    ctx.fillStyle = planet;
    ctx.beginPath(); ctx.arc(806, 112, 46, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "rgba(224,170,255,0.55)";
    ctx.lineWidth = 5;
    ctx.beginPath(); ctx.ellipse(806, 118, 82, 17, -0.32, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#e8e6ff";
    ctx.beginPath(); ctx.arc(128, 84, 21, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "rgba(160,150,220,0.5)";
    ctx.beginPath(); ctx.arc(120, 78, 5, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(137, 93, 4, 0, Math.PI * 2); ctx.fill();
    ctx.restore();

    // Stars (twinkle)
    stars.forEach(function (s) {
      ctx.globalAlpha = 0.45 + 0.55 * Math.abs(Math.sin(t * 1.6 + s.tw));
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2); ctx.fill();
    });
    ctx.globalAlpha = 1;

    // Mountain ranges (two parallax silhouettes)
    mountainLayer("#2a1152", 372, [70, 150, 96, 190, 120, 210, 88, 160, 110]);
    mountainLayer("#1c0b3d", GROUND_Y, [46, 104, 64, 132, 80, 118, 58, 96, 72]);

    // Alien ground
    var ground = ctx.createLinearGradient(0, GROUND_Y, 0, H);
    ground.addColorStop(0, "#233a6e");
    ground.addColorStop(1, "#101d3d");
    ctx.fillStyle = ground;
    ctx.fillRect(0, GROUND_Y, W, H - GROUND_Y);
    ctx.fillStyle = "rgba(100,255,218,0.35)";
    ctx.fillRect(0, GROUND_Y, W, 2);
    // Glowing crystals / rocks
    rocks.forEach(function (r, i) {
      ctx.fillStyle = i % 5 === 0 ? "rgba(100,255,218,0.75)" : "rgba(120,140,200,0.4)";
      ctx.beginPath();
      ctx.moveTo(r.x, r.y - r.s);
      ctx.lineTo(r.x + r.s * 0.7, r.y);
      ctx.lineTo(r.x - r.s * 0.7, r.y);
      ctx.closePath(); ctx.fill();
    });
  }

  function mountainLayer(color, baseY, peaks) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, baseY);
    var step = W / (peaks.length - 1);
    peaks.forEach(function (p, i) { ctx.lineTo(i * step, baseY - p); });
    ctx.lineTo(W, baseY);
    ctx.closePath(); ctx.fill();
  }

  function drawAstronaut() {
    var p = player;
    ctx.save();
    ctx.translate(p.x, p.y);
    // Shadow
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.beginPath(); ctx.ellipse(0, 20, 17, 5.5, 0, 0, Math.PI * 2); ctx.fill();
    // Legs (walk cycle)
    var legSwing = p.moving ? Math.sin(p.walkPhase) * 6 : 0;
    ctx.strokeStyle = "#dbe4ff";
    ctx.lineWidth = 6; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(-5, 8); ctx.lineTo(-6 + legSwing, 19); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(5, 8); ctx.lineTo(6 - legSwing, 19); ctx.stroke();
    // Backpack
    ctx.fillStyle = "#8892b0";
    roundRect(-15, -12, 9, 22, 4); ctx.fill();
    ctx.fillStyle = "#4cc9f0";
    ctx.fillRect(-13.5, -9, 6, 7);
    // Body suit
    ctx.fillStyle = "#f2f5ff";
    roundRect(-11, -13, 22, 24, 8); ctx.fill();
    ctx.fillStyle = "#64ffda";
    ctx.fillRect(-11, 2, 22, 3.5); // suit stripe
    ctx.fillStyle = "#ff6b9d";
    ctx.beginPath(); ctx.arc(5, -5, 2.6, 0, Math.PI * 2); ctx.fill(); // chest light
    // Helmet + visor
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(0, -20, 12.5, 0, Math.PI * 2); ctx.fill();
    var visor = ctx.createLinearGradient(-8, -28, 8, -12);
    visor.addColorStop(0, "#7be7ff");
    visor.addColorStop(1, "#1d4e89");
    ctx.fillStyle = visor;
    ctx.beginPath(); ctx.ellipse(2.5, -20, 8.2, 9.4, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "rgba(255,255,255,0.75)";
    ctx.beginPath(); ctx.ellipse(-1, -25, 3.2, 1.8, -0.6, 0, Math.PI * 2); ctx.fill();
    // Gun arm toward aim
    ctx.save();
    ctx.rotate(p.aim);
    ctx.strokeStyle = "#dbe4ff";
    ctx.lineWidth = 6;
    ctx.beginPath(); ctx.moveTo(4, -4); ctx.lineTo(17, 0); ctx.stroke();
    ctx.fillStyle = "#2b3350";
    roundRect(15, -3.5, 17, 7, 3); ctx.fill();
    ctx.fillStyle = "#64ffda";
    ctx.fillRect(28, -1.6, 5, 3.2);
    ctx.restore();
    // Hurt flash
    if (p.hurtCooldown > 0.18) {
      ctx.globalAlpha = 0.45;
      ctx.fillStyle = "#ff6b9d";
      ctx.beginPath(); ctx.arc(0, -4, 24, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1;
    }
    ctx.restore();
  }

  function drawAlien(e) {
    ctx.save();
    ctx.translate(e.x, e.y + Math.sin(e.wobble) * 2.5);
    var s = e.isBrute ? 1.65 : 1;
    ctx.scale(s, s);
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.beginPath(); ctx.ellipse(0, 17, 15, 4.6, 0, 0, Math.PI * 2); ctx.fill();
    // Tentacle legs
    ctx.strokeStyle = e.isBrute ? "#7b2cbf" : "#2f9e63";
    ctx.lineWidth = 4; ctx.lineCap = "round";
    for (var i = -1; i <= 1; i++) {
      var sway = Math.sin(e.wobble * 1.7 + i * 2.1) * 5;
      ctx.beginPath();
      ctx.moveTo(i * 8, 9);
      ctx.quadraticCurveTo(i * 11 + sway, 15, i * 9 + sway * 1.6, 20);
      ctx.stroke();
    }
    // Body
    var body = ctx.createRadialGradient(-5, -8, 3, 0, 0, 21);
    if (e.isBrute) { body.addColorStop(0, "#c77dff"); body.addColorStop(1, "#5a189a"); }
    else { body.addColorStop(0, "#95f5b8"); body.addColorStop(1, "#1f8a4c"); }
    ctx.fillStyle = e.hitFlash > 0.4 ? "#ffffff" : body;
    ctx.beginPath(); ctx.ellipse(0, -1, 16, 15, 0, 0, Math.PI * 2); ctx.fill();
    // Spikes / horns
    ctx.fillStyle = e.isBrute ? "#3c096c" : "#146c3a";
    [-11, 0, 11].forEach(function (hx) {
      ctx.beginPath();
      ctx.moveTo(hx - 4, -12);
      ctx.lineTo(hx, -22 - (hx === 0 ? 4 : 0));
      ctx.lineTo(hx + 4, -12);
      ctx.closePath(); ctx.fill();
    });
    // Eyes (track the player)
    var look = Math.atan2(player.y - e.y, player.x - e.x);
    var lx = Math.cos(look) * 2.4, ly = Math.sin(look) * 2;
    [[-6, -4], [6, -4]].forEach(function (eye) {
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(eye[0], eye[1], 4.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#160b38";
      ctx.beginPath(); ctx.arc(eye[0] + lx, eye[1] + ly, 2.3, 0, Math.PI * 2); ctx.fill();
    });
    if (e.isBrute) { // third eye
      ctx.fillStyle = "#ffe66d";
      ctx.beginPath(); ctx.arc(0, -11, 3.4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#160b38";
      ctx.beginPath(); ctx.arc(lx, -11 + ly, 1.6, 0, Math.PI * 2); ctx.fill();
    }
    // Fanged mouth
    ctx.fillStyle = "#160b38";
    ctx.beginPath(); ctx.ellipse(0, 6.5, 7, 3.6, 0, 0, Math.PI); ctx.fill();
    ctx.fillStyle = "#ffffff";
    [-4.5, 0, 4.5].forEach(function (fx) {
      ctx.beginPath();
      ctx.moveTo(fx - 1.8, 6.5); ctx.lineTo(fx, 10); ctx.lineTo(fx + 1.8, 6.5);
      ctx.closePath(); ctx.fill();
    });
    ctx.restore();

    // Health bar (only once damaged)
    if (e.hp < e.maxHp) {
      var w = e.isBrute ? 52 : 34;
      ctx.fillStyle = "rgba(6,15,30,0.75)";
      ctx.fillRect(e.x - w / 2, e.y - e.r - 15, w, 5);
      ctx.fillStyle = e.isBrute ? "#c77dff" : "#7bf1a8";
      ctx.fillRect(e.x - w / 2, e.y - e.r - 15, w * Math.max(0, e.hp / e.maxHp), 5);
    }
  }

  function drawCanister(c) {
    var y = c.y + Math.sin(c.bob) * 4;
    var blink = c.life < 3 && Math.floor(c.life * 5) % 2 === 0;
    ctx.save();
    ctx.translate(c.x, y);
    ctx.globalAlpha = blink ? 0.35 : 1;
    ctx.shadowColor = "#4cc9f0";
    ctx.shadowBlur = 16;
    ctx.fillStyle = "#dff6ff";
    roundRect(-8, -13, 16, 26, 7); ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#4cc9f0";
    ctx.fillRect(-8, -3, 16, 9);
    ctx.fillStyle = "#0a4d73";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("O₂", 0, 2);
    ctx.fillStyle = "#8892b0";
    ctx.fillRect(-4, -17, 8, 5); // valve
    ctx.restore();
  }

  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function draw(t) {
    ctx.save();
    if (shake > 0) {
      ctx.translate((Math.random() - 0.5) * shake, (Math.random() - 0.5) * shake);
    }
    drawBackground(t);

    if (state !== "menu") {
      canisters.forEach(drawCanister);
      // Bullets: glowing tracers
      bullets.forEach(function (b) {
        ctx.save();
        ctx.shadowColor = "#ffe66d"; ctx.shadowBlur = 10;
        ctx.fillStyle = "#fff3b0";
        ctx.beginPath(); ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      });
      enemies.forEach(drawAlien);
      if (state !== "gameover") drawAstronaut();
      particles.forEach(function (p) {
        ctx.globalAlpha = Math.max(0, p.life / p.maxLife);
        ctx.fillStyle = p.color;
        ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
      });
      ctx.globalAlpha = 1;
      floaters.forEach(function (f) {
        ctx.globalAlpha = Math.min(1, f.life);
        ctx.fillStyle = f.color;
        ctx.font = "bold 16px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(f.text, f.x, f.y);
      });
      ctx.globalAlpha = 1;

      // Touch joystick
      if (touchMove) {
        ctx.strokeStyle = "rgba(100,255,218,0.6)";
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(touchMove.ox, touchMove.oy, 42, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = "rgba(100,255,218,0.75)";
        ctx.beginPath();
        ctx.arc(touchMove.ox + touchMove.dx * 34, touchMove.oy + touchMove.dy * 34, 17, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();

    // Damage vignette
    if (flashRed > 0) {
      var vg = ctx.createRadialGradient(W / 2, H / 2, H * 0.32, W / 2, H / 2, H * 0.78);
      vg.addColorStop(0, "rgba(255,60,90,0)");
      vg.addColorStop(1, "rgba(255,60,90," + (flashRed * 0.55).toFixed(3) + ")");
      ctx.fillStyle = vg;
      ctx.fillRect(0, 0, W, H);
    }
    // Low-oxygen warning tint
    if (state === "playing" && player.oxygen <= 25) {
      ctx.fillStyle = "rgba(76,201,240," + (0.05 + 0.04 * Math.sin(t * 6)).toFixed(3) + ")";
      ctx.fillRect(0, 0, W, H);
    }
  }

  /* ---------------- Flow ---------------- */
  function setState(next) {
    state = next;
    el.startScreen.hidden = next !== "menu";
    el.pauseScreen.hidden = next !== "paused";
    el.gameOverScreen.hidden = next !== "gameover";
    el.hud.hidden = next === "menu";
  }

  function startGame() {
    resetRun();
    setState("playing");
    syncHud();
  }

  function gameOver() {
    burst(player.x, player.y, "#64ffda", 42, 260);
    burst(player.x, player.y, "#ff6b9d", 26, 200);
    if (score > best) {
      best = score;
      localStorage.setItem("starfall-best", String(best));
    }
    el.gameOverReason.textContent = player.oxygen <= 0 && player.health > 0
      ? "Your oxygen ran out under an alien sky."
      : "The planet's wildlife overwhelmed your suit.";
    el.finalStats.innerHTML =
      "<span><b>" + score + "</b>Score</span>" +
      "<span><b>" + wave + "</b>Wave reached</span>" +
      "<span><b>" + kills + "</b>Aliens down</span>" +
      "<span><b>" + best + "</b>Best score</span>";
    setState("gameover");
  }

  function togglePause() {
    if (state === "playing") setState("paused");
    else if (state === "paused") setState("playing");
  }

  /* ---------------- Input ---------------- */
  function toGameCoords(clientX, clientY) {
    var rect = canvas.getBoundingClientRect();
    return {
      x: (clientX - rect.left) / rect.width * W,
      y: (clientY - rect.top) / rect.height * H,
    };
  }

  window.addEventListener("keydown", function (e) {
    var k = e.key.toLowerCase();
    keys[k] = true;
    if ([" ", "arrowup", "arrowdown", "arrowleft", "arrowright"].indexOf(k) !== -1) e.preventDefault();
    if (k === "p" || k === "escape") togglePause();
    if (k === " " && state === "gameover") startGame();
    if (k === "enter" && state === "menu") startGame();
  });
  window.addEventListener("keyup", function (e) { keys[e.key.toLowerCase()] = false; });

  canvas.addEventListener("pointermove", function (e) {
    if (e.pointerType === "touch") return;
    var p = toGameCoords(e.clientX, e.clientY);
    mouse.x = p.x; mouse.y = p.y;
  });
  canvas.addEventListener("pointerdown", function (e) {
    if (e.pointerType === "touch") return;
    var p = toGameCoords(e.clientX, e.clientY);
    mouse.x = p.x; mouse.y = p.y; mouse.down = true;
  });
  window.addEventListener("pointerup", function () { mouse.down = false; });

  // Touch: left half = virtual joystick, right half hold = auto-fire.
  canvas.addEventListener("touchstart", function (e) {
    e.preventDefault();
    for (var i = 0; i < e.changedTouches.length; i++) {
      var t = e.changedTouches[i];
      var p = toGameCoords(t.clientX, t.clientY);
      if (p.x < W / 2 && !touchMove) {
        touchMove = { id: t.identifier, ox: p.x, oy: p.y, dx: 0, dy: 0 };
      } else {
        touchFire = true;
      }
    }
  }, { passive: false });
  canvas.addEventListener("touchmove", function (e) {
    e.preventDefault();
    for (var i = 0; i < e.changedTouches.length; i++) {
      var t = e.changedTouches[i];
      if (touchMove && t.identifier === touchMove.id) {
        var p = toGameCoords(t.clientX, t.clientY);
        var dx = (p.x - touchMove.ox) / 42;
        var dy = (p.y - touchMove.oy) / 42;
        var m = Math.sqrt(dx * dx + dy * dy);
        if (m > 1) { dx /= m; dy /= m; }
        touchMove.dx = dx; touchMove.dy = dy;
      }
    }
  }, { passive: false });
  function endTouch(e) {
    for (var i = 0; i < e.changedTouches.length; i++) {
      var t = e.changedTouches[i];
      if (touchMove && t.identifier === touchMove.id) touchMove = null;
    }
    if (e.touches.length === 0) touchFire = false;
    else if (!touchMove && e.touches.length === 1) touchFire = true;
  }
  canvas.addEventListener("touchend", endTouch);
  canvas.addEventListener("touchcancel", endTouch);

  document.getElementById("startBtn").addEventListener("click", startGame);
  document.getElementById("restartBtn").addEventListener("click", startGame);
  document.getElementById("restartBtnPause").addEventListener("click", startGame);
  document.getElementById("resumeBtn").addEventListener("click", togglePause);
  document.getElementById("pauseBtn").addEventListener("click", togglePause);
  document.addEventListener("visibilitychange", function () {
    if (document.hidden && state === "playing") setState("paused");
  });

  if (best > 0) el.bestLabel.textContent = "Best score so far: " + best;

  /* ---------------- Main loop ---------------- */
  // Menu backdrop: a calm planet scene behind the start overlay.
  player = { x: W / 2, y: H / 2 + 60, aim: 0, hurtCooldown: 0, walkPhase: 0, moving: false, oxygen: 100 };
  enemies = []; bullets = []; particles = []; canisters = []; floaters = [];
  shake = 0; flashRed = 0;

  var last = performance.now();
  function frame(now) {
    var dt = Math.min((now - last) / 1000, 0.05); // clamp tab-switch jumps
    last = now;
    if (state === "playing") update(dt);
    else if (state === "gameover") {
      // Let the death particles finish behind the overlay.
      particles = particles.filter(function (p) {
        p.x += p.vx * dt; p.y += p.vy * dt; p.vx *= 0.92; p.vy *= 0.92; p.life -= dt;
        return p.life > 0;
      });
    }
    draw(now / 1000);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
