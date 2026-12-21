# ✦ Starfall Survival

An original browser **space-survival game**: you're an astronaut stranded on a
purple alien planet, fighting waves of hostile wildlife while your suit oxygen
slowly runs out. Built with **vanilla JavaScript + Canvas** — no game engine,
no image assets, no dependencies. Every sprite (astronaut, aliens, ringed
planet, mountains, crystals) is drawn in code.

![Vanilla JS](https://img.shields.io/badge/vanilla-JS-f7df1e) ![Canvas](https://img.shields.io/badge/rendering-Canvas%202D-64ffda) ![Tests](https://img.shields.io/badge/logic-unit--tested-brightgreen)

## ▶ How to play

Open `index.html` in any modern browser — that's it. Or serve the folder:

```bash
cd starfall-survival
python3 -m http.server 8000
# then visit http://localhost:8000
```

### Controls

| Action | Keyboard / mouse | Touch |
|---|---|---|
| Move | `W A S D` or arrow keys | Left thumb — virtual joystick |
| Aim | Mouse | Auto-aim at nearest alien |
| Shoot | Click (hold) or `Space` | Hold right thumb |
| Pause | `P` or `Esc` | ❚❚ button |
| Restart | `Space` on the game-over screen | Tap **Try again** |

### Objective

- Survive escalating **waves** of aliens. Each wave spawns more, faster,
  tougher enemies; every 5th wave is a **surge wave** with giant brute aliens.
- Your **oxygen drains constantly** — grab the glowing **O₂ canisters**
  (one guaranteed per wave, plus random drops from kills) or you'll suffocate
  even at full health.
- Clearing a wave awards a bonus based on your remaining health + oxygen,
  and patches your suit for a small heal.
- Score multiplies on later waves, so deep runs are worth far more.
  Your best score is saved in `localStorage`.

## 🧠 How it's built

```
starfall-survival/
├── index.html          # page, HUD, start/pause/game-over overlays
├── style.css           # navy/purple/mint theme, responsive stage
├── logic.js            # PURE game logic — balancing, damage, oxygen, score
├── script.js           # game loop, Canvas rendering, input (keys/mouse/touch)
└── tests/
    └── logic.test.js   # unit tests for logic.js (node --test)
```

The key design decision: **all balancing maths is pure and testable.**
`logic.js` contains the difficulty curve (`waveConfig`), damage/heal rules,
oxygen drain/refill, scoring and collision helpers as side-effect-free
functions. It loads in the browser as `window.StarfallLogic` and in Node via
`module.exports`, so the exact code the game runs is the code under test.
`script.js` only owns mutable state, drawing and input.

Rendering is a single 960×540 canvas scaled responsively with CSS, drawn
every frame with `requestAnimationFrame` and delta-time movement (clamped so
tab switches don't teleport anything). The scene — gradient sky, twinkling
stars, ringed planet, two mountain silhouettes, glowing crystal ground — is
100% procedural.

## ✅ Tests

```bash
node --test        # 14 tests: wave scaling + caps, surge waves,
                   # damage/heal bounds, oxygen drain/refill,
                   # scoring, game-over conditions, collisions
node --check script.js && node --check logic.js
```

## 🚀 Future ideas

- **Unity / Godot port** — third-person 3D version with the same wave + oxygen
  loop; the pure-logic split maps cleanly onto a `GameBalance` class.
- Weapon pickups (spread shot, piercing rounds), dash with i-frames.
- Day/night cycle affecting oxygen drain and alien aggression.
- Leaderboard via a tiny serverless API; seeded runs for daily challenges.
- Sound: WebAudio-synthesised blips (no audio assets needed).

## 📄 License

MIT — free to play, fork and learn from.
