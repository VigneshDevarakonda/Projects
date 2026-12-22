# 🚀 Rocket Lander RL

Train an AI to land a rocket — entirely in your browser. No libraries, no build step, no server.
Open `index.html` directly, or host the folder on GitHub Pages.

![Black and mint lunar lander with an evolving population of ghost rockets](https://img.shields.io/badge/RL-neuroevolution-64ffda) ![No dependencies](https://img.shields.io/badge/dependencies-none-black)

## Mission mode (default): Earth → Mars → Earth

A full Falcon-style mission with a futuristic HUD, eased follow camera, parallax
starfield/nebula, detailed Earth and Mars, re-entry plasma and touchdown shockwaves.

Phases: countdown → launch + gravity turn → cruise to Mars (warp streaks, Earth
shrinking / Mars growing) → Mars descent + landing → ISRU refuel on Mars → Mars
liftoff → return cruise → Earth re-entry (plasma sheath, grid fins) → landing
burn → touchdown on LZ-1 with mission stats.

- **Autopilot ON** (default): sit back and watch the whole ~60 s mission.
- **Autopilot OFF**: you fly — hold `↑`/`W` for thrust, `←`/`→` to tilt
  (touch buttons on mobile). Follow the dashed guidance line, watch the velocity
  vector and fuel; hard, tilted or off-pad touchdowns crash.
- Mission physics/autopilot are pure logic (`createMission` / `stepMission` /
  `missionAutopilot` in `logic.js`) and covered by headless tests.


## Modes

- **🎮 Play** — fly it yourself with `←` `↑` `→` or `A` `W` `D` (touch buttons on mobile).
  Land gently on the glowing pad between the flags: slow, upright, on target.
- **👀 Watch AI** — the best genome found so far flies solo, respawning each episode.
- **🧠 Train AI** — a population of 60 rockets (ghosts) flies at once. The highlighted rocket is
  the current generation's leader. Speeds from 1× to 64×; at 16× a generation takes a few seconds.

## How the AI learns (neuroevolution)

Each rocket is controlled by a tiny neural network: **8 inputs → 16 hidden (tanh) → 4 actions**.

- **Observation (8 numbers):** x offset from pad, altitude, vx, vy, angle, angular velocity,
  left-leg contact, right-leg contact — shown live in the panel.
- **Actions (4):** do nothing, left engine, main engine, right engine.
- **Fitness:** total shaped reward over 3 episodes. Every genome in a generation flies the
  *same* three spawns, so selection compares skill, not luck.
- **Evolution:** top 8 survive unchanged (elitism); the rest are children of tournament-selected
  parents with uniform crossover and Gaussian mutation.

With default rewards the population typically starts landing within ~10 generations and lands
reliably by generation 20–30. The reward chart tracks best vs average fitness per generation.

## Reward shaping experiments

The sliders change the reward function live — retrain and watch behaviour change:

| Knob | Effect |
|---|---|
| Distance shaping | Pull toward the pad. Too low and the AI wanders; too high and it dives. |
| Speed penalty | Discourages fast approaches. Crank it and landings get cautious — or never happen. |
| Tilt penalty | Punishes leaning. |
| Fuel cost | Encourages short, efficient burns. |
| **Hover bonus** | **+1 per frame for hovering. The classic reward-hacking trap: the AI learns to float forever and never land. Try it — then fix it with the time penalty.** |
| Time penalty | Small per-frame cost so dawdling isn't free. |

The panel shows a live per-step reward breakdown so you can see exactly what the AI is optimising.

## Physics

Custom canvas engine: gravity, thrust along the rocket's axis, torque from side engines,
fuel, procedural terrain with a flat pad, leg-contact detection, and crash/landing judgement
(on pad, |vx| < 38, vy < 48, |angle| < 0.28 rad). Rendering is shaded 2.5D canvas art:
gradient sky, parallax mountain ridges, twinkling stars, a glowing pad with flags and runway
lights, a gradient-shaded rocket with specular highlight, flame particles and ground shadows.

## Files

- `index.html` — the whole game (inline CSS/JS, zero dependencies)
- `logic.js` — pure physics / reward / evolution logic, shared by the page and the tests
- `logic.test.js` — Node tests, including a headless training run that must learn to land

## Run the tests

```sh
node --test logic.test.js
```

Original code throughout; inspired by the classic Lunar Lander reinforcement-learning problem.
