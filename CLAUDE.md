# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

University AI exam exercise: train a PPO (Proximal Policy Optimization) agent to land a 3D lunar module on a target zone using Stable-Baselines3. The environment is a custom Gymnasium env with discrete actions, stochastic wind, and dense reward shaping.

Author: David Domingo Hermoso

## Commands

```bash
# Train the agent from scratch (saves ppo_lunar3d.zip + training plots)
python aterrizaje.py

# Evaluate a previously trained model (requires ppo_lunar3d.zip)
python evaluar_modelo.py
```

Training takes several minutes and produces ~500k timesteps. Evaluation runs 3 episodes with random starting positions.

## Architecture

Two standalone scripts, no shared module:

- **`aterrizaje.py`** — defines the environment (`LunarLander3DDiscreto`), trains PPO, saves the model, runs 3 fixed-seed eval episodes, and generates training plots + animation.
- **`evaluar_modelo.py`** — duplicates the environment class (required for `PPO.load`), loads `ppo_lunar3d.zip`, runs 3 random-seed eval episodes, and generates eval plots + action distribution + animation.

The environment class is copy-pasted between both files because `PPO.load` needs the env class in scope. Any physics/reward changes must be applied to both copies.

## Environment Design

- **Observation**: 6D vector `[x, y, z, vx, vy, vz]`, range [-20, 20]
- **Actions**: 7 discrete — 0:nothing, 1:+X, 2:-X, 3:+Y, 4:-Y, 5:+Z, 6:-Z
- **Physics**: gravity=-0.02 on Z, thrust_xy=0.04, thrust_z=0.08, stochastic wind on X/Y per episode
- **Landing zone**: square [-1, 1] in X and Y at Z=0
- **Reward**: potential-based shaping (`-100*dist - 100*speed`), fuel penalty (-0.3 per thrust), progressive speed penalty near ground (z<5), tiered terminal bonuses up to +700 for perfect landing

## Dependencies

- gymnasium, numpy, matplotlib, stable-baselines3 (includes PyTorch)
- pillow (for GIF export via matplotlib)

## Output Files

Training: `ppo_lunar3d.zip`, `entrenamiento_ppo.png`, `trayectorias_3d.png`, `evolucion_temporal.png`, `animacion_3d.gif`
Evaluation: `eval_trayectorias_3d.png`, `eval_evolucion_temporal.png`, `eval_acciones.png`, `eval_animacion_3d.gif`
