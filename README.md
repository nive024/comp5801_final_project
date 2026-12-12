# Cooperative MARL Under Temporary Freezes

Evaluating and improving fault tolerance in cooperative Multi-Agent Reinforcement Learning (MARL) under temporary freeze episodes. This project extends the four-agent Balance task from VMAS to simulate temporary communication freezes by zeroing a selected agent's acceleration for a fixed duration of timesteps and trains parameter-shared MAPPO policies to maintain stability and prevent package drops.

## Overview

In cooperative tasks, a brief single-agent freeze can trigger instability. This repository investigates how training-time fault exposure and teammate observability affect robustness across five MAPPO configurations:

1. **Baseline:** Trained fault-free using local observations only.
2. **Baseline + Teammate Observations:** Trained fault-free with anonymous teammate observations (relative positions and velocities).
3. **Freeze-Trained:** Trained  under active freeze injection using local observations only. 
4. **Freeze-Trained + Teammate Observations:** Trained under active freeze injection with anonymous teammate observations.
5. **Freeze-Trained + Teammate Observations + Oracle:** Trained under active freeze injection with both teammate bservations and the explicit freeze indicator.

## Experimental Configuration

| Parameter | Setting |
| :--- | :--- |
| **Environment** | VMAS Balance (`FreezeBalanceTask`) |
| **Agents** | 4 cooperative agents |
| **Algorithm** | MAPPO (shared policy parameters) |
| **Freeze Duration (k)** | 5, 10, 15 |
| **Evaluation Freeze Probabilities (p)** | `0.00`, `0.05`, `0.10`, `0.20`, `0.30` |
| **Evaluation Episodes** | 1,000 per model per freeze probability (100 parallel envs) |
| **Random Seed** | `42` (deterministic evaluation actions) |

## Evaluation Metrics

Each policy is evaluated across five metrics capturing both task performance and safety:

* **Mean Episode Reward:** Average cumulative reward obtained over an episode.
* **Package Drop Rate (%):** Percentage of episodes ending in a dropped package.
* **Mean Balance Error (rad):** Average absolute beam tilt angle ($|\theta|$) across active steps.
* **Recovery Time (steps):** Number of timesteps after a freeze ends until the beam stabilizes, with rotation at or below 0.08 rad and angular velocity at or below 0.25 rad/s for five consecutive steps.
* **Success Rate (%):** Percentage of episodes in which the package was successfully transported to the goal. 
