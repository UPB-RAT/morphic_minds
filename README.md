<div align="center">

# Morphic Minds: The Intertwined Dance of Form and Intelligence, Blurring the Boundary Between Engineered and Biological Learning

[![IEEE CIM 2026](https://img.shields.io/badge/IEEE%20CIM-2026-00629B?style=flat-square)](https://doi.org/10.1109/MCI.2026.3753903)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FMCI.2026.3753903-blue?style=flat-square)](https://doi.org/10.1109/MCI.2026.3753903)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-D22128?style=flat-square)](LICENSE)
[![Simulator](https://img.shields.io/badge/Isaac%20Lab-RL%20Environment-76B900?style=flat-square)](#requirements--setup)

**Van Huyen Dang, Erdi Sayar, Hürkan Şahin, Alper Yegenoglu, and Erdal Kayacan**  
*Autonomous and Intelligent Systems (AiS), Paderborn University, Germany*

</div>

---

## Overview

**Morphic Minds** provides the NVIDIA Isaac Lab environment and reinforcement learning training code for a **morphologically adaptive quadrotor** that learns flight control and **in-flight arm folding** together. Instead of fixing airframe width in advance, a single policy outputs flight commands and an arm-folding command so the drone can adapt its width to the gate aperture during flight.

- **Interpretable Shaping:** Fuzzy-logic reward shaping (FLRS) guides gate approach and arm-fold tracking.
- **Shared Observations & Rewards:** All compared methods use identical **15-dimensional pure-geometry observations** and identical sparse task rewards.
- **Zero-Shot Sim-to-Real:** Policies trained only in simulation transfer directly to physical flight tests without real-world fine-tuning.

<table>
  <tr>
    <td colspan="2" align="center">
      <img src="figures/method.png" alt="Morphology-aware Fuzzy Reward Shaping" /><br />
      <sub>Morphology-aware Fuzzy Reward Shaping</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/sim2real_00.png" alt="Circular" /><br />
      <sub>Sim2real circular course</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/sim2real_01.png" alt="Slalom" /><br />
      <sub>Sim2real slalom course</sub>
    </td>
  </tr>
</table>

---

<!-- > [!TIP]
> **Key Results**
> - **96.20 ± 3.60%** success on uniform gates and **86.80 ± 4.00%** on mixed gates with **Mamdani-FLRS**.
> - **Zero-shot sim-to-real** flight through a 5-gate circular course and a 4-gate slalom course without real-world fine-tuning.
> - **11.5% lower mean electrical power** using on-demand adaptive folding compared with a permanently folded configuration in hardware tests. -->

---

## Methods

| Method | Code | Reward Formulation |
| :--- | :--- | :--- |
| **FLRS** (Mamdani / Sugeno) | `P` | Fuzzy gate-approach progress + fuzzy arm-fold tracking |
| **FARS[+AF]** | `BS` | FARS distance, speed, and alignment terms + FLRS arm-fold reward |
| **PBRS** | `PBRS` | Potential-based reward shaping baseline |
| **DPBA** | `DPBA` | Dynamic potential-based value-function advice baseline |

---

## Experimental Results

Simulation results report **mean ± standard deviation across 5 random seeds**. Policies are trained on mixed gates and evaluated over **1,500 episodes per environment** across **256 parallel environments**.

### PPO Policy Evaluation

| Scenario | Method | Success (%) | Collision (%) | Timeout (%) |
| :--- | :--- | ---: | ---: | ---: |
| **Uniform gates** | PBRS | 89.30 ± 7.00 | 4.30 ± 3.80 | 6.40 ± 3.00 |
| **Uniform gates** | DPBA | 90.10 ± 4.00 | 3.60 ± 5.00 | 6.30 ± 6.00 |
| **Uniform gates** | Sugeno-FLRS | 94.00 ± 3.90 | 3.50 ± 6.00 | 2.50 ± 3.00 |
| **Uniform gates** | **Mamdani-FLRS** | **96.20 ± 3.60** | **1.80 ± 2.70** | **2.00 ± 4.00** |
| **Mixed gates** | PBRS | 77.70 ± 8.60 | 12.10 ± 2.90 | 10.20 ± 7.00 |
| **Mixed gates** | DPBA | 81.10 ± 5.90 | 9.60 ± 7.00 | 9.30 ± 7.00 |
| **Mixed gates** | Sugeno-FLRS | 82.00 ± 4.30 | 8.30 ± 2.00 | 9.70 ± 5.00 |
| **Mixed gates** | **Mamdani-FLRS** | **86.80 ± 4.00** | **5.60 ± 6.00** | **7.60 ± 4.00** |

### Comparison with Adapted FARS[+AF]

`FARS[+AF]` combines the FARS approach reward with the FLRS arm-folding reward. Policies are trained on mixed gates and tested on both benchmarks.

| Scenario | Method | Success (%) | Collision (%) | Timeout (%) |
| :--- | :--- | ---: | ---: | ---: |
| **Uniform gates** | FARS-Sugeno[+AF] | 91.61 ± 2.75 | 4.43 ± 2.08 | 3.96 ± 1.44 |
| **Uniform gates** | FARS-Mamdani[+AF] | 77.53 ± 35.33 | 21.75 ± 35.54 | 0.72 ± 1.28 |
| **Uniform gates** | Sugeno-FLRS | 94.00 ± 3.90 | 3.50 ± 6.00 | 2.50 ± 3.00 |
| **Uniform gates** | **Mamdani-FLRS** | **96.20 ± 3.60** | **1.80 ± 2.70** | **2.00 ± 4.00** |
| **Mixed gates** | FARS-Sugeno[+AF] | 80.29 ± 2.21 | 12.71 ± 2.05 | 7.00 ± 1.11 |
| **Mixed gates** | FARS-Mamdani[+AF] | 67.17 ± 28.53 | 26.76 ± 28.72 | 6.07 ± 0.98 |
| **Mixed gates** | Sugeno-FLRS | 82.00 ± 4.30 | 8.30 ± 2.00 | 9.70 ± 5.00 |
| **Mixed gates** | **Mamdani-FLRS** | **86.80 ± 4.00** | **5.60 ± 6.00** | **7.60 ± 4.00** |

### Real-World Hardware Evaluation

| Experiment | Outcome |
| :--- | :--- |
| **Circular course** | Zero-shot traversal of **5 gates** |
| **Slalom course** | Zero-shot traversal of **4 gates** |
| **Training transfer** | Trained entirely in simulation; no real-world fine-tuning |
| **Power efficiency** | **11.5% lower** mean electrical power with on-demand folding vs. permanently folded arms |

---

## Requirements & Setup

- **NVIDIA Isaac Lab + Isaac Sim** installed and accessible
- **CUDA-capable GPU**
- **Drone articulation config** in `assets/drone_config.py` (`ArticulationCfg`)
- **Gate USD models** placed under `assets/models/`

---

## Training & Configuration

All commands run on a single GPU. Set environment variables inline or export them in the **same shell session** before running `run_training.sh`.

```bash
# Full paper comparison suite: FLRS, FARS[+AF], PBRS, DPBA
FUZZY_INFERENCE_MODE=sugeno TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh PAPER

# Single method
bash run_training.sh FLRS
bash run_training.sh FARS_AF
bash run_training.sh PBRS
bash run_training.sh DPBA
```

### Recommended Experiment Settings

**Sugeno-FLRS**

```bash
FUZZY_INFERENCE_MODE=sugeno TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FLRS
```

**Mamdani-FLRS**

```bash
FUZZY_INFERENCE_MODE=mamdani TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FLRS
```

**FARS[+AF] (Mamdani or Sugeno)**

```bash
FUZZY_INFERENCE_MODE=mamdani TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FARS_AF

FUZZY_INFERENCE_MODE=sugeno TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FARS_AF
```

**PBRS / DPBA** (`FUZZY_INFERENCE_MODE` is ignored; `TIME_PENALTY_RATE` still applies)

```bash
TIME_PENALTY_RATE=0.2 SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh PBRS

TIME_PENALTY_RATE=0.2 SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh DPBA
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ISAACLAB_DIR` | `$HOME/spear_upb_ws/IsaacLab` | Path to Isaac Lab root |
| `GPU_ID` | `0` | GPU index (`CUDA_VISIBLE_DEVICES`) |
| `NUM_ENVS` | `1024` | Number of parallel simulation environments |
| `MAX_ITERATIONS` | `250` | Number of PPO training iterations |
| `SEED_LIST` | `62` | Space-separated random seeds (e.g., `"5 10 15"`) |
| `FUZZY_INFERENCE_MODE` | `mamdani` | Fuzzy inference mode (`mamdani` or `sugeno`) for FLRS and FARS |
| `TIME_PENALTY_RATE` | `0.5` | Per-second time penalty (`0.2` common in paper runs) |
| `FUZZY_APPROACH_SCALE` | `1.2` | FLRS approach reward scaling factor |
| `FOLD_TRACK_SCALE` | `0.8` | Arm-fold tracking reward scaling factor |
| `FARS_VD_SCALE` | `10.0` | FARS distance–velocity scaling factor |

### Optional Debugging

Enable `FLRS_DEBUG=1` to print periodic `[approach]` and `[fold]` reward diagnostics during training:

```bash
FLRS_DEBUG=1 FUZZY_INFERENCE_MODE=mamdani TIME_PENALTY_RATE=0.2 \
  bash run_training.sh FLRS
```

---

## Repository Layout

```text
morphic_minds/
├── env_config.py        # Environment, rewards, and scene configuration
├── flrs_configs.py      # FLRS fuzzy rule bases
├── pyTFuzzy.py          # Vectorized Mamdani and Sugeno inference
├── agents/              # rl_games PPO configuration
├── assets/              # Drone cfg and USD models (user-supplied)
└── run_training.sh      # Single-GPU training launcher
```

---

## Bug Reports & Contributions

If you find any bugs, unexpected behavior, or setup issues, please raise an issue in the repository and include your command, environment details, and relevant logs. Pull requests are also welcome.

---

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@ARTICLE{11815978,
  author={Dang, Van Huyen and Sayar, Erdi and Şahin, Hürkan and Yegenoglu, Alper and Kayacan, Erdal},
  journal={IEEE Computational Intelligence Magazine},
  title={Morphic Minds: The Intertwined Dance of Form and Intelligence, Blurring the Boundary Between Engineered and Biological Learning},
  year={2026},
  volume={},
  number={},
  pages={1-15},
  keywords={Learning (artificial intelligence);Shape;Morphology;Arm;Drones;Optimization;Design methodology;Modeling;Reinforcement learning;Training;Aerial robotics;morphology-policy co-adaptation;fuzzy reward shaping;reinforcement learning},
  doi={10.1109/MCI.2026.3753903}
}
```