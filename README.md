# Morphic Minds

Quadrotor gate-traversal environment for [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) with fuzzy-logic reward systems (FLRS / FARS).

## Methods (paper)

| Public name | Internal code | Description |
|-------------|---------------|-------------|
| **FLRS** (Mamdani / Sugeno) | `P` | Fuzzy approach progress + fuzzy squeeze (fold) tracking |
| **FARS[+AF]** | `BS` | FARS distance/speed + alignment, plus the same squeeze reward |
| **PBRS** | `PBRS` | Potential-based reward shaping baseline |
| **DPBA** | `DPBA` | Dynamic potential-based value-function advice |

All methods share identical 15-D pure-geometry observations and the same sparse task rewards.

## Requirements

- Isaac Lab + Isaac Sim
- CUDA GPU
- Project-specific drone `ArticulationCfg` in `assets/drone_config.py`
- Gate USD models under `assets/models/`

## Training (single GPU)

```bash
# Smoke test (short; not for reporting)
bash run_training.sh SMOKE

# Paper comparison set: FLRS, FARS[+AF], PBRS, DPBA
bash run_training.sh PAPER

# Single method
bash run_training.sh FLRS
bash run_training.sh FARS_AF
bash run_training.sh PBRS
bash run_training.sh DPBA
```

### Recommended paper-style settings

Hyperparameters must be set in the **same** command (or exported in the same shell) so the training process sees them.

**Sugeno-FLRS** (example matching common experiment settings):

```bash
FUZZY_INFERENCE_MODE=sugeno TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FLRS
```

**Mamdani-FLRS**:

```bash
FUZZY_INFERENCE_MODE=mamdani TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FLRS
```

**FARS[+AF]** (Mamdani or Sugeno):

```bash
FUZZY_INFERENCE_MODE=mamdani TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FARS_AF

FUZZY_INFERENCE_MODE=sugeno TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh FARS_AF
```

**PBRS / DPBA** (fuzzy mode is ignored; time penalty still applies):

```bash
TIME_PENALTY_RATE=0.2 SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh PBRS

TIME_PENALTY_RATE=0.2 SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh DPBA
```

**Full paper set with shared settings**:

```bash
FUZZY_INFERENCE_MODE=sugeno TIME_PENALTY_RATE=0.2 \
  SEED_LIST="5 10 15" MAX_ITERATIONS=250 \
  bash run_training.sh PAPER
```

### Environment variables

| Variable | Default | Notes |
|----------|---------|-------|
| `ISAACLAB_DIR` | `$HOME/spear_upb_ws/IsaacLab` | Isaac Lab root |
| `GPU_ID` | `0` | Physical GPU (`CUDA_VISIBLE_DEVICES`) |
| `NUM_ENVS` | `1024` (`64` for SMOKE) | Parallel environments |
| `MAX_ITERATIONS` | `250` (`5` for SMOKE) | Training iterations |
| `SEED_LIST` | `62` | Space-separated seeds, e.g. `"5 10 15"` |
| `FUZZY_INFERENCE_MODE` | `mamdani` | `mamdani` or `sugeno` (FLRS / FARS) |
| `TIME_PENALTY_RATE` | `0.5` | Per-second time cost; paper runs often use `0.2` |
| `FUZZY_APPROACH_SCALE` | `1.2` | FLRS approach scale |
| `FOLD_TRACK_SCALE` | `0.8` | Squeeze / fold tracking scale |
| `FARS_VD_SCALE` | `10.0` | FARS distance–velocity scale |

Verify the active config in the log:

```text
[reward] mode=FLRS variant=P fuzzy_inference=sugeno ... time_pen=0.2 obs_dim=15 ...
```

If `fuzzy_inference` or `time_pen` do not match what you set, the variables did not reach the process.

### Optional debug

```bash
FLRS_DEBUG=1 FUZZY_INFERENCE_MODE=mamdani TIME_PENALTY_RATE=0.2 \
  bash run_training.sh FLRS
```

Prints periodic `[approach]` / `[fold]` reward diagnostics.

## Layout

```
morphic_minds/
├── env_config.py        # Environment, rewards, scene
├── flrs_configs.py      # FLRS fuzzy rule bases
├── pyTFuzzy.py          # Vectorised Mamdani / Sugeno inference
├── agents/              # rl_games PPO config
├── assets/              # Drone cfg + USD models (user-supplied)
└── run_training.sh      # Single-GPU launcher
```

## Licence

BSD-3-Clause (see `LICENSE`).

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