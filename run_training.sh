#!/usr/bin/env bash
# Single-GPU training launcher for Morphic Minds (Isaac Lab + rl_games).
# Paper methods: FLRS (Mamdani/Sugeno), FARS+AF, PBRS, DPBA.
set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/spear_upb_ws/IsaacLab}"
TASK="${TASK:-morphic_minds}"
GPU_ID="${GPU_ID:-0}"
CHOICE="${1:-SMOKE}"
CHOICE="${CHOICE^^}"

# Public method names map to internal ablation codes used by env_config.py
case "$CHOICE" in
    SMOKE)
        # Quick sanity check of the main paper methods
        METHODS=(FLRS FARS_AF PBRS DPBA)
        ;;
    PAPER)
        # Full paper comparison set
        METHODS=(FLRS FARS_AF PBRS DPBA)
        ;;
    FLRS|FARS_AF|PBRS|DPBA)
        METHODS=("$CHOICE")
        ;;
    ALL)
        # All internal variants (includes ablations)
        METHODS=(FLRS FARS_AF FARS P_NO_SQ P_CONST_GAIN PBRS DPBA)
        ;;
    *)
        echo "Usage: bash $0 {SMOKE|PAPER|FLRS|FARS_AF|PBRS|DPBA|ALL}" >&2
        echo "  FLRS     – fuzzy approach + squeeze (set FUZZY_INFERENCE_MODE=mamdani|sugeno)" >&2
        echo "  FARS_AF  – FARS + arm-folding reward (paper FARS[+AF])" >&2
        echo "  PBRS     – potential-based reward shaping baseline" >&2
        echo "  DPBA     – dynamic potential-based value-function advice" >&2
        exit 2
        ;;
esac

if [[ "$CHOICE" == SMOKE ]]; then
    NUM_ENVS="${NUM_ENVS:-64}"
    MAX_ITERATIONS="${MAX_ITERATIONS:-5}"
else
    NUM_ENVS="${NUM_ENVS:-1024}"
    MAX_ITERATIONS="${MAX_ITERATIONS:-250}"
fi

SEED_LIST="${SEED_LIST:-62}"
FUZZY_INFERENCE_MODE="${FUZZY_INFERENCE_MODE:-mamdani}"

[[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ &&
   "$MAX_ITERATIONS" =~ ^[1-9][0-9]*$ &&
   "$GPU_ID" =~ ^[0-9]+$ ]] || {
    echo "Invalid NUM_ENVS / MAX_ITERATIONS / GPU_ID" >&2
    exit 2
}

read -r -a SEEDS <<< "$SEED_LIST"
[[ ${#SEEDS[@]} -gt 0 ]] || { echo "Empty SEED_LIST" >&2; exit 2; }
for SEED in "${SEEDS[@]}"; do
    [[ "$SEED" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $SEED" >&2; exit 2; }
done

cd "$ISAACLAB_DIR"
TRAIN_SCRIPT="scripts/reinforcement_learning/rl_games/train.py"
[[ -x ./isaaclab.sh && -f "$TRAIN_SCRIPT" ]] || {
    echo "Isaac Lab launcher or train script not found in $ISAACLAB_DIR" >&2
    exit 3
}

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1
export FUZZY_INFERENCE_MODE

# Clear legacy overrides that could alter reward behaviour if set in the shell
unset \
    FLRS_V2 \
    FIX_SQUEEZE_REFERENCE \
    FLRS_SOFT_ALIGN \
    SQUEEZE_RULES_V2 \
    APPROACH_RULES_V2 \
    SQUEEZE_RELEASE_M \
    FOLD_COST_RATE


LOG_DIR="logs/launcher/morphic_minds_gpu${GPU_ID}_${CHOICE}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$LOG_DIR"

echo "Task=$TASK  GPU=$GPU_ID  methods=${METHODS[*]}  seeds=${SEEDS[*]}"
echo "num_envs=$NUM_ENVS  iterations=$MAX_ITERATIONS  fuzzy=$FUZZY_INFERENCE_MODE"
echo "logs=$LOG_DIR"

for SEED in "${SEEDS[@]}"; do
    for METHOD in "${METHODS[@]}"; do
        case "$METHOD" in
            FLRS)
                VARIANT=P
                MODE=FLRS
                ;;
            FARS_AF)
                VARIANT=BS
                MODE=FARS_DIRECT
                ;;
            FARS)
                VARIANT=B
                MODE=FARS_DIRECT
                ;;
            P_NO_SQ)
                VARIANT=P_NO_SQ
                MODE=FLRS
                ;;
            P_CONST_GAIN)
                VARIANT=P_CONST_GAIN
                MODE=FLRS
                ;;
            PBRS)
                VARIANT=PBRS
                MODE=PBRS
                ;;
            DPBA)
                VARIANT=DPBA
                MODE=DPBA
                ;;
            *)
                echo "Unknown method: $METHOD" >&2
                exit 2
                ;;
        esac

        RUN_LOG="$LOG_DIR/${METHOD}_seed${SEED}.log"
        echo ">>> $METHOD  seed=$SEED  variant=$VARIANT"

        if ABLATION_VARIANT="$VARIANT" REWARD_MODE="$MODE" \
            ./isaaclab.sh -p "$TRAIN_SCRIPT" \
                --task "$TASK" \
                --device cuda:0 \
                --num_envs "$NUM_ENVS" \
                --seed "$SEED" \
                --max_iterations "$MAX_ITERATIONS" \
                --headless \
                2>&1 | tee "$RUN_LOG"
        then
            :
        else
            echo "Training failed (status ${PIPESTATUS[*]}); log=$RUN_LOG" >&2
            exit 1
        fi

        if ! grep -q "mode=${MODE}" "$RUN_LOG"; then
            echo "Validation failed for $METHOD; check log: $RUN_LOG" >&2
            exit 3
        fi

        echo "Finished $METHOD seed=$SEED"
    done
done

echo "Completed. Logs: $LOG_DIR"
