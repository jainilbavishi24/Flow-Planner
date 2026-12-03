#!/bin/bash
# Run Flow-Planner closed-loop simulation on the nuPlan val14 benchmark.
# val logs are a subset of trainval .db files.

export CUDA_VISIBLE_DEVICES=0
export HYDRA_FULL_ERROR=1

###################################
# Paths
###################################
export NUPLAN_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/nuplan-devkit
export NUPLAN_DATA_ROOT=/fast_scratch/autodp/nuplan/dataset
export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/nuplan/dataset/maps
export NUPLAN_EXP_ROOT=/scratch3/jainil.bavishi/flowplanner_exp

export FLOW_PLANNER_ROOT=/home/AutoDP/jainil.bavishi/Flow-Planner
PYTHON=/scratch3/jainil.bavishi/flowplanner_env/bin/python

mkdir -p "$NUPLAN_EXP_ROOT"

###################################
# Checkpoint
###################################
CKPT_DIR=/scratch3/jainil.bavishi/flowplanner_ckpt
CONFIG_FILE="$CKPT_DIR/model_config.yaml"
CKPT_FILE="$CKPT_DIR/model_wrapped.pth"

###################################
# Simulation config
###################################
BRANCH_NAME=flow_planner_release
PLANNER=flow_planner

# Challenge: closed_loop_nonreactive_agents | closed_loop_reactive_agents
CHALLENGE=closed_loop_nonreactive_agents
SPLIT=val14

FILENAME=$(basename "$CKPT_FILE")
FILENAME_WITHOUT_EXTENSION="${FILENAME%.*}"

# NOTE: nuPlan's default nuplan.yaml scenario_builder points to
#   ${NUPLAN_DATA_ROOT}/nuplan-v1.1/trainval
# On this server the actual layout is .../nuplan-v1.1/splits/trainval ,
# so override scenario_builder.data_root explicitly.

"$PYTHON" "$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py" \
    +simulation="$CHALLENGE" \
    planner="$PLANNER" \
    planner.flow_planner.config_path="$CONFIG_FILE" \
    planner.flow_planner.ckpt_path="$CKPT_FILE" \
    scenario_builder=nuplan \
    scenario_builder.data_root="$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/trainval" \
    scenario_filter="$SPLIT" \
    experiment_uid="$PLANNER/$SPLIT/$BRANCH_NAME/${FILENAME_WITHOUT_EXTENSION}_$(date '+%Y-%m-%d-%H-%M-%S')" \
    verbose=true \
    worker=ray_distributed \
    worker.threads_per_node=64 \
    distributed_mode='SINGLE_NODE' \
    number_of_gpus_allocated_per_simulation=0.15 \
    enable_simulation_progress_bar=true \
    hydra.searchpath="[pkg://flow_planner.nuplan_simulation.scenario_filter, pkg://flow_planner.nuplan_simulation, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]"
