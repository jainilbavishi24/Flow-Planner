#!/bin/bash
# Run Flow-Planner on the InterPlan benchmark (closed-loop simulation).
# Combines Flow-Planner's launch_sim_nuplan.sh with interPlan's sim_pdm_closed.sh layout.

export CUDA_VISIBLE_DEVICES=0
export HYDRA_FULL_ERROR=1

###################################
# Paths on spectre
###################################
export NUPLAN_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/nuplan-devkit
export NUPLAN_DATA_ROOT=/fast_scratch/autodp/nuplan/dataset
export NUPLAN_MAPS_ROOT=/scratch3/jainil.bavishi/nuplan_maps/maps
export NUPLAN_EXP_ROOT=/scratch3/jainil.bavishi/flowplanner_exp

export INTERPLAN_PLUGIN_ROOT=/home/AutoDP/jainil.bavishi/interPlan
export FLOW_PLANNER_ROOT=/home/AutoDP/jainil.bavishi/Flow-Planner

mkdir -p "$NUPLAN_EXP_ROOT"

###################################
# Flow-Planner checkpoint paths
###################################
CKPT_DIR=/scratch3/jainil.bavishi/flowplanner_ckpt
CONFIG_FILE="$CKPT_DIR/model_config.yaml"
CKPT_FILE="$CKPT_DIR/model_wrapped.pth"

###################################
# Simulation config
###################################
EXPERIMENT=flow_planner_interplan_full335
# scenario filter choices from InterPlan:
#   - interplan10  (80 scenarios, official paper subset)
#   - benchmark_scenarios  (full 335)
SCENARIO_FILTER=benchmark_scenarios

# InterPlan benchmark flavour (default: reactive-ish closed-loop, PDMS scored)
SIM_CONFIG=default_interplan_benchmark

PLANNER=flow_planner

python "$INTERPLAN_PLUGIN_ROOT/interplan/planning/script/run_simulation.py" \
    +simulation="$SIM_CONFIG" \
    planner="$PLANNER" \
    planner.flow_planner.config_path="$CONFIG_FILE" \
    planner.flow_planner.ckpt_path="$CKPT_FILE" \
    scenario_filter="$SCENARIO_FILTER" \
    scenario_builder.data_root="$NUPLAN_DATA_ROOT/nuplan-v1.1/test" \
    experiment_name="$EXPERIMENT" \
    worker=ray_distributed \
    worker.threads_per_node=16 \
    number_of_gpus_allocated_per_simulation=0.15 \
    verbose=true \
    enable_simulation_progress_bar=true \
    hydra.searchpath="[\
pkg://flow_planner.nuplan_simulation.scenario_filter,\
pkg://flow_planner.nuplan_simulation,\
pkg://interplan.planning.script.config.common,\
pkg://interplan.planning.script.config.simulation,\
pkg://interplan.planning.script.experiments,\
pkg://nuplan.planning.script.config.common,\
pkg://nuplan.planning.script.config.simulation,\
pkg://nuplan.planning.script.experiments\
]"
