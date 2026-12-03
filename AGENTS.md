# Agent Instructions for Flow-Planner

These notes help coding agents get productive quickly. Keep changes minimal and link to source docs.
<!--  -->
## Start Here

- Project overview and setup: [README.md](README.md)

## Common Commands

- Install dependencies (after cloning): see [README.md](README.md)
- Train: [flow_planner/run_script/launch_train.sh](flow_planner/run_script/launch_train.sh)
- Simulate (nuPlan): [flow_planner/run_script/launch_sim_nuplan.sh](flow_planner/run_script/launch_sim_nuplan.sh)
- Convenience sim scripts with local paths: [run_mini_sim.sh](run_mini_sim.sh), [run_val14_sim.sh](run_val14_sim.sh), [run_interplan_sim.sh](run_interplan_sim.sh)

## Configuration Entry Points (Hydra)

- Root training config: [flow_planner/script/flow_planner_standard.yaml](flow_planner/script/flow_planner_standard.yaml)
- Dataset path wiring: [flow_planner/script/data/dataset/nuplan_data.yaml](flow_planner/script/data/dataset/nuplan_data.yaml)
- Model/core configs: [flow_planner/script/model/flow_planner.yaml](flow_planner/script/model/flow_planner.yaml), [flow_planner/script/core/flow_matching.yaml](flow_planner/script/core/flow_matching.yaml)
- Optimizer/scheduler/recorder: [flow_planner/script/optimizer/adamw.yaml](flow_planner/script/optimizer/adamw.yaml), [flow_planner/script/scheduler/step_lr.yaml](flow_planner/script/scheduler/step_lr.yaml), [flow_planner/script/recorder/tensorboard.yaml](flow_planner/script/recorder/tensorboard.yaml)

## Key Modules

- Planner entry (simulation): [flow_planner/planner.py](flow_planner/planner.py)
- Training entry: [flow_planner/trainer.py](flow_planner/trainer.py)
- Core flow matching: [flow_planner/core/flow_matching_core.py](flow_planner/core/flow_matching_core.py)
- Model code: [flow_planner/model/](flow_planner/model/)
- Data pipeline: [flow_planner/data/](flow_planner/data/)
- nuPlan sim configs: [flow_planner/nuplan_simulation/](flow_planner/nuplan_simulation/)

## Data Preprocessing

- NuPlan to npz conversion: [preprocess_nuplan.py](preprocess_nuplan.py)
- Dataset loader: [flow_planner/data/dataset/nuplan.py](flow_planner/data/dataset/nuplan.py)

## Gotchas

- Many scripts hardcode local paths (preprocess, sim, nuBoard, video render). Expect to edit for your environment: [preprocess_nuplan.py](preprocess_nuplan.py), [launch_nuboard.py](launch_nuboard.py), [render_sim_video.py](render_sim_video.py), [run_val14_sim.sh](run_val14_sim.sh).
- Training relies on env vars for data/output paths; ensure they are set in [flow_planner/run_script/launch_train.sh](flow_planner/run_script/launch_train.sh).
- Simulation expects both a checkpoint and matching Hydra config; see [flow_planner/run_script/launch_sim_nuplan.sh](flow_planner/run_script/launch_sim_nuplan.sh).
