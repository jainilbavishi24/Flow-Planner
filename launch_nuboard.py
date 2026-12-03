"""Launch nuBoard for the mini closed-loop simulation run."""

import os
import sys

# nuBoard asserts these env vars on page load (for its Cloud tab)
os.environ.setdefault('NUPLAN_EXP_ROOT',  '/scratch3/jainil.bavishi/flowplanner_exp')
os.environ.setdefault('NUPLAN_DATA_ROOT', '/fast_scratch/autodp/nuplan/dataset')
os.environ.setdefault('NUPLAN_MAPS_ROOT', '/fast_scratch/autodp/nuplan/dataset/maps')

sys.path.insert(0, '/home/AutoDP/jainil.bavishi/nuplan-devkit')

import nest_asyncio
nest_asyncio.apply()

from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.nuboard.nuboard import NuBoard
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping

NUBOARD_FILE = ('/scratch3/jainil.bavishi/flowplanner_exp/exp/simulation/'
                'closed_loop_nonreactive_agents/flow_planner/mini/flow_planner_release/'
                'model_wrapped_2026-04-23-21-05-06/nuboard_1776978322.nuboard')
DATA_ROOT    = '/fast_scratch/autodp/nuplan/dataset/nuplan-v1.1/splits/mini'
MAPS_ROOT    = '/fast_scratch/autodp/nuplan/dataset/maps'
SENSOR_ROOT  = '/fast_scratch/autodp/nuplan/dataset/nuplan-v1.1/sensor_blobs'
PORT         = 5006

print('Building scenario builder...')
scenario_builder = NuPlanScenarioBuilder(
    data_root=DATA_ROOT,
    map_root=MAPS_ROOT,
    sensor_root=SENSOR_ROOT,
    db_files=None,
    map_version='nuplan-maps-v1.0',
    scenario_mapping=ScenarioMapping(scenario_map={}, subsample_ratio_override=0.5),
    vehicle_parameters=get_pacifica_parameters(),
    verbose=True,
)

print(f'Launching nuBoard at http://localhost:{PORT}')
nuboard = NuBoard(
    nuboard_paths=[NUBOARD_FILE],
    scenario_builder=scenario_builder,
    vehicle_parameters=get_pacifica_parameters(),
    port_number=PORT,
    async_scenario_rendering=True,
)
nuboard.run()
