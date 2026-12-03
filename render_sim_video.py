"""Render BEV videos from Flow-Planner closed-loop simulation logs.

Light-theme rendering matching the paper's qualitative figure:
  - pale green route corridor (route roadblocks)
  - yellow ego with blue driven-path tail + planned trajectory
  - black other vehicles with heading chevrons
  - pink pedestrians, small black static obstacles
  - dashed light lane centerlines
  - full 15 s at 10 fps

Usage:
    cd /home/AutoDP/jainil.bavishi/Flow-Planner
    MPLBACKEND=Agg /scratch3/jainil.bavishi/flowplanner_env/bin/python3 render_sim_video.py
"""

import sys
sys.path.insert(0, '/home/AutoDP/jainil.bavishi/nuplan-devkit')
sys.path.insert(0, '/home/AutoDP/jainil.bavishi/interPlan')

import io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import imageio.v2 as imageio

from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

# ── Config ────────────────────────────────────────────────────────────────────
SIM_ROOT = Path('/scratch3/jainil.bavishi/flowplanner_exp/exp/simulation/'
                'closed_loop_nonreactive_agents/flow_planner/mini/'
                'flow_planner_release/model_wrapped_2026-04-23-18-59-56/'
                'simulation_log/diffusion_planner')
OUT_DIR  = Path('/scratch3/jainil.bavishi/flowplanner_videos/mini_paper')
OUT_DIR.mkdir(parents=True, exist_ok=True)

RENDER_TYPES = [
    'starting_protected_noncross_turn',
    'starting_unprotected_cross_turn',
    'stopping_at_stop_sign_with_lead',
    'waiting_for_pedestrian_to_cross',
]
MAX_PER_TYPE = 1
FRAME_SKIP   = 1        # 1 → all 150 steps (15 s @ 10 Hz)
FPS          = 10
VIEW_RANGE   = 40       # metres around ego
MAP_RADIUS   = 70       # how far to query map objects
FIGSIZE      = (7, 7)
DPI          = 110

# ── Paper-style palette (light theme) ────────────────────────────────────────
COL_BG         = '#fafafa'   # off-white page background
COL_OFFROAD    = '#ffffff'   # page / off-road
COL_LANE_FILL  = '#ffffff'   # road surface white
COL_LANE_EDGE  = '#b8b8b8'   # grey lane boundaries
COL_CENTERLINE = '#dbe6f0'   # pale blue dashed centerlines
COL_CONNECTOR  = '#f2f4f7'   # intersection connector slightly off-white
COL_INTERSECT  = '#ededed'   # intersection fill
COL_CROSSWALK  = '#e8dfc0'   # crosswalk tan
COL_CROSSWALK_E= '#bfae73'
COL_ROUTE      = '#c6e9c9'   # pale green route corridor
COL_ROUTE_EDGE = '#9ccda0'

COL_EGO        = '#f7c948'   # yellow ego
COL_EGO_EDGE   = '#b78d17'
COL_DRIVEN     = '#7ec3ea'   # light blue driven tail
COL_PREDICTED  = '#0d47a1'   # navy blue for planned trajectory ahead
COL_VEHICLE    = '#1a1a1a'   # near-black other vehicles
COL_VEHICLE_E  = '#3a3a3a'
COL_STATIC     = '#2a2a2a'
COL_PED        = '#c94a7a'   # pink pedestrians

# ── Helpers ───────────────────────────────────────────────────────────────────
def draw_shapely_poly(ax, poly, fc, ec, lw=0.5, alpha=1.0, zorder=1):
    try:
        coords = np.array(poly.exterior.coords)
        ax.add_patch(MplPolygon(coords, closed=True, fc=fc, ec=ec,
                                lw=lw, alpha=alpha, zorder=zorder))
    except Exception:
        pass

def draw_box(ax, cx, cy, heading, length, width, color, ec='white',
             alpha=0.95, zorder=5, lw=0.8):
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    corners_local = np.array([
        [ length/2,  width/2],
        [ length/2, -width/2],
        [-length/2, -width/2],
        [-length/2,  width/2],
    ])
    R = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    corners = (R @ corners_local.T).T + np.array([cx, cy])
    ax.add_patch(MplPolygon(corners, closed=True, fc=color, ec=ec,
                            lw=lw, alpha=alpha, zorder=zorder))

def draw_chevron(ax, cx, cy, heading, length, color='white',
                 alpha=0.9, zorder=6):
    """Small triangle showing vehicle heading (like paper figure)."""
    size = min(length * 0.35, 1.2)
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    tri_local = np.array([
        [ size * 0.9,  0.0],
        [-size * 0.4,  size * 0.55],
        [-size * 0.4, -size * 0.55],
    ])
    R = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    tri = (R @ tri_local.T).T + np.array([cx, cy])
    ax.add_patch(MplPolygon(tri, closed=True, fc=color, ec=color,
                            alpha=alpha, zorder=zorder))


def draw_route(ax, mapa, route_ids):
    """Pale green corridor over route roadblocks + connectors."""
    for rid in route_ids:
        for layer in (SemanticMapLayer.ROADBLOCK,
                      SemanticMapLayer.ROADBLOCK_CONNECTOR):
            obj = mapa.get_map_object(rid, layer)
            if obj is None:
                continue
            draw_shapely_poly(ax, obj.polygon, fc=COL_ROUTE, ec=COL_ROUTE_EDGE,
                              lw=0.6, alpha=0.55, zorder=2)
            break


def draw_map(ax, mapa, ego_pt, radius=MAP_RADIUS):
    layers = [SemanticMapLayer.LANE,
              SemanticMapLayer.LANE_CONNECTOR,
              SemanticMapLayer.INTERSECTION,
              SemanticMapLayer.CROSSWALK]
    try:
        result = mapa.get_proximal_map_objects(
            point=ego_pt, radius=radius, layers=layers)
    except Exception:
        return

    # intersections
    for obj in result.get(SemanticMapLayer.INTERSECTION, []):
        draw_shapely_poly(ax, obj.polygon, fc=COL_INTERSECT, ec=COL_LANE_EDGE,
                          lw=0.3, zorder=1)

    # lane connectors
    for obj in result.get(SemanticMapLayer.LANE_CONNECTOR, []):
        draw_shapely_poly(ax, obj.polygon, fc=COL_CONNECTOR, ec=COL_LANE_EDGE,
                          lw=0.3, alpha=0.9, zorder=1)

    # lanes
    for lane in result.get(SemanticMapLayer.LANE, []):
        draw_shapely_poly(ax, lane.polygon, fc=COL_LANE_FILL, ec=COL_LANE_EDGE,
                          lw=0.6, zorder=3)
        try:
            pts = np.array([[p.x, p.y] for p in lane.baseline_path.discrete_path])
            ax.plot(pts[:, 0], pts[:, 1], color=COL_CENTERLINE, lw=0.8,
                    linestyle=(0, (4, 4)), alpha=0.9, zorder=3)
        except Exception:
            pass

    # crosswalks
    for obj in result.get(SemanticMapLayer.CROSSWALK, []):
        draw_shapely_poly(ax, obj.polygon, fc=COL_CROSSWALK,
                          ec=COL_CROSSWALK_E, lw=0.8, alpha=0.8, zorder=4)


# ── Render one scenario ───────────────────────────────────────────────────────
def render_scenario(log_path: Path, out_path: Path, label: str):
    print(f'  Loading {log_path.name}...')
    sim_log  = SimulationLog.load_data(log_path)
    hist     = sim_log.simulation_history
    steps    = hist.data
    mapa     = hist.map_api
    route_ids = sim_log.scenario.get_route_roadblock_ids()

    # Pre-compute full driven path across all steps so each frame can
    # show the tail up to that moment.
    driven_xy = np.array([[st.ego_state.rear_axle.x,
                           st.ego_state.rear_axle.y] for st in steps])

    frames = []
    for idx in range(0, len(steps), FRAME_SKIP):
        s        = steps[idx]
        ego      = s.ego_state
        ex, ey   = ego.rear_axle.x, ego.rear_axle.y
        eheading = ego.rear_axle.heading

        try:
            traj_wps = s.trajectory.get_sampled_trajectory()
            traj_xy  = np.array([[wp.rear_axle.x, wp.rear_axle.y]
                                 for wp in traj_wps])
        except Exception:
            traj_xy = np.empty((0, 2))

        agents  = s.observation.tracked_objects.get_agents()
        statics = s.observation.tracked_objects.get_static_objects()

        fig, ax = plt.subplots(figsize=FIGSIZE, facecolor=COL_BG)
        ax.set_facecolor(COL_OFFROAD)
        ax.set_aspect('equal')
        ax.set_xlim(ex - VIEW_RANGE, ex + VIEW_RANGE)
        ax.set_ylim(ey - VIEW_RANGE, ey + VIEW_RANGE)
        ax.axis('off')

        # 1. route corridor (deepest)
        draw_route(ax, mapa, route_ids)

        # 2. base map
        draw_map(ax, mapa, ego.rear_axle)

        # 3. driven path tail (blue behind ego)
        if idx >= 1:
            tail = driven_xy[:idx+1]
            ax.plot(tail[:, 0], tail[:, 1], color=COL_DRIVEN,
                    lw=3.2, alpha=0.95, zorder=7, solid_capstyle='round')

        # 4. planned trajectory ahead (navy solid line, like paper)
        if len(traj_xy) > 1:
            ax.plot(traj_xy[:, 0], traj_xy[:, 1], color=COL_PREDICTED,
                    lw=2.5, alpha=0.95, zorder=8, solid_capstyle='round')

        # 5. static obstacles
        for obj in statics:
            try:
                b = getattr(obj, 'box', None)
                l2, w2 = (b.length, b.width) if b else (1.0, 1.0)
                draw_box(ax, obj.center.x, obj.center.y, obj.center.heading,
                         max(l2, 0.6), max(w2, 0.6),
                         color=COL_STATIC, ec=COL_STATIC,
                         zorder=6, lw=0.3, alpha=0.95)
            except Exception:
                pass

        # 6. dynamic agents
        for agent in agents:
            try:
                cx, cy = agent.center.x, agent.center.y
                h      = agent.center.heading
                if agent.tracked_object_type == TrackedObjectType.PEDESTRIAN:
                    ax.scatter(cx, cy, c=COL_PED, s=55, zorder=7,
                               edgecolors='white', linewidths=0.6)
                else:
                    b = getattr(agent, 'box', None)
                    l2, w2 = (b.length, b.width) if b else (4.5, 2.0)
                    draw_box(ax, cx, cy, h, l2, w2,
                             color=COL_VEHICLE, ec=COL_VEHICLE_E,
                             zorder=6, lw=0.6)
                    draw_chevron(ax, cx, cy, h, l2,
                                 color='white', zorder=7)
            except Exception:
                pass

        # 7. ego (on top)
        draw_box(ax, ex, ey, eheading, length=4.8, width=2.0,
                 color=COL_EGO, ec=COL_EGO_EDGE, zorder=9, lw=1.0)
        draw_chevron(ax, ex, ey, eheading, 4.8, color=COL_EGO_EDGE,
                     zorder=10, alpha=1.0)

        # 8. time annotation (bottom-left, paper style)
        t_sec = idx * 0.1
        ax.text(ex - VIEW_RANGE + 2, ey - VIEW_RANGE + 2,
                f't = {t_sec:.0f}s', color='#222',
                fontsize=16, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='white', edgecolor='#bbb',
                          alpha=0.9, lw=0.8),
                zorder=20)

        # save frame
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=DPI, bbox_inches=None,
                    facecolor=COL_BG, pad_inches=0)
        buf.seek(0)
        img = imageio.imread(buf)
        h, w = img.shape[:2]
        img = img[:h - h % 2, :w - w % 2]       # libx264 needs even dims
        frames.append(img)
        plt.close(fig)

    if not frames:
        print('  No frames generated.')
        return

    imageio.mimwrite(str(out_path), frames, fps=FPS, macro_block_size=1)
    print(f'  Saved {len(frames)} frames → {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────
scenario_types = sorted(p.name for p in SIM_ROOT.iterdir() if p.is_dir())
if RENDER_TYPES:
    scenario_types = [s for s in scenario_types if s in RENDER_TYPES]

print(f'Rendering scenario types: {scenario_types}')

for stype in scenario_types:
    stype_dir = SIM_ROOT / stype
    log_files = sorted(stype_dir.rglob('*.msgpack.xz'))[:MAX_PER_TYPE]
    print(f'\n[{stype}]  {len(log_files)} scenario(s)')
    for log_path in log_files:
        scenario_id = log_path.stem.replace('.msgpack', '')
        out_path    = OUT_DIR / f'{stype}__{scenario_id}.mp4'
        label       = f'{stype} / {scenario_id}'
        try:
            render_scenario(log_path, out_path, label)
        except Exception as e:
            import traceback
            print(f'  ERROR: {e}')
            traceback.print_exc()

print(f'\nDone. Videos in {OUT_DIR}')
