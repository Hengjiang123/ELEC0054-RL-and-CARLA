#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enforce a road_id whitelist for all vehicles (hero + optional NPCs).

Modes:
  - bounce   : teleport vehicle back to last valid pose when leaving whitelist
  - airwall  : zero velocity and push vehicle slightly back inside (feels like invisible wall)
  - physical : spawn construction barriers along whitelist boundary (real blocking)

Usage:
  1) Edit WHITELIST_IDS below (put your ring-road road_ids).
  2) Start CARLA server.
  3) Run this script, e.g.:
       python whitelist_enforcer.py --host 127.0.0.1 --port 2000 --mode bounce
     or  python whitelist_enforcer.py --mode airwall
     or  python whitelist_enforcer.py --mode physical --rows 2 --spacing 1.8

Notes:
- Script does NOT reload the map nor change sync settings.
- In training, prefer "bounce/airwall" (cleaner than mass barriers).
"""

import argparse
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import carla

# ======================= EDIT YOUR WHITELIST HERE =======================
WHITELIST_IDS: List[int] = [
    266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41, 1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43
]
# =======================================================================

ROLE_HERO = "hero"

# --------------------------- Helpers (core) ----------------------------

def get_wp(world: carla.World, loc: carla.Location) -> Optional[carla.Waypoint]:
    return world.get_map().get_waypoint(
        loc, project_to_road=True, lane_type=carla.LaneType.Driving
    )

def current_road_id(world: carla.World, actor: carla.Actor) -> Optional[int]:
    wp = get_wp(world, actor.get_location())
    return int(wp.road_id) if wp else None

def zero_velocity(actor: carla.Actor):
    try:
        actor.set_target_velocity(carla.Vector3D(0, 0, 0))
        actor.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
    except Exception:
        pass

def draw_text(world: carla.World, loc: carla.Location, text: str, life: float = 1.2):
    try:
        world.debug.draw_string(loc + carla.Location(z=1.6), text, life_time=life)
    except Exception:
        pass

def find_hero(world: carla.World) -> Optional[carla.Actor]:
    for v in world.get_actors().filter("vehicle.*"):
        if v.attributes.get("role_name", "") == ROLE_HERO:
            return v
    return None

# --------------------- Physical barrier utilities ----------------------

BARRIER_BPS = [
    "static.prop.constructionbarrier",
    "static.prop.streetbarrier",
    "static.prop.barrier",
]

def pick_barrier_bp(world: carla.World):
    lib = world.get_blueprint_library()
    for n in BARRIER_BPS:
        try:
            bp = lib.find(n)
            if bp:
                return bp
        except Exception:
            continue
    raise RuntimeError("No barrier blueprint found.")

def road_total_width_at(world: carla.World, loc: carla.Location) -> Tuple[float, carla.Waypoint, carla.Vector3D, carla.Vector3D]:
    m = world.get_map()
    wp_center = get_wp(world, loc)
    if wp_center is None:
        raise RuntimeError("No driving waypoint near location.")
    total_w = wp_center.lane_width
    left = wp_center
    right = wp_center
    while True:
        nl = left.get_left_lane()
        if nl is None or nl.lane_type != carla.LaneType.Driving:
            break
        total_w += nl.lane_width
        left = nl
    while True:
        nr = right.get_right_lane()
        if nr is None or nr.lane_type != carla.LaneType.Driving:
            break
        total_w += nr.lane_width
        right = nr
    fwd = wp_center.transform.get_forward_vector()
    right_vec = carla.Vector3D(fwd.y, -fwd.x, 0.0)
    return float(total_w), wp_center, fwd, right_vec

def spawn_barrier_line(world: carla.World, center_tf: carla.Transform, total_width: float, bp: carla.ActorBlueprint,
                       spacing: float = 1.5, overhang: float = 2.0, rows: int = 1, row_offset: float = 1.0) -> List[carla.Actor]:
    actors = []
    fwd = center_tf.get_forward_vector()
    right_vec = carla.Vector3D(fwd.y, -fwd.x, 0.0)

    def offset(loc: carla.Location, along: float, cross: float) -> carla.Location:
        return carla.Location(
            x=loc.x + along * fwd.x + cross * right_vec.x,
            y=loc.y + along * fwd.y + cross * right_vec.y,
            z=loc.z + along * fwd.z + cross * right_vec.z,
        )

    cover = total_width + 2 * overhang
    n_cols = max(1, int(cover / max(spacing, 0.5)))
    half = cover * 0.5
    base_loc = center_tf.location

    for r in range(rows):
        along = (r - (rows-1)/2.0) * row_offset
        jitter = (0.5 * spacing) if (r % 2 == 1) else 0.0
        for i in range(n_cols):
            cross = -half + i * spacing + jitter
            tf = carla.Transform(offset(base_loc, along, cross), carla.Rotation(yaw=center_tf.rotation.yaw))
            a = world.try_spawn_actor(bp, tf)
            if a is None:
                tf.location.z += 0.05
                a = world.try_spawn_actor(bp, tf)
            if a:
                actors.append(a)
    return actors

def build_boundary_transforms(world: carla.World, whitelist: Set[int]) -> List[carla.Transform]:
    """
    Use map topology to find edges that cross from whitelist -> non-whitelist.
    Place a barrier line perpendicular to road direction at those edges.
    """
    m = world.get_map()
    topos = m.get_topology()  # list of (wp_start, wp_end)
    transforms = []
    for a, b in topos:
        ra, rb = int(a.road_id), int(b.road_id)
        if (ra in whitelist) ^ (rb in whitelist):  # boundary edge
            # Use the mid transform between a and b as center
            la = a.transform.location
            lb = b.transform.location
            mid = carla.Location((la.x + lb.x) * 0.5, (la.y + lb.y) * 0.5, (la.z + lb.z) * 0.5)
            # Perpendicular line uses yaw of 'a' (or 'b'); close enough for a short fence
            transforms.append(carla.Transform(mid, a.transform.rotation))
    return transforms

# ------------------------- Enforcement modes --------------------------

def bounce(world: carla.World, actor: carla.Actor,
           last_valid: Dict[int, carla.Transform], cooldown: Dict[int, int], cooldown_frames: int = 8):
    aid = actor.id
    if cooldown.get(aid, 0) > 0:
        cooldown[aid] -= 1
        return
    tf = last_valid.get(aid, None)
    if tf is None:
        wp = get_wp(world, actor.get_location())
        tf = wp.transform if wp else actor.get_transform()
    zero_velocity(actor)
    tf.location.z += 0.05
    actor.set_transform(tf)
    zero_velocity(actor)
    cooldown[aid] = cooldown_frames

def airwall(world: carla.World, actor: carla.Actor,
            last_valid: Dict[int, carla.Transform], cooldown: Dict[int, int], backoff: float = 0.8, cooldown_frames: int = 6):
    aid = actor.id
    if cooldown.get(aid, 0) > 0:
        cooldown[aid] -= 1
        return
    tf = last_valid.get(aid, None)
    if tf is None:
        wp = get_wp(world, actor.get_location())
        tf = wp.transform if wp else actor.get_transform()
    # Push a bit further inside along -forward
    fwd = tf.get_forward_vector()
    pushed = carla.Transform(
        carla.Location(tf.location.x - backoff * fwd.x,
                       tf.location.y - backoff * fwd.y,
                       tf.location.z + 0.05),
        tf.rotation
    )
    zero_velocity(actor)
    actor.set_transform(pushed)
    zero_velocity(actor)
    cooldown[aid] = cooldown_frames

# ------------------------------ Main loop -----------------------------

def supervise_loop(host: str, port: int, whitelist_ids: List[int], mode: str,
                   include_npc: bool, label: bool,
                   barrier_rows: int, barrier_spacing: float, barrier_overhang: float, barrier_row_offset: float):
    whitelist = set(int(x) for x in whitelist_ids)
    if not whitelist:
        print("[ERROR] WHITELIST_IDS is empty. Edit the script and add road_ids.")
        return

    client = carla.Client(host, port)
    client.set_timeout(20.0)
    world = client.get_world()

    print(f"[INFO] Whitelist road_ids: {sorted(list(whitelist))}")

    # Physical barrier mode: spawn fences along the boundary and just return (no runtime supervision)
    spawned = []
    if mode.lower() == "physical":
        bp = pick_barrier_bp(world)
        tfs = build_boundary_transforms(world, whitelist)
        print(f"[INFO] Boundary edges: {len(tfs)} → spawning barrier lines...")
        for tf in tfs:
            total_w, _, _, _ = road_total_width_at(world, tf.location)
            spawned += spawn_barrier_line(
                world, tf, total_w, bp,
                spacing=barrier_spacing, overhang=barrier_overhang, rows=barrier_rows, row_offset=barrier_row_offset
            )
        print(f"[READY] Spawned {len(spawned)} barriers along whitelist boundary. Keep this script running (Ctrl+C to cleanup).")
        try:
            while True:
                world.wait_for_tick()
        except KeyboardInterrupt:
            print("\n[EXIT] KeyboardInterrupt. Cleaning up barriers...")
            for a in spawned[::-1]:
                try: a.destroy()
                except Exception: pass
            print("[DONE]")
        return

    # Runtime supervision (bounce / airwall)
    last_valid_tf: Dict[int, carla.Transform] = {}
    cooldown = defaultdict(int)

    hero = None
    try:
        while True:
            world.wait_for_tick()

            if hero is None:
                hero = find_hero(world)
                if hero:
                    last_valid_tf[hero.id] = hero.get_transform()
                    print(f"[HERO] Attached to hero id={hero.id}")

            actors = []
            if hero is not None:
                actors.append(hero)
            if include_npc:
                for v in world.get_actors().filter("vehicle.*"):
                    if hero and v.id == hero.id:
                        continue
                    actors.append(v)

            for v in actors:
                rid = current_road_id(world, v)
                if rid is None:
                    continue

                # Update last-valid when inside whitelist
                if rid in whitelist:
                    last_valid_tf[v.id] = v.get_transform()
                    if label:
                        draw_text(world, v.get_location(), f"OK road_id={rid}", life=0.6)
                    continue

                # Outside whitelist: enforce
                if label:
                    draw_text(world, v.get_location(), f"BLOCK road_id={rid}", life=1.0)

                if mode.lower() == "bounce":
                    bounce(world, v, last_valid_tf, cooldown)
                else:  # airwall
                    airwall(world, v, last_valid_tf, cooldown)

    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt. Bye.")
        return

# ------------------------------- CLI ---------------------------------

def main():
    ap = argparse.ArgumentParser(description="Enforce road_id whitelist with bounce/airwall/physical barriers.")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--mode", type=str, choices=["bounce", "airwall", "physical"], default="bounce")
    ap.add_argument("--include-npc", action="store_true", help="Also enforce for NPC vehicles")
    ap.add_argument("--label", action="store_true", help="Draw tiny debug labels when enforcing")
    # physical barrier params
    ap.add_argument("--rows", type=int, default=2, help="[physical] number of rows for barrier lines")
    ap.add_argument("--spacing", type=float, default=1.6, help="[physical] lateral spacing between barriers (m)")
    ap.add_argument("--overhang", type=float, default=2.0, help="[physical] extend beyond road width (m) at both ends")
    ap.add_argument("--row-offset", type=float, default=1.0, help="[physical] longitudinal offset between rows (m)")
    args = ap.parse_args()

    supervise_loop(args.host, args.port, WHITELIST_IDS, args.mode,
                   include_npc=args.include_npc, label=args.label,
                   barrier_rows=args.rows, barrier_spacing=args.spacing,
                   barrier_overhang=args.overhang, barrier_row_offset=args.row_offset)

if __name__ == "__main__":
    main()
