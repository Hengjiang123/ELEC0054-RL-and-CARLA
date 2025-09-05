# whitelist_enforcer_put_barrier.py
from __future__ import annotations
import argparse
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
import sys
import time

# PyYAML only needed for spawning exit barriers from config
try:
    import yaml
except Exception:
    yaml = None

import carla

# ======================= EDIT YOUR WHITELIST HERE =======================
WHITELIST_IDS: List[int] = [
    266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41, 1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43
]
# =======================================================================

ROLE_HERO = "hero"

BARRIER_BP_CANDIDATES = [
    "static.prop.streetbarrier",
    "static.prop.constructionbarrier",
    "static.prop.barrier",
]

# --------------------------- Helpers ----------------------------

def get_wp(world: carla.World, loc: carla.Location) -> Optional[carla.Waypoint]:
    return world.get_map().get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)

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

def pick_barrier_bp(world: carla.World) -> carla.ActorBlueprint:
    lib = world.get_blueprint_library()
    for n in BARRIER_BP_CANDIDATES:
        try:
            bp = lib.find(n)
            if bp:
                return bp
        except Exception:
            continue
    raise RuntimeError("Barrier blueprint not found. Tried: " + ", ".join(BARRIER_BP_CANDIDATES))

def road_total_width_at(world: carla.World, loc: carla.Location) -> Tuple[float, carla.Waypoint, carla.Vector3D, carla.Vector3D]:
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

def draw_barrier_debug(world: carla.World, actor: carla.Actor, label: str, life_time: float = 2.0):
    try:
        bb = actor.bounding_box
        tf = actor.get_transform()
        world.debug.draw_box(bb, tf.rotation, tf.location, thickness=0.1, life_time=life_time)
        world.debug.draw_string(tf.location + carla.Location(z=1.6), label, draw_shadow=False, life_time=life_time)
    except Exception:
        pass

# -------------------- Whitelist enforcement (bounce/airwall/physical) --------------------

def build_boundary_transforms(world: carla.World, whitelist: Set[int]) -> List[carla.Transform]:
    m = world.get_map()
    topos = m.get_topology()
    transforms = []
    for a, b in topos:
        ra, rb = int(a.road_id), int(b.road_id)
        if (ra in whitelist) ^ (rb in whitelist):
            la = a.transform.location
            lb = b.transform.location
            mid = carla.Location((la.x + lb.x) * 0.5, (la.y + lb.y) * 0.5, (la.z + lb.z) * 0.5)
            transforms.append(carla.Transform(mid, a.transform.rotation))
    return transforms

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

# -------------------- Exit barriers from config.yaml --------------------

def load_cfg(path: str) -> Optional[dict]:
    if yaml is None:
        print("[INFO] PyYAML not installed. Skip exit-barrier spawning. (pip install pyyaml)")
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"[INFO] Cannot read {path}: {e}. Skip exit-barrier spawning.")
        return None

def spawn_barriers_from_points(world: carla.World, points: List[dict], barrier_bp: carla.ActorBlueprint) -> List[carla.Actor]:
    actors = []
    for i, p in enumerate(points):
        tf = carla.Transform(
            carla.Location(
                x=float(p["x"]),
                y=float(p["y"]),
                z=float(p.get("z", 0.15)),
            ),
            carla.Rotation(yaw=float(p.get("yaw", 0.0))),
        )
        actor = world.try_spawn_actor(barrier_bp, tf)
        if actor is None:
            print(f"[WARN] Failed to spawn barrier #{i} at {tf.location}")
            continue
        actors.append(actor)
        draw_barrier_debug(world, actor, label=f"EXIT_BLOCK #{i}")
    print(f"[OK] Spawned {len(actors)}/{len(points)} barrier(s).")
    return actors

# ------------------------------- MAIN ----------------------------------

def main():
    ap = argparse.ArgumentParser(description="CARLA Highway All-in-One (whitelist + exit barriers). All flags optional.")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)

    # (Optional) allow overriding defaults if desired:
    ap.add_argument("--mode", type=str, choices=["bounce", "airwall", "physical"], default="bounce",
                    help="Whitelist enforcement mode (default: bounce)")
    ap.add_argument("--include-npc", action="store_true", help="Also enforce NPC vehicles (default: off)")
    ap.add_argument("--label", action="store_true", help="Draw tiny labels (default: off)")
    ap.add_argument("--rows", type=int, default=2, help="[physical] rows for whitelist boundary fences")
    ap.add_argument("--spacing", type=float, default=1.6, help="[physical] lateral spacing between barriers (m)")
    ap.add_argument("--overhang", type=float, default=2.0, help="[physical] extend beyond width at both ends (m)")
    ap.add_argument("--row-offset", type=float, default=1.0, help="[physical] longitudinal offset between rows (m)")

    ap.add_argument("--config", type=str, default="config.yaml", help="[spawn-exits] path to config.yaml")
    ap.add_argument("--no-destroy", action="store_true", help="[spawn-exits] keep barriers after exit (default: destroy)")
    ap.add_argument("--no-reload", action="store_true", help="[spawn-exits] do NOT reload town (default: reload if config has carla.town)")
    args = ap.parse_args()

    # Connect
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)

    # Try spawn exits from config (original default would reload if town is in config)
    barriers: List[carla.Actor] = []
    cfg = load_cfg(args.config)
    if cfg:
        use_town = (cfg.get("carla", {}) or {}).get("town", None)
        if (not args.no_reload) and use_town:
            print(f"[INFO] Loading world: {use_town}")
            client.load_world(use_town)
            time.sleep(1.0)

    world = client.get_world()

    if cfg:
        closure_points = (cfg.get("carla", {}).get("highway_closure_points") or [])
        if closure_points:
            try:
                bp = pick_barrier_bp(world)
                barriers = spawn_barriers_from_points(world, closure_points, bp)
            except Exception as e:
                print(f"[WARN] Failed to spawn exit barriers: {e}")

    # If user selected "physical" for whitelist: build boundary fences once
    spawned_boundary = []
    if args.mode.lower() == "physical":
        try:
            wl = set(int(x) for x in WHITELIST_IDS)
            tfs = build_boundary_transforms(world, wl)
            bp = pick_barrier_bp(world)
            for tf in tfs:
                total_w, _, _, _ = road_total_width_at(world, tf.location)
                spawned_boundary += spawn_barrier_line(
                    world, tf, total_w, bp,
                    spacing=args.spacing, overhang=args.overhang, rows=args.rows, row_offset=args.row_offset
                )
            print(f"[READY] Spawned {len(spawned_boundary)} boundary barriers (physical).")
        except Exception as e:
            print(f"[WARN] Failed to spawn whitelist boundary barriers: {e}")
        # physical mode does NOT need runtime supervision; we still run loop to keep debug overlays and handle cleanup

    # Runtime supervision for bounce/airwall (default: bounce)
    last_valid_tf: Dict[int, carla.Transform] = {}
    cooldown = defaultdict(int)
    hero = None

    print("[RUN] All-in-one loop started. Ctrl+C to exit.")
    try:
        while True:
            world.wait_for_tick()

            # Refresh debug on exit barriers so labels/boxes persist
            for i, a in enumerate(barriers):
                draw_barrier_debug(world, a, label=f"EXIT_BLOCK #{i}", life_time=2.0)
            for i, a in enumerate(spawned_boundary):
                draw_barrier_debug(world, a, label=f"BORDER #{i}", life_time=2.0)

            # Whitelist runtime enforcement (only for bounce/airwall)
            if args.mode.lower() in ("bounce", "airwall"):
                if hero is None:
                    hero = find_hero(world)
                    if hero:
                        last_valid_tf[hero.id] = hero.get_transform()
                        print(f"[HERO] Attached to hero id={hero.id}")

                actors = []
                if hero is not None:
                    actors.append(hero)
                if args.include_npc:
                    for v in world.get_actors().filter("vehicle.*"):
                        if hero and v.id == hero.id:
                            continue
                        actors.append(v)

                wl = set(int(x) for x in WHITELIST_IDS)
                for v in actors:
                    rid = current_road_id(world, v)
                    if rid is None:
                        continue

                    if rid in wl:
                        last_valid_tf[v.id] = v.get_transform()
                        if args.label:
                            draw_text(world, v.get_location(), f"OK road_id={rid}", life=0.6)
                        continue

                    if args.label:
                        draw_text(world, v.get_location(), f"BLOCK road_id={rid}", life=1.0)

                    if args.mode.lower() == "bounce":
                        bounce(world, v, last_valid_tf, cooldown)
                    else:
                        airwall(world, v, last_valid_tf, cooldown)

    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt received. Cleaning up...")

    # Cleanup (match original spawn-exits default behavior: destroy unless --no-destroy)
    if not args.no_destroy:
        for a in barriers[::-1]:
            try:
                a.destroy()
            except Exception:
                pass
        for a in spawned_boundary[::-1]:
            try:
                a.destroy()
            except Exception:
                pass
        print("[DONE] Barriers destroyed.")
    else:
        print("[INFO] --no-destroy set. Barriers remain in the world.")

if __name__ == "__main__":
    main()
