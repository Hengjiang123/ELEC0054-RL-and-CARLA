#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spawn highway-exit barriers from config.yaml and keep them alive
so you can test with CARLA's manual_control.py.

Usage:
  python test_close_exits.py --config config.yaml
  # optional:
  #   --host 127.0.0.1 --port 2000 --town Town04 --no-destroy

Notes:
- Keep this script running while you drive in manual_control.py.
- Press Ctrl+C here to remove barriers (unless --no-destroy).
"""

import argparse
import sys
import time
from typing import List

try:
    import yaml
except Exception:
    print("Missing dependency: PyYAML. Install with: pip install pyyaml")
    sys.exit(1)

import carla


BARRIER_BP_CANDIDATES = [
    "static.prop.streetbarrier",
    "static.prop.constructionbarrier",
    "static.prop.barrier",
]


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_barrier_bp(world: carla.World) -> carla.ActorBlueprint:
    bp_lib = world.get_blueprint_library()
    for name in BARRIER_BP_CANDIDATES:
        try:
            bp = bp_lib.find(name)
            if bp:
                return bp
        except Exception:
            continue
    raise RuntimeError("Barrier blueprint not found. Tried: " + ", ".join(BARRIER_BP_CANDIDATES))


def spawn_barriers(world: carla.World, points: List[dict], barrier_bp: carla.ActorBlueprint) -> List[carla.Actor]:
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
        # visual helper: draw bbox and label for quick inspection
        draw_barrier_debug(world, actor, label=f"EXIT_BLOCK #{i}")
    print(f"[OK] Spawned {len(actors)}/{len(points)} barrier(s).")
    return actors


def draw_barrier_debug(world: carla.World, actor: carla.Actor, label: str, life_time: float = 10.0):
    dbg = world.debug
    try:
        bb = actor.bounding_box
        tf = actor.get_transform()
        dbg.draw_box(bb, tf.rotation, tf.location, thickness=0.1, life_time=life_time)
        dbg.draw_string(tf.location + carla.Location(z=1.6), label, draw_shadow=False, life_time=life_time)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Test closing Town04 highway exits by spawning barriers from config.")
    ap.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    ap.add_argument("--host", type=str, default=None, help="CARLA host (default: from config or localhost)")
    ap.add_argument("--port", type=int, default=None, help="CARLA port (default: from config.carla.port)")
    ap.add_argument("--town", type=str, default=None, help="MAP name (default: from config.carla.town)")
    ap.add_argument("--no-destroy", action="store_true", help="Do NOT destroy barriers on exit")
    ap.add_argument("--no-reload", action="store_true", help="Do NOT reload town (attach to current world)")
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    host = args.host or cfg["carla"].get("host", "localhost")
    port = args.port or int(cfg["carla"].get("port", 2000))
    town = args.town or cfg["carla"].get("town", "Town04")

    closure_points = (cfg.get("carla", {}).get("highway_closure_points") or [])
    if not closure_points:
        print("[INFO] No 'carla.highway_closure_points' in config. Nothing to spawn.")
        return

    client = carla.Client(host, port)
    client.set_timeout(20.0)

    if not args.no_reload:
        print(f"[INFO] Loading world: {town}")
        client.load_world(town)
        time.sleep(1.0)

    world = client.get_world()
    settings = world.get_settings()
    # Do NOT force sync here to avoid fighting with manual_control.py;
    # We keep existing world mode as-is.
    print(f"[INFO] World synchronous_mode={settings.synchronous_mode}, fixed_delta_seconds={settings.fixed_delta_seconds}")

    # Spawn
    barrier_bp = find_barrier_bp(world)
    barriers = spawn_barriers(world, closure_points, barrier_bp)

    if not barriers:
        print("[WARN] No barriers were spawned. Check your coordinates.")
        return

    print("\n[READY] Barriers are up.")
    print("       Now run CARLA's manual_control.py (same host/port) to drive and verify the exits are blocked.")
    print("       This script will keep the barriers alive until you press Ctrl+C here.")
    print("       (Use --no-destroy if you want to keep them after exit.)\n")

    try:
        # Keep refreshing debug drawings so they remain visible
        while True:
            for i, a in enumerate(barriers):
                draw_barrier_debug(world, a, label=f"EXIT_BLOCK #{i}", life_time=2.0)
            world.wait_for_tick()
    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt received.")

    if args.no_destroy:
        print("[INFO] --no-destroy is set. Barriers will remain in the world.")
        return

    print("[CLEANUP] Destroying barriers...")
    for a in barriers[::-1]:
        try:
            a.destroy()
        except Exception:
            pass
    print("[DONE] Cleanup complete.")


if __name__ == "__main__":
    main()
