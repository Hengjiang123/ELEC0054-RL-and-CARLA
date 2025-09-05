# configure_carla.py
import argparse
import time
import sys
from typing import Optional, List

import carla

# builtin aliases (best-effort; final resolution still checks server list)
ALIASES = {
    "Town01":   ["Carla/Maps/Town01"],
    "Town01opt":   ["Carla/Maps/Town01_Opt"],
    "Town02":   ["Carla/Maps/Town02"],
    "Town02opt":   ["Carla/Maps/Town02_Opt"],
    "Town03":   ["Carla/Maps/Town03"],
    "Town03opt":   ["Carla/Maps/Town03_Opt"],
    "Town04":   ["Carla/Maps/Town04"],
    "Town04opt":   ["Carla/Maps/Town04_Opt"],
    "Town05":   ["Carla/Maps/Town05"],
    "Town05opt":   ["Carla/Maps/Town05_Opt"],
    "Town10HD": ["Carla/Maps/Town10HD"],
    "Town10HDopt": ["Carla/Maps/Town10HD_Opt"],
    "Mine_01":   ["Carla/Maps/Mine_01"],
}

def _resolve_map_name(client: carla.Client, requested: str) -> str:
    """Resolve a user-friendly map name (e.g., 'Town10HD') to a real map id like 'Carla/Maps/Town10HD_Opt'."""
    maps: List[str] = client.get_available_maps()
    req = requested.strip().lower()

    # 1) direct match
    for m in maps:
        if m.lower() == req:
            return m

    # 2) alias table
    if req in ALIASES:
        for cand in ALIASES[req]:
            for m in maps:
                if m.lower() == cand.lower():
                    return m

    # 3) fuzzy: endswith/contains (case-insensitive)
    for m in maps:
        if m.lower().endswith("/" + req) or m.lower().endswith("_" + req) or req in m.lower():
            return m

    # 4) not found → helpful message
    raise RuntimeError(
        f"Map '{requested}' not found on this server.\n"
        f"Available maps: {maps}\n"
        f"Tip: try passing the full id exactly as listed above, e.g. 'Carla/Maps/Town10HD_Opt'."
    )

def configure_world(host: str = "localhost",
                    port: int = 2000,
                    map_name: str = "Town10HD",
                    sync: bool = True,
                    delta: float = 0.05) -> carla.World:
    """
    Connect to CARLA and configure world: load map, set sync mode and fixed delta.
    """
    client = carla.Client(host, port)
    client.set_timeout(30.0)

    # wait for server
    for _ in range(20):
        try:
            world = client.get_world()
            break
        except Exception:
            time.sleep(1.0)
    else:
        raise RuntimeError("Cannot connect to CARLA server. Ensure the server is running and the port is correct.")

    # resolve map id
    target_map_id = _resolve_map_name(client, map_name)

    # load map if different
    current = world.get_map().name if world.get_map() is not None else None
    if current != target_map_id:
        print(f"[configure] load map: {target_map_id} (current: {current})")
        world = client.load_world(target_map_id)
        time.sleep(1.0)  # let UE settle a frame

    # sync / async
    settings = world.get_settings()
    if sync:
        if (not settings.synchronous_mode) or (settings.fixed_delta_seconds != float(delta)):
            print(f"[configure] enable sync mode, fixed_delta_seconds={delta}")
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = float(delta)
            settings.substepping = True
            world.apply_settings(settings)
        else:
            print("[configure] sync mode already configured")
    else:
        if settings.synchronous_mode:
            print("[configure] disable sync mode")
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)

    settings = world.get_settings()
    print(f"[configure] done. map: {world.get_map().name} | sync: {settings.synchronous_mode} | Δt: {settings.fixed_delta_seconds}")
    return world

def parse_args(argv: Optional[list] = None):
    p = argparse.ArgumentParser(description="Configure CARLA world after server is up.")
    p.add_argument("--host", type=str, default="localhost")
    p.add_argument("--port", type=int, default=2000)
    # keep friendly names; real id will be resolved at runtime
    p.add_argument("--map", type=str, default="Town04", help="Map name or id. e.g., 'Town10HD' or 'Carla/Maps/Town10HD_Opt'")
    p.add_argument("--sync", action="store_true", help="Enable synchronous mode")
    p.add_argument("--delta", type=float, default=0.05, help="fixed_delta_seconds when sync")
    return p.parse_args(argv)

def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    configure_world(host=args.host, port=args.port,
                    map_name=args.map, sync=args.sync, delta=args.delta)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
