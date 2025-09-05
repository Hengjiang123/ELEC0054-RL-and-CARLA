#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA Highway All-in-One (UE4 0.9.15)
- Spawn & maintain NPCs strictly on ROAD-ID whitelist (+ optional one-direction lanes)
- Absolute-speed smoothing [min_kmh, max_kmh] (low-pass + slope limit)
- Enable lane-change behaviour; ignore traffic lights (highway)
- Spawn exit barriers from config points; optional auto boundary fences along whitelist edges
- Runtime whitelist enforcement: airwall / bounce / respawn (default respawn)
- Collision sensors for NPCs; on hitting obstacles or leaving whitelist -> respawn
- Stall handling: replace vehicles that stay stopped for several seconds on whitelist roads
- Sync/Async safe main loop; configurable run duration

---------------------------
config.yaml (example)
---------------------------
carla:
  host: 127.0.0.1
  port: 2000
  town: Town04

  whitelist_ids: [266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41, 1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43]
  vehicle_whitelist: []

  spawn:
    num_npcs: 90
    min_separation: 7.0
    lane_id_sign: 1
    max_attempts_factor: 40

  tm:
    tm_port: 8000
    seed: 42
    global_distance: 2.0
    base_speed_perc: 0.0
    auto_lane_change: true
    ignore_lights_percentage: 100.0
    speed_diff_range: [10, 35]
    random_left_pct: 20.0
    random_right_pct: 20.0

  speed:
    absolute:
      enabled: true
      min_kmh: 60
      max_kmh: 120
      retarget_interval: 8.0
      max_delta_kmh_per_sec: 12.0
      lowpass_alpha: 0.35
    print_every: 1.0

  enforce:
    mode: respawn
    label: false
    violation_grace: 2
    boundary_barrier:
      enabled: false
      rows: 2
      spacing: 1.6
      overhang: 2.0
      row_offset: 1.0
    stall_replacement:
      enabled: true
      speed_threshold_mps: 0.6
      seconds: 3.5

  highway_closure_points:
    - {x: -21.2, y: 34.7, z: 0.15, yaw: 90}
"""

from __future__ import annotations
# import debugpy
# debugpy.debug_this_thread()


import argparse
import math
import random
import time
import faulthandler
from typing import Dict, List, Optional, Tuple, Set

try:
    import yaml
except Exception:
    yaml = None
    print("[WARN] PyYAML not installed. Will ignore --config. (pip install pyyaml)")

import carla

# ----------------------------- Defaults -----------------------------

DEFAULT_WHITELIST_IDS: List[int] = [
    266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41,
    1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43
]
DEFAULT_VEHICLE_WHITELIST: List[str] = []

DEFAULT_TM = {
    "seed": 42,
    "global_distance": 2.0,
    "base_speed_perc": 0.0,
    "auto_lane_change": True,
    "ignore_lights_percentage": 100.0,
    "speed_diff_range": (10, 35),
    "tm_port": 8000,
    "random_left_pct": 20.0,
    "random_right_pct": 20.0,
}

DEFAULT_SPAWN = {
    "num_npcs": 80,
    "min_separation": 7.5,
    "lane_id_sign": 1,
    "max_attempts_factor": 40,
}

DEFAULT_SPEED_ABS = {
    "enabled": True,
    "min_kmh": 60.0,
    "max_kmh": 120.0,
    "retarget_interval": 8.0,
    "max_delta_kmh_per_sec": 12.0,
    "lowpass_alpha": 0.35,
    "print_every": 1.0,
}

DEFAULT_ENFORCE = {
    "mode": "respawn",
    "label": False,
    "violation_grace": 2,
    "boundary_barrier": {
        "enabled": False,
        "rows": 2,
        "spacing": 1.6,
        "overhang": 2.0,
        "row_offset": 1.0,
    },
    "stall_replacement": {
        "enabled": True,
        "speed_threshold_mps": 0.6,
        "seconds": 3.5,
    },
}

BARRIER_BPS = ["static.prop.streetbarrier", "static.prop.constructionbarrier", "static.prop.barrier"]

_TM_SPEED_RANGE: Tuple[int, int] = DEFAULT_TM["speed_diff_range"]

# ----------------------------- Helpers -----------------------------

def load_cfg(path: Optional[str]) -> dict:
    if not path or yaml is None:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[WARN] Failed to load config '{path}': {e}")
        return {}

def cfg_get(cfg: dict, dotted: str, default=None):
    cur = cfg
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def distance2d(a: carla.Location, b: carla.Location) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)

def get_wp(world: carla.World, loc: carla.Location) -> Optional[carla.Waypoint]:
    return world.get_map().get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)

def current_road_id(world: carla.World, actor: carla.Actor) -> Optional[int]:
    wp = get_wp(world, actor.get_location())
    return int(wp.road_id) if wp else None

def zero_vel(actor: carla.Actor):
    try:
        actor.set_target_velocity(carla.Vector3D(0, 0, 0))
        actor.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
    except Exception as e:
        aid = getattr(actor, "id", "?")
        print(f"[WARN] zero_vel failed for actor {aid}: {e}")

def draw_text(world: carla.World, loc: carla.Location, text: str, life: float = 1.0):
    try:
        world.debug.draw_string(loc + carla.Location(z=1.6), text, life_time=life)
    except Exception as e:
        print(f"[WARN] draw_text failed at {loc}: {e}")

def vehicle_speed_mps(v: carla.Vehicle) -> float:
    try:
        vel = v.get_velocity()
        return float(math.sqrt(vel.x*vel.x + vel.y*vel.y + vel.z*vel.z))
    except Exception as e:
        print(f"[WARN] vehicle_speed_mps failed for {getattr(v,'id','?')}: {e}")
        return 0.0

# ----------------------------- Traffic Manager -----------------------------

def configure_tm(client: carla.Client,
                 tm_port: int,
                 seed: int,
                 global_distance: float,
                 base_speed_perc: float,
                 speed_diff_range: Tuple[int, int]) -> carla.TrafficManager:
    tm = client.get_trafficmanager(int(tm_port))
    tm.set_random_device_seed(int(seed))
    tm.set_global_distance_to_leading_vehicle(float(global_distance))
    tm.set_synchronous_mode(False)
    tm.set_hybrid_physics_mode(True)
    tm.set_respawn_dormant_vehicles(True)
    tm.set_boundaries_respawn_dormant_vehicles(25, 50)
    try:
        tm.global_percentage_speed_difference(float(base_speed_perc))
    except Exception as e:
        print(f"[WARN] global_percentage_speed_difference failed: {e}")
    global _TM_SPEED_RANGE
    _TM_SPEED_RANGE = (int(speed_diff_range[0]), int(speed_diff_range[1]))
    return tm

def apply_per_vehicle_tm(tm: carla.TrafficManager,
                         v: carla.Vehicle,
                         auto_lane_change: bool,
                         ignore_lights_percentage: float,
                         random_left_pct: float,
                         random_right_pct: float):
    try:
        tm.auto_lane_change(v, bool(auto_lane_change))
    except Exception as e:
        print(f"[WARN] auto_lane_change failed for {v.id}: {e}")
    try:
        tm.ignore_lights_percentage(v, float(ignore_lights_percentage))
    except Exception as e:
        print(f"[WARN] ignore_lights_percentage failed for {v.id}: {e}")

    def _try(fn_name, pct):
        try:
            getattr(tm, fn_name)(v, float(pct))
            return True
        except Exception as e:
            print(f"[WARN] {fn_name} failed for {v.id}: {e}")
            return False

    _try("random_left_lanechange_percentage", random_left_pct) or \
    _try("random_left_lane_change_percentage", random_left_pct)

    _try("random_right_lanechange_percentage", random_right_pct) or \
    _try("random_right_lane_change_percentage", random_right_pct)

def tm_set_speed_diff(tm: carla.TrafficManager, v: carla.Vehicle, perc: float):
    try:
        tm.vehicle_percentage_speed_difference(v, int(round(float(perc))))
    except Exception as e:
        print(f"[WARN] vehicle_percentage_speed_difference failed for {v.id}: {e}")

# ----------------------------- Spawning NPCs -----------------------------

def pick_vehicle_blueprint(lib: carla.BlueprintLibrary,
                           allow_ids: Optional[List[str]]) -> carla.ActorBlueprint:
    pool = []
    if allow_ids:
        for bid in allow_ids:
            try:
                bp = lib.find(bid)
                if bp:
                    pool.append(bp)
            except Exception as e:
                print(f"[WARN] blueprint not found '{bid}': {e}")
    if not pool:
        pool = lib.filter("vehicle.*")
    bp = random.choice(pool)
    if bp.has_attribute('role_name'):
        bp.set_attribute('role_name', 'autopilot')
    if bp.has_attribute('color'):
        bp.set_attribute('color', random.choice(bp.get_attribute('color').recommended_values))
    if bp.has_attribute('driver_id'):
        bp.set_attribute('driver_id', random.choice(bp.get_attribute('driver_id').recommended_values))
    return bp

def sample_whitelist_wps(world: carla.World,
                         whitelist: Set[int],
                         step: float,
                         lane_id_sign: int) -> List[carla.Waypoint]:
    m = world.get_map()
    keep: List[carla.Waypoint] = []
    for wp in m.generate_waypoints(step):
        if wp.lane_type != carla.LaneType.Driving:
            continue
        if int(wp.road_id) not in whitelist:
            continue
        if lane_id_sign ==  1 and wp.lane_id <= 0: continue
        if lane_id_sign == -1 and wp.lane_id >= 0: continue
        keep.append(wp)
    return keep

def wp_to_tf(wp: carla.Waypoint) -> carla.Transform:
    tf = wp.transform
    tf.location.z += 0.15
    return tf

def try_spawn_on_whitelist(world: carla.World,
                           tm: carla.TrafficManager,
                           num: int,
                           whitelist: Set[int],
                           veh_whitelist_ids: Optional[List[str]],
                           lane_id_sign: int,
                           min_separation: float,
                           max_attempts: int) -> List[carla.Vehicle]:
    lib = world.get_blueprint_library()
    wps = sample_whitelist_wps(world, whitelist, step=8.0, lane_id_sign=lane_id_sign)
    if not wps:
        print("[ERROR] no waypoints after filtering")
        return []
    random.shuffle(wps)
    used: List[carla.Location] = []
    spawned: List[carla.Vehicle] = []
    attempts = 0
    while len(spawned) < num and attempts < max_attempts and wps:
        attempts += 1
        wp = wps.pop()
        loc = wp.transform.location
        if any(distance2d(loc, u) < min_separation for u in used):
            continue
        bp = pick_vehicle_blueprint(lib, veh_whitelist_ids)
        tf = wp_to_tf(wp)
        a = world.try_spawn_actor(bp, tf)
        if a is None or not isinstance(a, carla.Vehicle):
            if a:
                try:
                    a.destroy()
                except Exception as e:
                    print(f"[WARN] failed to destroy non-vehicle actor: {e}")
            continue
        v: carla.Vehicle = a
        v.set_autopilot(True, tm.get_port())
        used.append(loc)
        spawned.append(v)
    return spawned

# ----------------------------- Speed smoothing ------------------------

class SpeedSmootherAbsolute:
    def __init__(self, tm: carla.TrafficManager, vehicles: List[carla.Vehicle],
                 min_kmh: float, max_kmh: float,
                 retarget_interval: float, max_delta_kmh_per_sec: float, lowpass_alpha: float):
        self.tm = tm
        self.min_kmh, self.max_kmh = float(min_kmh), float(max_kmh)
        self.retarget_interval = float(retarget_interval)
        self.max_delta = float(max_delta_kmh_per_sec)
        self.alpha = float(lowpass_alpha)
        self.state: Dict[int, Dict[str, float]] = {}
        now = time.time()
        for v in vehicles:
            init = self._rand_target()
            self.state[v.id] = {"current": init, "target": init, "next": now + self._rand_dt()}
            self._apply(v, init)

    def add_vehicle(self, v: carla.Vehicle):
        init = self._rand_target()
        self.state[v.id] = {"current": init, "target": init, "next": time.time() + self._rand_dt()}
        self._apply(v, init)

    def remove_vehicle(self, v_id: int):
        self.state.pop(v_id, None)

    def _rand_dt(self) -> float:
        return self.retarget_interval * random.uniform(0.7, 1.3)

    def _rand_target(self) -> float:
        return random.uniform(self.min_kmh, self.max_kmh)

    @staticmethod
    def _limit_kmh(v: carla.Vehicle) -> float:
        try:
            return float(v.get_speed_limit())
        except Exception as e:
            print(f"[WARN] get_speed_limit failed for {getattr(v,'id','?')}: {e}")
            return 50.0

    def _apply(self, v: carla.Vehicle, kmh: float):
        limit = max(1e-3, self._limit_kmh(v))
        diff = 100.0 * (limit - kmh) / limit
        tm_set_speed_diff(self.tm, v, diff)

    def step(self, dt: float, vehicles: List[carla.Vehicle]):
        now = time.time()
        id2veh = {v.id: v for v in vehicles}
        # 清理已销毁
        for vid in list(self.state.keys()):
            if vid not in id2veh:
                self.state.pop(vid, None)
        # 更新
        for v in vehicles:
            st = self.state.get(v.id)
            if st is None:
                self.add_vehicle(v)
                st = self.state[v.id]
            if now >= st["next"]:
                st["target"] = self._rand_target()
                st["next"] = now + self._rand_dt()
            cur, tgt = st["current"], st["target"]
            if self.alpha > 0.0:
                cur = (1.0 - self.alpha) * cur + self.alpha * tgt
            if self.max_delta > 0.0 and dt > 0.0:
                max_step = self.max_delta * dt
                delta = max(-max_step, min(max_step, (tgt - cur)))
                cur = cur + delta
            cur = max(self.min_kmh, min(self.max_kmh, cur))
            st["current"] = cur
            self._apply(v, cur)

# ----------------------------- Barriers (exit + boundary) ------------

def pick_barrier_bp(world: carla.World):
    lib = world.get_blueprint_library()
    for n in BARRIER_BPS:
        try:
            bp = lib.find(n)
            if bp: return bp
        except Exception as e:
            print(f"[WARN] barrier blueprint lookup '{n}' failed: {e}")
            continue
    raise RuntimeError("No barrier blueprint found.")

def draw_barrier_debug(world: carla.World, actor: carla.Actor, label: str, life: float = 2.0):
    try:
        bb = actor.bounding_box
        tf = actor.get_transform()
        world.debug.draw_box(bb, tf.rotation, thickness=0.1, life_time=life)
        world.debug.draw_string(tf.location + carla.Location(z=1.6), label, draw_shadow=False, life_time=life)
    except Exception as e:
        print(f"[WARN] draw_barrier_debug failed for {getattr(actor,'id','?')}: {e}")

def spawn_barriers_from_points(world: carla.World, points: List[dict], bp: carla.ActorBlueprint) -> List[carla.Actor]:
    actors = []
    for i, p in enumerate(points):
        tf = carla.Transform(
            carla.Location(float(p["x"]), float(p["y"]), float(p["z"])),
            carla.Rotation(yaw=float(p["yaw"])))
        a = world.spawn_actor(bp, tf)
        if a:
            actors.append(a)
            draw_barrier_debug(world, a, f"EXIT#{i}")
    return actors

def road_total_width_at(world: carla.World, loc: carla.Location) -> float:
    wp = get_wp(world, loc)
    if wp is None: return 6.0
    total = wp.lane_width
    L, R = wp, wp
    while True:
        nl = L.get_left_lane()
        if not nl or nl.lane_type != carla.LaneType.Driving: break
        total += nl.lane_width; L = nl
    while True:
        nr = R.get_right_lane()
        if not nr or nr.lane_type != carla.LaneType.Driving: break
        total += nr.lane_width; R = nr
    return float(total)

def build_boundary_transforms(world: carla.World, whitelist: Set[int]) -> List[carla.Transform]:
    tfs: List[carla.Transform] = []
    for a, b in world.get_map().get_topology():
        ra, rb = int(a.road_id), int(b.road_id)
        if (ra in whitelist) ^ (rb in whitelist):
            la, lb = a.transform.location, b.transform.location
            mid = carla.Location((la.x+lb.x)*0.5, (la.y+lb.y)*0.5, (la.z+lb.z)*0.5)
            tfs.append(carla.Transform(mid, a.transform.rotation))
    return tfs

def spawn_barrier_line(world: carla.World, center_tf: carla.Transform, total_width: float, bp: carla.ActorBlueprint,
                       spacing: float, overhang: float, rows: int, row_offset: float) -> List[carla.Actor]:
    actors = []
    fwd = center_tf.get_forward_vector()
    right = carla.Vector3D(fwd.y, -fwd.x, 0.0)
    def offset(loc, along, cross):
        return carla.Location(loc.x + along*fwd.x + cross*right.x,
                              loc.y + along*fwd.y + cross*right.y,
                              loc.z + along*fwd.z + cross*right.z)
    cover = total_width + 2*overhang
    n_cols = max(1, int(cover/max(spacing,0.5)))
    half = cover*0.5
    base = center_tf.location
    for r in range(rows):
        along = (r - (rows-1)/2.0)*row_offset
        jitter = (0.5*spacing) if (r % 2 == 1) else 0.0
        for i in range(n_cols):
            tf = carla.Transform(offset(base, along, -half + i*spacing + jitter),
                                 carla.Rotation(yaw=center_tf.rotation.yaw))
            a = world.try_spawn_actor(bp, tf)
            if a:
                actors.append(a)
    return actors

# ----------------------------- Enforcement (airwall/bounce/respawn) --

def bounce(world: carla.World, v: carla.Vehicle, last_valid: Dict[int, carla.Transform]):
    tf = last_valid.get(v.id)
    if tf is None:
        wp = get_wp(world, v.get_location())
        tf = wp.transform if wp else v.get_transform()
    zero_vel(v)
    tf.location.z += 0.05
    v.set_transform(tf)
    zero_vel(v)

def airwall(world: carla.World, v: carla.Vehicle, last_valid: Dict[int, carla.Transform], backoff: float = 0.8):
    tf = last_valid.get(v.id)
    if tf is None:
        wp = get_wp(world, v.get_location())
        tf = wp.transform if wp else v.get_transform()
    fwd = tf.get_forward_vector()
    pushed = carla.Transform(carla.Location(tf.location.x - backoff*fwd.x,
                                            tf.location.y - backoff*fwd.y,
                                            tf.location.z + 0.05),
                             tf.rotation)
    zero_vel(v)
    v.set_transform(pushed)
    zero_vel(v)

# ----------------------------- Collision sensor ---------------------

def attach_collision_sensor(world: carla.World, vehicle: carla.Vehicle, on_hit) -> Optional[carla.Sensor]:
    try:
        lib = world.get_blueprint_library()
        bp = lib.find("sensor.other.collision")
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=vehicle)
        sensor.listen(lambda e: on_hit(vehicle.id, e))
        return sensor
    except Exception as e:
        print(f"[WARN] attach_collision_sensor failed for {vehicle.id}: {e}")
        return None

# ----------------------------- Main monitor loop --------------------

def monitor_loop(world: carla.World,
                 tm: carla.TrafficManager,
                 target_num: int,
                 vehicles: List[carla.Vehicle],
                 veh_allow_list: Optional[List[str]],
                 whitelist: Set[int],
                 lane_id_sign: int,
                 min_sep: float,
                 max_attempts_factor: int,
                 smoother: Optional[SpeedSmootherAbsolute],
                 enforce_mode: str,
                 enforce_label: bool,
                 violation_grace: int,
                 collision_hits: Dict[int, int],
                 sensors: Dict[int, carla.Sensor],
                 print_every: float,
                 duration: float,
                 stall_enabled: bool,
                 stall_thr_mps: float,
                 stall_seconds: float,
                 random_left_pct: float,
                 random_right_pct: float):
    settings = world.get_settings()
    sync = bool(settings.synchronous_mode)
    fixed_dt = float(settings.fixed_delta_seconds or 0.05) if sync else None

    try:
        tm.set_synchronous_mode(sync)
    except Exception as e:
        print(f"[WARN] failed to set TM sync mode: {e}")

    t0 = time.time()
    last_time = t0
    next_print = t0
    timeout = 1.0 if not sync else 0.0

    last_valid: Dict[int, carla.Transform] = {}
    off_counter: Dict[int, int] = {}
    stall_timer: Dict[int, float] = {}

    def need_respawn(v: carla.Vehicle, off_now: bool) -> bool:
        vid = v.id
        if collision_hits.get(vid, 0) > 0:
            return True
        if off_now:
            c = off_counter.get(vid, 0) + 1
            off_counter[vid] = c
            if c >= violation_grace:
                return True
        else:
            off_counter[vid] = 0
        return False

    def respawn_replace(v: carla.Vehicle):
        try:
            sid = sensors.pop(v.id, None)
            if sid:
                try:
                    sid.stop()
                except Exception as e2:
                    print(f"[WARN] sensor.stop failed for {v.id}: {e2}")
                try:
                    sid.destroy()
                except Exception as e3:
                    print(f"[WARN] sensor.destroy failed for {v.id}: {e3}")
            v.destroy()
        except Exception as e:
            print(f"[WARN] failed to destroy vehicle {getattr(v,'id','?')}: {e}")
        if v in vehicles:
            vehicles.remove(v)
        new = try_spawn_on_whitelist(world, tm, 1, whitelist, veh_allow_list,
                                     lane_id_sign, min_sep, max(500, target_num*max_attempts_factor))
        if new:
            nv = new[0]
            apply_per_vehicle_tm(tm, nv, True, 100.0, random_left_pct, random_right_pct)
            vehicles.append(nv)
            if smoother: smoother.add_vehicle(nv)
            sen = attach_collision_sensor(world, nv, lambda vid, e: collision_hits.__setitem__(vid, collision_hits.get(vid,0)+1))
            if sen: sensors[nv.id] = sen
            stall_timer.pop(v.id, None)
            off_counter.pop(v.id, None)

    while True:
        if duration >= 0 and (time.time() - t0) >= duration:
            break

        if sync:
            world.tick()
            dt = fixed_dt
        else:
            try:
                world.wait_for_tick(timeout)
            except RuntimeError as e:
                print(f"[WARN] wait_for_tick() timeout: {e}")
                continue
            now = time.time()
            dt = max(1e-3, now - last_time)
        last_time = time.time()

        if smoother is not None:
            smoother.step(dt, vehicles)

        for v in list(vehicles):
            rid = current_road_id(world, v)
            if rid is None:
                continue

            if stall_enabled and (rid in whitelist):
                sp = vehicle_speed_mps(v)
                if sp < stall_thr_mps:
                    # print(f"[CAR_STOP] vehicle {v.id} stalled at {sp:.2f} m/s on road {rid}")
                    # respawn_replace(v)
                    stall_timer[v.id] = stall_timer.get(v.id, 0.0) + (dt if dt else 0.0)
                    if stall_timer[v.id] >= stall_seconds:
                        if enforce_label:
                            draw_text(world, v.get_location(), f"STALL->RESPAWN", 1.0)
                        respawn_replace(v)
                        print(f"[CAR_STOP] vehicle {v.id} replaced after stalling for {stall_timer[v.id]:.1f}s")
                        continue  # v is gone; move on
                    continue
                else:
                    stall_timer[v.id] = 0.0

            if rid in whitelist:
                last_valid[v.id] = v.get_transform()
                if enforce_label:
                    draw_text(world, v.get_location(), f"OK {rid}", 0.5)
                off_counter[v.id] = 0
                continue

            if enforce_mode == "respawn":
                if need_respawn(v, off_now=True):
                    respawn_replace(v)
                else:
                    airwall(world, v, last_valid)
            else:
                if enforce_label:
                    draw_text(world, v.get_location(), f"OFF {rid}", 0.8)
                if enforce_mode == "airwall":
                    airwall(world, v, last_valid)
                elif enforce_mode == "bounce":
                    bounce(world, v, last_valid)

        if len(vehicles) < target_num:
            add = try_spawn_on_whitelist(world, tm, target_num - len(vehicles), whitelist,
                                         veh_allow_list, lane_id_sign, min_sep,
                                         max(500, target_num*max_attempts_factor))
            for nv in add:
                apply_per_vehicle_tm(tm, nv, True, 100.0, random_left_pct, random_right_pct)
                vehicles.append(nv)
                if smoother: smoother.add_vehicle(nv)
                sen = attach_collision_sensor(world, nv, lambda vid, e: collision_hits.__setitem__(vid, collision_hits.get(vid,0)+1))
                if sen: sensors[nv.id] = sen

        now = time.time()
        if now >= next_print:
            next_print = now + print_every
            inside = sum(1 for v in vehicles if (current_road_id(world, v) in whitelist))
            print(f"[MONITOR] inside={inside}/{len(vehicles)}")

# --------------------------------- Main -------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--host", type=str, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--town", type=str, default=None)
    ap.add_argument("--no-reload", action="store_true")
    ap.add_argument("--duration", type=float, default=-1)
    ap.add_argument("--speed-min", type=float, default=None)
    ap.add_argument("--speed-max", type=float, default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    host = args.host or cfg_get(cfg, "carla.host", "127.0.0.1")
    port = int(args.port or cfg_get(cfg, "carla.port", 2000))
    town_cfg = cfg_get(cfg, "carla.town", None)
    town = args.town or town_cfg

    wl_ids = cfg_get(cfg, "carla.whitelist_ids", DEFAULT_WHITELIST_IDS)
    veh_whitelist = cfg_get(cfg, "carla.vehicle_whitelist", DEFAULT_VEHICLE_WHITELIST)
    whitelist = set(int(x) for x in wl_ids)

    num_npcs = int(cfg_get(cfg, "carla.spawn.num_npcs", DEFAULT_SPAWN["num_npcs"]))
    min_sep = float(cfg_get(cfg, "carla.spawn.min_separation", DEFAULT_SPAWN["min_separation"]))
    lane_id_sign = int(cfg_get(cfg, "carla.spawn.lane_id_sign", DEFAULT_SPAWN["lane_id_sign"]))
    max_attempts_factor = int(cfg_get(cfg, "carla.spawn.max_attempts_factor", DEFAULT_SPAWN["max_attempts_factor"]))

    tm_seed = int(cfg_get(cfg, "carla.tm.seed", DEFAULT_TM["seed"]))
    tm_global_dist = float(cfg_get(cfg, "carla.tm.global_distance", DEFAULT_TM["global_distance"]))
    tm_base_speed = float(cfg_get(cfg, "carla.tm.base_speed_perc", DEFAULT_TM["base_speed_perc"]))
    tm_alc = bool(cfg_get(cfg, "carla.tm.auto_lane_change", DEFAULT_TM["auto_lane_change"]))
    tm_ignore = float(cfg_get(cfg, "carla.tm.ignore_lights_percentage", DEFAULT_TM["ignore_lights_percentage"]))
    tm_speed_range = cfg_get(cfg, "carla.tm.speed_diff_range", list(DEFAULT_TM["speed_diff_range"]))
    tm_port = int(cfg_get(cfg, "carla.tm.tm_port", DEFAULT_TM["tm_port"]))
    tm_speed_range = (int(tm_speed_range[0]), int(tm_speed_range[1])) if isinstance(tm_speed_range,(list,tuple)) else DEFAULT_TM["speed_diff_range"]

    tm_random_left = float(cfg_get(cfg, "carla.tm.random_left_pct", DEFAULT_TM["random_left_pct"]))
    tm_random_right = float(cfg_get(cfg, "carla.tm.random_right_pct", DEFAULT_TM["random_right_pct"]))

    sp_enabled = bool(cfg_get(cfg, "carla.speed.absolute.enabled", DEFAULT_SPEED_ABS["enabled"]))
    sp_min = float(args.speed_min if args.speed_min is not None else cfg_get(cfg, "carla.speed.absolute.min_kmh", DEFAULT_SPEED_ABS["min_kmh"]))
    sp_max = float(args.speed_max if args.speed_max is not None else cfg_get(cfg, "carla.speed.absolute.max_kmh", DEFAULT_SPEED_ABS["max_kmh"]))
    sp_retarget = float(cfg_get(cfg, "carla.speed.absolute.retarget_interval", DEFAULT_SPEED_ABS["retarget_interval"]))
    sp_delta = float(cfg_get(cfg, "carla.speed.absolute.max_delta_kmh_per_sec", DEFAULT_SPEED_ABS["max_delta_kmh_per_sec"]))
    sp_alpha = float(cfg_get(cfg, "carla.speed.absolute.lowpass_alpha", DEFAULT_SPEED_ABS["lowpass_alpha"]))
    print_every = float(cfg_get(cfg, "carla.speed.print_every", DEFAULT_SPEED_ABS["print_every"]))

    enforce_mode = str(cfg_get(cfg, "carla.enforce.mode", DEFAULT_ENFORCE["mode"])).lower()
    enforce_label = bool(cfg_get(cfg, "carla.enforce.label", DEFAULT_ENFORCE["label"]))
    violation_grace = int(cfg_get(cfg, "carla.enforce.violation_grace", DEFAULT_ENFORCE["violation_grace"]))
    bcfg = cfg_get(cfg, "carla.enforce.boundary_barrier", DEFAULT_ENFORCE["boundary_barrier"])
    boundary_enabled = bool(bcfg.get("enabled", False))
    barr_rows = int(bcfg.get("rows", 2)); barr_spacing = float(bcfg.get("spacing", 1.6))
    barr_overhang = float(bcfg.get("overhang", 2.0)); barr_row_offset = float(bcfg.get("row_offset", 1.0))

    scfg = cfg_get(cfg, "carla.enforce.stall_replacement", DEFAULT_ENFORCE["stall_replacement"])
    stall_enabled = bool(scfg.get("enabled", True))
    stall_thr_mps = float(scfg.get("speed_threshold_mps", 0.6))
    stall_seconds = float(scfg.get("seconds", 3.5))

    closure_points = cfg_get(cfg, "carla.highway_closure_points", []) or []

    client = carla.Client(host, port)
    client.set_timeout(20.0)
    if town and (not args.no_reload):
        print(f"[INFO] Loading map: {town}")
        client.load_world(town)
        time.sleep(1.0)

    world = client.get_world()
    settings = world.get_settings()
    print(f"[INFO] World sync={settings.synchronous_mode}, fixed_dt={settings.fixed_delta_seconds}")

    tm = configure_tm(client, tm_port, tm_seed, tm_global_dist, tm_base_speed, tm_speed_range)
    random.seed(tm_seed)

    spawned_exit_barriers: List[carla.Actor] = []
    if closure_points:
        try:
            bp = pick_barrier_bp(world)
            spawned_exit_barriers = spawn_barriers_from_points(world, closure_points, bp)
            print(f"[BARRIER] exit barriers: {len(spawned_exit_barriers)}")
        except Exception as e:
            print(f"[BARRIER] failed: {e}")

    spawned_boundary: List[carla.Actor] = []
    if boundary_enabled:
        try:
            bp = pick_barrier_bp(world)
            for tf in build_boundary_transforms(world, whitelist):
                total_w = road_total_width_at(world, tf.location)
                spawned_boundary += spawn_barrier_line(world, tf, total_w, bp,
                                                       spacing=barr_spacing, overhang=barr_overhang,
                                                       rows=barr_rows, row_offset=barr_row_offset)
            print(f"[BARRIER] boundary barriers: {len(spawned_boundary)}")
        except Exception as e:
            print(f"[BARRIER] boundary failed: {e}")

    print(f"[SPAWN] target={num_npcs} | lanesign={lane_id_sign}")
    vehicles = try_spawn_on_whitelist(world, tm, num_npcs, whitelist, veh_whitelist,
                                      lane_id_sign, min_sep, max(500, num_npcs*DEFAULT_SPAWN["max_attempts_factor"]))
    print(f"[SPAWN] spawned {len(vehicles)}")

    for v in vehicles:
        apply_per_vehicle_tm(tm, v, tm_alc, tm_ignore, tm_random_left, tm_random_right)

    collision_hits: Dict[int, int] = {}
    sensors: Dict[int, carla.Sensor] = {}
    for v in vehicles:
        sen = attach_collision_sensor(world, v, lambda vid, e: collision_hits.__setitem__(vid, collision_hits.get(vid,0)+1))
        if sen: sensors[v.id] = sen

    smoother = None
    if sp_enabled and vehicles:
        smoother = SpeedSmootherAbsolute(tm, vehicles, sp_min, sp_max, sp_retarget, sp_delta, sp_alpha)
    print(f"[SPD] absolute={sp_enabled} range=[{sp_min}, {sp_max}] km/h; enforce={enforce_mode}")

    def refresh_barrier_debug():
        for i, a in enumerate(spawned_exit_barriers):
            draw_barrier_debug(world, a, f"EXIT#{i}", life=2.0)
        for i, a in enumerate(spawned_boundary):
            draw_barrier_debug(world, a, f"BORDER#{i}", life=2.0)

# try:
    t0 = time.time()
    last_dbg = 0.0
    while True:
        if args.duration >= 0 and (time.time() - t0) >= args.duration:
            break
        monitor_loop(world, tm, num_npcs, vehicles, veh_whitelist, whitelist,
                        lane_id_sign, min_sep, DEFAULT_SPAWN["max_attempts_factor"],
                        smoother, enforce_mode, enforce_label, violation_grace,
                        collision_hits, sensors, print_every=DEFAULT_SPEED_ABS["print_every"],
                        duration=0.5,
                        stall_enabled=stall_enabled,
                        stall_thr_mps=stall_thr_mps,
                        stall_seconds=stall_seconds,
                        random_left_pct=tm_random_left,
                        random_right_pct=tm_random_right)
        print("[INFO] monitor loop exited")
        if time.time() - last_dbg > 0.8:
            refresh_barrier_debug()
            last_dbg = time.time()
# except RuntimeError as e:
#     print(f"\n[ERROR] {e}")
# except KeyboardInterrupt:
#     print("\n[EXIT] Ctrl+C")
# finally:
    print("[CLEANUP] Destroying NPCs and barriers...")
    for sid in list(sensors.values()):
        try:
            sid.stop()
        except Exception as e:
            print(f"[WARN] sensor.stop during cleanup failed: {e}")
        try:
            sid.destroy()
        except Exception as e:
            print(f"[WARN] sensor.destroy during cleanup failed: {e}")
    for v in vehicles[::-1]:
        try:
            v.destroy()
        except Exception as e:
            print(f"[WARN] vehicle.destroy during cleanup failed: {e}")
    for a in spawned_exit_barriers[::-1]:
        try:
            a.destroy()
        except Exception as e:
            print(f"[WARN] exit barrier destroy failed: {e}")
    for a in spawned_boundary[::-1]:
        try:
            a.destroy()
        except Exception as e:
            print(f"[WARN] boundary barrier destroy failed: {e}")
    print("[DONE]")

if __name__ == "__main__":

    faulthandler.enable() #start @ the beginning
    main()
