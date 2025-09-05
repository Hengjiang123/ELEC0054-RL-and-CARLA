# test_spawn_whitelist_npcs.py
"""
Spawn NPCs strictly on ROAD-ID whitelist and (optional) VEHICLE-BLUEPRINT whitelist.
CARLA 0.9.15-compatible (per-vehicle TM settings) + lane direction filter + sync-safe ticking
+ speed smoothing (absolute km/h range or percentage) + configurable run duration.

- TM sync mode follows world sync mode.
- Sync world: world.tick(); Async world: world.wait_for_tick(timeout) with safe timeout & exception guard.
- Duration controlled by --duration (seconds); use -1 for run-until-CTRL+C.
"""

import argparse
import math
import random
import time
from typing import Dict, List, Optional, Tuple, Set

try:
    import yaml
except Exception:
    yaml = None
    print("[WARN] PyYAML not installed. Will ignore --config and use script defaults. (pip install pyyaml)")

import carla

# ----------------------------- Script defaults -----------------------------

DEFAULT_WHITELIST_IDS: List[int] = [
    266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41,
    1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43
]

DEFAULT_VEHICLE_WHITELIST: List[str] = []  # empty -> allow all "vehicle.*"

DEFAULT_TM = {
    "seed": 42,
    "global_distance": 2.0,                # 跟驰更近→更高密度
    "base_speed_perc": 0.0,                # 启用“绝对速度”时建议置 0，避免叠加
    "auto_lane_change": True,              # 逐车设置（0.9.15）
    "ignore_lights_percentage": 0.0,       # 逐车设置（0~100）
    "speed_diff_range": (10, 35),          # 逐车随机“慢于限速”范围（百分比），仅在未启用绝对速度时用
    "tm_port": 8000,
}

DEFAULT_SPAWN = {
    "num_npcs": 80,
    "min_separation": 7.5,                 # 更小间距→更高密度
    "lane_id_sign": 1,                     # 1: 只用 lane_id>0；-1: 只用 lane_id<0；0: 两向都可
    "max_attempts_factor": 40,             # 尝试次数 = max(500, num_npcs*factor)
}

DEFAULT_SPEED_ABS = {
    "enabled": True,
    "min_kmh": 60.0,
    "max_kmh": 120.0,
    "retarget_interval": 8.0,              # 每 N 秒为每辆车抽一个新目标速度
    "max_delta_kmh_per_sec": 12.0,         # 限坡：每秒最大速度变化
    "lowpass_alpha": 0.35,                 # 低通系数（0~1）
    "print_every": 1.0,
}

_TM_SPEED_RANGE: Tuple[int, int] = DEFAULT_TM["speed_diff_range"]

# ----------------------------- Utilities -----------------------------------

def load_cfg(path: Optional[str]) -> dict:
    if not path or yaml is None:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[WARN] Cannot read config file '{path}': {e}. Using defaults.")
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

# ----------------------------- Traffic Manager -----------------------------

def configure_tm(client: carla.Client,
                 tm_port: int,
                 seed: int,
                 global_distance: float,
                 base_speed_perc: float,
                 speed_diff_range: Tuple[int, int]) -> carla.TrafficManager:
    """
    Configure TM for CARLA 0.9.15 (UE4). Global base speed is best-effort (try/except).
    """
    tm = client.get_trafficmanager(int(tm_port))
    tm.set_random_device_seed(int(seed))
    tm.set_global_distance_to_leading_vehicle(float(global_distance))
    tm.set_synchronous_mode(False)             # 初始先设为 False，随后跟随世界模式
    tm.set_hybrid_physics_mode(True)
    tm.set_respawn_dormant_vehicles(True)
    tm.set_boundaries_respawn_dormant_vehicles(25, 50)

    # 全局基准降速（若 API 存在）
    try:
        tm.global_percentage_speed_difference(float(base_speed_perc))
    except Exception:
        pass

    global _TM_SPEED_RANGE
    _TM_SPEED_RANGE = (int(speed_diff_range[0]), int(speed_diff_range[1]))
    return tm

def apply_per_vehicle_tm_settings(tm: carla.TrafficManager,
                                  vehicle: carla.Vehicle,
                                  auto_lane_change: bool,
                                  ignore_lights_percentage: float):
    """Per-vehicle TM settings (0.9.15 API)."""
    try:
        tm.auto_lane_change(vehicle, bool(auto_lane_change))
    except Exception:
        pass
    try:
        tm.ignore_lights_percentage(vehicle, float(ignore_lights_percentage))
    except Exception:
        pass

def tm_set_speed_diff(tm: carla.TrafficManager, vehicle: carla.Vehicle, perc: float):
    """安全包一层，避免类型问题。"""
    try:
        tm.vehicle_percentage_speed_difference(vehicle, int(round(float(perc))))
    except Exception:
        pass

# ----------------------------- Spawning -------------------------------------

def pick_vehicle_blueprint(bp_lib: carla.BlueprintLibrary,
                           whitelist_ids: Optional[List[str]]) -> carla.ActorBlueprint:
    if whitelist_ids:
        pool = []
        for bid in whitelist_ids:
            try:
                bp = bp_lib.find(bid)
                if bp:
                    pool.append(bp)
            except RuntimeError:
                print(f"[WARN] Vehicle blueprint not found: {bid}")
        if not pool:
            print("[WARN] No valid vehicles from config whitelist. Falling back to 'vehicle.*'.")
            pool = bp_lib.filter("vehicle.*")
    else:
        pool = bp_lib.filter("vehicle.*")

    bp = random.choice(pool)
    if bp.has_attribute('role_name'):
        bp.set_attribute('role_name', 'autopilot')
    if bp.has_attribute('color'):
        col = random.choice(bp.get_attribute('color').recommended_values)
        bp.set_attribute('color', col)
    if bp.has_attribute('driver_id'):
        did = random.choice(bp.get_attribute('driver_id').recommended_values)
        bp.set_attribute('driver_id', did)
    return bp

def sample_whitelist_waypoints(world: carla.World,
                               whitelist: Set[int],
                               step: float,
                               lane_id_sign: int) -> List[carla.Waypoint]:
    """
    采样白名单路段的 waypoint，并按 lane_id_sign 过滤方向：
      lane_id_sign =  1 -> 只用 lane_id > 0
      lane_id_sign = -1 -> 只用 lane_id < 0
      lane_id_sign =  0 -> 两向都可
    """
    m = world.get_map()
    wps = m.generate_waypoints(step)
    keep = []
    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving:
            continue
        if int(wp.road_id) not in whitelist:
            continue
        if lane_id_sign == 1 and wp.lane_id <= 0:
            continue
        if lane_id_sign == -1 and wp.lane_id >= 0:
            continue
        keep.append(wp)
    return keep

def wp_to_spawn_transform(wp: carla.Waypoint) -> carla.Transform:
    tf = wp.transform
    tf.location.z += 0.15
    return tf

def try_spawn_vehicles_on_whitelist(world: carla.World,
                                    tm: carla.TrafficManager,
                                    num: int,
                                    whitelist: Set[int],
                                    veh_whitelist_ids: Optional[List[str]],
                                    lane_id_sign: int,
                                    min_separation: float,
                                    max_attempts: int) -> List[carla.Vehicle]:
    """
    Attempt to spawn 'num' vehicles on whitelisted waypoints, respecting min separation and lane direction.
    """
    bp_lib = world.get_blueprint_library()
    whitelist_wps = sample_whitelist_waypoints(world, whitelist, step=8.0, lane_id_sign=lane_id_sign)
    if not whitelist_wps:
        print("[ERROR] No waypoints on whitelisted road_ids (after lane_id_sign filter).")
        return []

    random.shuffle(whitelist_wps)
    used_spots: List[carla.Location] = []
    spawned: List[carla.Vehicle] = []
    attempts = 0

    while len(spawned) < num and attempts < max_attempts and whitelist_wps:
        attempts += 1
        wp = whitelist_wps.pop()
        loc = wp.transform.location

        if any(distance2d(loc, s) < min_separation for s in used_spots):
            continue

        bp = pick_vehicle_blueprint(bp_lib, veh_whitelist_ids)
        tf = wp_to_spawn_transform(wp)
        actor = world.try_spawn_actor(bp, tf)
        if actor is None:
            continue

        veh: Optional[carla.Vehicle] = actor if isinstance(actor, carla.Vehicle) else None
        if veh is None:
            try:
                actor.destroy()
            except Exception:
                pass
            continue

        veh.set_autopilot(True, tm.get_port())
        used_spots.append(loc)
        spawned.append(veh)

    return spawned

# ----------------------------- Speed Smoothing ------------------------------

class SpeedSmootherPercent:
    """
    百分比模式（相对限速）：维护 current_diff% → target_diff%，低通+限坡逐步逼近。
    """
    def __init__(self,
                 tm: carla.TrafficManager,
                 vehicles: List[carla.Vehicle],
                 speed_range_pct: Tuple[int, int],
                 retarget_interval: float = 8.0,
                 max_step_per_sec_pct: float = 6.0,
                 lowpass_alpha: float = 0.35):
        self.tm = tm
        self.vehicles = list(vehicles)
        self.lo, self.hi = int(speed_range_pct[0]), int(speed_range_pct[1])
        self.retarget_interval = float(retarget_interval)
        self.max_step_per_sec = float(max_step_per_sec_pct)
        self.lowpass_alpha = float(lowpass_alpha)
        self.state: Dict[int, Dict[str, float]] = {}
        now = time.time()
        for v in self.vehicles:
            init = random.randint(self.lo, self.hi)
            self.state[v.id] = {
                "current": float(init),
                "target": float(init),
                "next_retarget": now + self._rand_retarget_delta(),
            }
            tm_set_speed_diff(tm, v, init)

    def _rand_retarget_delta(self) -> float:
        return self.retarget_interval * random.uniform(0.7, 1.3)

    def _sample_target(self) -> float:
        return float(random.randint(self.lo, self.hi))

    def step(self, dt: float):
        now = time.time()
        for v in self.vehicles:
            info = self.state.get(v.id)
            if info is None:
                continue
            if now >= info["next_retarget"]:
                info["target"] = self._sample_target()
                info["next_retarget"] = now + self._rand_retarget_delta()

            cur = info["current"]
            tgt = info["target"]

            # 低通 + 限坡
            if self.lowpass_alpha > 0.0:
                cur = (1.0 - self.lowpass_alpha) * cur + self.lowpass_alpha * tgt

            if self.max_step_per_sec > 0.0 and dt > 0.0:
                max_step = self.max_step_per_sec * dt
                delta = max(-max_step, min(max_step, (tgt - cur)))
                cur = cur + delta

            info["current"] = cur
            tm_set_speed_diff(self.tm, v, cur)

class SpeedSmootherAbsolute:
    """
    绝对速度模式（km/h）：维护 current_kmh → target_kmh，低通+限坡逐步逼近。
    每帧将 current_kmh 转换为百分比差 diff% = 100 * (speed_limit - current_kmh) / speed_limit
    再通过 TM 的 vehicle_percentage_speed_difference() 生效。
    """
    def __init__(self,
                 tm: carla.TrafficManager,
                 vehicles: List[carla.Vehicle],
                 min_kmh: float,
                 max_kmh: float,
                 retarget_interval: float = 8.0,
                 max_delta_kmh_per_sec: float = 12.0,
                 lowpass_alpha: float = 0.35):
        assert max_kmh > 0 and max_kmh >= min_kmh
        self.tm = tm
        self.vehicles = list(vehicles)
        self.min_kmh = float(min_kmh)
        self.max_kmh = float(max_kmh)
        self.retarget_interval = float(retarget_interval)
        self.max_delta_per_sec = float(max_delta_kmh_per_sec)
        self.lowpass_alpha = float(lowpass_alpha)
        self.state: Dict[int, Dict[str, float]] = {}
        now = time.time()
        for v in self.vehicles:
            init = self._sample_target()
            self.state[v.id] = {
                "current": float(init),
                "target": float(init),
                "next_retarget": now + self._rand_retarget_delta(),
            }
            # 初始化时也推一次设置
            self._apply(v, init)

    def _rand_retarget_delta(self) -> float:
        return self.retarget_interval * random.uniform(0.7, 1.3)

    def _sample_target(self) -> float:
        return random.uniform(self.min_kmh, self.max_kmh)

    @staticmethod
    def _veh_speed_limit_kmh(v: carla.Vehicle) -> float:
        # CARLA 的 get_speed_limit() 返回单位通常为 km/h
        try:
            return float(v.get_speed_limit())
        except Exception:
            return 50.0

    def _apply(self, v: carla.Vehicle, desired_kmh: float):
        # 将绝对速度转为 TM 百分比
        lim = max(1e-3, self._veh_speed_limit_kmh(v))
        diff = 100.0 * (lim - desired_kmh) / lim
        tm_set_speed_diff(self.tm, v, diff)

    def step(self, dt: float):
        now = time.time()
        for v in self.vehicles:
            info = self.state.get(v.id)
            if info is None:
                continue
            if now >= info["next_retarget"]:
                info["target"] = self._sample_target()
                info["next_retarget"] = now + self._rand_retarget_delta()

            cur = info["current"]
            tgt = info["target"]

            # 低通
            if self.lowpass_alpha > 0.0:
                cur = (1.0 - self.lowpass_alpha) * cur + self.lowpass_alpha * tgt

            # 限坡
            if self.max_delta_per_sec > 0.0 and dt > 0.0:
                max_step = self.max_delta_per_sec * dt
                delta = max(-max_step, min(max_step, (tgt - cur)))
                cur = cur + delta

            # 夹到范围内
            cur = max(self.min_kmh, min(self.max_kmh, cur))
            info["current"] = cur
            self._apply(v, cur)

# ----------------------------- Monitoring / Main loop -----------------------

def current_road_id(world: carla.World, actor: carla.Actor) -> Optional[int]:
    try:
        wp = world.get_map().get_waypoint(actor.get_location(),
                                          project_to_road=True, lane_type=carla.LaneType.Driving)
        return int(wp.road_id) if wp else None
    except RuntimeError:
        return None

def monitor_loop(world: carla.World,
                 tm: carla.TrafficManager,
                 vehicles: List[carla.Vehicle],
                 whitelist: Set[int],
                 duration: float,
                 smoother,
                 print_every: float = 1.0):
    """
    根据世界同步设置选择 tick/等待；可无限运行（duration<0）或运行指定秒数。
    """
    settings = world.get_settings()
    sync = bool(settings.synchronous_mode)
    fixed_dt = float(settings.fixed_delta_seconds or 0.05) if sync else None

    t0 = time.time()
    next_print = t0
    total_checks = 0
    inside_counts = 0

    last_step_time = time.time()
    timeout = 1.0 if not sync else 0.0  # async 时 wait_for_tick 的超时

    # TM 同步跟随世界
    try:
        tm.set_synchronous_mode(sync)
    except Exception:
        pass

    while True:
        if duration >= 0 and (time.time() - t0) >= duration:
            break

        # 一帧
        if sync:
            world.tick()
            dt = fixed_dt
        else:
            try:
                world.wait_for_tick(timeout)
            except RuntimeError:
                # 超时就跳过这一帧，避免直接抛异常退出
                continue
            now = time.time()
            dt = max(1e-3, now - last_step_time)
        last_step_time = time.time()

        # 速度平滑步进
        if smoother is not None:
            smoother.step(dt)

        # 统计
        now = time.time()
        if now >= next_print:
            next_print = now + print_every
            inside, total = 0, 0
            for v in vehicles:
                rid = current_road_id(world, v)
                if rid is None:
                    continue
                total += 1
                if rid in whitelist:
                    inside += 1
            total_checks += max(1, total)
            inside_counts += inside
            print(f"[MONITOR] inside={inside}/{total}")

    if total_checks > 0:
        ratio = inside_counts / float(total_checks)
        print(f"[RESULT] Avg inside ratio: {ratio:.3f}")

# --------------------------------- Main -------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Spawn NPCs on road-id whitelist with optional speed smoothing (absolute km/h) and lane direction filter.")
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--host", type=str, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--town", type=str, default=None)
    ap.add_argument("--no-reload", action="store_true")
    ap.add_argument("--num-npcs", type=int, default=None)         # override spawn.num_npcs
    ap.add_argument("--seed", type=int, default=None)              # override tm.seed
    ap.add_argument("--min-sep", type=float, default=None)         # override spawn.min_separation
    ap.add_argument("--tm-port", type=int, default=None)           # override tm.tm_port
    ap.add_argument("--duration", type=float, default=-1)          # seconds; -1 => run until Ctrl+C
    ap.add_argument("--debug", action="store_true")
    # 覆盖绝对速度范围
    ap.add_argument("--speed-min", type=float, default=None)       # override speed.absolute.min_kmh
    ap.add_argument("--speed-max", type=float, default=None)       # override speed.absolute.max_kmh
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    # connection
    host = args.host or cfg_get(cfg, "carla.host", "127.0.0.1")
    port = int(args.port or cfg_get(cfg, "carla.port", 2000))
    town_cfg = cfg_get(cfg, "carla.town", None)
    town = args.town or town_cfg

    # whitelist
    wl_ids = cfg_get(cfg, "carla.whitelist_ids", DEFAULT_WHITELIST_IDS)
    veh_whitelist = cfg_get(cfg, "carla.vehicle_whitelist", DEFAULT_VEHICLE_WHITELIST)
    whitelist = set(int(x) for x in wl_ids)

    # TM config
    tm_seed = int(args.seed if args.seed is not None else cfg_get(cfg, "carla.tm.seed", DEFAULT_TM["seed"]))
    tm_global_dist = float(cfg_get(cfg, "carla.tm.global_distance", DEFAULT_TM["global_distance"]))
    tm_base_speed = float(cfg_get(cfg, "carla.tm.base_speed_perc", DEFAULT_TM["base_speed_perc"]))
    tm_alc = bool(cfg_get(cfg, "carla.tm.auto_lane_change", DEFAULT_TM["auto_lane_change"]))
    tm_ignore = float(cfg_get(cfg, "carla.tm.ignore_lights_percentage", DEFAULT_TM["ignore_lights_percentage"]))
    tm_speed_range = cfg_get(cfg, "carla.tm.speed_diff_range", list(DEFAULT_TM["speed_diff_range"]))
    tm_port = int(args.tm_port if args.tm_port is not None else cfg_get(cfg, "carla.tm.tm_port", DEFAULT_TM["tm_port"]))
    if isinstance(tm_speed_range, (list, tuple)) and len(tm_speed_range) == 2:
        tm_speed_range = (int(tm_speed_range[0]), int(tm_speed_range[1]))
    else:
        tm_speed_range = DEFAULT_TM["speed_diff_range"]

    # Spawn config
    num_npcs = int(args.num_npcs if args.num_npcs is not None else cfg_get(cfg, "carla.spawn.num_npcs", DEFAULT_SPAWN["num_npcs"]))
    min_sep = float(args.min_sep if args.min_sep is not None else cfg_get(cfg, "carla.spawn.min_separation", DEFAULT_SPAWN["min_separation"]))
    lane_id_sign = int(cfg_get(cfg, "carla.spawn.lane_id_sign", DEFAULT_SPAWN["lane_id_sign"]))
    max_attempts_factor = int(cfg_get(cfg, "carla.spawn.max_attempts_factor", DEFAULT_SPAWN["max_attempts_factor"]))

    # Speed absolute config
    sp_abs_enabled = bool(cfg_get(cfg, "carla.speed.absolute.enabled", DEFAULT_SPEED_ABS["enabled"]))
    sp_min_kmh = float(args.speed_min if args.speed_min is not None else cfg_get(cfg, "carla.speed.absolute.min_kmh", DEFAULT_SPEED_ABS["min_kmh"]))
    sp_max_kmh = float(args.speed_max if args.speed_max is not None else cfg_get(cfg, "carla.speed.absolute.max_kmh", DEFAULT_SPEED_ABS["max_kmh"]))
    sp_retarget = float(cfg_get(cfg, "carla.speed.absolute.retarget_interval", DEFAULT_SPEED_ABS["retarget_interval"]))
    sp_max_delta = float(cfg_get(cfg, "carla.speed.absolute.max_delta_kmh_per_sec", DEFAULT_SPEED_ABS["max_delta_kmh_per_sec"]))
    sp_alpha = float(cfg_get(cfg, "carla.speed.absolute.lowpass_alpha", DEFAULT_SPEED_ABS["lowpass_alpha"]))
    print_every = float(cfg_get(cfg, "carla.speed.print_every", DEFAULT_SPEED_ABS["print_every"]))

    # connect
    client = carla.Client(host, port)
    client.set_timeout(20.0)

    # optional reload
    if town and (not args.no_reload):
        print(f"[INFO] Loading map: {town}")
        client.load_world(town)
        time.sleep(1.0)

    world = client.get_world()
    settings = world.get_settings()
    print(f"[INFO] World sync={settings.synchronous_mode}, fixed_dt={settings.fixed_delta_seconds}")

    # configure TM
    tm = configure_tm(client,
                      tm_port=tm_port,
                      seed=tm_seed,
                      global_distance=tm_global_dist,
                      base_speed_perc=tm_base_speed,
                      speed_diff_range=tm_speed_range)

    random.seed(tm_seed)
    print(f"[CFG]  Roads={len(whitelist)} | VehWhitelist={len(veh_whitelist)} | NPCs={num_npcs} | LaneSign={lane_id_sign}")
    if sp_abs_enabled:
        print(f"[SPD]  Absolute smooth range = [{sp_min_kmh:.1f}, {sp_max_kmh:.1f}] km/h")
    else:
        print(f"[SPD]  Percent smooth range = {tm_speed_range} % of speed-limit (positive=slower)")

    # spawn
    max_attempts = max(500, num_npcs * max_attempts_factor)
    print(f"[STEP] Spawning up to {num_npcs} NPCs on whitelisted roads ...")
    vehicles = try_spawn_vehicles_on_whitelist(
        world, tm, num_npcs, whitelist,
        veh_whitelist_ids=veh_whitelist if veh_whitelist else None,
        lane_id_sign=lane_id_sign,
        min_separation=min_sep,
        max_attempts=max_attempts,
    )
    print(f"[OK] Spawned {len(vehicles)}/{num_npcs} vehicle(s).")

    # per-vehicle settings
    for v in vehicles:
        apply_per_vehicle_tm_settings(tm, v, tm_alc, tm_ignore)

    # build smoother
    smoother = None
    if vehicles:
        if sp_abs_enabled:
            # 启用绝对速度平滑
            smoother = SpeedSmootherAbsolute(tm, vehicles,
                                             min_kmh=sp_min_kmh,
                                             max_kmh=sp_max_kmh,
                                             retarget_interval=sp_retarget,
                                             max_delta_kmh_per_sec=sp_max_delta,
                                             lowpass_alpha=sp_alpha)
        else:
            # 兼容旧逻辑：百分比平滑
            smoother = SpeedSmootherPercent(tm, vehicles,
                                            speed_range_pct=tm_speed_range,
                                            retarget_interval=sp_retarget,
                                            max_step_per_sec_pct=sp_max_delta,  # 这里解释为 “每秒最大百分点”
                                            lowpass_alpha=sp_alpha)

    # debug labels
    if args.debug:
        for i, v in enumerate(vehicles[:min(10, len(vehicles))]):
            loc = v.get_location()
            world.debug.draw_string(loc + carla.Location(z=1.6),
                                    f"NPC#{i} id={v.id}", life_time=8.0)

    # run
    monitor_loop(world, tm, vehicles, whitelist,
                 duration=float(args.duration),
                 smoother=smoother,
                 print_every=print_every)

    # cleanup
    print("[CLEANUP] Destroying spawned NPCs...")
    for v in vehicles[::-1]:
        try:
            v.destroy()
        except Exception:
            pass
    print("[DONE]")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[EXIT] Ctrl+C")
