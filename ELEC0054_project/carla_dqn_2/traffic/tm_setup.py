# traffic/tm_setup.py
# 关键：持续执行 NPC 速度控制策略，避免道路限速变化导致“突然加速/减速”。

from __future__ import annotations
import random
from typing import List, Dict, Any, Tuple, Optional, Set

import carla

from utils.carla_compat import require_methods

# =========================
# spawn points filtering（只白名单 + lane_id>0）
# =========================
def get_filtered_spawn_points(world: carla.World, sfcfg: Dict[str, Any]) -> List[carla.Transform]:
    # replacing get_spawn_points by using map.generate_waypoints(20.0)
    recommanded_spawns = world.get_map().get_spawn_points()

    waypoints = world.get_map().generate_waypoints(20.0)
    spawns:list[carla.Transform]=[]
    if waypoints:
        for wp in waypoints:
            tf = wp.transform
            spawns.append(carla.Transform(tf.location + carla.Location(z=0.2819424271583557), tf.rotation))

    if not bool(sfcfg.get("enabled", False)):
        print(f"[Init] 出生点数量: {len(spawns)}（未开启过滤）")
        return spawns

    whitelist = set(int(x) for x in (sfcfg.get("whitelist_road_ids", []) or []))
    if not whitelist:
        print("[WARN] spawn_filter.enabled=True 但未提供 whitelist_road_ids，退回全部出生点。")
        print(f"[Init] 出生点数量: {len(spawns)}（未提供白名单）")
        return spawns

    m = world.get_map()
    out: List[carla.Transform] = []
    # logic for map.generate_waypoints(20.0)

    # for wp in spawns:
    #     if wp is None:
    #         continue
    #     if int(wp.road_id) not in whitelist:
    #         continue
    #     if wp.lane_id <= 0:  # 只取正向车道
    #         continue
    #     print(wp.transform.location)
    #     out.append(wp.transform)

    # Update:
    # logic for recommanded spawn points
    for tf in spawns:
        wp = m.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        if int(wp.road_id) not in whitelist:
            continue
        if wp.lane_id <= 0:  # 只取正向车道
            continue
        out.append(tf)

    if not out:
        print("[WARN] 过滤后无可用出生点，退回全部出生点。")
        print(f"[Init] 出生点数量: {len(spawns)}（过滤为空，已退回）")
        return spawns

    print(f"[Init] 过滤后出生点数量: {len(out)}（whitelist & lane_id>0）")
    return out

# =========================
# closures / air-walls
# =========================
def _choose_barrier_bp(world: carla.World, candidates: List[str]) -> Optional[carla.ActorBlueprint]:
    lib = world.get_blueprint_library()
    for bid in candidates:
        try:
            bp = lib.find(bid)
            if bp is not None:
                return bp
        except Exception:
            continue
    props = lib.filter('static.prop*')
    return props[0] if props else None

def build_closures_from_cfg(world: carla.World, m: carla.Map, clos_cfg: Dict[str, Any]) -> List[carla.Actor]:
    pts = clos_cfg.get("points", []) or []
    if not pts:
        return []

    bp = _choose_barrier_bp(world, clos_cfg.get("blueprint_candidates", []) or [])
    if bp is None:
        return []

    actors = []
    for p in pts:
        x = float(p.get("x", 0.0)); y = float(p.get("y", 0.0)); z = float(p.get("z", 0.0))
        yaw = float(p.get("yaw", 0.0))

        try:
            ground_wp = m.get_waypoint(carla.Location(x, y, z), project_to_road=True, lane_type=carla.LaneType.Any)
            ground_z = ground_wp.transform.location.z if ground_wp is not None else z
        except Exception:
            ground_z = z

        tf = carla.Transform(carla.Location(x=x, y=y, z=ground_z + 0.20), carla.Rotation(yaw=yaw))
        actor = world.try_spawn_actor(bp, tf)
        if actor:
            try:
                actor.set_simulate_physics(False)
            except Exception:
                pass
            actors.append(actor)
    if actors:
        print(f"[Closures] Spawned {len(actors)} air-wall actors.")
    return actors

# =========================
# blueprints filtering
# =========================
def _filter_out_two_wheelers(bps: List[carla.ActorBlueprint]) -> List[carla.ActorBlueprint]:
    out = []
    for bp in bps:
        bid = bp.id.lower()
        if any(k in bid for k in ["bike", "bicycle", "motorcycle", "vespa", "scooter"]):
            continue
        if bp.has_attribute("number_of_wheels"):
            try:
                if bp.get_attribute("number_of_wheels").as_int() < 4:
                    continue
            except Exception:
                pass
        out.append(bp)
    return out

def _filter_out_large_vehicles(bps: List[carla.ActorBlueprint]) -> List[carla.ActorBlueprint]:
    large_keys = ["truck", "bus", "firetruck", "ambulance", "hgv", "sprinter", "european_hgv", "van"]
    out = []
    for bp in bps:
        bid = bp.id.lower()
        if any(k in bid for k in large_keys):
            continue
        out.append(bp)
    return out

def _filter_vehicle_blueprints(lib, cfg_blue: Dict[str, Any]) -> List[carla.ActorBlueprint]:
    bps = lib.filter("vehicle.*")

    # 显式排除
    blist = set((cfg_blue.get("exclude_ids", []) or []))
    if blist:
        blset = set(i.lower() for i in blist)
        bps = [bp for bp in bps if bp.id.lower() not in blset]

    # 两轮剔除
    if bool(cfg_blue.get("exclude_two_wheelers", True)):
        bps = _filter_out_two_wheelers(bps)

    # 大型车剔除
    if bool(cfg_blue.get("exclude_large", True)):
        bps = _filter_out_large_vehicles(bps)

    # 排序稳定
    bps = sorted(bps, key=lambda x: x.id)
    return bps

# =========================
# NPC supervisor helpers（只“构建命令”，不执行）
# =========================
def _is_location_free(world: carla.World, loc: carla.Location, exclude_vehicle_id: int, radius: float) -> bool:
    for other in world.get_actors().filter("vehicle.*"):
        if other.id == exclude_vehicle_id:
            continue
        try:
            if other.get_location().distance(loc) < radius:
                return False
        except RuntimeError:
            continue
    return True

def _choose_respawn_transform(
    world: carla.World,
    m: carla.Map,
    pool: List[carla.Transform],
    vehicle: carla.Vehicle,
    use_lane_heading: bool,
    occupancy_radius: float
) -> Optional[carla.Transform]:
    if not pool:
        return None
    # 不打乱 pool，依次尝试前若干个
    for cand in pool[: min(10, len(pool))]:
        tf = cand
        if use_lane_heading:
            try:
                wp = m.get_waypoint(cand.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                if wp is not None:
                    tf = wp.transform
            except RuntimeError:
                pass
        if _is_location_free(world, tf.location, exclude_vehicle_id=vehicle.id, radius=occupancy_radius):
            return tf
    return None

def _make_teleport_cmds(
    world: carla.World,
    tm: carla.TrafficManager,
    m: carla.Map,
    vehicle: carla.Vehicle,
    pool: List[carla.Transform],
    cfg: Dict[str, Any]
) -> List[carla.command.Command]:
    tcfg = cfg.get("npc_supervisor", {}).get("teleport", {}) or {}
    use_lane_heading = bool(tcfg.get("use_lane_heading", True))
    occupancy_radius = float(tcfg.get("occupancy_radius", 7.5))

    tf = _choose_respawn_transform(world, m, pool, vehicle, use_lane_heading, occupancy_radius)
    if tf is None:
        return []

    try:
        vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
        vehicle.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
    except RuntimeError:
        pass

    vid = vehicle.id
    return [
        carla.command.SetAutopilot(vid, False),
        carla.command.ApplyTransform(vid, tf),
        carla.command.SetAutopilot(vid, True, tm.get_port()),
    ]

def npc_supervisor_collect_commands(
    world: carla.World,
    tm: carla.TrafficManager,
    sup: Dict[str, Any],
    whitelist_roads: Set[int],
    map_object: carla.Map,
    cfg: Dict[str, Any],
) -> List[carla.command.Command]:
    if not sup:
        return []

    tcfg = cfg.get("npc_supervisor", {}).get("teleport", {}) or {}
    enable_leave = bool(tcfg.get("on_leave_whitelist", True))
    enable_collision = bool(tcfg.get("on_collision", True))

    cooldown = sup.setdefault("cooldown", {})  # vid -> timestamp
    pending: Set[int] = sup.setdefault("pending", set())
    vehicles: List[carla.Vehicle] = sup.get("vehicles", []) or []
    pool: List[carla.Transform] = sup.get("respawn_transforms", []) or []

    cd_sec = float(tcfg.get("cooldown_seconds", 2.0))
    max_per_tick = int(tcfg.get("max_teleports_per_tick", 5))

    try:
        now_time = world.get_snapshot().timestamp.elapsed_seconds
    except Exception:
        now_time = 0.0

    cmds: List[carla.command.Command] = []
    processed = 0

    # 离开白名单 → 回传
    if enable_leave and whitelist_roads:
        for veh in vehicles:
            if processed >= max_per_tick:
                break
            try:
                wp = map_object.get_waypoint(veh.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
            except RuntimeError:
                continue
            if wp is None:
                continue
            if int(wp.road_id) not in whitelist_roads:
                last = float(cooldown.get(veh.id, 0.0))
                if (now_time - last) > cd_sec:
                    tcmds = _make_teleport_cmds(world, tm, map_object, veh, pool, cfg)
                    if tcmds:
                        cmds.extend(tcmds)
                        cooldown[veh.id] = now_time
                        processed += 1

    # 碰撞 → 回传
    if enable_collision and processed < max_per_tick and pending:
        ids = list(pending)
        pending.clear()
        for vid in ids:
            if processed >= max_per_tick:
                break
            veh = world.get_actor(vid)
            if veh is None:
                continue
            last = float(cooldown.get(vid, 0.0))
            if (now_time - last) > cd_sec:
                tcmds = _make_teleport_cmds(world, tm, map_object, veh, pool, cfg)
                if tcmds:
                    cmds.extend(tcmds)
                    cooldown[vid] = now_time
                    processed += 1

    return cmds

# =========================
# 速度控制（新增）
# - 生成时为每辆车抽取一个目标速度（min_kmh ~ max_kmh）
# - 若 override_speed_limit_kmh>0 则对目标做上限裁剪
# - 训练与预热期间周期性强制执行：
#     * 优先 set_desired_speed（绝对值，km/h）
#     * 否则使用 vehicle_percentage_speed_difference（相对当前限速）
#     * 若相对模式且有 override，则每次重置车辆限速
# =========================
def _init_speed_policy_state(tm: carla.TrafficManager, cfg: Dict[str, Any]) -> Dict[str, Any]:
    sp = cfg.get("traffic", {}).get("speed", {}) or {}
    mode_cfg = str(sp.get("control_mode", "auto")).lower()  # auto | absolute | relative
    has_abs = hasattr(tm, "set_desired_speed")
    mode = "absolute" if (mode_cfg == "absolute" or (mode_cfg == "auto" and has_abs)) else "relative"
    interval = int(sp.get("policy_interval_ticks", 20))
    min_kmh = float(sp.get("min_kmh", 60))
    max_kmh = float(sp.get("max_kmh", 120))
    override = float(sp.get("override_speed_limit_kmh", 0.0)) if "override_speed_limit_kmh" in sp else 0.0

    state = dict(
        mode=mode,
        interval=interval,
        min_kmh=min_kmh,
        max_kmh=max_kmh,
        override=override,
        targets={},      # vid -> target_kmh
        last_lim={},     # vid -> last_speed_limit_kmh（相对模式下用于检测变化）
        printed=False,
    )
    return state

def _draw_target_for_vehicle(vid: int, speed_state: Dict[str, Any]) -> float:
    # 在 [min, max] 均匀抽一个作为目标速度（km/h）
    mn = speed_state["min_kmh"]; mx = speed_state["max_kmh"]
    if mx < mn: mx = mn
    target = random.uniform(mn, mx)
    if speed_state["override"] > 0.0:
        target = min(target, speed_state["override"])
    speed_state["targets"][vid] = target
    return target

def _apply_target_speed(tm: carla.TrafficManager, veh: carla.Vehicle, target_kmh: float, speed_state: Dict[str, Any]) -> None:
    mode = speed_state["mode"]
    override = float(speed_state["override"])

    if mode == "absolute" and hasattr(tm, "set_desired_speed"):
        try:
            tm.set_desired_speed(veh, float(target_kmh))  # km/h
        except Exception:
            pass
        # 可选：也把限速设为不低于目标，避免引擎过度约束
        try:
            if override > 0.0:
                veh.set_speed_limit(max(override, target_kmh))
        except Exception:
            pass
    else:
        # 相对限速模式：必要时重置限速；然后给出折减百分比
        try:
            lim = max(veh.get_speed_limit(), 1e-3)
        except Exception:
            lim = max(target_kmh, 1.0)

        if override > 0.0:
            try:
                veh.set_speed_limit(override)
                lim = override
            except Exception:
                pass

        # perc = 100 * (1 - target/lim)，夹到 [0, 90]
        perc = 100.0 * (1.0 - (target_kmh / lim))
        if perc < 0.0:
            perc = 0.0
        if perc > 90.0:
            perc = 90.0
        try:
            tm.vehicle_percentage_speed_difference(veh, float(perc))
        except Exception:
            pass
        speed_state["last_lim"][veh.id] = lim

def enforce_speed_policy(world: carla.World, tm: carla.TrafficManager, sup: Dict[str, Any], cfg: Dict[str, Any], tick_count: int) -> None:
    """
    周期性执行速度控制。建议在 env.step() 里每步调用一次，这里内部会按 interval 节流。
    预热期间可每 tick 调用一次（见 CarlaEnv 的 warmup 循环）。
    """
    if not sup:
        return
    sp_state = sup.get("speed_state")
    if sp_state is None:
        return

    interval = int(sp_state.get("interval", 20))
    if interval <= 0:
        interval = 1
    if (tick_count % interval) != 0:
        return

    # 首次打印策略信息
    if not sp_state.get("printed", False):
        print(f"[SpeedPolicy] mode={sp_state['mode']} interval={interval} ticks, "
              f"min~max={sp_state['min_kmh']}~{sp_state['max_kmh']} km/h, "
              f"override={sp_state['override'] if sp_state['override']>0 else 'none'}")
        sp_state["printed"] = True

    vehicles: List[carla.Vehicle] = sup.get("vehicles", []) or []
    for veh in vehicles:
        if veh is None:
            continue
        vid = veh.id
        target = sp_state["targets"].get(vid)
        if target is None:
            target = _draw_target_for_vehicle(vid, sp_state)

        # 目标需要再次裁剪到 override（防止用户调整配置后超出）
        if sp_state["override"] > 0.0:
            target = min(target, sp_state["override"])
            sp_state["targets"][vid] = target

        _apply_target_speed(tm, veh, target, sp_state)

# =========================
# setup traffic（数量 = respawn_pool 长度；不打乱；蓝图轮转）
# =========================
def setup_traffic(
    world: carla.World,
    tm: carla.TrafficManager,
    cfg: Dict[str, Any],
    respawn_pool: List[carla.Transform],
    client: carla.Client
) -> Tuple[List[carla.Actor], Dict[str, Any]]:
    tcfg = cfg.get("traffic", {}) or {}
    count = len(respawn_pool)
    seed = int(tcfg.get("seed", 42))
    random.seed(seed)

    tm.set_synchronous_mode(bool(tcfg.get("synchronous", True)))
    try:
        tm.set_random_device_seed(seed)
    except Exception:
        pass

    # 全局减速：建议 0.0，避免与单车折减叠加导致“静止/突变”
    try:
        gpd = float(tcfg.get("speed", {}).get("global_percentage_speed_difference", 0.0))
        tm.global_percentage_speed_difference(gpd)
    except Exception:
        pass

    lib = world.get_blueprint_library()
    bps = _filter_vehicle_blueprints(lib, tcfg.get("blueprints", {}) or {})
    if not bps:
        raise RuntimeError("[Traffic] No vehicle blueprints available after filtering.")

    vehicles: List[carla.Vehicle] = []
    sup: Dict[str, Any] = dict(
        vehicles=[],
        respawn_transforms=list(respawn_pool) if respawn_pool else [],
        sensors={},
        pending=set(),
        cooldown={},
    )

    # 初始化速度策略状态
    sup["speed_state"] = _init_speed_policy_state(tm, cfg)

    batch = []
    for i, tf in enumerate(respawn_pool[:count]):
        bp = bps[i % len(bps)]  # 轮转选择，增强多样性
        if bp.has_attribute("color"):
            try:
                color = bp.get_attribute("color").recommended_values[0]
                bp.set_attribute("color", color)
            except Exception:
                pass
        if bp.has_attribute("driver_id"):
            try:
                driver_id = bp.get_attribute("driver_id").recommended_values[0]
                bp.set_attribute("driver_id", driver_id)
            except Exception:
                pass
        bp.set_attribute("role_name", "autopilot")

        batch.append(
            carla.command.SpawnActor(bp, tf).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())
            )
        )

    responses = client.apply_batch_sync(batch, False)
    for resp in responses:
        if resp.error:
            print(resp.error)
            continue
        veh = world.get_actor(resp.actor_id)
        if veh is None:
            continue

        _apply_tm_behaviors(tm, veh, cfg)

        # 为该车抽取并应用“初始目标速度”，并存入 sup["speed_state"]
        target = _draw_target_for_vehicle(veh.id, sup["speed_state"])
        _apply_target_speed(tm, veh, target, sup["speed_state"])

        vehicles.append(veh)
        sup["vehicles"].append(veh)

        # 碰撞传感器 → pending
        try:
            bp_col = world.get_blueprint_library().find("sensor.other.collision")
            s = world.spawn_actor(bp_col, carla.Transform(), attach_to=veh)
            def _cb(event, vid=veh.id):
                sup["pending"].add(vid)
            s.listen(_cb)
            sup["sensors"][veh.id] = s
        except Exception:
            pass

    print(f"[Traffic] 成功生成 NPC 数量: {len(vehicles)} / 计划: {count}（剩余出生点数: {len(respawn_pool)}）")
    return vehicles, sup

def _apply_tm_behaviors(tm: carla.TrafficManager, veh: carla.Vehicle, cfg: Dict[str, Any]) -> None:
    b = cfg["traffic"].get("behavior", {}) or {}
    dbg = cfg.get("debug", {}) or {}
    strict = bool(dbg.get("strict_api", True))

    require_methods(tm, [
        "ignore_lights_percentage",
        "auto_lane_change",
        "random_left_lanechange_percentage",
        "random_right_lanechange_percentage",
        "distance_to_leading_vehicle",
        "vehicle_percentage_speed_difference",
    ], strict, "TrafficManager")

    tm.ignore_lights_percentage(veh, int(b.get("ignore_lights_percentage", 100)))
    tm.auto_lane_change(veh, bool(b.get("auto_lane_change", False)))
    tm.random_left_lanechange_percentage(veh, int(b.get("random_left_lanechange_percentage", 0)))
    tm.random_right_lanechange_percentage(veh, int(b.get("random_right_lanechange_percentage", 0)))
    tm.distance_to_leading_vehicle(veh, float(b.get("distance_to_leading_vehicle", 2.5)))

    if hasattr(tm, "ignore_signs_percentage"):
        try:
            tm.ignore_signs_percentage(veh, int(b.get("ignore_signs_percentage", 100)))
        except Exception:
            pass
    if hasattr(tm, "keep_right_rule_percentage"):
        try:
            tm.keep_right_rule_percentage(veh, int(b.get("keep_right_rule_percentage", 0)))
        except Exception:
            pass

    # 直行路线
    r = cfg["traffic"].get("routes", {}) or {}
    if bool(r.get("set_straight", True)) and hasattr(tm, "set_route"):
        try:
            tm.set_route(veh, ["Straight"] * int(r.get("straight_length", 100)), empty_buffer=True)
        except TypeError:
            try:
                tm.set_route(veh, ["Straight"] * int(r.get("straight_length", 100)))
            except Exception:
                pass
        except Exception:
            pass

def destroy_supervisor(world: carla.World, sup: Dict[str, Any]) -> None:
    if not sup:
        return
    sensors = sup.get("sensors", {}) or {}
    for s in list(sensors.values()):
        try:
            s.stop()
        except Exception:
            pass
        try:
            s.destroy()
        except Exception:
            pass
    sup["sensors"].clear()
