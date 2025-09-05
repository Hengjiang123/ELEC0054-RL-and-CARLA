# traffic/tm_setup.py
# 关键：NPC 监督不再驱动 tick。所有回传操作只“构建命令”，由 env.step() 统一 apply_batch（无 tick）。

from __future__ import annotations

import random
from typing import List, Dict, Any, Tuple, Optional, Set

import carla

from utils.carla_compat import require_methods

# =========================
# spawn points filtering（与脚本一致：只白名单 + lane_id>0）
# =========================

def get_filtered_spawn_points(world: carla.World, sfcfg: Dict[str, Any]) -> List[carla.Transform]:
    spawns = world.get_map().get_spawn_points()
    if not bool(sfcfg.get("enabled", False)):
        print(f"[Init] 启用的出生点数量: {len(spawns)}（未开启过滤）")
        return spawns

    whitelist = set(int(x) for x in (sfcfg.get("whitelist_road_ids", []) or []))
    if not whitelist:
        print("[WARN] spawn_filter.enabled=True 但未提供 whitelist_road_ids，退回全部出生点。")
        print(f"[Init] 启用的出生点数量: {len(spawns)}（未提供白名单）")
        return spawns

    m = world.get_map()
    out: List[carla.Transform] = []
    for tf in spawns:
        wp = m.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        if int(wp.road_id) not in whitelist:
            continue
        if wp.lane_id <= 0:  # 与脚本严格一致
            continue
        out.append(tf)

    if not out:
        print("[WARN] 过滤后无可用出生点，退回全部出生点。")
        print(f"[Init] 启用的出生点数量: {len(spawns)}（过滤为空，已退回）")
        return spawns

    print(f"[Init] 启用的出生点数量: {len(out)}（whitelist & lane_id>0）")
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
        if any(k in bid for k in ["bike", "bicycle", "motorcycle", "vespa"]):
            continue
        if bp.has_attribute("number_of_wheels"):
            try:
                if bp.get_attribute("number_of_wheels").as_int() < 4:
                    continue
            except Exception:
                pass
        out.append(bp)
    return out

def _filter_vehicle_blueprints(lib, cfg_blue: Dict[str, Any]) -> List[carla.ActorBlueprint]:
    wlist = cfg_blue.get("whitelist", []) or []
    blist = cfg_blue.get("exclude_ids", []) or []
    exclude_two = bool(cfg_blue.get("exclude_two_wheelers", True))

    bps = lib.filter("vehicle.*")
    if wlist:
        idset = set(wlist)
        bps = [bp for bp in bps if bp.id in idset]
    else:
        if blist:
            blset = set(i.lower() for i in blist)
            bps = [bp for bp in bps if bp.id.lower() not in blset]

    if exclude_two:
        bps = _filter_out_two_wheelers(bps)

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
    candidates = list(pool)
    random.shuffle(candidates)

    for cand in candidates[: min(10, len(candidates))]:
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

    # 清零速度（直接调 actor 方法，不会触发 tick）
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
    """
    返回本帧需要执行的 carla.command 命令列表。
    由外部（env.step）统一 client.apply_batch(commands)（无 tick）。
    """
    if not sup:
        return []

    cooldown = sup.setdefault("cooldown", {})  # vid -> timestamp
    pending: Set[int] = sup.setdefault("pending", set())
    vehicles: List[carla.Vehicle] = sup.get("vehicles", []) or []
    pool: List[carla.Transform] = sup.get("respawn_transforms", []) or []

    tcfg = cfg.get("npc_supervisor", {}).get("teleport", {}) or {}
    cd_sec = float(tcfg.get("cooldown_seconds", 2.0))
    max_per_tick = int(tcfg.get("max_teleports_per_tick", 5))

    try:
        now_time = world.get_snapshot().timestamp.elapsed_seconds
    except Exception:
        now_time = 0.0

    cmds: List[carla.command.Command] = []
    processed = 0

    # 1) 离开白名单 → 回传
    if whitelist_roads:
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

    # 2) 碰撞 → 回传
    if processed < max_per_tick and pending:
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
# setup traffic（初始化阶段提交批命令，可不tick）
# =========================

def _attach_collision_sensor(world: carla.World, veh: carla.Vehicle, sup: Dict[str, Any]) -> None:
    bp = world.get_blueprint_library().find("sensor.other.collision")
    s = world.spawn_actor(bp, carla.Transform(), attach_to=veh)

    pending: Set[int] = sup.setdefault("pending", set())
    def _cb(event, vid=veh.id):
        pending.add(vid)

    s.listen(_cb)
    sensors = sup.setdefault("sensors", {})
    sensors[veh.id] = s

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

    # 可选 API：尽量容错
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

def _set_vehicle_target_speed(tm: carla.TrafficManager, veh: carla.Vehicle, cfg: Dict[str, Any]) -> None:
    sp = cfg["traffic"].get("speed", {}) or {}
    mn = float(sp.get("min_kmh", 60)); mx = float(sp.get("max_kmh", 120))
    kmh = random.uniform(mn, mx)
    try:
        lim = max(veh.get_speed_limit(), 1e-6)
    except Exception:
        lim = mx
    perc = 100.0 - (kmh / lim * 100.0)
    try:
        tm.vehicle_percentage_speed_difference(veh, perc)
    except Exception:
        pass

def setup_traffic(
    world: carla.World,
    tm: carla.TrafficManager,
    cfg: Dict[str, Any],
    respawn_pool: List[carla.Transform],
    client: carla.Client
) -> Tuple[List[carla.Actor], Dict[str, Any]]:
    tcfg = cfg.get("traffic", {}) or {}
    count = int(tcfg.get("vehicle_count", 60))
    seed = int(tcfg.get("seed", 42))
    random.seed(seed)

    tm.set_synchronous_mode(bool(tcfg.get("synchronous", True)))
    try:
        tm.set_random_device_seed(seed)
    except Exception:
        pass

    try:
        gpd = float(tcfg.get("speed", {}).get("global_percentage_speed_difference", 50.0))
        tm.global_percentage_speed_difference(gpd)
    except Exception:
        pass

    lib = world.get_blueprint_library()
    bps = _filter_vehicle_blueprints(lib, tcfg.get("blueprints", {}) or {})
    if not bps:
        raise RuntimeError("[Traffic] No vehicle blueprints available after filtering.")

    spawns = list(respawn_pool) if respawn_pool else world.get_map().get_spawn_points()
    random.shuffle(spawns)

    vehicles: List[carla.Vehicle] = []
    sup: Dict[str, Any] = dict(
        vehicles=[],
        respawn_transforms=list(respawn_pool) if respawn_pool else [],
        sensors={},
        pending=set(),
        cooldown={}
    )

    batch = []
    role_name_flag = True
    for i, tf in enumerate(spawns[:count]):
        bp = random.choice(bps)
        if bp.has_attribute("color"):
            color = random.choice(bp.get_attribute("color").recommended_values)
            bp.set_attribute("color", color)
        if bp.has_attribute("driver_id"):
            driver_id = random.choice(bp.get_attribute("driver_id").recommended_values)
            bp.set_attribute("driver_id", driver_id)
        bp.set_attribute("role_name", "hero" if role_name_flag else "autopilot")
        role_name_flag = False

        batch.append(
            carla.command.SpawnActor(bp, tf).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())
            )
        )

    # 初始化阶段：提交批处理，不强制 tick（保持后续统一时钟）
    responses = client.apply_batch_sync(batch, False)
    for resp in responses:
        if resp.error:
            continue
        veh = world.get_actor(resp.actor_id)
        if veh is None:
            continue

        _apply_tm_behaviors(tm, veh, cfg)
        _set_vehicle_target_speed(tm, veh, cfg)

        vehicles.append(veh)
        sup["vehicles"].append(veh)

        # 碰撞传感器
        try:
            bp_col = world.get_blueprint_library().find("sensor.other.collision")
            s = world.spawn_actor(bp_col, carla.Transform(), attach_to=veh)
            def _cb(event, vid=veh.id):
                sup["pending"].add(vid)
            s.listen(_cb)
            sup["sensors"][veh.id] = s
        except Exception:
            pass

    print(f"[Traffic] 生成的 NPC 数量: {len(vehicles)} / 计划数量: {count}（可用出生点数: {len(spawns)}）")
    return vehicles, sup

# =========================
# destroy
# =========================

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
