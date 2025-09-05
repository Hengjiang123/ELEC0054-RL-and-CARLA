#spawn_npcs_env.py

# Copyright (c) 2021 Computer Vision Center (CVC)
# MIT License

"""Example script to generate traffic in the simulation (filtered to highway whitelist & lane_id==1).
Adds auto-teleport: if an environment vehicle leaves the whitelist roads OR collides, it is moved back to its spawn_point.
"""

import glob
import os
import sys
import time
from pathlib import Path
try:
    sys.path.append(glob.glob('./carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
from carla import VehicleLightState as VehicleLightState

import argparse
import logging
from numpy import random

# ====== 高速白名单（仅使用这些 road_id 的出生点） ======
WHITELIST_ROAD_IDS = {
    266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41,
    1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43, 1076, 1101, 1194, 1595, 1594, 1161, 1162
}

RESPAWN_TRANSFORMS = []

# =========================
# 工具函数（放在 main 之前）
# =========================
def is_target_location_free(world: carla.World,
                            target_location: carla.Location,
                            exclude_vehicle_id: int,
                            radius: float = 6.0) -> bool:
    """检查目标点附近是否空闲（简单占位检测）"""
    for other_actor in world.get_actors().filter('vehicle.*'):
        if other_actor.id == exclude_vehicle_id:
            continue
        try:
            if other_actor.get_location().distance(target_location) < radius:
                return False
        except RuntimeError:
            # actor 可能已销毁
            continue
    return True


def teleport_vehicle_to_home(
    client: carla.Client,
    world: carla.World,
    traffic_manager,
    map_object: carla.Map,
    home_transforms: dict,          # 保持签名不变（不再依赖它）
    vehicle_actor: carla.Vehicle,
    use_lane_heading: bool = True
) -> bool:
    """
    将车辆瞬移到【随机重生点】（来自已过滤的 spawn_points），并清零速度，重新交给 Traffic Manager。
    为兼容 CARLA 0.9.15，使用 set_target_velocity / set_target_angular_velocity。
    """
    # 1) 从全局重生池随机挑一个可用点（尝试最多 10 次以避免与其它车重叠）
    global RESPAWN_TRANSFORMS
    if not RESPAWN_TRANSFORMS:
        return False

    target_transform = None
    max_trials = min(10, len(RESPAWN_TRANSFORMS))  # 不要无限循环
    for _ in range(max_trials):
        candidate = random.choice(RESPAWN_TRANSFORMS)  # 已经是过滤后的高速主线点
        # 可选：对齐到该位置最近 Driving 车道的朝向，避免横置落地
        if use_lane_heading:
            try:
                waypoint_home = map_object.get_waypoint(
                    candidate.location,
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving
                )
                if waypoint_home is not None:
                    candidate = waypoint_home.transform
            except RuntimeError:
                pass
        # 占位检测：避免落到其它车辆身上
        if is_target_location_free(world, candidate.location, exclude_vehicle_id=vehicle_actor.id, radius=7.5):
            target_transform = candidate
            break

    if target_transform is None:
        # 本帧没找到空位，放弃（下个 tick 再试），以保持其余逻辑不变
        return False

    vehicle_id = vehicle_actor.id

    # 2) 暂停 TM -> 传送到目标位姿
    client.apply_batch_sync([
        carla.command.SetAutopilot(vehicle_id, False),
        carla.command.ApplyTransform(vehicle_id, target_transform),
    ], True)

    # 3) 清零线速度 / 角速度（0.9.15 的 set_target_*）
    try:
        vehicle_actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        vehicle_actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    except RuntimeError:
        pass

    # 4) 重新交给 TM
    client.apply_batch_sync([
        carla.command.SetAutopilot(vehicle_id, True, traffic_manager.get_port()),
    ], True)

    # 5) 重置直行路线，清空 TM buffer，避免立刻又走偏
    try:
        traffic_manager.set_route(vehicle_actor, ["Straight"] * 50, empty_buffer=True)
    except RuntimeError:
        pass

    return True


def get_actor_blueprints(world: carla.World, blueprint_filter: str, generation: str):
    blueprint_library = world.get_blueprint_library().filter(blueprint_filter)

    if generation.lower() == "all":
        return blueprint_library

    # If the filter returns only one bp, we assume that this one needed
    # and therefore, we ignore the generation
    if len(blueprint_library) == 1:
        return blueprint_library

    try:
        int_generation = int(generation)
        if int_generation in [1, 2, 3]:
            blueprint_library = [x for x in blueprint_library if int(x.get_attribute('generation')) == int_generation]
            return blueprint_library
        else:
            print("   Warning! Actor Generation is not valid. No actor will be spawned.")
            return []
    except:
        print("   Warning! Actor Generation is not valid. No actor will be spawned.")
        return []


def filter_out_two_wheelers(blueprints):
    """剔除自行车/摩托车等两轮车"""
    filtered = []
    for bp in blueprints:
        bp_id = bp.id.lower()
        if any(k in bp_id for k in ['bike', 'bicycle', 'motorcycle', 'vespa']):
            # 蓝图 id 包含明显关键词的直接剔除
            continue
        if bp.has_attribute('number_of_wheels'):
            try:
                if bp.get_attribute('number_of_wheels').as_int() < 4:
                    continue
            except Exception:
                pass
        filtered.append(bp)
    return filtered


def attach_collision_sensor(world: carla.World,
                            vehicle_actor: carla.Vehicle,
                            sensors_by_vehicle: dict,
                            pending_teleport_vehicle_ids: set):
    """为车辆挂载碰撞传感器；发生碰撞时将车辆 id 放入待回传集合"""
    collision_bp = world.get_blueprint_library().find('sensor.other.collision')
    # 传感器位置无关紧要，放到车体坐标原点
    sensor = world.spawn_actor(collision_bp, carla.Transform(), attach_to=vehicle_actor)
    sensors_by_vehicle[vehicle_actor.id] = sensor

    def _on_collision(event, vid=vehicle_actor.id):
        # 不区分对象类型：车辆/静态物/道具都算，发生碰撞就标记
        pending_teleport_vehicle_ids.add(vid)

    sensor.listen(_on_collision)


def spawn_roadblock_at(world: carla.World,
                       map_object: carla.Map,
                       x: float, y: float, z: float, yaw_deg: float) -> carla.Actor:
    """
    在给定坐标放置一个“路障”类静态物体。优先尝试 barrier 类蓝图，不存在则回退到 trafficcone。
    返回生成的 Actor；失败返回 None。
    """
    blueprint_library = world.get_blueprint_library()
    candidate_ids = [
        'static.prop.constructionbarrier',
        'static.prop.trafficbarrier',
        'static.prop.roadbarrier',
        'static.prop.trafficwarning',
        'static.prop.trafficcone01',  # 兜底
    ]
    blueprint = None
    for bp_id in candidate_ids:
        try:
            blueprint = blueprint_library.find(bp_id)
            if blueprint is not None:
                break
        except RuntimeError:
            continue
        except IndexError:
            continue

    if blueprint is None:
        # 最后再兜底任意 static.prop*
        props = blueprint_library.filter('static.prop*')
        if not props:
            return None
        blueprint = props[0]

    # 贴地：用道路 waypoint 的 z 值，略微抬高避免穿插地面
    try:
        ground_wp = map_object.get_waypoint(carla.Location(x, y, z), project_to_road=True, lane_type=carla.LaneType.Any)
        ground_z = ground_wp.transform.location.z if ground_wp is not None else z
    except RuntimeError:
        ground_z = z
    location = carla.Location(x=x, y=y, z=ground_z + 0.20)
    rotation = carla.Rotation(pitch=0.0, yaw=yaw_deg, roll=0.0)
    transform = carla.Transform(location, rotation)

    actor = world.spawn_actor(blueprint, transform)
    # 确保它不参与物理（不被顶走）
    try:
        actor.set_simulate_physics(False)
    except Exception:
        pass
    return actor


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument('--host', metavar='H', default='127.0.0.1',
                                help='IP of the host server (default: 127.0.0.1)')
    argument_parser.add_argument('-p', '--port', metavar='P', default=2000, type=int,
                                help='TCP port to listen to (default: 2000)')
    argument_parser.add_argument('-n', '--number-of-vehicles', metavar='N', default=150, type=int,
                                help='Number of vehicles (default: 150)')
    argument_parser.add_argument('-w', '--number-of-walkers', metavar='W', default=0, type=int,
                                help='Number of walkers (default: 0)')
    argument_parser.add_argument('--safe', action='store_true',
                                help='Avoid spawning vehicles prone to accidents')
    argument_parser.add_argument('--filterv', metavar='PATTERN', default='vehicle.*',
                                help='Filter vehicle model (default: "vehicle.*")')
    argument_parser.add_argument('--generationv', metavar='G', default='All',
                                help='restrict to certain vehicle generation (values: "1","2","All" - default: "All")')
    argument_parser.add_argument('--filterw', metavar='PATTERN', default='walker.pedestrian.*',
                                help='Filter pedestrian type (default: "walker.pedestrian.*")')
    argument_parser.add_argument('--generationw', metavar='G', default='2',
                                help='restrict to certain pedestrian generation (values: "1","2","All" - default: "2")')
    argument_parser.add_argument('--tm-port', metavar='P', default=8000, type=int,
                                help='Port to communicate with TM (default: 8000)')
    argument_parser.add_argument('--asynch', action='store_true',
                                help='Activate asynchronous mode execution')
    argument_parser.add_argument('--hybrid', action='store_true',
                                help='Activate hybrid mode for Traffic Manager')
    argument_parser.add_argument('-s', '--seed', metavar='S', type=int,
                                help='Set random device seed and deterministic mode for Traffic Manager')
    argument_parser.add_argument('--seedw', metavar='S', default=0, type=int,
                                help='Set the seed for pedestrians module')
    argument_parser.add_argument('--car-lights-on', action='store_true', default=False,
                                help='Enable automatic car light management')
    argument_parser.add_argument('--hero', action='store_true', default=False,
                                help='Set one of the vehicles as hero')
    argument_parser.add_argument('--respawn', action='store_true', default=False,
                                help='Automatically respawn dormant vehicles (only in large maps)')
    argument_parser.add_argument('--no-rendering', action='store_true', default=False,
                                help='Activate no rendering mode')
    arguments = argument_parser.parse_args()

    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    vehicles_list = []
    walkers_list = []
    all_actor_ids = []
    home_transforms = {}       # 记录每辆车的出生 Transform（vehicle_id -> carla.Transform）
    teleport_cooldown = {}     # 记录每辆车上次瞬移时间（vehicle_id -> float 时间戳）
    collision_sensors_by_vehicle = {}   # vehicle_id -> sensor actor
    pending_teleport_vehicle_ids = set()
    roadblock_actor = None     # NEW: 路障 actor（用于 finally 中清理）

    client = carla.Client(arguments.host, arguments.port)
    client.set_timeout(10.0)
    synchronous_master = False
    random.seed(arguments.seed if arguments.seed is not None else int(time.time()))

    try:
        world = client.get_world()
        # Load Town04 optimized
        world = client.load_world('Town04_Opt', carla.MapLayer.All)

        # Toggle all buildings off (keeps roads/nav)  取消建筑物渲染
        world.unload_map_layer(carla.MapLayer.All)

        # 获取蓝图库
        blueprint_library = world.get_blueprint_library()
        # 列出所有车辆蓝图 ID
        for bp in blueprint_library.filter('vehicle.*'):
            print(bp.id)

        traffic_manager = client.get_trafficmanager(arguments.tm_port)
        traffic_manager.set_global_distance_to_leading_vehicle(2.5)
        if arguments.respawn:
            traffic_manager.set_respawn_dormant_vehicles(True)
        if arguments.hybrid:
            traffic_manager.set_hybrid_physics_mode(True)
            traffic_manager.set_hybrid_physics_radius(70.0)
        if arguments.seed is not None:
            traffic_manager.set_random_device_seed(arguments.seed)

        traffic_manager.set_osm_mode(True)

        settings = world.get_settings()
        if not arguments.asynch:
            traffic_manager.set_synchronous_mode(True)
            if not settings.synchronous_mode:
                synchronous_master = True
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = 0.05
            else:
                synchronous_master = False
        else:
            print("You are currently in asynchronous mode. If this is a traffic simulation, "
                  "you could experience some issues. If it's not working correctly, switch to synchronous "
                  "mode by using traffic_manager.set_synchronous_mode(True)")

        if arguments.no_rendering:
            settings.no_rendering_mode = True
        world.apply_settings(settings)

        # === NEW: 在指定坐标放置一个“路障” ===
        map_object_for_block = world.get_map()
        roadblock_actor = spawn_roadblock_at(
            world=world,
            map_object=map_object_for_block,
            x=2.47, y=-300.31, z=0.0, yaw_deg=208.65
        )

        blueprints = get_actor_blueprints(world, arguments.filterv, arguments.generationv)
        if not blueprints:
            raise ValueError("Couldn't find any vehicles with the specified filters")
        # 剔除两轮车
        blueprints = filter_out_two_wheelers(blueprints)

        # ===== 手动排除指定蓝图 =====
        excluded_blueprint_ids = {
            'vehicle.ford.ambulance',              # 救护车
            'vehicle.carlamotors.firetruck',       # 消防车
            'vehicle.carlamotors.european_hgv',    # 欧洲重型货车
            'vehicle.mitsubishi.fusorosa',         # 大型客车（可能是Fuso Rosa巴士）
            'vehicle.mercedes.sprinter',           # 大型厢式车/小巴
        }
        blueprints = [bp for bp in blueprints if bp.id not in excluded_blueprint_ids]
        if not blueprints:
            raise ValueError("No vehicle blueprints left after manual exclusion.")

        blueprints_walkers = get_actor_blueprints(world, arguments.filterw, arguments.generationw)
        if not blueprints_walkers:
            raise ValueError("Couldn't find any walkers with the specified filters")

        if arguments.safe:
            blueprints = [x for x in blueprints if x.get_attribute('base_type') == 'car']

        blueprints = sorted(blueprints, key=lambda bp: bp.id)

        # ====== 获取并过滤出生点 ======
        all_spawn_points = world.get_map().get_spawn_points()

        # 仅保留：road_id 在白名单，且一侧车道（示例：lane_id>0；若需严格四车道，可再加 abs(lane_id) in {1,2,3,4}）
        map_object = world.get_map()
        filtered_spawn_points = []

        lane_id_sign = 1   # +1: 仅保留 lane_id>0 的一侧；-1: 仅保留 lane_id<0 的一侧
        keep_abs_lanes = {1, 2, 3, 4}  # 一侧四车道（如需启用把下面注释放开）

        for spawn_point_transform in all_spawn_points:
            waypoint = map_object.get_waypoint(
                spawn_point_transform.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving
            )
            if waypoint is None:
                continue
            # 1) 高速白名单
            if int(waypoint.road_id) not in WHITELIST_ROAD_IDS:
                continue
            # 2) 一侧的方向（根据 lane_id 正负决定保留哪一侧）
            if lane_id_sign == 1 and waypoint.lane_id <= 0:
                continue
            # if lane_id_sign == -1 and waypoint.lane_id >= 0:
            #     continue
            # 3) 只保留该侧的四条车道（需要的话解注释）
            # if abs(waypoint.lane_id) not in keep_abs_lanes:
            #     continue

            filtered_spawn_points.append(spawn_point_transform)

        # 后续逻辑基于过滤后的出生点
        spawn_points = filtered_spawn_points
        number_of_spawn_points = len(spawn_points)
        global RESPAWN_TRANSFORMS
        RESPAWN_TRANSFORMS = list(spawn_points)

        if number_of_spawn_points == 0:
            raise RuntimeError("No spawn points left after filtering by whitelist & lane side.")

        # 打乱/裁剪数量
        if arguments.number_of_vehicles < number_of_spawn_points:
            random.shuffle(spawn_points)
        elif arguments.number_of_vehicles > number_of_spawn_points:
            msg = 'requested %d vehicles, but could only find %d filtered spawn points'
            logging.warning(msg, arguments.number_of_vehicles, number_of_spawn_points)
            arguments.number_of_vehicles = number_of_spawn_points

        # -------------
        # 给过滤后的出生点打标号（红色数字）
        # -------------
        for index, transform in enumerate(spawn_points):
            location = transform.location
            world.debug.draw_string(location, str(index), draw_shadow=True,
                                    color=carla.Color(r=255, g=0, b=0), life_time=1200.0,
                                    persistent_lines=True)
        print('filtered spawn points: %d (whitelist & chosen lane side).' % len(spawn_points))

        # --------------
        # 让所有红绿灯都变成绿灯
        # --------------
        traffic_lights = world.get_actors().filter('traffic_light*')
        for traffic_light in traffic_lights:
            traffic_light.set_state(carla.TrafficLightState.Green)

        # --------------
        # Spawn vehicles
        # --------------
        command_batch = []
        planned_transforms = []   # 记录与 batch 一一对应的 transform
        hero_flag = arguments.hero
        for index, transform in enumerate(spawn_points):
            if index >= arguments.number_of_vehicles:
                break
            vehicle_blueprint = random.choice(blueprints)
            if vehicle_blueprint.has_attribute('color'):
                color = random.choice(vehicle_blueprint.get_attribute('color').recommended_values)
                vehicle_blueprint.set_attribute('color', color)
            if vehicle_blueprint.has_attribute('driver_id'):
                driver_id = random.choice(vehicle_blueprint.get_attribute('driver_id').recommended_values)
                vehicle_blueprint.set_attribute('driver_id', driver_id)
            if hero_flag:
                vehicle_blueprint.set_attribute('role_name', 'hero')
                hero_flag = False
            else:
                vehicle_blueprint.set_attribute('role_name', 'autopilot')

            planned_transforms.append(transform)
            command_batch.append(
                carla.command.SpawnActor(vehicle_blueprint, transform).then(
                    carla.command.SetAutopilot(carla.command.FutureActor, True, traffic_manager.get_port())
                )
            )

        responses = client.apply_batch_sync(command_batch, synchronous_master)
        for index_response, response in enumerate(responses):
            if response.error:
                logging.error(response.error)
            else:
                vehicle_id = response.actor_id
                vehicles_list.append(vehicle_id)
                home_transforms[vehicle_id] = planned_transforms[index_response]   # 记住出生点
                teleport_cooldown[vehicle_id] = 0.0

        # Set automatic vehicle lights update if specified
        if arguments.car_lights_on:
            all_vehicle_actors = world.get_actors(vehicles_list)
            for actor in all_vehicle_actors:
                traffic_manager.update_vehicle_lights(actor, True)

        # 忽略交通灯和路牌，并引导为直行；关闭随机变道
        for vehicle_actor in world.get_actors(vehicles_list):
            traffic_manager.ignore_lights_percentage(vehicle_actor, 100)
            traffic_manager.ignore_signs_percentage(vehicle_actor, 100)
            traffic_manager.set_route(vehicle_actor, ["Straight"] * 100, empty_buffer=True)

            traffic_manager.keep_right_rule_percentage(vehicle_actor, 0)
            traffic_manager.random_left_lanechange_percentage(vehicle_actor, 0)
            traffic_manager.random_right_lanechange_percentage(vehicle_actor, 0)

        # ====== 为每辆车挂载碰撞传感器（新增） ======
        for vehicle_id in vehicles_list:
            vehicle_actor = world.get_actor(vehicle_id)
            if vehicle_actor is None:
                continue
            attach_collision_sensor(world, vehicle_actor, collision_sensors_by_vehicle, pending_teleport_vehicle_ids)

        # -------------
        # Spawn Walkers（如不需要可保持为0）
        # -------------
        percentage_pedestrians_running = 0.0
        percentage_pedestrians_crossing = 0.0
        if arguments.seedw:
            world.set_pedestrians_seed(arguments.seedw)
            random.seed(arguments.seedw)

        spawn_points_walker = []
        for i in range(arguments.number_of_walkers):
            spawn_point_transform = carla.Transform()
            random_location = world.get_random_location_from_navigation()
            if (random_location is not None):
                spawn_point_transform.location = random_location
                spawn_points_walker.append(spawn_point_transform)

        command_batch = []
        walker_speed = []
        for walker_spawn_point in spawn_points_walker:
            walker_blueprint = random.choice(blueprints_walkers)
            if walker_blueprint.has_attribute('is_invincible'):
                walker_blueprint.set_attribute('is_invincible', 'false')
            if walker_blueprint.has_attribute('speed'):
                if (random.random() > percentage_pedestrians_running):
                    walker_speed.append(walker_blueprint.get_attribute('speed').recommended_values[1])
                else:
                    walker_speed.append(walker_blueprint.get_attribute('speed').recommended_values[2])
            else:
                print("Walker has no speed")
                walker_speed.append(0.0)
            command_batch.append(carla.command.SpawnActor(walker_blueprint, walker_spawn_point))

        results = client.apply_batch_sync(command_batch, True)
        walker_speed2 = []
        for i in range(len(results)):
            if results[i].error:
                logging.error(results[i].error)
            else:
                walkers_list.append({"id": results[i].actor_id})
                walker_speed2.append(walker_speed[i])
        walker_speed = walker_speed2

        command_batch = []
        walker_controller_blueprint = world.get_blueprint_library().find('controller.ai.walker')
        for i in range(len(walkers_list)):
            command_batch.append(carla.command.SpawnActor(walker_controller_blueprint, carla.Transform(), walkers_list[i]["id"]))
        results = client.apply_batch_sync(command_batch, True)
        for i in range(len(results)):
            if results[i].error:
                logging.error(results[i].error)
            else:
                walkers_list[i]["con"] = results[i].actor_id

        for i in range(len(walkers_list)):
            all_actor_ids.append(walkers_list[i]["con"])
            all_actor_ids.append(walkers_list[i]["id"])
        all_actors_list = world.get_actors(all_actor_ids)

        if arguments.asynch or not synchronous_master:
            world.wait_for_tick()
        else:
            world.tick()

        world.set_pedestrians_cross_factor(percentage_pedestrians_crossing)
        for i in range(0, len(all_actor_ids), 2):
            all_actors_list[i].start()
            all_actors_list[i].go_to_location(world.get_random_location_from_navigation())
            all_actors_list[i].set_max_speed(float(walker_speed[int(i/2)]))

        print('spawned %d vehicles and %d walkers, press Ctrl+C to exit.' %
              (len(vehicles_list), len(walkers_list)))

        traffic_manager.global_percentage_speed_difference(50.0)

        # 预先获取 map 引用
        map_object = world.get_map()

        # ======================
        # 主循环（离开白名单 / 发生碰撞 -> 回家）
        # ======================
        while True:
            if not arguments.asynch and synchronous_master:
                world.tick()
            else:
                world.wait_for_tick()

            # 1) 离开白名单 -> 回家
            for vehicle_actor in world.get_actors(vehicles_list):
                waypoint = map_object.get_waypoint(
                    vehicle_actor.get_location(),
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving
                )
                if waypoint is None:
                    continue

                if int(waypoint.road_id) not in WHITELIST_ROAD_IDS:
                    current_time = time.time()
                    last_time = teleport_cooldown.get(vehicle_actor.id, 0.0)
                    if (current_time - last_time) > 2.0:
                        ok = teleport_vehicle_to_home(
                            client=client,
                            world=world,
                            traffic_manager=traffic_manager,
                            map_object=map_object,
                            home_transforms=home_transforms,
                            vehicle_actor=vehicle_actor,
                            use_lane_heading=True
                        )
                        teleport_cooldown[vehicle_actor.id] = current_time if ok else last_time

            # 2) 碰撞 -> 回家（由传感器回调填充的 pending_teleport_vehicle_ids）
            if pending_teleport_vehicle_ids:
                # 拷贝并清空集合，防止在处理期间又写入
                to_process = list(pending_teleport_vehicle_ids)
                pending_teleport_vehicle_ids.clear()
                for vehicle_id in to_process:
                    vehicle_actor = world.get_actor(vehicle_id)
                    if vehicle_actor is None:
                        continue
                    current_time = time.time()
                    last_time = teleport_cooldown.get(vehicle_id, 0.0)
                    if (current_time - last_time) > 2.0:
                        ok = teleport_vehicle_to_home(
                            client=client,
                            world=world,
                            traffic_manager=traffic_manager,
                            map_object=map_object,
                            home_transforms=home_transforms,
                            vehicle_actor=vehicle_actor,
                            use_lane_heading=True
                        )
                        teleport_cooldown[vehicle_id] = current_time if ok else last_time

    finally:
        # 关闭并销毁碰撞传感器
        for sensor in list(collision_sensors_by_vehicle.values()):
            try:
                sensor.stop()
            except Exception:
                pass
            try:
                sensor.destroy()
            except Exception:
                pass

        # NEW: 清理路障 actor
        if roadblock_actor is not None:
            try:
                roadblock_actor.destroy()
            except Exception:
                pass

        if not arguments.asynch and synchronous_master:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.no_rendering_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)

        print('\ndestroying %d vehicles' % len(vehicles_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in vehicles_list])

        for i in range(0, len(all_actor_ids), 2):
            all_actors_list[i].stop()

        print('\ndestroying %d walkers' % len(walkers_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in all_actor_ids])

        time.sleep(0.5)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('\ndone.')
