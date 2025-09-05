#!/usr/bin/env python

# Copyright (c) 2021 Computer Vision Center (CVC)
# MIT License

"""Example script to generate traffic in the simulation (filtered to highway whitelist & lane_id==1)."""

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
from carla import VehicleLightState as vls

import argparse
import logging
from numpy import random

# ====== 高速白名单（仅使用这些 road_id 且 lane_id == 1 的出生点） ======
WHITELIST_ROAD_IDS = {
    266, 42, 50, 1174, 49, 902, 48, 775, 47, 1073, 46, 144, 45, 6, 41,
    1400, 1442, 1432, 1421, 1412, 40, 1185, 39, 1092, 38, 1601, 37, 761, 36, 862, 35, 43
}


def get_actor_blueprints(world, filter, generation):
    bps = world.get_blueprint_library().filter(filter)

    if generation.lower() == "all":
        return bps

    # If the filter returns only one bp, we assume that this one needed
    # and therefore, we ignore the generation
    if len(bps) == 1:
        return bps

    try:
        int_generation = int(generation)
        if int_generation in [1, 2, 3]:
            bps = [x for x in bps if int(x.get_attribute('generation')) == int_generation]
            return bps
        else:
            print("   Warning! Actor Generation is not valid. No actor will be spawned.")
            return []
    except:
        print("   Warning! Actor Generation is not valid. No actor will be spawned.")
        return []


def main():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument('--host', metavar='H', default='127.0.0.1',
                           help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument('-p', '--port', metavar='P', default=2000, type=int,
                           help='TCP port to listen to (default: 2000)')
    argparser.add_argument('-n', '--number-of-vehicles', metavar='N', default=150, type=int,
                           help='Number of vehicles (default: 150)')
    argparser.add_argument('-w', '--number-of-walkers', metavar='W', default=0, type=int,
                           help='Number of walkers (default: 0)')
    argparser.add_argument('--safe', action='store_true',
                           help='Avoid spawning vehicles prone to accidents')
    argparser.add_argument('--filterv', metavar='PATTERN', default='vehicle.*',
                           help='Filter vehicle model (default: "vehicle.*")')
    argparser.add_argument('--generationv', metavar='G', default='All',
                           help='restrict to certain vehicle generation (values: "1","2","All" - default: "All")')
    argparser.add_argument('--filterw', metavar='PATTERN', default='walker.pedestrian.*',
                           help='Filter pedestrian type (default: "walker.pedestrian.*")')
    argparser.add_argument('--generationw', metavar='G', default='2',
                           help='restrict to certain pedestrian generation (values: "1","2","All" - default: "2")')
    argparser.add_argument('--tm-port', metavar='P', default=8000, type=int,
                           help='Port to communicate with TM (default: 8000)')
    argparser.add_argument('--asynch', action='store_true',
                           help='Activate asynchronous mode execution')
    argparser.add_argument('--hybrid', action='store_true',
                           help='Activate hybrid mode for Traffic Manager')
    argparser.add_argument('-s', '--seed', metavar='S', type=int,
                           help='Set random device seed and deterministic mode for Traffic Manager')
    argparser.add_argument('--seedw', metavar='S', default=0, type=int,
                           help='Set the seed for pedestrians module')
    argparser.add_argument('--car-lights-on', action='store_true', default=False,
                           help='Enable automatic car light management')
    argparser.add_argument('--hero', action='store_true', default=False,
                           help='Set one of the vehicles as hero')
    argparser.add_argument('--respawn', action='store_true', default=False,
                           help='Automatically respawn dormant vehicles (only in large maps)')
    argparser.add_argument('--no-rendering', action='store_true', default=False,
                           help='Activate no rendering mode')
    args = argparser.parse_args()

    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    vehicles_list = []
    walkers_list = []
    all_id = []
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    synchronous_master = False
    random.seed(args.seed if args.seed is not None else int(time.time()))

    try:
        world = client.get_world()
        # Load Town04 optimized
        world = client.load_world('Town04_Opt', carla.MapLayer.All)

        # Toggle all buildings off (keeps roads/nav)  取消建筑物渲染
        world.unload_map_layer(carla.MapLayer.All)

        traffic_manager = client.get_trafficmanager(args.tm_port)
        traffic_manager.set_global_distance_to_leading_vehicle(2.5)
        if args.respawn:
            traffic_manager.set_respawn_dormant_vehicles(True)
        if args.hybrid:
            traffic_manager.set_hybrid_physics_mode(True)
            traffic_manager.set_hybrid_physics_radius(70.0)
        if args.seed is not None:
            traffic_manager.set_random_device_seed(args.seed)

        traffic_manager.set_osm_mode(True)

        settings = world.get_settings()
        if not args.asynch:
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

        if args.no_rendering:
            settings.no_rendering_mode = True
        world.apply_settings(settings)

        blueprints = get_actor_blueprints(world, args.filterv, args.generationv)
        if not blueprints:
            raise ValueError("Couldn't find any vehicles with the specified filters")
        blueprintsWalkers = get_actor_blueprints(world, args.filterw, args.generationw)
        if not blueprintsWalkers:
            raise ValueError("Couldn't find any walkers with the specified filters")

        if args.safe:
            blueprints = [x for x in blueprints if x.get_attribute('base_type') == 'car']

        blueprints = sorted(blueprints, key=lambda bp: bp.id)

        # ====== 获取并过滤出生点 ======
        all_spawn_points = world.get_map().get_spawn_points()

        # 仅保留：road_id 在白名单，且同侧四车道（按 lane_id 符号与绝对值筛选）
        m = world.get_map()
        filtered_spawn_points = []

        lane_id_sign = 1   # +1: 仅保留 lane_id>0 的一侧；-1: 仅保留 lane_id<0 的一侧
        keep_abs_lanes = {1, 2, 3, 4}  # 一侧四车道

        for sp in all_spawn_points:
            wp = m.get_waypoint(
                sp.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving
            )
            if wp is None:
                continue
            # 1) 高速白名单
            if int(wp.road_id) not in WHITELIST_ROAD_IDS:
                continue
            # 2) 一侧的方向（根据 lane_id 正负决定保留哪一侧）
            if lane_id_sign ==  1 and wp.lane_id <= 0:
                continue
            # if lane_id_sign == -1 and wp.lane_id >= 0:
            #     continue
            # # 3) 只保留该侧的四条车道
            # if abs(wp.lane_id) not in keep_abs_lanes:
            #     continue

            filtered_spawn_points.append(sp)

        # 后续逻辑基于过滤后的出生点
        spawn_points = filtered_spawn_points
        number_of_spawn_points = len(spawn_points)

        if number_of_spawn_points == 0:
            raise RuntimeError("No spawn points left after filtering by whitelist & lane_id==1.")

        # 打乱/裁剪数量
        if args.number_of_vehicles < number_of_spawn_points:
            random.shuffle(spawn_points)
        elif args.number_of_vehicles > number_of_spawn_points:
            msg = 'requested %d vehicles, but could only find %d filtered spawn points'
            logging.warning(msg, args.number_of_vehicles, number_of_spawn_points)
            args.number_of_vehicles = number_of_spawn_points

        # -------------
        # 给过滤后的出生点打标号（红色数字）
        # -------------
        for n, transform in enumerate(spawn_points):
            loc = transform.location
            world.debug.draw_string(loc, str(n), draw_shadow=True,
                                    color=carla.Color(r=255, g=0, b=0), life_time=1200.0,
                                    persistent_lines=True)
        print('filtered spawn points: %d (whitelist & lane_id==1).' % len(spawn_points))

        # --------------
        # 让所有红绿灯都变成绿灯
        # --------------
        traffic_lights = world.get_actors().filter('traffic_light*')
        for tl in traffic_lights:
            tl.set_state(carla.TrafficLightState.Green)

        # --------------
        # Spawn vehicles
        # --------------
        batch = []
        hero = args.hero
        for n, transform in enumerate(spawn_points):
            if n >= args.number_of_vehicles:
                break
            blueprint = random.choice(blueprints)
            if blueprint.has_attribute('color'):
                color = random.choice(blueprint.get_attribute('color').recommended_values)
                blueprint.set_attribute('color', color)
            if blueprint.has_attribute('driver_id'):
                driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                blueprint.set_attribute('driver_id', driver_id)
            if hero:
                blueprint.set_attribute('role_name', 'hero')
                hero = False
            else:
                blueprint.set_attribute('role_name', 'autopilot')

            # spawn the cars and set their autopilot and light state all together
            batch.append(carla.command.SpawnActor(blueprint, transform)
                         .then(carla.command.SetAutopilot(carla.command.FutureActor, True, traffic_manager.get_port())))

        for response in client.apply_batch_sync(batch, synchronous_master):
            if response.error:
                logging.error(response.error)
            else:
                vehicles_list.append(response.actor_id)

        # Set automatic vehicle lights update if specified
        if args.car_lights_on:
            all_vehicle_actors = world.get_actors(vehicles_list)
            for actor in all_vehicle_actors:
                traffic_manager.update_vehicle_lights(actor, True)

        # 忽略交通灯和路牌，并引导为直行+随机变道（可按需调整）
        for actor in world.get_actors(vehicles_list):
            traffic_manager.ignore_lights_percentage(actor, 100)
            traffic_manager.ignore_signs_percentage(actor, 100)
            traffic_manager.set_route(actor, ["Straight"] * 100, empty_buffer=True)
            traffic_manager.keep_right_rule_percentage(actor, 0)
            traffic_manager.random_left_lanechange_percentage(actor, 30)
            traffic_manager.random_right_lanechange_percentage(actor, 30)

        # -------------
        # Spawn Walkers（如不需要可保持为0）
        # -------------
        percentagePedestriansRunning = 0.0
        percentagePedestriansCrossing = 0.0
        if args.seedw:
            world.set_pedestrians_seed(args.seedw)
            random.seed(args.seedw)

        spawn_points_walker = []
        for i in range(args.number_of_walkers):
            spawn_point = carla.Transform()
            loc = world.get_random_location_from_navigation()
            if (loc is not None):
                spawn_point.location = loc
                spawn_points_walker.append(spawn_point)

        batch = []
        walker_speed = []
        for spw in spawn_points_walker:
            walker_bp = random.choice(blueprintsWalkers)
            if walker_bp.has_attribute('is_invincible'):
                walker_bp.set_attribute('is_invincible', 'false')
            if walker_bp.has_attribute('speed'):
                if (random.random() > percentagePedestriansRunning):
                    walker_speed.append(walker_bp.get_attribute('speed').recommended_values[1])
                else:
                    walker_speed.append(walker_bp.get_attribute('speed').recommended_values[2])
            else:
                print("Walker has no speed")
                walker_speed.append(0.0)
            batch.append(carla.command.SpawnActor(walker_bp, spw))
        results = client.apply_batch_sync(batch, True)
        walker_speed2 = []
        for i in range(len(results)):
            if results[i].error:
                logging.error(results[i].error)
            else:
                walkers_list.append({"id": results[i].actor_id})
                walker_speed2.append(walker_speed[i])
        walker_speed = walker_speed2

        batch = []
        walker_controller_bp = world.get_blueprint_library().find('controller.ai.walker')
        for i in range(len(walkers_list)):
            batch.append(carla.command.SpawnActor(walker_controller_bp, carla.Transform(), walkers_list[i]["id"]))
        results = client.apply_batch_sync(batch, True)
        for i in range(len(results)):
            if results[i].error:
                logging.error(results[i].error)
            else:
                walkers_list[i]["con"] = results[i].actor_id

        for i in range(len(walkers_list)):
            all_id.append(walkers_list[i]["con"])
            all_id.append(walkers_list[i]["id"])
        all_actors = world.get_actors(all_id)

        if args.asynch or not synchronous_master:
            world.wait_for_tick()
        else:
            world.tick()

        world.set_pedestrians_cross_factor(percentagePedestriansCrossing)
        for i in range(0, len(all_id), 2):
            all_actors[i].start()
            all_actors[i].go_to_location(world.get_random_location_from_navigation())
            all_actors[i].set_max_speed(float(walker_speed[int(i/2)]))

        print('spawned %d vehicles and %d walkers, press Ctrl+C to exit.' %
              (len(vehicles_list), len(walkers_list)))

        traffic_manager.global_percentage_speed_difference(50.0)

        while True:
            if not args.asynch and synchronous_master:
                world.tick()
            else:
                world.wait_for_tick()
            # 可选：在循环中检查车辆当前 waypoint 信息
            # for vehicle in world.get_actors(vehicles_list):
            #     waypoint = world.get_map().get_waypoint(
            #         vehicle.get_location(),
            #         project_to_road=True,
            #         lane_type=(carla.LaneType.Driving | carla.LaneType.Shoulder | carla.LaneType.Sidewalk)
            #     )
            #     pass

    finally:
        if not args.asynch and synchronous_master:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.no_rendering_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)

        print('\ndestroying %d vehicles' % len(vehicles_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in vehicles_list])

        for i in range(0, len(all_id), 2):
            all_actors[i].stop()

        print('\ndestroying %d walkers' % len(walkers_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in all_id])

        time.sleep(0.5)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('\ndone.')
