# reward/highway_reward.py
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
import carla

def _yaw_rad(rot: carla.Rotation) -> float:
    return np.deg2rad(rot.yaw)

def _ego_speed_ms(ego: carla.Actor) -> float:
    v = ego.get_velocity()
    return float(np.hypot(v.x, v.y))

def _lane_center_features(world: carla.World, ego: carla.Actor):
    m = world.get_map()
    tf = ego.get_transform()
    wp = m.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    right_vec = tf.get_right_vector()
    delta = tf.location - wp.transform.location
    lane_off = delta.x * right_vec.x + delta.y * right_vec.y + delta.z * right_vec.z
    yaw_wp = _yaw_rad(wp.transform.rotation)
    yaw_ego = _yaw_rad(tf.rotation)
    yaw_err = float(np.arctan2(np.sin(yaw_ego - yaw_wp), np.cos(yaw_ego - yaw_wp)))
    return float(lane_off), yaw_err, wp

def _nearest_same_lane(world: carla.World, ego: carla.Actor, ego_wp: carla.Waypoint):
    ego_loc = ego.get_location()
    ego_v = ego.get_velocity()
    ego_speed = float(np.hypot(ego_v.x, ego_v.y))
    fwd = ego_wp.transform.get_forward_vector()

    min_front = 1e9; min_rear = 1e9
    rv_front = 0.0; rv_rear = 0.0

    for v in world.get_actors().filter("vehicle.*"):
        if v.id == ego.id:
            continue
        v_wp = world.get_map().get_waypoint(v.get_location(), project_to_road=True,
                                            lane_type=carla.LaneType.Driving)
        if v_wp.road_id != ego_wp.road_id or v_wp.lane_id != ego_wp.lane_id:
            continue
        delta = v.get_location() - ego_loc
        longi = delta.x * fwd.x + delta.y * fwd.y + delta.z * fwd.z
        dist_xy = float(np.hypot(delta.x, delta.y))
        vv = v.get_velocity()
        v_speed = float(np.hypot(vv.x, vv.y))
        rel_v = v_speed - ego_speed
        if longi > 0:
            if dist_xy < min_front:
                min_front = dist_xy; rv_front = rel_v
        else:
            if dist_xy < min_rear:
                min_rear = dist_xy; rv_rear = rel_v

    if min_front == 1e9: min_front = 120.0
    if min_rear == 1e9: min_rear = 120.0
    return float(min_front), float(rv_front), float(min_rear), float(rv_rear)

def _overtake_heuristic(ego: carla.Actor, d_front_now: float) -> bool:
    last = getattr(ego, "_last_front_dist", None)
    overtake = False
    if last is not None and last <= 10.0 and d_front_now >= 15.0:
        overtake = True
    setattr(ego, "_last_front_dist", d_front_now)
    return overtake

def _sensor_flags(ego: carla.Actor):
    return dict(
        collision=bool(getattr(ego, "collision_flag", False)),
        lane_invasion=bool(getattr(ego, "lane_invasion_flag", False)),
    )

def compute_reward(ego: carla.Actor, world: carla.World, obs, cfg: Dict):
    defaults = dict(
        target_speed=30.0,
        front_sat=80.0,
        rear_danger_dist=8.0,
        w_speed=1.0,
        w_centering=-0.05,
        w_yaw=-0.05,
        w_front_dist=0.02,
        w_rear_safe=-0.01,
        w_time=-0.001,
        overtake_bonus=1.0,
        lane_invasion_pen=-2.0,
        collision_pen=-20.0,
    )
    rcfg = {**defaults, **cfg.get("reward", {})}

    speed = _ego_speed_ms(ego)
    lane_off, yaw_err, wp = _lane_center_features(world, ego)
    d_front, rv_front, d_rear, rv_rear = _nearest_same_lane(world, ego, wp)
    flags = _sensor_flags(ego)
    is_overtake = _overtake_heuristic(ego, d_front)

    r_speed = np.clip(speed / max(rcfg["target_speed"], 1e-6), 0.0, 1.2)
    r_center = -abs(lane_off)
    r_yaw = -abs(yaw_err)
    r_front = min(d_front / rcfg["front_sat"], 1.0)
    r_rear = -1.0 if (d_rear <= rcfg["rear_danger_dist"] and rv_rear > 0.0) else 0.0
    bonus_overtake = rcfg["overtake_bonus"] if is_overtake else 0.0
    penal_inv = rcfg["lane_invasion_pen"] if flags["lane_invasion"] else 0.0
    penal_crash = rcfg["collision_pen"] if flags["collision"] else 0.0
    penal_time = rcfg["w_time"]

    reward = 0.0
    reward += rcfg["w_speed"]      * r_speed
    reward += rcfg["w_centering"]  * abs(r_center)
    reward += rcfg["w_yaw"]        * abs(r_yaw)
    reward += rcfg["w_front_dist"] * r_front
    reward += rcfg["w_rear_safe"]  * (1.0 if r_rear < 0.0 else 0.0)
    reward += bonus_overtake + penal_inv + penal_crash + penal_time

    info = dict(
        speed_ms=float(speed),
        lane_offset=float(lane_off),
        yaw_error=float(yaw_err),
        d_front=float(d_front),
        rel_v_front=float(rv_front),
        d_rear=float(d_rear),
        rel_v_rear=float(rv_rear),
        overtake=bool(is_overtake),
        lane_invasion=bool(flags["lane_invasion"]),
        collision=bool(flags["collision"]),
        terms=dict(
            r_speed=float(r_speed),
            r_center=float(r_center),
            r_yaw=float(r_yaw),
            r_front=float(r_front),
            rear_penalty=float(r_rear),
            overtake_bonus=float(bonus_overtake),
            penal_inv=float(penal_inv),
            penal_crash=float(penal_crash),
            penal_time=float(penal_time),
        )
    )
    return float(reward), info
