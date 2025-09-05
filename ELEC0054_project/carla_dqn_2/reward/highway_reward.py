# reward/highway_reward.py
from __future__ import annotations
from typing import Dict
import numpy as np
import carla

# ============ 小工具 ============
def _yaw_rad(rot: carla.Rotation) -> float:
    return np.deg2rad(rot.yaw)

def _ego_speed_ms(ego: carla.Actor) -> float:
    v = ego.get_velocity()
    return float(np.hypot(v.x, v.y))  # 水平速度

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
    return float(lane_off), float(yaw_err), wp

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
    if min_rear  == 1e9: min_rear  = 120.0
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
        lane_invasion=bool(getattr(ego, "lane_invasion_flag", False)),  # 仅实线置位（参见 sensors.py）
    )

# ============ 奖励 ============
def compute_reward(ego: carla.Actor, world: carla.World, obs, cfg: Dict):
    """
    目标：不干等 → 尽快起步、保持一定速度、沿道中心、必要时超车；严惩碰撞与压实线。
    关键项：
      - 线性速度奖励：v∈[v_min,v_max] → 线性 0~1；区间外给轻惩；低速阈值以下额外惩罚，促起步
      - 居中与方向对齐（高斯×cos）
      - 前车安全距离线性惩罚（可微弱，以 TM 为主）
      - 超车奖励、小额“趋左”偏好（在右侧通行的正向多车道里，lane_id 越大越靠左）
      - 大额碰撞/压实线惩罚、轻微时间项
    """
    # ---- 默认参数（可在 config.reward 覆盖）----
    defaults = dict(
        # 速度区间（鼓励先达到 0~40km/h）
        v_min_kmh=0.0,
        v_max_kmh=40.0,
        w_speed_linear=3.0,
        w_speed_out_of_range=-0.05,

        # 低速惩罚：v < v_low_kmh 时按 (1 - v/v_low) 线性惩罚
        v_low_kmh=5.0,
        w_low_speed=-0.2,

        # 居中对齐
        sigma_center=0.35,   # 偏移高斯尺度（米）
        w_center=0.6,
        w_yaw_align=0.4,

        # 前/后安全（简单塑形，主逻辑由 TM 处理）
        front_safe_dist_m=12.0,
        w_front_close=-0.08,   # d_front<safe → 线性惩罚
        rear_danger_dist=8.0,
        w_rear_safe=-0.015,    # 保留后车危险时的小惩罚（用不到也行）

        # 事件/偏好
        overtake_bonus=0.5,
        lane_invasion_pen=-8.0,
        collision_pen=-80.0,
        w_time=-0.0005,

        # 靠左微奖励（正向多车道里 lane_id 越大越靠左）
        w_left_lane_pref=0.08,
        lane_id_pref_max=4,    # 以 lane_id=1..4 归一（>=4 视作 1.0）
    )
    rcfg = {**defaults, **(cfg.get("reward", {}) or {})}

    # ---- 状态 ----
    speed_ms = _ego_speed_ms(ego)
    speed_kmh = speed_ms * 3.6
    lane_off, yaw_err, wp = _lane_center_features(world, ego)
    d_front, rv_front, d_rear, rv_rear = _nearest_same_lane(world, ego, wp)
    flags = _sensor_flags(ego)
    is_overtake = _overtake_heuristic(ego, d_front)

    # ---- 速度线性奖励 ----
    vmin = float(rcfg["v_min_kmh"]); vmax = float(rcfg["v_max_kmh"])
    if vmax <= vmin + 1e-6:
        vmax = vmin + 1.0
    if speed_kmh < vmin or speed_kmh > vmax:
        r_speed_linear = 0.0
        r_speed_out = 1.0
    else:
        r_speed_linear = (speed_kmh - vmin) / (vmax - vmin)
        r_speed_out = 0.0
    # 低速惩罚
    v_low = float(rcfg["v_low_kmh"])
    r_low_speed = 0.0
    if speed_kmh < v_low:
        r_low_speed = 1.0 - (speed_kmh / max(v_low, 1e-3))

    # ---- 居中与对齐 ----
    sigma = max(1e-6, float(rcfg["sigma_center"]))
    r_center_gauss = float(np.exp(- (abs(lane_off) / sigma) ** 2))
    r_yaw_align = float((np.cos(yaw_err) + 1.0) * 0.5)
    r_center = r_center_gauss * r_yaw_align

    # ---- 前后安全（线性塑形）----
    safe_m = float(rcfg["front_safe_dist_m"])
    r_front_close = 0.0
    if d_front < safe_m:
        r_front_close = 1.0 - (d_front / safe_m)  # 0..1
    rear_danger = (d_rear <= float(rcfg["rear_danger_dist"]) and rv_rear > 0.0)

    # ---- 偏好靠左（lane_id 越大越靠左；Town04 正向为 lane_id>0）----
    lid = float(getattr(wp, "lane_id", 1.0))
    lid_norm = max(0.0, (6.0-lid)/3.0)

    # ---- 事件项 ----
    bonus_overtake = float(rcfg["overtake_bonus"]) if is_overtake else 0.0
    penal_inv = float(rcfg["lane_invasion_pen"]) if flags["lane_invasion"] else 0.0
    penal_crash = float(rcfg["collision_pen"]) if flags["collision"] else 0.0
    penal_time = float(rcfg["w_time"])

    # ---- 合成 ----
    reward = 0.0
    reward += rcfg["w_speed_linear"]        * r_speed_linear
    reward += rcfg["w_speed_out_of_range"]  * r_speed_out
    reward += rcfg["w_low_speed"]           * r_low_speed

    reward += rcfg["w_center"]              * r_center
    reward += rcfg["w_yaw_align"]           * r_yaw_align

    reward += rcfg["w_front_close"]         * r_front_close
    reward += rcfg["w_rear_safe"]           * (1.0 if rear_danger else 0.0)

    reward += rcfg["w_left_lane_pref"]      * lid_norm

    reward += bonus_overtake + penal_inv + penal_crash + penal_time

    # ---- 诊断 ----
    info = dict(
        speed_ms=float(speed_ms),
        speed_kmh=float(speed_kmh),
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
            r_speed_linear=float(r_speed_linear),
            r_speed_out_of_range=float(r_speed_out),
            r_low_speed=float(r_low_speed),
            r_center_gauss=float(r_center_gauss),
            r_yaw_align=float(r_yaw_align),
            r_center=float(r_center),
            r_front_close=float(r_front_close),
            rear_danger=float(1.0 if rear_danger else 0.0),
            overtake_bonus=float(bonus_overtake),
            penal_inv=float(penal_inv),
            penal_crash=float(penal_crash),
            penal_time=float(penal_time),
            left_lane_pref=float(lid_norm),
        )
    )
    return float(reward), info
