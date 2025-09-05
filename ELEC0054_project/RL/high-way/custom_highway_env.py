"""
custom_highway_env.py  (linear-weighted reward, no safety factor)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from __future__ import annotations
import numpy as np

from highway_env import utils
from highway_env.envs.highway_env import HighwayEnv
from highway_env.envs.common.action import Action
from highway_env.vehicle.kinematics import Vehicle


class CustomHighwayEnv(HighwayEnv):
    """Highway environment with linear-weighted reward (no safety factor)."""

    # ───────────────────────────────────────────────────────────── #
    # 1. 默认配置：增加各奖励/惩罚项权重                            #
    # ───────────────────────────────────────────────────────────── #
    @classmethod
    def default_config(cls) -> dict:
        cfg = super().default_config()
        cfg.update(
            {
                # 速度映射区间
                "reward_speed_range": [15, 30],    # m/s
                # 风险阈值
                "target_ttc": 3.0,                 # s
                "safe_distance": 10.0,             # m
                # 线性权重
                "w_collision": -5.0,
                "w_risk":      -0.2,               # 前+侧风险惩罚  was -1.0
                "w_speed":      1.0,               # 速度奖励     was 1.0
                "w_overtake":   1.0,               # 超车奖励     was 0.5
                "w_right_lane": 0.05,
                "low_speed_penalty": -0.1,      
                # 其他
                "normalize_reward": False,
                "lanes_count": 4,
            }
        )
        return cfg

    # ───────────────────────────────────────────────────────────── #
    # 2. 逐车奖励计算                                               #
    # ───────────────────────────────────────────────────────────── #
    def _agent_rewards(self, action: Action, vehicle: Vehicle) -> dict[str, float]:
        cfg = self.config

        # # === 调试：输出本帧环境车辆速度上下限 ===
        # live_speeds = [v.speed for v in self.road.vehicles if not v.crashed]
        # env_fastest = max(live_speeds) if live_speeds else 0.0
        # env_slowest = min(live_speeds) if live_speeds else 0.0
        # print(f"[DEBUG] fastest={env_fastest:.1f} m/s, slowest={env_slowest:.1f} m/s")

        # -------- 前向风险 (TTC) -------- #
        v_front, d_front = self._get_nearest_front(vehicle)
        rel_v = vehicle.speed - (v_front.speed if v_front else 0.0)
        ttc = d_front / rel_v if rel_v > 1e-3 else np.inf
        risk_front = float(np.exp(-ttc / cfg["target_ttc"]))

        # -------- 侧向风险 (纵向重叠 + 横距) -------- #
        risk_side = 0.0
        for v in self.road.vehicles:
            if v is vehicle or v.crashed or v.lane_index == vehicle.lane_index:
                continue
            if abs(v.position[0] - vehicle.position[0]) < vehicle.LENGTH:
                lat_gap = abs(v.position[1] - vehicle.position[1])
                risk_side = max(
                    risk_side,
                    np.clip(1.0 - lat_gap / cfg["safe_distance"], 0.0, 1.0),
                )

        # risk_total = max(risk_front, risk_side)  # 取前向风险和侧向风险的最大值
        risk_total = risk_front   # 仅使用前向风险

        # # -------- 速度奖励 -------- #
        # env_fastest = max([v.speed for v in self.road.vehicles if not v.crashed] or [0])
        # v_min = max(cfg["reward_speed_range"][0], env_fastest)
        # v_max = cfg["reward_speed_range"][1]
        # fwd_speed = vehicle.speed * np.cos(vehicle.heading)
        # speed_reward = np.clip(utils.lmap(fwd_speed, [v_min, v_max], [0.0, 1.0]), 0, 1)

        # low_speed_penalty = cfg["low_speed_penalty"] if fwd_speed < 0.9*v_min - 1e-3 else 0.0

        # -------- 速度奖励 (改进版) -------- #
        live = [v.speed for v in self.road.vehicles if not v.crashed]
        p30  = np.percentile(live, 30) if live else 0.0
        p90  = np.percentile(live, 90) if live else 0.0

        v_min = max(p30, cfg["reward_speed_range"][0])  # 不低于15
        v_max = min(p90 + 2, cfg["reward_speed_range"][1])  # 最多 30 m/s

        fwd_speed   = vehicle.speed * np.cos(vehicle.heading)
        speed_reward = np.clip(utils.lmap(fwd_speed, [v_min, v_max], [0., 1.]), 0., 1.)

        low_speed_penalty = cfg["low_speed_penalty"] if fwd_speed < v_min - 1e-3 else 0.0

        # -------- 超车奖励 -------- #
        overtake_reward = (
            1.0 if v_front is not None and d_front < -Vehicle.LENGTH else 0.0
        )

        # -------- 右道偏好 -------- #
        lane_idx = vehicle.lane_index[2]
        right_lane_reward = lane_idx / max(cfg["lanes_count"] - 1, 1)

        # -------- 碰撞 & 在路面标记 -------- #
        collision_flag = float(vehicle.crashed)
        on_road_flag = float(vehicle.on_road)

        # -------- 线性加权和 -------- #
        total = (
            cfg["w_collision"] * collision_flag
            + cfg["w_risk"] * risk_total
            + cfg["w_speed"] * speed_reward
            + cfg["w_overtake"] * overtake_reward
            + cfg["w_right_lane"] * right_lane_reward
            + low_speed_penalty
        ) * on_road_flag

        return {"total": total}

    # ───────────────────────────────────────────────────────────── #
    # 3. 聚合输出                                                  #
    # ───────────────────────────────────────────────────────────── #
    def _agent_reward(self, a: Action, v: Vehicle) -> float:
        return self._agent_rewards(a, v)["total"]

    def _reward(self, a: Action) -> float:
        return sum(self._agent_reward(a, v) for v in self.controlled_vehicles) / len(
            self.controlled_vehicles
        )

    # ───────────────────────────────────────────────────────────── #
    # 4. 工具函数（沿用原实现）                                    #
    # ───────────────────────────────────────────────────────────── #
    def _get_nearest_front(self, vehicle: Vehicle) -> tuple[Vehicle | None, float]:
        nearest, dist = None, np.inf
        for v in self.road.vehicles:
            if v is vehicle or v.crashed:
                continue
            if v.lane_index == vehicle.lane_index:
                d = v.position[0] - vehicle.position[0]
                if 0 < d < dist:
                    nearest, dist = v, d
        return nearest, dist
