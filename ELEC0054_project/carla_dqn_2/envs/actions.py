# envs/actions.py
from __future__ import annotations
from dataclasses import dataclass
import gymnasium as gym
import carla

# ==== 基类 ====
class BaseActionModel:
    def apply(self, vehicle: carla.Actor, action: int) -> None:
        raise NotImplementedError

    @property
    def space(self) -> gym.Space:
        raise NotImplementedError


# ==== TM 高层动作：保持/加速/减速/左变道/右变道 ====
@dataclass
class TMHighLevelConfig:
    speed_step_kmh: float = 5.0
    init_kmh: float = 30.0
    min_kmh_ego: float = 0.0
    max_kmh_ego: float = 80.0
    reapply_each_step: bool = True
    use_set_desired_speed_if_available: bool = True  # TM>=0.9.14 支持

class TMHighLevelAction(BaseActionModel):
    """
    动作定义（Discrete(5)）：
      0: 保持目标速度
      1: 目标速度 +step
      2: 目标速度 -step
      3: 强制左变道
      4: 强制右变道
    低层纵横向均由 TrafficManager 接管（ego.set_autopilot(True, tm_port)）。
    """
    def __init__(self, tm: carla.TrafficManager, cfg: TMHighLevelConfig, tm_speed_override_kmh: float = 0.0):
        self.tm = tm
        self.cfg = cfg
        self._space = gym.spaces.Discrete(5)
        self._has_set_desired = hasattr(self.tm, "set_desired_speed")
        self._override_kmh = float(tm_speed_override_kmh) if tm_speed_override_kmh else 0.0

    # ---------- utils ----------
    def _get_target(self, veh: carla.Actor) -> float:
        v = getattr(veh, "tm_target_speed_kmh", None)
        if v is None:
            v = float(self.cfg.init_kmh)
            setattr(veh, "tm_target_speed_kmh", v)
        return float(v)

    def _set_target(self, veh: carla.Actor, kmh: float) -> None:
        setattr(veh, "tm_target_speed_kmh", float(kmh))

    def _apply_speed(self, veh: carla.Actor, kmh: float) -> None:
        """
        优先用 TM.set_desired_speed（绝对 km/h）。若不可用则 fallback 到 percentage。
        在 fallback 时，如配置里有 override_speed_limit_kmh，会先重置车辆限速再计算百分比。
        """
        kmh = float(kmh)
        # 绝对速度（首选）
        if self.cfg.use_set_desired_speed_if_available and self._has_set_desired:
            try:
                self.tm.set_desired_speed(veh, kmh)
            except Exception:
                pass
            # 可选：保证限速不低于目标（若 override 配置存在）
            if self._override_kmh > 0.0:
                try:
                    veh.set_speed_limit(max(self._override_kmh, kmh))
                except Exception:
                    pass
            return

        # 相对速度（百分比）
        try:
            lim = max(veh.get_speed_limit(), 1e-3)
        except Exception:
            lim = max(kmh, 1.0)
        # 如配置了 override（来自 traffic.speed.override_speed_limit_kmh）
        if self._override_kmh > 0.0:
            try:
                veh.set_speed_limit(self._override_kmh)
                lim = self._override_kmh
            except Exception:
                pass
        perc = 100.0 * (1.0 - (kmh / lim))
        perc = float(min(max(perc, 0.0), 90.0))
        try:
            self.tm.vehicle_percentage_speed_difference(veh, perc)
        except Exception:
            pass

    # ---------- BaseActionModel ----------
    @property
    def space(self) -> gym.Space:
        return self._space

    def apply(self, vehicle: carla.Actor, action: int) -> None:
        # 目标速度
        tgt = self._get_target(vehicle)
        step = float(self.cfg.speed_step_kmh)
        lo = float(self.cfg.min_kmh_ego)
        hi = float(self.cfg.max_kmh_ego)

        if action == 1:          # 加速
            tgt = min(hi, tgt + step)
            self._set_target(vehicle, tgt)
            self._apply_speed(vehicle, tgt)

        elif action == 2:        # 减速
            tgt = max(lo, tgt - step)
            self._set_target(vehicle, tgt)
            self._apply_speed(vehicle, tgt)

        elif action == 3:        # 左变道
            # 关闭自动变道，由 agent 主动触发（训练更稳定）
            try:
                if hasattr(self.tm, "auto_lane_change"):
                    self.tm.auto_lane_change(vehicle, False)
            except Exception:
                pass
            # 强制左变道（CARLA API: force_lane_change(vehicle, to_left: bool)）
            try:
                if hasattr(self.tm, "force_lane_change"):
                    self.tm.force_lane_change(vehicle, True)
            except Exception:
                pass
            if self.cfg.reapply_each_step:
                self._apply_speed(vehicle, tgt)

        elif action == 4:        # 右变道
            try:
                if hasattr(self.tm, "auto_lane_change"):
                    self.tm.auto_lane_change(vehicle, False)
            except Exception:
                pass
            try:
                if hasattr(self.tm, "force_lane_change"):
                    self.tm.force_lane_change(vehicle, False)
            except Exception:
                pass
            if self.cfg.reapply_each_step:
                self._apply_speed(vehicle, tgt)

        else:                    # 0: 保持
            if self.cfg.reapply_each_step:
                self._apply_speed(vehicle, tgt)


# ==== 工厂：根据 config 构建 ====
def build_action_model(cfg: dict, tm: carla.TrafficManager | None = None) -> BaseActionModel:
    acfg = cfg.get("control", {}).get("action", {}) or {}
    typ = (acfg.get("type") or "tm_highlevel").lower()

    if typ == "tm_highlevel":
        if tm is None:
            raise ValueError("TMHighLevelAction 需要 TrafficManager 实例（tm）")
        speed_cfg = cfg.get("traffic", {}).get("speed", {}) or {}
        # 覆盖 TM fallback 模式下的限速
        override = float(speed_cfg.get("override_speed_limit_kmh", 0.0)) if "override_speed_limit_kmh" in speed_cfg else 0.0
        return TMHighLevelAction(
            tm=tm,
            cfg=TMHighLevelConfig(
                speed_step_kmh=float(acfg.get("tm_highlevel", {}).get("speed_step_kmh", 5.0)),
                init_kmh=float(speed_cfg.get("min_kmh", 30.0)),
                min_kmh_ego=float(speed_cfg.get("min_kmh_ego", 0.0)),
                max_kmh_ego=float(speed_cfg.get("max_kmh_ego", 60.0)),
                reapply_each_step=bool(acfg.get("tm_highlevel", {}).get("reapply_each_step", True)),
                use_set_desired_speed_if_available=True
            ),
            tm_speed_override_kmh=override
        )

    # 其他类型（旧的底层动作）已弃用
    raise ValueError(f"Unknown action type: {typ}")
