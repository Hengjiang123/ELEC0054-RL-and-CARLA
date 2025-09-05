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

# ==== Discrete5: idle/throttle/brake/left/right ====
@dataclass
class Discrete5Config:
    throttle: float = 0.6
    brake: float = 0.6
    turn_throttle: float = 0.4
    steer_angle: float = 0.3

class Discrete5Action(BaseActionModel):
    def __init__(self, cfg: Discrete5Config):
        self.cfg = cfg
        self._space = gym.spaces.Discrete(5)

    @property
    def space(self) -> gym.Space:
        return self._space

    def apply(self, vehicle: carla.Actor, action: int) -> None:
        ctrl = carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0)
        if action == 1:      # throttle
            ctrl.throttle = self.cfg.throttle
        elif action == 2:    # brake
            ctrl.brake = self.cfg.brake
        elif action == 3:    # steer left
            ctrl.throttle = self.cfg.turn_throttle
            ctrl.steer = -abs(self.cfg.steer_angle)
        elif action == 4:    # steer right
            ctrl.throttle = self.cfg.turn_throttle
            ctrl.steer = abs(self.cfg.steer_angle)
        vehicle.apply_control(ctrl)

# ==== 工厂：从 config 构建 ====
def build_action_model(cfg: dict) -> BaseActionModel:
    acfg = cfg.get("control", {}).get("action", {}) or {}
    typ = (acfg.get("type") or "discrete5").lower()

    if typ == "discrete5":
        p = acfg.get("discrete5", {}) or {}
        return Discrete5Action(
            Discrete5Config(
                throttle=float(p.get("throttle", 0.6)),
                brake=float(p.get("brake", 0.6)),
                turn_throttle=float(p.get("turn_throttle", 0.4)),
                steer_angle=float(p.get("steer_angle", 0.3)),
            )
        )

    # 未来可扩展更多动作模型
    raise ValueError(f"Unknown action type: {typ}")
