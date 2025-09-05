# callback/tensorboard_callback.py
from stable_baselines3.common.callbacks import BaseCallback

class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [{}])
        info0 = infos[0] if isinstance(infos, (list, tuple)) and infos else {}

        # 常用标量
        if "speed_ms" in info0:
            self.logger.record("custom/speed_ms", float(info0["speed_ms"]))
        if "collision" in info0:
            self.logger.record("custom/collision_flag", 1.0 if info0["collision"] else 0.0)
        if "overtake" in info0:
            self.logger.record("custom/overtake_flag", 1.0 if info0["overtake"] else 0.0)

        # 奖励分项
        terms = info0.get("terms", {})
        for k, v in terms.items():
            try:
                self.logger.record(f"terms/{k}", float(v))
            except Exception:
                pass
        return True
