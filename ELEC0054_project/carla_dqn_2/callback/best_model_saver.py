# callback/best_model_saver.py
from __future__ import annotations
import os
from stable_baselines3.common.callbacks import BaseCallback

class BestModelSaverCallback(BaseCallback):
    """
    在训练环境的每个 episode 结束时，若回报达到历史最好，则保存模型到 save_path（不带扩展名）。
    依赖 VecMonitor 将 'episode' 写入 infos。
    """
    def __init__(self, save_path: str, verbose: int = 1):
        super().__init__(verbose)
        self.save_path = save_path
        self.best_reward = None
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if not isinstance(infos, (list, tuple)):
            return True
        for info in infos:
            ep = info.get("episode")
            if ep is None:
                continue
            ep_reward = float(ep.get("r", 0.0))
            if (self.best_reward is None) or (ep_reward > self.best_reward):
                self.best_reward = ep_reward
                self.model.save(self.save_path)
                if self.verbose > 0:
                    print(f"[Best] 新最佳回报 {ep_reward:.3f}，已保存 → {self.save_path}.zip")
        return True
