# callback/sb3_log_callback.py
from stable_baselines3.common.callbacks import BaseCallback

class SB3LogCallback(BaseCallback):
    """
    补充型日志回调：
    - 记录 DQN 探索率 epsilon
    - 记录学习率、replay buffer size
    - 捕捉 episode 信息（VecMonitor 提供），在终端打印并写入 TensorBoard
    """
    def __init__(self, verbose=1):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        # DQN 探索率
        if hasattr(self.model, "exploration_rate"):
            try:
                self.logger.record("dqn/epsilon", float(self.model.exploration_rate))
            except Exception:
                pass

        # 学习率（对于 SB3，大多算法使用 lr_schedule）
        try:
            lr = self.model.lr_schedule(self.model._current_progress_remaining)
            self.logger.record("train/learning_rate", float(lr))
        except Exception:
            pass

        # 回放缓冲区大小
        try:
            size = self.model.replay_buffer.size()
            self.logger.record("replay_buffer/size", int(size))
        except Exception:
            pass

        # 每个 episode 的回报/长度（VecMonitor 会把 'episode' 放到 infos 里）
        infos = self.locals.get("infos", [])
        if isinstance(infos, (list, tuple)):
            for info in infos:
                ep = info.get("episode", None)
                if ep is not None:
                    r = float(ep.get("r", 0.0))
                    l = int(ep.get("l", 0))
                    # 终端简单打印
                    if self.verbose > 0:
                        print(f"[EP] reward={r:.2f}  len={l}")
                    # 同步到 TensorBoard
                    self.logger.record("rollout/ep_rew", r)
                    self.logger.record("rollout/ep_len", l)

        return True
