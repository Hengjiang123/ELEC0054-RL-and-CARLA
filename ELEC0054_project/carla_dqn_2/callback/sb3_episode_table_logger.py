# callback/sb3_episode_table_logger.py
import time
from stable_baselines3.common.callbacks import BaseCallback


class SB3EpisodeTableLoggerCallback(BaseCallback):
    """
    在“每个 episode 结束时”按 SB3 的 key 记录并立即 logger.dump()，
    从而输出类似于：
    ---------------------------------
    | time/                |        |
    |    fps               | 850    |
    |    iterations        | 5      |
    |    time_elapsed      | 12     |
    |    total_timesteps   | 5000   |
    | train/               |        |
    |    learning_rate     | 5e-4   |
    |    exploration_rate  | 0.35   |
    | rollouts/            |        |
    |    ep_len_mean       | 1432   |
    |    ep_rew_mean       | 18.7   |
    ---------------------------------
    依赖 VecMonitor 在 infos 中注入 'episode' 字段。
    """
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episodes = 0
        self._start_time = None

    def _on_training_start(self) -> None:
        self._start_time = time.time()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if not isinstance(infos, (list, tuple)) or not infos:
            return True

        for info in infos:
            ep = info.get("episode")
            if ep is None:
                continue

            # 一个 episode 结束
            self._episodes += 1
            num_steps = int(self.model.num_timesteps)
            elapsed = max(1e-6, (time.time() - (self._start_time or time.time())))
            fps = num_steps / elapsed

            # 取当前 episode 的统计（也可扩展为滑动平均）
            ep_reward = float(ep.get("r", 0.0))
            ep_len = int(ep.get("l", 0))

            # 记录 time/*
            self.logger.record("time/fps", float(fps))
            self.logger.record("time/iterations", int(self._episodes))
            self.logger.record("time/time_elapsed", float(elapsed))
            self.logger.record("time/total_timesteps", int(num_steps))

            # 记录 train/*
            # 学习率
            try:
                lr = float(self.model.lr_schedule(self.model._current_progress_remaining))
                self.logger.record("train/learning_rate", lr)
            except Exception:
                pass
            # 探索率（DQN）
            if hasattr(self.model, "exploration_rate"):
                try:
                    self.logger.record("train/exploration_rate", float(self.model.exploration_rate))
                except Exception:
                    pass

            # 记录 rollout/*
            self.logger.record("rollout/ep_len_mean", float(ep_len))
            self.logger.record("rollout/ep_rew_mean", float(ep_reward))

            # 立刻 dump：这样每个 episode 后都会输出 SB3 标准表格
            self.logger.dump(step=num_steps)

        return True
