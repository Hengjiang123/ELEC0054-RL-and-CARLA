# callback/episode_printer_callback.py
from stable_baselines3.common.callbacks import BaseCallback


class EpisodePrinterCallback(BaseCallback):
    """
    在每个 episode 结束时，立即在终端打印关键信息：
    - global timesteps
    - episodes count
    - episode reward / length
    - epsilon (for DQN)
    - learning rate
    - replay buffer size
    依赖 VecMonitor 在 infos 中注入 'episode' 字段。
    """
    def __init__(self, verbose: int = 1):
        super().__init__(verbose)
        self._printed_header = False
        self._episodes = 0

    def _print_header(self):
        if self._printed_header:
            return
        print(
            "\n{:<12} {:<10} {:<12} {:<8} {:<10} {:<12} {:<12}".format(
                "timesteps", "episodes", "ep_reward", "ep_len", "epsilon", "lr", "buffer_size"
            )
        )
        self._printed_header = True

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if not isinstance(infos, (list, tuple)):
            return True

        for info in infos:
            ep = info.get("episode")
            if ep is None:
                continue

            self._episodes += 1
            timesteps = int(self.model.num_timesteps)
            ep_reward = float(ep.get("r", 0.0))
            ep_len = int(ep.get("l", 0))

            # 可能获取到的 dqn 状态
            epsilon = getattr(self.model, "exploration_rate", None)
            try:
                lr = float(self.model.lr_schedule(self.model._current_progress_remaining))
            except Exception:
                lr = None
            try:
                buf_size = int(self.model.replay_buffer.size())
            except Exception:
                buf_size = None

            self._print_header()
            print(
                "{:<12d} {:<10d} {:<12.3f} {:<8d} {:<10} {:<12} {:<12}".format(
                    timesteps,
                    self._episodes,
                    ep_reward,
                    ep_len,
                    f"{epsilon:.5f}" if epsilon is not None else "-",
                    f"{lr:.6f}" if lr is not None else "-",
                    f"{buf_size}" if buf_size is not None else "-"
                )
            )
        return True
