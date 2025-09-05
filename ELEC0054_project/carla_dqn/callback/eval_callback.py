# callback/eval_callback.py
import numpy as np
from stable_baselines3.common.callbacks import EvalCallback

class CustomEvalCallback(EvalCallback):
    def __init__(self, eval_env, best_model_save_path: str,
                 log_path: str, eval_freq: int = 10000,
                 n_eval_episodes: int = 5,
                 reward_threshold: float = None,
                 deterministic: bool = True,
                 render: bool = False):
        super().__init__(
            eval_env=eval_env,
            best_model_save_path=best_model_save_path,
            log_path=log_path,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=deterministic,
            render=render
        )
        self.reward_threshold = reward_threshold

    def _on_step(self) -> bool:
        result = super()._on_step()
        if self.reward_threshold is not None:
            mean_reward = getattr(self, "last_mean_reward", None)
            if mean_reward is not None and mean_reward >= self.reward_threshold:
                print(f"[Eval] Reward threshold {self.reward_threshold} reached → stopping training.")
                return False
        return result
