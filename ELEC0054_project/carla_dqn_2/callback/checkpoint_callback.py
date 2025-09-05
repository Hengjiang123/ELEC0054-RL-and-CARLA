# callback/checkpoint_callback.py
import os
from stable_baselines3.common.callbacks import BaseCallback

class CheckpointCallback(BaseCallback):
    """
    Save model checkpoints every `save_freq` steps.
    """
    def __init__(self, save_freq: int, save_path: str, verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = int(save_freq)
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = os.path.join(self.save_path, f"model_step_{self.n_calls}")
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"[Checkpoint] Saved model at step {self.n_calls} → {model_path}")
        return True
