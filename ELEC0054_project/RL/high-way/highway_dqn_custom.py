from __future__ import annotations

import pprint
import gymnasium as gym
from gymnasium.envs.registration import register

import highway_env  # keep highway-env registered
from custom_highway_env import CustomHighwayEnv
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback


# --------------------------------------------------------------------------- #
# Register custom env
# --------------------------------------------------------------------------- #
register(id="CustomHighway-v0", entry_point="custom_highway_env:CustomHighwayEnv")


# --------------------------------------------------------------------------- #
# Shared observation config (8 vehicles × 8 features) ----------------------- #
OBS_KWARGS = {
    "type": "Kinematics",
    "vehicles_count": 8,
    "features": [
        "presence",
        "x",
        "y",
        "vx",
        "vy",
        "heading",
        "cos_h",
        "sin_h",
    ],
    "absolute": False,
    "order": "sorted",
}
# --------------------------------------------------------------------------- #


def make_env(render_mode: str, duration: int) -> gym.Env:
    """Factory that returns a configured CustomHighwayEnv instance."""
    env = gym.make("CustomHighway-v0", render_mode=render_mode)
    env.unwrapped.configure(
        {
            "observation": OBS_KWARGS,
            "vehicles_count": 50,   # was 50
            "duration": duration,
            "normalize_reward": True,
        }
    )
    env.reset()
    return env


def train() -> None:
    # ===== Training Environment =====
    train_env = Monitor(make_env(render_mode="rgb_array", duration=100))
    train_env = DummyVecEnv([lambda: train_env])

    # ===== Evaluation Environment =====
    eval_env = DummyVecEnv(
        [lambda: Monitor(make_env(render_mode="rgb_array", duration=200))]
    )

    # ===== DQN Model =====
    model = DQN(
        "MlpPolicy",
        train_env,
        policy_kwargs=dict(net_arch=[256, 256, 128]),  # was [256, 256]
        learning_rate=2e-4,                 # was 5e-4
        buffer_size=200_000,                # was 100_000
        learning_starts=2000,
        batch_size=32,
        gamma=0.95,
        train_freq=1,
        gradient_steps=4,                   # was 1
        target_update_interval=1000,        # was 500 # update target network every 1000 steps
        verbose=1,
        tensorboard_log="highway_log_dqn/",
    )

    # ===== Callback: Save best model =====
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path="highway_model_dqn/sb3_model_custom_3",
        log_path="highway_log_dqn/",
        eval_freq=5_000,        # evaluate every 5000 steps
        deterministic=True,
        render=False,
        n_eval_episodes=50,     # was 5 # evaluate using 50 episodes
    )

    # ===== Train =====
    model.learn(total_timesteps=int(2e5), callback=eval_callback)     # was 2e4
    model.save("highway_model_dqn/sb3_model_custom_3/final_model")


def test(model_path: str = "highway_model_dqn/sb3_model_custom_3/final_model.zip") -> None:
    """Render the trained agent with a pygame window."""
    env = make_env(render_mode="human", duration=200)
    model = DQN.load(model_path, env=env)

    while True:
        done = truncated = False
        obs, info = env.reset()
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)


if __name__ == "__main__":
    # ---- train the agent ----
    # train()

    

    # ---- watch the best model ----
    test()
