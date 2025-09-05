# evaluate.py
import os
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from envs.carla_env import CarlaEnv

def _make_eval_env(cfg, render=True):
    def _init():
        return CarlaEnv(cfg, eval_mode=True, render=render)
    vec = DummyVecEnv([_init])
    vec = VecMonitor(vec)  # 统计 mean_reward 等
    return vec

def evaluate_agent(cfg, model_path: str):
    eval_env = _make_eval_env(cfg, render=cfg["eval"].get("render", True))

    # vecnorm 与权重同目录
    weights_dir = os.path.dirname(model_path)
    stats_path = os.path.join(weights_dir, "vecnorm.pkl")
    if os.path.exists(stats_path):
        eval_env = VecNormalize.load(stats_path, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False

    model = DQN.load(model_path, env=eval_env)

    episodes = cfg["eval"]["episodes"]
    for ep in range(episodes):
        obs = eval_env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=cfg["eval"].get("deterministic", True))
            obs, rewards, dones, infos = eval_env.step(action)
            ep_reward += float(rewards[0])
            # eval_env.render()
            done = bool(dones[0])
        print(f"[Eval] Episode {ep+1}/{episodes} reward: {ep_reward:.2f}")

    eval_env.close()
