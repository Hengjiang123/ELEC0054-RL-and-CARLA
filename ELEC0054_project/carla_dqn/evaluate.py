import os
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from envs.carla_env import CarlaEnv

def _make_eval_env(cfg, render=True, port_override=None, tm_port_override=None):
    def _init():
        if port_override is not None:
            cfg_local = {**cfg, "carla": {**cfg["carla"], "port": port_override}}
            cfg_local["traffic"] = {**cfg["traffic"], "tm_port": tm_port_override or cfg["traffic"]["tm_port"]}
            return CarlaEnv(cfg_local, eval_mode=True, render=render)
        return CarlaEnv(cfg, eval_mode=True, render=render)
    return DummyVecEnv([_init])

def evaluate_agent(cfg, model_path: str):
    eval_env = _make_eval_env(
        cfg,
        render=cfg["eval"].get("render", True),
        port_override=cfg["carla"]["eval_port"],
        tm_port_override=cfg["traffic"]["tm_eval_port"]
    )

    stats_path = cfg["paths"]["vecnorm_stats"]
    if cfg["train"]["vecnormalize"]["enabled"] and os.path.exists(stats_path):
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
            eval_env.render()
            done = bool(dones[0])
        print(f"[Eval] Episode {ep+1}/{episodes} reward: {ep_reward:.2f}")

    eval_env.close()
