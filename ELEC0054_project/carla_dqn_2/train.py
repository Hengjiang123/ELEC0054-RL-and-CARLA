# train.py
import os
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.logger import configure

from callback.checkpoint_callback import CheckpointCallback
from callback.tensorboard_callback import TensorboardCallback
from callback.sb3_log_callback import SB3LogCallback
from callback.sb3_episode_table_logger import SB3EpisodeTableLoggerCallback
from callback.best_model_saver import BestModelSaverCallback  # 新增

from envs.carla_env import CarlaEnv


def _make_vec_env(cfg, eval_mode: bool = False, render: bool = False, log_dir: str = None):
    def _init():
        env = CarlaEnv(cfg, eval_mode=eval_mode, render=render)
        return env

    vec = DummyVecEnv([_init])

    # Monitor for SB3 episode stats
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        vec = VecMonitor(vec, filename=os.path.join(log_dir, "monitor.csv"))
    else:
        vec = VecMonitor(vec)

    # VecNormalize（仅训练）
    if (not eval_mode) and cfg["train"]["vecnormalize"]["enabled"]:
        vcfg = cfg["train"]["vecnormalize"]
        vec = VecNormalize(
            vec,
            norm_obs=vcfg["norm_obs"],
            norm_reward=vcfg["norm_reward"],
            clip_obs=vcfg["clip_obs"],
            gamma=vcfg["gamma"],
        )
    return vec


def _next_run_dir(root: str = "model") -> str:
    os.makedirs(root, exist_ok=True)
    i = 1
    while os.path.exists(os.path.join(root, f"model{i}")):
        i += 1
    run_dir = os.path.join(root, f"model{i}")
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "weights"), exist_ok=True)
    return run_dir


def train_agent(cfg):
    # === Run 目录 ===
    run_dir = _next_run_dir("model")
    log_dir = os.path.join(run_dir, "logs")
    weights_dir = os.path.join(run_dir, "weights")
    print(f"[Run] 本次训练输出目录：{run_dir}")
    print(f"      日志：{log_dir}")
    print(f"      权重：{weights_dir}")

    # === Train env ===
    env = _make_vec_env(cfg, eval_mode=False, render=False, log_dir=log_dir)

    # === 构建 DQN ===
    policy_kwargs = cfg["train"].get("policy_kwargs", {"net_arch": [512, 512, 256]})
    model = DQN(
        "MlpPolicy",
        env,
        seed=cfg["traffic"].get("seed", 42),
        learning_rate=cfg["train"]["lr"],
        buffer_size=cfg["train"]["buffer_size"],
        learning_starts=cfg["train"]["learning_starts"],
        batch_size=cfg["train"]["batch_size"],
        gamma=cfg["train"]["gamma"],
        train_freq=cfg["train"]["train_freq"],
        gradient_steps=cfg["train"].get("gradient_steps", 1),
        target_update_interval=cfg["train"]["target_update_interval"],
        exploration_fraction=cfg["train"]["exploration_fraction"],
        exploration_final_eps=cfg["train"]["exploration_final_eps"],
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=os.path.join(log_dir, "tb")
    )

    # === SB3 日志：stdout + csv + tensorboard ===
    formats = (cfg.get("logging", {}) or {}).get("sb3_formats", ["stdout", "csv", "tensorboard"])
    new_logger = configure(log_dir, formats)
    model.set_logger(new_logger)

    # === 回调 ===
    total_ts = int(cfg["train"]["timesteps"])
    # 50 等距 checkpoint
    ckpt_every = max(1, total_ts // 50)
    ckpt_cb = CheckpointCallback(save_freq=ckpt_every, save_path=weights_dir, verbose=1)
    tb_cb = TensorboardCallback()
    sb3_log_cb = SB3LogCallback(verbose=0)
    ep_table_cb = SB3EpisodeTableLoggerCallback()
    best_cb = BestModelSaverCallback(save_path=os.path.join(weights_dir, "best_model"))

    callbacks = [ckpt_cb, tb_cb, sb3_log_cb, ep_table_cb, best_cb]

    # === 训练 ===
    log_interval = cfg["train"].get("log_interval", 1000)
    model.learn(
        total_timesteps=total_ts,
        callback=callbacks,
        tb_log_name=cfg["train"].get("tb_log_name", "train"),
        log_interval=log_interval,
        progress_bar=False
    )

    # === 保存最终模型 ===
    model.save(os.path.join(weights_dir, "final_model"))

    # === 保存 VecNormalize 统计 ===
    if cfg["train"]["vecnormalize"]["enabled"]:
        env.save(os.path.join(weights_dir, "vecnorm.pkl"))

    # 清理
    env.close()
