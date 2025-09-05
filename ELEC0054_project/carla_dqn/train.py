# train.py

import os
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.logger import configure

from callback.checkpoint_callback import CheckpointCallback
from callback.tensorboard_callback import TensorboardCallback
from callback.eval_callback import CustomEvalCallback
from callback.sb3_log_callback import SB3LogCallback

from envs.carla_env import CarlaEnv


def _make_vec_env(cfg, eval_mode: bool = False, render: bool = False,
                  log_dir: str = None, port_override: int = None, tm_port_override: int = None):
    """
    创建向量化环境。
    关键修正：
      - 始终用 VecMonitor 包装（eval/train 都要），这样 SB3 才能统计并输出 ep_rew/ep_len 到 logger。
      - 如果提供 log_dir，就把 Monitor CSV 写到 log_dir/monitor.csv。
    """
    def _init():
        if port_override is not None:
            cfg_local = {
                **cfg,
                "carla": {**cfg["carla"], "port": port_override},
                "traffic": {**cfg["traffic"], "tm_port": tm_port_override or cfg["traffic"]["tm_port"]},
            }
            env = CarlaEnv(cfg_local, eval_mode=eval_mode, render=render)
        else:
            env = CarlaEnv(cfg, eval_mode=eval_mode, render=render)
        return env

    vec = DummyVecEnv([_init])

    # ★ 关键：Monitor for SB3 episode stats
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        vec = VecMonitor(vec, filename=os.path.join(log_dir, "monitor.csv"))
    else:
        vec = VecMonitor(vec)  # 评估环境也包一下，才能正确统计 mean_reward

    # 训练时可选开启 VecNormalize；评估时单独设置 training=False 并复用统计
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


def train_agent(cfg):
    # 目录准备
    log_dir = cfg["train"]["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.join(log_dir, "checkpoints"), exist_ok=True)
    os.makedirs(cfg["paths"]["best_models"], exist_ok=True)
    os.makedirs(os.path.dirname(cfg["paths"]["vecnorm_stats"]), exist_ok=True)

    # === Train env ===
    env = _make_vec_env(cfg, eval_mode=False, render=False, log_dir=log_dir)

    # === Eval env（可选）===
    eval_cfg = cfg["train"]["eval"]
    eval_env = None
    eval_cb = None
    if eval_cfg["enabled"]:
        if eval_cfg["use_separate_server"]:
            eval_env = _make_vec_env(
                cfg, eval_mode=True, render=False, log_dir=None,
                port_override=cfg["carla"]["eval_port"],
                tm_port_override=cfg["traffic"]["tm_eval_port"],
            )
        else:
            if not eval_cfg.get("allow_same_server_eval", False):
                print("[WARN] Online eval disabled to avoid world conflicts (same server).")
            else:
                eval_env = _make_vec_env(cfg, eval_mode=True, render=False, log_dir=None)

        # 评估环境与训练环境共享 VecNormalize 统计
        if eval_env is not None and cfg["train"]["vecnormalize"]["enabled"]:
            eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)
            # 将训练 env 的统计对象拷贝过去
            eval_env.obs_rms = env.obs_rms

    # === 构建 DQN ===
    model = DQN(
        "MlpPolicy",
        env,
        seed=cfg["traffic"].get("seed", 42),
        learning_rate=cfg["train"]["lr"],
        batch_size=cfg["train"]["batch_size"],
        buffer_size=cfg["train"]["buffer_size"],
        learning_starts=cfg["train"]["learning_starts"],
        train_freq=cfg["train"]["train_freq"],
        gamma=cfg["train"]["gamma"],
        target_update_interval=cfg["train"]["target_update_interval"],
        exploration_fraction=cfg["train"]["exploration_fraction"],
        exploration_final_eps=cfg["train"]["exploration_final_eps"],
        verbose=1,
        tensorboard_log=os.path.join(log_dir, "tb")  # 事件文件放到 logs/tb
    )

    # === SB3 日志：stdout + csv + tensorboard ===
    # 这样终端会显示表格（含 fps/iterations/ep_len_mean/ep_rew_mean 等），
    # 同时写 progress.csv 和 TensorBoard 事件文件。
    formats = (cfg.get("logging", {}) or {}).get("sb3_formats", ["stdout", "csv", "tensorboard"])
    new_logger = configure(log_dir, formats)
    model.set_logger(new_logger)

    # === 回调 ===
    ckpt_cb = CheckpointCallback(
        save_freq=cfg["train"]["save_freq"],
        save_path=os.path.join(log_dir, "checkpoints")
    )
    tb_cb = TensorboardCallback()
    sb3_log_cb = SB3LogCallback(verbose=1)

    if eval_cfg["enabled"] and eval_env is not None:
        eval_cb = CustomEvalCallback(
            eval_env=eval_env,
            best_model_save_path=cfg["paths"]["best_models"],
            log_path=log_dir,
            eval_freq=eval_cfg["eval_freq"],
            n_eval_episodes=cfg["eval"].get("episodes", 5),
            reward_threshold=cfg["eval"].get("early_stop_reward", None),
            deterministic=True,
            render=False
        )

    callbacks = [ckpt_cb, tb_cb, sb3_log_cb] + ([eval_cb] if eval_cb is not None else [])

    # === 训练 ===
    log_interval = cfg["train"].get("log_interval", 1000)  # 控制表格刷新的频率
    model.learn(
        total_timesteps=cfg["train"]["timesteps"],
        callback=callbacks,
        tb_log_name=cfg["train"].get("tb_log_name", "train"),
        log_interval=log_interval,
        progress_bar=False  # True 会用 tqdm 覆盖 stdout 表格，不建议
    )

    # === 保存最终模型 ===
    model.save(os.path.join(log_dir, "final_model"))

    # === 保存 VecNormalize 统计 ===
    if cfg["train"]["vecnormalize"]["enabled"]:
        # env 是 VecNormalize 包装后的对象，直接保存其统计
        env.save(cfg["paths"]["vecnorm_stats"])

    # 清理
    env.close()
    if eval_cfg["enabled"] and eval_env is not None:
        eval_env.close()
