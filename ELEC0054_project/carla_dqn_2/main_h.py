# main_h.py
import argparse
import os
import sys
import time
from typing import Optional

from utils.config_loader import load_config
from envs.carla_env import CarlaEnv


# --------------------- 非阻塞键盘读取（Windows / POSIX） ---------------------
class KeyPoller:
    def __init__(self):
        self._posix = (os.name != "nt")
        self._fd = None
        self._old = None

    def __enter__(self):
        if self._posix:
            import termios, tty
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)  # 立即响应单键，无需回车
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._posix and self._old is not None:
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def poll(self) -> Optional[str]:
        """返回单个按键字符（小写）；无按键时返回 None。关注 h/b/v/n/q。"""
        if os.name == "nt":
            import msvcrt
            if msvcrt.kbhit():
                ch = msvcrt.getwch()  # 宽字符，避免编码问题
                if ch == "\x03":  # Ctrl-C
                    raise KeyboardInterrupt
                return ch.lower()
            return None
        else:
            import select
            rlist, _, _ = select.select([sys.stdin], [], [], 0)
            if rlist:
                ch = sys.stdin.read(1)
                return (ch or "").lower()
            return None


# --------------------- 速度/配置辅助 ---------------------
def _float(x, default):
    try:
        return float(x)
    except Exception:
        return float(default)


def _get_speed_step(cfg: dict) -> float:
    return _float(
        (((cfg.get("control", {}) or {}).get("action", {}) or {})
         .get("tm_highlevel", {}) or {}).get("speed_step_kmh", 10.0),
        10.0
    )


def _compute_neutral_speed_kmh(cfg: dict, cli_override: Optional[float]) -> float:
    """
    计算更高的默认巡航速度：
    - 若提供 --neutral-speed 则优先；
    - 否则优先使用 override_speed_limit_kmh，其次 max_kmh_ego；
    - 总是至少 70 km/h。
    """
    sp = (cfg.get("traffic", {}) or {}).get("speed", {}) or {}
    if cli_override is not None:
        neutral = float(cli_override)
    else:
        override = _float(sp.get("override_speed_limit_kmh", 0.0), 0.0)
        max_ego = sp.get("max_kmh_ego", None)
        if override > 0.0:
            neutral = override
        elif max_ego is not None:
            try:
                neutral = float(max_ego)
            except Exception:
                neutral = 70.0
        else:
            neutral = 70.0
    # 下限保护
    if neutral < 70.0:
        neutral = 70.0
    return float(neutral)


def _apply_desired_speed(tm, ego, kmh: float, override_speed_limit_kmh: float = 0.0):
    """
    强力应用目标速度：
      1) 优先 TrafficManager.set_desired_speed(绝对 km/h)
      2) 同步把车辆限速提高到不低于目标（若提供 override 或目标更高）
      3) 若无 set_desired_speed（极少见），退回百分比模式
    """
    kmh = float(kmh)
    # 1) 绝对速度
    if hasattr(tm, "set_desired_speed"):
        try:
            tm.set_desired_speed(ego, kmh)
        except Exception:
            pass
        # 2) 限速不低于目标
        try:
            if override_speed_limit_kmh > 0.0:
                ego.set_speed_limit(max(override_speed_limit_kmh, kmh))
            else:
                ego.set_speed_limit(max(ego.get_speed_limit(), kmh))
        except Exception:
            pass
        return

    # 3) 相对模式兜底
    try:
        lim = max(ego.get_speed_limit(), 1e-3)
    except Exception:
        lim = max(kmh, 1.0)
    try:
        if override_speed_limit_kmh > 0.0:
            ego.set_speed_limit(override_speed_limit_kmh)
            lim = override_speed_limit_kmh
    except Exception:
        pass
    perc = 100.0 * (1.0 - (kmh / lim))
    if perc < 0.0:
        perc = 0.0
    if perc > 90.0:
        perc = 90.0
    try:
        tm.vehicle_percentage_speed_difference(ego, perc)
    except Exception:
        pass


def _setup_ego_tm(env: CarlaEnv, neutral_speed_kmh: float):
    """
    仅针对自车配置 TM 行为：
    - 低层仍由 TM 接管（跟线/避障）
    - 禁止自动/随机变道与 keep-right 规则，避免“自动顶回”
    - 清零速度折减
    - 将 tm_target_speed_kmh 写成默认巡航速度，便于 env 内部保持动作同步
    """
    tm = env.tm
    ego = env.ego

    try:
        ego.set_autopilot(True, tm.get_port())
    except Exception:
        ego.set_autopilot(True)

    try:
        if hasattr(tm, "auto_lane_change"):
            tm.auto_lane_change(ego, False)
    except Exception:
        pass
    try:
        if hasattr(tm, "random_left_lanechange_percentage"):
            tm.random_left_lanechange_percentage(ego, 0)
        if hasattr(tm, "random_right_lanechange_percentage"):
            tm.random_right_lanechange_percentage(ego, 0)
    except Exception:
        pass
    try:
        if hasattr(tm, "keep_right_rule_percentage"):
            tm.keep_right_rule_percentage(ego, 0)
    except Exception:
        pass
    try:
        if hasattr(tm, "vehicle_percentage_speed_difference"):
            tm.vehicle_percentage_speed_difference(ego, 0.0)
    except Exception:
        pass

    try:
        setattr(ego, "tm_target_speed_kmh", float(neutral_speed_kmh))
    except Exception:
        pass


# --------------------- 主逻辑 ---------------------
def main():
    parser = argparse.ArgumentParser(description="CARLA manual control (HVBN) with forced lane-change & higher cruise")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--episodes", type=int, default=None, help="Override number of eval episodes")
    parser.add_argument("--sleep", type=float, default=None,
                        help="Seconds to sleep per step (default: carla.fixed_delta_seconds)")
    parser.add_argument("--neutral-speed", type=float, default=None,
                        help="默认巡航速度（km/h），未按键时强制应用；缺省自动取更高值")
    args = parser.parse_args()

    cfg = load_config(args.config)
    episodes = int(args.episodes) if args.episodes is not None else int(cfg.get("eval", {}).get("episodes", 1))
    step_sleep = args.sleep
    if step_sleep is None:
        step_sleep = _float(cfg.get("carla", {}).get("fixed_delta_seconds", 0.05), 0.05)

    spcfg = (cfg.get("traffic", {}) or {}).get("speed", {}) or {}
    override_lim = _float(spcfg.get("override_speed_limit_kmh", 0.0), 0.0)
    neutral_speed_kmh = _compute_neutral_speed_kmh(cfg, args.neutral_speed)
    step_kmh = _get_speed_step(cfg)

    print(
        "\n[Controls]  H=加速  B=减速  V=左变道  N=右变道  (无键=默认巡航)  Q=退出"
        f"\n[Info]     默认巡航 = {neutral_speed_kmh:.1f} km/h,  步长 = {step_kmh:.1f} km/h\n"
        "[Echo]     按键与动作会在终端回显。\n"
    )

    env = None
    try:
        env = CarlaEnv(cfg, eval_mode=True, render=bool(cfg.get("eval", {}).get("render", True)))
        _setup_ego_tm(env, neutral_speed_kmh)

        with KeyPoller() as keys:
            for ep in range(episodes):
                obs, info = env.reset()
                _setup_ego_tm(env, neutral_speed_kmh)  # reset 后再设一次

                ep_reward = 0.0
                done = False
                truncated = False
                print(f"[Manual] Episode {ep+1}/{episodes} started.")

                while not (done or truncated):
                    ch = keys.poll()
                    tm = env.tm
                    ego = env.ego

                    # 默认行为：强制默认巡航速度（每步重申，确保“强制提高”）
                    forced_speed = neutral_speed_kmh
                    do_force_lane_change = None  # None / True(right) / False(left)
                    echo_msg = None

                    if ch is not None:
                        if ch == "q":
                            print("[Key] 'q' -> quit")
                            raise KeyboardInterrupt

                        # H/B: 立即在默认速度基础上 +/− 步长后应用
                        if ch == "h":
                            forced_speed = neutral_speed_kmh + step_kmh
                            echo_msg = f"[Key] 'h' -> set_desired_speed {forced_speed:.1f} km/h"
                        elif ch == "b":
                            forced_speed = max(0.0, neutral_speed_kmh - step_kmh)
                            echo_msg = f"[Key] 'b' -> set_desired_speed {forced_speed:.1f} km/h"
                        # V/N: 强制变道（使用 TrafficManager.force_lane_change）
                        # 注意：根据你给出的定义 True=右, False=左
                        elif ch == "v":
                            do_force_lane_change = False  # 左
                            echo_msg = "[Key] 'v' -> force_lane_change LEFT (direction=False)"
                        elif ch == "n":
                            do_force_lane_change = True   # 右
                            echo_msg = "[Key] 'n' -> force_lane_change RIGHT (direction=True)"
                        else:
                            echo_msg = f"[Key] '{ch}' -> (unused) default cruise"

                        if echo_msg:
                            print(echo_msg)

                    # --- 先应用速度（强制更高巡航 / 或 H/B 调整后的速度）---
                    try:
                        # 写入属性，方便 env 内的保持动作同步
                        setattr(ego, "tm_target_speed_kmh", float(forced_speed))
                    except Exception:
                        pass
                    _apply_desired_speed(tm, ego, forced_speed, override_speed_limit_kmh=override_lim)

                    # --- 如需变道，使用 TM 的“强制变道”API ---
                    if do_force_lane_change is not None:
                        try:
                            if hasattr(tm, "force_lane_change"):
                                # True=右, False=左（严格按照你的 API 说明）
                                tm.force_lane_change(ego, bool(do_force_lane_change))
                        except Exception as e:
                            print(f"[WARN] force_lane_change failed: {e}")

                    # 推进一步仿真：这里不再依赖高层动作模型变道/调速，所以传 0（保持）
                    obs, reward, terminated, truncated, info = env.step(0)
                    ep_reward += float(reward)
                    done = bool(terminated)

                    # 关键事件时输出
                    if info.get("collision") or info.get("lane_invasion") or info.get("overtake"):
                        tags = []
                        if info.get("collision"):
                            tags.append("collision")
                        if info.get("lane_invasion"):
                            tags.append("lane_invasion")
                        if info.get("overtake"):
                            tags.append("overtake")
                        sp = info.get("speed_kmh", 0.0)
                        print(f"[Info] events={'+'.join(tags)}  speed_kmh={sp:.1f}")

                    if step_sleep > 0:
                        time.sleep(step_sleep)

                print(f"[Manual] Episode {ep+1}/{episodes} reward: {ep_reward:.2f}")

    except KeyboardInterrupt:
        print("\n[Manual] Interrupted by user.")
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()