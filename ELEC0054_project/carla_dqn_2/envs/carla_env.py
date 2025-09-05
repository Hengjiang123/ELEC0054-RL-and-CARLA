# envs/carla_env.py
from __future__ import annotations
import time
import random
from typing import List, Optional, Dict, Any, Tuple

import carla
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.sensors import SensorManager
from envs.actions import build_action_model
from reward.highway_reward import compute_reward
from traffic.tm_setup import (
    get_filtered_spawn_points,
    build_closures_from_cfg,
    setup_traffic,
    npc_supervisor_collect_commands,
    destroy_supervisor,
    enforce_speed_policy,
    _apply_tm_behaviors,  # 用于给 ego 设置 TM 行为参数（禁用自动变道等）
)
from utils.carla_compat import check_version_compat


class CarlaEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, cfg: Dict[str, Any], eval_mode: bool = False, render: bool = False):
        super().__init__()
        self.cfg = cfg
        self.eval_mode = bool(eval_mode)
        self.render_enabled = bool(render)

        # ---------- Connect ----------
        host = cfg["carla"].get("host", "localhost")
        port = int(cfg["carla"]["eval_port"] if self.eval_mode else cfg["carla"]["port"])
        self.client = carla.Client(host, port)
        self.client.set_timeout(20.0)

        # 版本校验
        dbg = cfg.get("debug", {}) or {}
        check_version_compat(
            self.client,
            strict=bool(dbg.get("strict_api", True)),
            fail_on_mismatch=bool(dbg.get("fail_on_version_mismatch", True))
        )

        # ---------- Load world ----------
        town = str(cfg["carla"].get("town", "Town04"))
        map_cfg = cfg["carla"].get("map", {}) or {}
        load_optimized = bool(map_cfg.get("load_optimized", False))
        disable_layers = bool(map_cfg.get("disable_layers", False))

        desired_town = "Town04_Opt" if (load_optimized and town == "Town04") else town
        try:
            self.client.load_world(desired_town, carla.MapLayer.All)
        except Exception:
            self.client.load_world(desired_town)
        time.sleep(0.8)

        self.world = self.client.get_world()

        if disable_layers:
            try:
                self.world.unload_map_layer(carla.MapLayer.All)
            except Exception:
                pass

        # ---------- Sync settings ----------
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(cfg["carla"].get("fixed_delta_seconds", 0.05))
        settings.substepping = bool(cfg["carla"].get("substepping", True))
        self.world.apply_settings(settings)

        # ---------- Closures ----------
        self._closures: List[carla.Actor] = []
        clos_cfg = (cfg["carla"].get("closures", {}) or {})
        if bool(clos_cfg.get("enabled", False)):
            self._closures = build_closures_from_cfg(self.world, self.world.get_map(), clos_cfg)

        # ---------- Spawn filter & pool ----------
        sfcfg = cfg["carla"].get("spawn_filter", {}) or {}
        pre_pool = get_filtered_spawn_points(self.world, sfcfg)  # 只做白名单+正向车道过滤
        print(f"[Init] 过滤后出生点数量(可视化编号使用此列表): {len(pre_pool)}")

        # # 可选：绘制出生点编号
        # dbg_draw = cfg.get("debug", {}) or {}
        # if bool(dbg_draw.get("draw_spawn_indices", False)):
        #     life = float(dbg_draw.get("draw_spawn_indices_lifetime", 60.0))
        #     for i, tf in enumerate(pre_pool):
        #         loc = tf.location + carla.Location(z=1.0)
        #         self.world.debug.draw_string(
        #             loc, str(i), draw_shadow=False,
        #             color=carla.Color(255, 0, 0), life_time=life, persistent_lines=False
        #         )

        # 剔除 exclude_indices（按“可视化编号”）
        excl = list(sfcfg.get("exclude_indices", []) or [])
        excl_set = set(int(i) for i in excl)
        usable_indices = [i for i in range(len(pre_pool)) if i not in excl_set]
        if excl_set:
            print(f"[Init] 已剔除出生点(按可视化编号): {sorted(excl_set)} → 可用 {len(usable_indices)}")
        if not usable_indices:
            raise RuntimeError("过滤剔除后无可用出生点，无法继续。")

        # Ego 出生点（按可视化编号）
        m = self.world.get_map()
        ego_cfg = cfg.get("ego", {}) or {}
        if isinstance(ego_cfg.get("spawn_index", None), int):
            req = int(ego_cfg["spawn_index"])
            if req in usable_indices:
                ego_pre_idx = req
                print(f"[Ego] 使用配置的 spawn_index(pre)={ego_pre_idx}")
            else:
                ego_pre_idx = min(usable_indices, key=lambda x: abs(x - req))
                print(f"[Ego] 请求 spawn_index(pre)={req} 不可用，改用就近(pre)={ego_pre_idx}")
        else:
            found = None
            for i in usable_indices:
                tf = pre_pool[i]
                wp = m.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                if wp is not None and wp.lane_id == 2:
                    found = i
                    break
            ego_pre_idx = found if found is not None else usable_indices[0]
            print(f"[Ego] 自动选择 spawn_index(pre)={ego_pre_idx}")

        ego_spawn_tf = pre_pool[ego_pre_idx]

        # NPC 使用的池 & 数量（支持 vehicle_count）
        npc_all_indices = [i for i in usable_indices if i != ego_pre_idx]
        req_npc = cfg.get("traffic", {}).get("vehicle_count", None)
        if req_npc is None:
            selected_npc_indices = npc_all_indices
        else:
            req_npc = int(max(0, req_npc))
            if req_npc >= len(npc_all_indices):
                selected_npc_indices = npc_all_indices
            else:
                random.seed(int(cfg.get("traffic", {}).get("seed", 42)))
                selected_npc_indices = random.sample(npc_all_indices, req_npc)
        npc_pool = [pre_pool[i] for i in selected_npc_indices]

        # ---------- Traffic Manager ----------
        tm_port = int(cfg["traffic"]["tm_eval_port"] if self.eval_mode else cfg["traffic"]["tm_port"])
        self.tm = self.client.get_trafficmanager(tm_port)

        # ---------- NPCs ----------
        self.traffic_actors, self.npc_sup = setup_traffic(
            world=self.world,
            tm=self.tm,
            cfg=cfg,
            respawn_pool=npc_pool,
            client=self.client
        )
        self._actors: List[carla.Actor] = []
        self._actors.extend(self.traffic_actors)

        # ---------- Warmup ----------
        wcfg = cfg.get("warmup", {}) or {}
        if bool(wcfg.get("enabled", False)):
            sec = float(wcfg.get("seconds", 60))
            dt = float(cfg["carla"].get("fixed_delta_seconds", 0.05))
            ticks = max(0, int(sec / max(dt, 1e-6)))
            if ticks > 0:
                print(f"[Warmup] 预热 {sec:.1f}s（{ticks} ticks）以稳定车流…")
                for t in range(ticks):
                    enforce_speed_policy(self.world, self.tm, self.npc_sup, self.cfg, t)
                    self.world.tick()

        # ---------- Ego vehicle ----------
        bp_lib = self.world.get_blueprint_library()
        ego_bp_id = str(ego_cfg.get("blueprint", "vehicle.tesla.model3"))
        try:
            ego_bp = bp_lib.find(ego_bp_id)
        except Exception:
            cands = bp_lib.filter("vehicle.*model3*") or bp_lib.filter("vehicle.*")
            ego_bp = cands[0]
            print(f"[Ego] 未找到 {ego_bp_id}，使用 {ego_bp.id}")
        ego_bp.set_attribute("role_name", "ego")
        if ego_bp.has_attribute("color"):
            try:
                ego_bp.set_attribute("color", "0,255,0")
            except Exception:
                pass

        ego_actor = self.world.try_spawn_actor(ego_bp, ego_spawn_tf)
        if ego_actor is None:
            print("[Ego] 目标出生点被占用，寻找最近可行点...")
            candidates: List[Tuple[int, carla.Transform]] = [(i, pre_pool[i]) for i in usable_indices if i != ego_pre_idx]
            candidates.sort(key=lambda pair: _tf_dist2(pair[1], ego_spawn_tf))
            for i_idx, tf in candidates:
                ego_actor = self.world.try_spawn_actor(ego_bp, tf)
                if ego_actor is not None:
                    print(f"[Ego] 使用备选最近点(pre)={i_idx}")
                    ego_pre_idx = i_idx
                    ego_spawn_tf = tf
                    break
        if ego_actor is None:
            raise RuntimeError("Ego 无法在任何候选出生点生成，请调低 NPC 数量或调整出生点过滤。")

        self.ego = ego_actor
        self.ego_spawn_tf = ego_spawn_tf
        self._actors.append(self.ego)

        # 让 TM 接管低层控制（自动沿车道，避障，遵循限速）
        try:
            self.ego.set_autopilot(True, self.tm.get_port())
        except Exception:
            self.ego.set_autopilot(True)

        # 为 ego 应用与 NPC 相同的 TM 行为配置（但通常关闭自动变道）
        _apply_tm_behaviors(self.tm, self.ego, self.cfg)
        try:
            if hasattr(self.tm, "auto_lane_change"):
                self.tm.auto_lane_change(self.ego, False)
        except Exception:
            pass

        # ---------- 高层动作模型（基于 TM） ----------
        self.action_model = build_action_model(cfg, tm=self.tm)

        # 初始化 ego 的 TM 目标速度
        try:
            # 把初始 min_kmh 作为起步目标（actions 里会维护并更新）
            init_kmh = float(self.cfg.get("traffic", {}).get("speed", {}).get("min_kmh", 30.0))
            setattr(self.ego, "tm_target_speed_kmh", init_kmh)
        except Exception:
            pass

        # ---------- 传感器 ----------
        self.sensor_mgr = SensorManager(self.world, self.ego, cfg)
        self.sensor_mgr.spawn_all()

        # ---------- Gym API ----------
        self.action_space: spaces.Space = self.action_model.space
        obs_dim = int(self.sensor_mgr.obs_dim)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # ---------- Episode control ----------
        self.step_count = 0
        self.max_steps = int(
            (cfg.get("eval", {}) or {}).get("max_steps")
            if self.eval_mode
            else (cfg.get("train", {}) or {}).get("max_steps", 1500)
        )

        # spectator 初始位姿
        self._update_spectator()

    # ================= Gymnasium API =================
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.step_count = 0

        # Ego 固定点复位
        self.ego.set_transform(self.ego_spawn_tf)
        try:
            self.ego.set_target_velocity(carla.Vector3D(0, 0, 0))
            self.ego.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
        except Exception:
            pass

        # 确保 autopilot 打开
        try:
            self.ego.set_autopilot(True, self.tm.get_port())
        except Exception:
            self.ego.set_autopilot(True)

        # 恢复/写入起步目标速度
        init_kmh = float(self.cfg.get("traffic", {}).get("speed", {}).get("min_kmh", 30.0))
        setattr(self.ego, "tm_target_speed_kmh", init_kmh)

        self.world.tick()

        self.sensor_mgr.reset_flags()
        self._update_spectator()

        obs = self.sensor_mgr.get_observation()
        info = {}
        return obs, info

    def step(self, action: int):
        self.step_count += 1

        # 1) 自车高层动作（TM）
        self.action_model.apply(self.ego, int(action))

        # 2) NPC 监督 & 速度策略（都不触发 tick）
        if bool(self.cfg.get("npc_supervisor", {}).get("enabled", True)):
            whitelist = set(int(x) for x in (self.cfg.get("carla", {}).get("spawn_filter", {}).get("whitelist_road_ids", []) or []))
            cmds = npc_supervisor_collect_commands(
                world=self.world,
                tm=self.tm,
                sup=self.npc_sup,
                whitelist_roads=whitelist,
                map_object=self.world.get_map(),
                cfg=self.cfg
            )
            if cmds:
                try:
                    self.client.apply_batch(cmds)
                except RuntimeError as e:
                    print(f"[NPC] apply_batch failed: {e}")

        # 周期性强制执行速度策略（NPC）
        enforce_speed_policy(self.world, self.tm, self.npc_sup, self.cfg, self.step_count)

        # 3) tick
        self.world.tick()

        # 4) 观测、奖励、终止
        obs = self.sensor_mgr.get_observation()
        reward, info = compute_reward(self.ego, self.world, obs, self.cfg)

        # Ego 是否离开白名单路段
        off_whitelist = False
        try:
            wp = self.world.get_map().get_waypoint(self.ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp is not None:
                whitelist = set(int(x) for x in (self.cfg.get("carla", {}).get("spawn_filter", {}).get("whitelist_road_ids", []) or []))
                off_whitelist = bool(whitelist) and int(wp.road_id) not in whitelist
        except Exception:
            pass
        info["off_whitelist"] = bool(off_whitelist)

        # 终止条件（按配置）
        end_cfg = (self.cfg.get("episode_end") or {})
        terminated = False
        if bool(end_cfg.get("end_on_collision", True)) and bool(info.get("collision", False)):
            terminated = True
        if bool(end_cfg.get("end_on_lane_invasion", True)) and bool(info.get("lane_invasion", False)):
            terminated = True
        if bool(end_cfg.get("end_on_leave_whitelist", True)) and off_whitelist:
            terminated = True

        truncated = self.step_count >= self.max_steps

        # 5) 渲染（绘制 Ego 标签）
        self.render()

        return obs, float(reward), terminated, truncated, info

    def render(self):
        self._update_spectator()
        dbg = self.cfg.get("debug", {}) or {}
        if bool(dbg.get("draw_ego_label", True)):
            try:
                loc = self.ego.get_transform().location + carla.Location(z=2.5)
                self.world.debug.draw_string(
                    loc, "EGO", draw_shadow=False,
                    color=carla.Color(0, 255, 0), life_time=0.06, persistent_lines=False
                )
            except Exception:
                pass

    def close(self):
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        except Exception:
            pass

        try:
            self.sensor_mgr.destroy()
        except Exception:
            pass

        for a in getattr(self, "_closures", []):
            try:
                a.destroy()
            except Exception:
                pass
        self._closures.clear()

        try:
            destroy_supervisor(self.world, self.npc_sup)
        except Exception:
            pass

        for a in self._actors[::-1]:
            try:
                a.destroy()
            except Exception:
                pass
        self._actors.clear()

    # ================= Helpers =================
    def _update_spectator(self):
        spec_cfg = self.cfg["carla"].get("spectator", {}) or {}
        follow = bool(spec_cfg.get("follow", True))
        if not self.render_enabled or not follow:
            return
        try:
            back = float(spec_cfg.get("back", 8.0))
            height = float(spec_cfg.get("height", 3.0))
            pitch = float(spec_cfg.get("pitch", -10.0))

            spect = self.world.get_spectator()
            tf = self.ego.get_transform()
            fwd = tf.get_forward_vector()
            up = carla.Vector3D(0, 0, 1)

            loc = tf.location - back * fwd + height * up
            rot = carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw)
            spect.set_transform(carla.Transform(loc, rot))
        except Exception:
            pass


def _tf_dist2(a: carla.Transform, b: carla.Transform) -> float:
    dx = a.location.x - b.location.x
    dy = a.location.y - b.location.y
    dz = a.location.z - b.location.z
    return dx * dx + dy * dy + dz * dz
