# envs/carla_env.py

from __future__ import annotations

import random
import time
from typing import List, Optional, Dict, Any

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
    npc_supervisor_collect_commands,  # ← 改：改为“收集命令”的接口
    destroy_supervisor,
)
from utils.carla_compat import check_version_compat


class CarlaEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, cfg: Dict[str, Any], eval_mode: bool = False, render: bool = False):
        super().__init__()
        self.cfg = cfg
        self.eval_mode = bool(eval_mode)
        self.render_enabled = bool(render)

        # ---------- Connect to CARLA ----------
        host = cfg["carla"].get("host", "localhost")
        port = int(cfg["carla"]["eval_port"] if self.eval_mode else cfg["carla"]["port"])
        self.client = carla.Client(host, port)
        self.client.set_timeout(20.0)

        # === 版本兼容检查（可控是否抛错） ===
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

        desired_town = town
        if load_optimized and town == "Town04":
            desired_town = "Town04_Opt"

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

        # ---------- Closures / Air-walls ----------
        self._closures: List[carla.Actor] = []
        clos_cfg = (cfg["carla"].get("closures", {}) or {})
        if bool(clos_cfg.get("enabled", False)):
            self._closures = build_closures_from_cfg(self.world, self.world.get_map(), clos_cfg)

        # ---------- Action model ----------
        self.action_model = build_action_model(cfg)

        # ---------- Spawn filter & pool ----------
        sfcfg = cfg["carla"].get("spawn_filter", {}) or {}
        self.spawn_pool = get_filtered_spawn_points(self.world, sfcfg)
        print(f"[Init] 启用的出生点数量: {len(self.spawn_pool)}")
        if not self.spawn_pool:
            self.spawn_pool = self.world.get_map().get_spawn_points()

        # ---------- Traffic Manager & NPCs ----------
        tm_port = int(cfg["traffic"]["tm_eval_port"] if self.eval_mode else cfg["traffic"]["tm_port"])
        self.tm = self.client.get_trafficmanager(tm_port)

        # 生成 NPC + supervisor
        self.traffic_actors, self.npc_sup = setup_traffic(
            world=self.world,
            tm=self.tm,
            cfg=cfg,
            respawn_pool=self.spawn_pool,
            client=self.client
        )
        self._actors: List[carla.Actor] = []
        self._actors.extend(self.traffic_actors)

        # ---------- Warmup（让交通流先跑一段时间） ----------
        wcfg = cfg.get("warmup", {}) or {}
        if bool(wcfg.get("enabled", False)):
            sec = float(wcfg.get("seconds", 60))
            dt = float(cfg["carla"].get("fixed_delta_seconds", 0.05))
            ticks = max(0, int(sec / max(dt, 1e-6)))
            if ticks > 0:
                print(f"[Warmup] 预热 {sec:.1f}s（{ticks} ticks）以稳定车流…")
                for _ in range(ticks):
                    self.world.tick()

        # ---------- Ego vehicle ----------
        bp_lib = self.world.get_blueprint_library()
        ego_candidates = bp_lib.filter("vehicle.*model3*") or bp_lib.filter("vehicle.*")
        ego_bp = ego_candidates[0]
        ego_bp.set_attribute("role_name", "ego")

        random.shuffle(self.spawn_pool)
        self.ego = self.world.try_spawn_actor(ego_bp, self.spawn_pool[0])
        if self.ego is None:
            sp_all = self.world.get_map().get_spawn_points()
            random.shuffle(sp_all)
            for sp in sp_all:
                self.ego = self.world.try_spawn_actor(ego_bp, sp)
                if self.ego is not None:
                    break
        if self.ego is None:
            raise RuntimeError("Failed to spawn ego vehicle.")
        self._actors.append(self.ego)

        # ---------- Sensors ----------
        self.sensor_mgr = SensorManager(self.world, self.ego, cfg)
        self.sensor_mgr.spawn_all()

        # ---------- Gym API ----------
        self.action_space: spaces.Space = self.action_model.space
        obs_dim = int(self.sensor_mgr.obs_dim)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # ---------- Episode control ----------
        self.step_count = 0
        self.max_steps = int(cfg["train"].get("max_steps", 1500))

        # spectator 初始位姿
        self._update_spectator()

    # ======================================================================
    # Gymnasium API
    # ======================================================================
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.step_count = 0

        # ego respawn（复用同一个 world 与 traffic）
        random.shuffle(self.spawn_pool)
        self.ego.set_transform(self.spawn_pool[0])
        try:
            self.ego.set_target_velocity(carla.Vector3D(0, 0, 0))
            self.ego.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
        except Exception:
            pass

        self.world.tick()

        self.sensor_mgr.reset_flags()
        self._update_spectator()

        obs = self.sensor_mgr.get_observation()
        info = {}
        return obs, info

    def step(self, action: int):
        self.step_count += 1

        # 1) 应用自车控制
        self.action_model.apply(self.ego, int(action))

        # 2) 收集 NPC 监督命令（离开白名单/碰撞回传），统一由环境提交（不触发 tick）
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
                    # 重要：不触发 tick，由环境统一掌控时钟
                    self.client.apply_batch(cmds)
                except RuntimeError as e:
                    print(f"[NPC] apply_batch failed: {e}")

        # 3) 推进世界（唯一 tick 入口）
        self.world.tick()

        # 4) 观测、奖励、终止
        obs = self.sensor_mgr.get_observation()
        reward, info = compute_reward(self.ego, self.world, obs, self.cfg)
        terminated = bool(info.get("collision", False))
        truncated = self.step_count >= self.max_steps

        # 5) 渲染：跟随机位
        self.render()

        return obs, float(reward), terminated, truncated, info

    def render(self):
        self._update_spectator()

    def close(self):
        # world back to async
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        except Exception:
            pass

        # sensors
        try:
            self.sensor_mgr.destroy()
        except Exception:
            pass

        # closures
        for a in getattr(self, "_closures", []):
            try:
                a.destroy()
            except Exception:
                pass
        self._closures.clear()

        # NPC supervisor (sensors etc.)
        try:
            destroy_supervisor(self.world, self.npc_sup)
        except Exception:
            pass

        # all actors
        for a in self._actors[::-1]:
            try:
                a.destroy()
            except Exception:
                pass
        self._actors.clear()

    # ======================================================================
    # Helpers
    # ======================================================================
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
