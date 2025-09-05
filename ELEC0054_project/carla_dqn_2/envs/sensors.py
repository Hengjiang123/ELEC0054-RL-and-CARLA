# envs/sensors.py
import carla
import numpy as np

class SensorManager:
    """
    统一管理观测构建：
    - mode: vector / radar / lidar（三选一）
    - 永远挂载：collision & lane_invasion（用于奖励/终止）
    """
    def __init__(self, world: carla.World, ego: carla.Actor, cfg: dict):
        self.world = world
        self.ego = ego
        self.cfg = cfg
        self.mode = (cfg["carla"]["sensors"]["mode"] or "vector").lower()
        self.sensors = []
        self.obs_dim = None
        self._radar_vec = None
        self._lidar_vec = None

    # ---------- lifecycle ----------
    def spawn_all(self):
        # primary observation
        if self.mode == "vector":
            self.obs_dim = 12
        elif self.mode == "radar":
            self.obs_dim = 12 + 8
            self._spawn_radar()
        elif self.mode == "lidar":
            self.obs_dim = 12 + 64
            self._spawn_lidar()
        else:
            raise ValueError(f"Unknown sensor mode: {self.mode}")

        # events
        self._spawn_collision()
        self._spawn_lane_invasion()

    def reset_flags(self):
        setattr(self.ego, "collision_flag", False)
        # 注意：lane_invasion_flag 仅在跨越“实线”时才置位
        setattr(self.ego, "lane_invasion_flag", False)
        setattr(self.ego, "_last_front_dist", None)
        self._radar_vec = None
        self._lidar_vec = None

    def destroy(self):
        for s in self.sensors:
            try:
                s.stop()
            except Exception:
                pass
            try:
                s.destroy()
            except Exception:
                pass
        self.sensors.clear()

    # ---------- events ----------
    def _spawn_collision(self):
        bp = self.world.get_blueprint_library().find("sensor.other.collision")
        s = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.ego)
        s.listen(lambda event: setattr(self.ego, "collision_flag", True))
        self.sensors.append(s)

    def _spawn_lane_invasion(self):
        """
        仅当跨越“实线”（Solid 系）时，才置位 lane_invasion_flag。
        允许跨越“虚线”（Broken）用于换道，不触发结束。
        """
        bp = self.world.get_blueprint_library().find("sensor.other.lane_invasion")
        s = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.ego)

        SOLID_TYPES = {
            carla.LaneMarkingType.Solid,
            carla.LaneMarkingType.SolidSolid,
            carla.LaneMarkingType.SolidBroken,
            carla.LaneMarkingType.BrokenSolid,
        }

        def _cb(event):
            try:
                marks = getattr(event, "crossed_lane_markings", []) or []
                is_solid = any(
                    getattr(m, "type", None) in SOLID_TYPES
                    for m in marks
                )
                if is_solid:
                    setattr(self.ego, "lane_invasion_flag", True)
            except Exception:
                # 容错：若读取失败，不置位
                pass

        s.listen(_cb)
        self.sensors.append(s)

    # ---------- radar ----------
    def _spawn_radar(self):
        bp = self.world.get_blueprint_library().find("sensor.other.radar")
        rcfg = self.cfg["carla"]["sensors"]["radar"]
        bp.set_attribute("horizontal_fov", str(rcfg.get("horizontal_fov", 35)))
        bp.set_attribute("vertical_fov", str(rcfg.get("vertical_fov", 5)))
        bp.set_attribute("range", str(rcfg.get("range", 80)))
        t = carla.Transform(carla.Location(x=2.0, z=1.0))
        s = self.world.spawn_actor(bp, t, attach_to=self.ego)

        def _cb(data):
            pts = [(d.depth, d.azimuth, d.velocity) for d in data]
            if not pts:
                self._radar_vec = np.zeros(8, dtype=np.float32)
                return
            pts = np.array(pts, dtype=np.float32)
            az = pts[:, 1]; depth = pts[:, 0]; vel = pts[:, 2]
            sectors = [
                (-0.25, 0.25),    # front
                (0.25, 0.75),     # right-front
                (-0.75, -0.25),   # left-front
                (2.3, -2.3),      # rear (wrap)
            ]
            out = []
            for lo, hi in sectors:
                if lo < hi:
                    mask = (az >= lo) & (az < hi)
                else:
                    mask = (az >= lo) | (az < hi)
                if np.any(mask):
                    min_r = float(np.min(depth[mask]))
                    mean_v = float(np.mean(vel[mask]))
                else:
                    min_r = float(rcfg.get("range", 80))
                    mean_v = 0.0
                out.extend([min_r, mean_v])
            self._radar_vec = np.array(out, dtype=np.float32)

        s.listen(_cb)
        self.sensors.append(s)

    # ---------- lidar ----------
    def _spawn_lidar(self):
        bp = self.world.get_blueprint_library().find("sensor.lidar.ray_cast")
        lcfg = self.cfg["carla"]["sensors"]["lidar"]
        bp.set_attribute("range", str(lcfg.get("range", 80)))
        bp.set_attribute("channels", str(lcfg.get("channels", 32)))
        bp.set_attribute("rotation_frequency", str(lcfg.get("rotation_frequency", 10)))
        bp.set_attribute("points_per_second", str(lcfg.get("points_per_second", 20000)))
        t = carla.Transform(carla.Location(x=0.0, z=2.5))
        s = self.world.spawn_actor(bp, t, attach_to=self.ego)

        def _cb(data):
            pts = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)[:, :3]
            if pts.size == 0:
                self._lidar_vec = np.zeros(64, dtype=np.float32)
                return
            xy = pts[:, :2]
            r = np.linalg.norm(xy, axis=1)
            ang = np.arctan2(xy[:, 1], xy[:, 0])  # [-pi, pi]
            rbins = np.linspace(0, lcfg.get("range", 80), 9)   # 8 radial bins
            abins = np.linspace(-np.pi, np.pi, 9)              # 8 angular bins
            hist, _, _ = np.histogram2d(r, ang, bins=[rbins, abins])
            hist = hist.astype(np.float32).ravel()
            if hist.max() > 0:
                hist = hist / hist.max()
            self._lidar_vec = hist

        s.listen(_cb)
        self.sensors.append(s)

    # ---------- observation ----------
    def get_observation(self) -> np.ndarray:
        base = self._vector_features()  # 12-dim base
        if self.mode == "vector":
            return base
        elif self.mode == "radar":
            rv = self._radar_vec if self._radar_vec is not None else np.zeros(8, dtype=np.float32)
            return np.concatenate([base, rv], axis=0)
        elif self.mode == "lidar":
            lv = self._lidar_vec if self._lidar_vec is not None else np.zeros(64, dtype=np.float32)
            return np.concatenate([base, lv], axis=0)

    # ---------- vector base (12 dims) ----------
    def _vector_features(self) -> np.ndarray:
        # 1) speed
        v = self.ego.get_velocity()
        speed = float(np.hypot(v.x, v.y))

        # 2) lane center offset & yaw error
        m = self.world.get_map()
        ego_tf = self.ego.get_transform()
        wp = m.get_waypoint(ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        right = ego_tf.get_right_vector()
        delta = ego_tf.location - wp.transform.location
        lane_off = delta.x * right.x + delta.y * right.y + delta.z * right.z
        yaw_wp = np.deg2rad(wp.transform.rotation.yaw)
        yaw_ego = np.deg2rad(ego_tf.rotation.yaw)
        yaw_err = float(np.arctan2(np.sin(yaw_ego - yaw_wp), np.cos(yaw_ego - yaw_wp)))

        # 3) nearest front/rear in same lane
        d_front, rel_v_front, d_rear, rel_v_rear = self._nearest_same_lane(wp)

        # 4) simple time gap proxy
        ttc = d_front / max(speed, 0.1)

        return np.array(
            [speed, lane_off, yaw_err, d_front, rel_v_front, d_rear, rel_v_rear, ttc,
             float(getattr(self.ego, "lane_invasion_flag", False)),
             float(getattr(self.ego, "collision_flag", False)),
             float(wp.lane_id),
             float(wp.road_id)],
            dtype=np.float32
        )

    def _nearest_same_lane(self, wp: carla.Waypoint):
        ego_loc = self.ego.get_location()
        ego_vel = self.ego.get_velocity()
        ego_speed = float(np.hypot(ego_vel.x, ego_vel.y))
        forward = wp.transform.get_forward_vector()

        min_front = 1e9; rv_front = 0.0
        min_rear  = 1e9; rv_rear  = 0.0

        for v in self.world.get_actors().filter("vehicle.*"):
            if v.id == self.ego.id:
                continue
            v_wp = self.world.get_map().get_waypoint(v.get_location(), project_to_road=True,
                                                     lane_type=carla.LaneType.Driving)
            if (v_wp.road_id != wp.road_id) or (v_wp.lane_id != wp.lane_id):
                continue
            d = v.get_location() - ego_loc
            longi = d.x * forward.x + d.y * forward.y + d.z * forward.z
            dist = float(np.hypot(d.x, d.y))
            vv = v.get_velocity()
            v_speed = float(np.hypot(vv.x, vv.y))
            if longi > 0:  # front
                if dist < min_front:
                    min_front = dist
                    rv_front = v_speed - ego_speed
            else:          # rear
                if dist < min_rear:
                    min_rear = dist
                    rv_rear = v_speed - ego_speed

        if min_front == 1e9: min_front = 120.0
        if min_rear  == 1e9: min_rear  = 120.0
        return min_front, rv_front, min_rear, rv_rear
