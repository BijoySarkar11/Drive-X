"""Camera + Depth + LiDAR 3D obstacle fusion, ego-compensated filtering, and heading stabilization."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FusedObstacle:
    track_id: int
    class_name: str
    confidence: float
    x: float  # base_link forward (m)
    y: float  # base_link left (m)
    z: float  # base_link up (m)
    sx: float
    sy: float
    sz: float
    vx_rel: float
    vy_rel: float
    distance: float
    heading: float
    is_stationary: bool


@dataclass
class _TrackState:
    t: float
    x: float
    y: float
    z: float
    fast_x: float
    fast_y: float
    anchor_x: float
    anchor_y: float
    sx: float
    sy: float
    sz: float
    wx: float  # Ground-frame velocity in base_link X (m/s)
    wy: float  # Ground-frame velocity in base_link Y (m/s)
    heading: float
    has_heading: bool
    is_stationary: bool
    move_streak: int
    stat_streak: int
    obs_count: int
    max_lat_speed: float = 0.0


class SensorFusionEngine:
    """Fuses 2D tracked boxes, depth image, and LiDAR 3D clusters into base_link."""

    def __init__(
        self,
        cam_x: float = 1.6,
        cam_y: float = 0.0,
        cam_z: float = 1.45,
        cam_pitch_deg: float = -5.0,
        lidar_match_radius_m: float = 2.8,
        vel_alpha: float = 0.35,
    ) -> None:
        self.cam_x = cam_x
        self.cam_y = cam_y
        self.cam_z = cam_z
        # CARLA pitch=-5 deg means camera tilts downward 5 deg (ROS +pitch = +5 deg)
        self.pitch_rad = -math.radians(cam_pitch_deg)
        self.lidar_match_radius_m = lidar_match_radius_m
        self.vel_alpha = vel_alpha
        self._state: Dict[int, _TrackState] = {}
        self._surround_state: Dict[int, _TrackState] = {}
        self._next_surround_id: int = 200000

    def depth_pixel_to_base_link(
        self,
        u: float,
        v: float,
        depth_m: float,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> Tuple[float, float, float]:
        """Back-project optical pixel (u, v, depth_m) into ego base_link (x, y, z)."""
        # Optical frame: Z forward, X right, Y down
        x_opt = (u - cx) * depth_m / max(1e-3, fx)
        y_opt = (v - cy) * depth_m / max(1e-3, fy)
        z_opt = depth_m

        # Unpitched camera body frame: x_c = z_opt, y_c = -x_opt, z_c = -y_opt
        xc = z_opt
        yc = -x_opt
        zc = -y_opt

        # Apply pitch rotation around +Y (ROS right-handed: +pitch tilts +X downward toward -Z)
        cp = math.cos(self.pitch_rad)
        sp = math.sin(self.pitch_rad)
        xb = cp * xc + sp * zc + self.cam_x
        yb = yc + self.cam_y
        zb = -sp * xc + cp * zc + self.cam_z
        return float(xb), float(yb), float(zb)

    def sample_box_depth(
        self,
        depth_img: np.ndarray,
        cx_px: float,
        cy_px: float,
        w_px: float,
        h_px: float,
        use_full_fallback: bool = False,
    ) -> Optional[float]:
        """Median valid depth inside central 40% of box (expanding to 80% foreground for small traffic lights)."""
        h_img, w_img = depth_img.shape[:2]
        x1 = max(0, int(cx_px - 0.2 * w_px))
        x2 = min(w_img, int(cx_px + 0.2 * w_px) + 1)
        y1 = max(0, int(cy_px - 0.2 * h_px))
        y2 = min(h_img, int(cy_px + 0.2 * h_px) + 1)
        if x2 > x1 and y2 > y1:
            patch = depth_img[y1:y2, x1:x2]
            valid = patch[np.isfinite(patch) & (patch > 0.4) & (patch < 120.0)]
            if valid.size > 0:
                return float(np.median(valid))
        if not use_full_fallback:
            return None
        fx1 = max(0, int(cx_px - 0.4 * w_px))
        fx2 = min(w_img, int(cx_px + 0.4 * w_px) + 1)
        fy1 = max(0, int(cy_px - 0.4 * h_px))
        fy2 = min(h_img, int(cy_px + 0.4 * h_px) + 1)
        if fx2 <= fx1 or fy2 <= fy1:
            return None
        patch = depth_img[fy1:fy2, fx1:fx2]
        valid = patch[np.isfinite(patch) & (patch > 0.4) & (patch < 120.0)]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, 25))

    def _update_track_state(
        self,
        state_map: Dict[int, _TrackState],
        tid: int,
        timestamp_s: float,
        bx: float,
        by: float,
        bz: float,
        sx: float,
        sy: float,
        sz: float,
        ego_vx: float,
        ego_wz: float,
        radar_vel_hint: Optional[Tuple[float, float]] = None,
    ) -> _TrackState:
        """Create or update an ego-compensated track state with optional surround radar Doppler hint."""
        st = state_map.get(tid)
        if st is None:
            st = _TrackState(
                t=timestamp_s,
                x=bx,
                y=by,
                z=bz,
                fast_x=bx,
                fast_y=by,
                anchor_x=bx,
                anchor_y=by,
                sx=sx,
                sy=sy,
                sz=sz,
                wx=0.0,
                wy=0.0,
                heading=0.0,
                has_heading=False,
                is_stationary=True,
                move_streak=0,
                stat_streak=3,
                obs_count=1,
            )
            state_map[tid] = st
            return st

        dt = timestamp_s - st.t
        if 0.005 < dt < 0.6:
            dtheta = ego_wz * dt
            c_d, s_d = math.cos(dtheta), math.sin(dtheta)

            def _ego_shift(px_i: float, py_i: float) -> Tuple[float, float]:
                dx_e = px_i - ego_vx * dt
                return (c_d * dx_e + s_d * py_i, -s_d * dx_e + c_d * py_i)

            ego_px, ego_py = _ego_shift(st.x, st.y)
            ego_fx, ego_fy = _ego_shift(st.fast_x, st.fast_y)
            ego_ax, ego_ay = _ego_shift(st.anchor_x, st.anchor_y)
            wx_rot = c_d * st.wx + s_d * st.wy
            wy_rot = -s_d * st.wx + c_d * st.wy

            if st.has_heading and abs(dtheta) > 1e-6:
                st.heading = math.atan2(
                    math.sin(st.heading - dtheta),
                    math.cos(st.heading - dtheta),
                )

            fast_alpha = 0.45
            fast_x_new = ego_fx + fast_alpha * (bx - ego_fx)
            fast_y_new = ego_fy + fast_alpha * (by - ego_fy)
            inst_wx = max(-35.0, min(35.0, (fast_x_new - ego_fx) / dt))
            inst_wy = max(-20.0, min(20.0, (fast_y_new - ego_fy) / dt))
            if radar_vel_hint is not None:
                inst_wx = 0.75 * inst_wx + 0.25 * radar_vel_hint[0]
                inst_wy = 0.75 * inst_wy + 0.25 * radar_vel_hint[1]

            if st.obs_count == 1:
                wx, wy = inst_wx, inst_wy
            else:
                v_alpha = self.vel_alpha if not st.is_stationary else 0.16
                wx = v_alpha * inst_wx + (1.0 - v_alpha) * wx_rot
                wy = v_alpha * inst_wy + (1.0 - v_alpha) * wy_rot

            if st.obs_count >= 2 and not st.is_stationary:
                pred_x = ego_px + wx * dt
                pred_y = ego_py + wy * dt
            else:
                pred_x = ego_px
                pred_y = ego_py

            rx = bx - pred_x
            ry = by - pred_y
            innov = math.hypot(rx, ry)

            if st.is_stationary:
                if innov < 0.12:
                    pos_alpha = 0.08
                elif innov < 0.45:
                    pos_alpha = 0.16
                else:
                    pos_alpha = 0.35
            else:
                pos_alpha = 0.35 if innov < 0.50 else 0.55

            x_s = pred_x + pos_alpha * rx
            y_s = pred_y + pos_alpha * ry
            z_s = 0.25 * bz + 0.75 * st.z
            sx_s = 0.18 * sx + 0.82 * st.sx
            sy_s = 0.18 * sy + 0.82 * st.sy
            sz_s = 0.18 * sz + 0.82 * st.sz

            disp = math.hypot(x_s - ego_ax, y_s - ego_ay)
            abs_speed = math.hypot(wx, wy)
            if st.is_stationary:
                # Require sustained speed AND real ground displacement before unlocking heading
                if abs_speed < 0.75 and disp < 0.65:
                    ego_ax = ego_ax + 0.15 * (x_s - ego_ax)
                    ego_ay = ego_ay + 0.15 * (y_s - ego_ay)
                lateral_spike = abs(wy) > 1.45 * max(0.7, abs(wx)) and disp < 1.80
                move_streak = (
                    (st.move_streak + 1)
                    if (abs_speed >= 2.25 and disp >= 1.25 and not lateral_spike)
                    else 0
                )
                stat_streak = 0
                is_stat = move_streak < 4
                if not is_stat:
                    move_streak = 0
            else:
                stat_streak = st.stat_streak + 1 if abs_speed < 0.70 else 0
                move_streak = 0
                is_stat = stat_streak >= 3
                if is_stat:
                    stat_streak = 0
                    ego_ax, ego_ay = x_s, y_s

            heading = st.heading
            has_heading = st.has_heading
            max_lat = st.max_lat_speed
            if not is_stat and abs_speed >= 2.80:
                max_lat = max(max_lat, abs(wy))
            # Only learn/update heading during strong sustained motion; ignore braking lateral noise
            lateral_noise = abs(wy) > 1.15 * max(0.9, abs(wx)) and abs(wy) < 3.40
            if not is_stat and abs_speed >= 2.80 and disp >= 1.25 and not lateral_noise:
                raw_hdg = math.atan2(wy, wx)
                if not has_heading:
                    heading = raw_hdg
                    has_heading = True
                else:
                    diff = math.atan2(math.sin(raw_hdg - heading), math.cos(raw_hdg - heading))
                    ang = heading + 0.18 * diff
                    heading = math.atan2(math.sin(ang), math.cos(ang))
            elif is_stat and has_heading and max_lat < 3.20 and abs(math.sin(heading)) > 0.60:
                # Road-aligned vehicle cannot stop sideways unless it genuinely drove cross-street
                heading = 0.0 if math.cos(heading) >= 0.0 else math.pi

            st.t = timestamp_s
            st.x, st.y, st.z = x_s, y_s, z_s
            st.fast_x, st.fast_y = fast_x_new, fast_y_new
            st.anchor_x, st.anchor_y = ego_ax, ego_ay
            st.sx, st.sy, st.sz = sx_s, sy_s, sz_s
            st.wx, st.wy = wx, wy
            st.heading = heading
            st.has_heading = has_heading
            st.is_stationary = is_stat
            st.move_streak = move_streak
            st.stat_streak = stat_streak
            st.max_lat_speed = max_lat
            st.obs_count += 1
        elif dt >= 0.6:
            st.x, st.y, st.z = bx, by, bz
            st.fast_x, st.fast_y = bx, by
            st.anchor_x, st.anchor_y = bx, by
            st.sx, st.sy, st.sz = sx, sy, sz
            st.wx, st.wy = 0.0, 0.0
            st.is_stationary = True
            st.move_streak = 0
            st.stat_streak = 3
            st.max_lat_speed = 0.0
            st.t = timestamp_s
        else:
            st.t = timestamp_s
        return st

    @staticmethod
    def _estimate_radar_vel_hint(
        lx: float,
        ly: float,
        lsx: float,
        lsy: float,
        ego_vx: float,
        radar_pts: Optional[np.ndarray],
    ) -> Optional[Tuple[float, float]]:
        """Estimate world-frame velocity vector along target azimuth from nearby radar Doppler points."""
        if radar_pts is None or radar_pts.size == 0:
            return None
        hx = max(1.2, 0.5 * lsx + 0.9)
        hy = max(1.2, 0.5 * lsy + 0.9)
        mask = (np.abs(radar_pts[:, 0] - lx) <= hx) & (np.abs(radar_pts[:, 1] - ly) <= hy)
        sub = radar_pts[mask]
        if sub.shape[0] < 2:
            return None
        r = float(math.hypot(lx, ly))
        if r < 0.8:
            return None
        ux, uy = lx / r, ly / r
        radial_med = float(np.median(sub[:, 3]))
        # radial_vel = (wx - ego_vx)*ux + wy*uy -> ground speed projected onto ray:
        v_proj = radial_med + ego_vx * ux
        return (v_proj * ux, v_proj * uy)

    @staticmethod
    def _match_rear_class(
        lx: float,
        ly: float,
        rear_dets: Optional[List[Tuple[str, float, float]]],
    ) -> Optional[Tuple[str, float]]:
        if not rear_dets or lx >= -1.0:
            return None
        cluster_ang = math.atan2(ly, lx)
        best: Optional[Tuple[str, float]] = None
        best_err = 0.30
        for cls_name, conf, bearing in rear_dets:
            err = abs(math.atan2(math.sin(cluster_ang - bearing), math.cos(cluster_ang - bearing)))
            if err < best_err:
                best_err = err
                best = (cls_name, conf)
        return best

    def fuse(
        self,
        timestamp_s: float,
        ego_vx: float,
        tracks_2d: List[Tuple[int, str, float, float, float, float, float]],  # id, cls, conf, u, v, w, h
        depth_img: Optional[np.ndarray],
        intrinsics: Optional[Tuple[float, float, float, float]],  # fx, fy, cx, cy
        lidar_boxes: List[Tuple[float, float, float, float, float, float]],  # cx, cy, cz, sx, sy, sz
        ego_wz: float = 0.0,
        rear_dets: Optional[List[Tuple[str, float, float]]] = None,  # cls, conf, bearing_rad
        radar_pts: Optional[np.ndarray] = None,  # Nx4 [x, y, z, radial_vel]
    ) -> List[FusedObstacle]:
        results: List[FusedObstacle] = []
        used_lidar = set()
        lat_match_max = min(1.65, max(1.2, 0.6 * self.lidar_match_radius_m))

        for tid, cls_name, conf, u, v, w_px, h_px in tracks_2d:
            pos_cam: Optional[Tuple[float, float, float]] = None
            if depth_img is not None and intrinsics is not None:
                d = self.sample_box_depth(
                    depth_img, u, v, w_px, h_px, use_full_fallback=("traffic_light" in cls_name)
                )
                if d is not None:
                    pos_cam = self.depth_pixel_to_base_link(u, v, d, *intrinsics)

            if pos_cam is None:
                continue

            bx, by, bz = pos_cam
            sx, sy, sz = 4.2, 1.85, 1.5
            if "pedestrian" in cls_name:
                sx, sy, sz = 0.7, 0.7, 1.7

            # Associate nearest unmatched LiDAR 3D cluster using lane-safe lateral gating
            best_li = -1
            best_d = self.lidar_match_radius_m
            for li, lbox in enumerate(lidar_boxes):
                if li in used_lidar:
                    continue
                if abs(lbox[1] - by) > lat_match_max:
                    continue
                dist_cl = math.hypot(lbox[0] - bx, lbox[1] - by)
                if dist_cl < best_d:
                    best_d = dist_cl
                    best_li = li

            if best_li >= 0 and "traffic_light" not in cls_name:
                used_lidar.add(best_li)
                lx, ly, lz, lsx, lsy, lsz = lidar_boxes[best_li]
                bx, by, bz = 0.7 * lx + 0.3 * bx, 0.7 * ly + 0.3 * by, lz
                sx, sy, sz = lsx, lsy, lsz

            st = self._update_track_state(
                self._state, tid, timestamp_s, bx, by, bz, sx, sy, sz, ego_vx, ego_wz
            )

            vx_rel = st.wx - ego_vx + ego_wz * st.y
            vy_rel = st.wy - ego_wz * st.x
            dist = math.hypot(st.x, st.y)
            results.append(
                FusedObstacle(
                    track_id=tid,
                    class_name=cls_name,
                    confidence=conf,
                    x=st.x,
                    y=st.y,
                    z=st.z,
                    sx=st.sx,
                    sy=st.sy,
                    sz=st.sz,
                    vx_rel=vx_rel,
                    vy_rel=vy_rel,
                    distance=dist,
                    heading=st.heading,
                    is_stationary=st.is_stationary,
                )
            )

        # Surround 360° tracking (side blind-spot + rear) combining LiDAR, surround Radar, and Rear Camera
        used_surround_ids = set()
        for li, (lx, ly, lz, lsx, lsy, lsz) in enumerate(lidar_boxes):
            if li in used_lidar:
                continue

            in_side_or_rear = (
                (-26.0 <= lx <= -0.3 and abs(ly) <= 7.8)
                or (-4.0 <= lx <= 3.0 and 1.3 <= abs(ly) <= 7.8)
            )
            max_dim = max(lsx, lsy)
            min_dim = min(lsx, lsy)
            is_fence_strip = (max_dim > 4.9 and min_dim < 1.15) or (abs(ly) >= 5.2 and min_dim < 1.2)
            vehicle_sized = (1.35 <= max_dim <= 8.8) and (0.80 <= lsz <= 3.4) and not is_fence_strip

            rear_cls = self._match_rear_class(lx, ly, rear_dets)
            if in_side_or_rear and (vehicle_sized or rear_cls is not None):
                # Associate to existing surround track using ego-compensated position prediction
                best_sid = -1
                best_sd = 2.6
                for sid, prev in self._surround_state.items():
                    if sid in used_surround_ids:
                        continue
                    dt_s = max(0.0, min(0.5, timestamp_s - prev.t))
                    pred_sx = prev.x + (prev.wx - ego_vx + ego_wz * prev.y) * dt_s
                    pred_sy = prev.y + (prev.wy - ego_wz * prev.x) * dt_s
                    d_s = math.hypot(lx - pred_sx, ly - pred_sy)
                    if d_s < best_sd:
                        best_sd = d_s
                        best_sid = sid
                if best_sid < 0:
                    best_sid = self._next_surround_id
                    self._next_surround_id += 1
                used_surround_ids.add(best_sid)

                if rear_cls is not None:
                    cls_out, conf_out = rear_cls
                else:
                    cls_out = "truck" if (max_dim >= 5.4 or lsz >= 2.15) else "car"
                    conf_out = 0.78
                rvel = self._estimate_radar_vel_hint(lx, ly, lsx, lsy, ego_vx, radar_pts)
                st = self._update_track_state(
                    self._surround_state,
                    best_sid,
                    timestamp_s,
                    lx,
                    ly,
                    lz,
                    lsx,
                    lsy,
                    lsz,
                    ego_vx,
                    ego_wz,
                    radar_vel_hint=rvel,
                )
                vx_rel = st.wx - ego_vx + ego_wz * st.y
                vy_rel = st.wy - ego_wz * st.x
                results.append(
                    FusedObstacle(
                        track_id=best_sid,
                        class_name=cls_out,
                        confidence=conf_out,
                        x=st.x,
                        y=st.y,
                        z=st.z,
                        sx=st.sx,
                        sy=st.sy,
                        sz=st.sz,
                        vx_rel=vx_rel,
                        vy_rel=vy_rel,
                        distance=math.hypot(st.x, st.y),
                        heading=st.heading,
                        is_stationary=st.is_stationary,
                    )
                )
                continue

            in_front = 0.5 <= lx <= 50.0 and abs(ly) <= 6.0
            in_rear = -10.0 <= lx <= -0.5 and abs(ly) <= 1.6
            if not (in_front or in_rear):
                continue
            results.append(
                FusedObstacle(
                    track_id=100000 + li,
                    class_name="obstacle",
                    confidence=0.65,
                    x=lx,
                    y=ly,
                    z=lz,
                    sx=lsx,
                    sy=lsy,
                    sz=lsz,
                    vx_rel=-ego_vx,
                    vy_rel=0.0,
                    distance=math.hypot(lx, ly),
                    heading=0.0,
                    is_stationary=True,
                )
            )

        # Prune stale track velocity states older than 3s
        for smap in (self._state, self._surround_state):
            stale = [k for k, v in smap.items() if (timestamp_s - v.t) > 3.0]
            for k in stale:
                del smap[k]

        return results
