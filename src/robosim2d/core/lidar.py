"""2D LiDARセンサーモデル"""

import numpy as np


class Lidar2D:
    """2D LiDARセンサー

    指定されたFOV内でレイキャストを行い、障害物までの距離を計測する。
    レイ-セグメント交差とレイ-円交差の両方をベクトル化して高速に処理。

    Attributes:
        num_rays: レイの数
        max_range: 最大検出距離 [m]
        min_range: 最小検出距離 [m]
        fov: 視野角 [rad]
        offset_x: センサーオフセットX（ロボットローカル座標）
        offset_y: センサーオフセットY（ロボットローカル座標）
    """

    def __init__(
        self,
        num_rays: int = 1081,
        max_range: float = 30.0,
        min_range: float = 0.1,
        fov: float = 2 * np.pi,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ):
        self.num_rays = num_rays
        self.max_range = max_range
        self.min_range = min_range
        self.fov = fov
        self.offset_x = offset_x
        self.offset_y = offset_y

        self.angles = np.linspace(-fov / 2, fov / 2, num_rays, endpoint=False)
        self._local_cos = np.cos(self.angles)
        self._local_sin = np.sin(self.angles)

    def scan(
        self,
        sensor_x: float,
        sensor_y: float,
        sensor_yaw: float,
        edges: list[tuple[np.ndarray, np.ndarray]],
        circles: list[tuple[float, float, float]] | None = None,
    ) -> np.ndarray:
        """LiDARスキャンを実行

        Args:
            sensor_x: センサーのX座標
            sensor_y: センサーのY座標
            sensor_yaw: センサーの向き [rad]
            edges: 障害物の辺リスト [(start, end), ...]
            circles: 円障害物リスト [(cx, cy, radius), ...]

        Returns:
            各レイの距離値 (num_rays,) の配列
        """
        cos_yaw = np.cos(sensor_yaw)
        sin_yaw = np.sin(sensor_yaw)

        # センサー位置（オフセット適用）
        sx = sensor_x + self.offset_x * cos_yaw - self.offset_y * sin_yaw
        sy = sensor_y + self.offset_x * sin_yaw + self.offset_y * cos_yaw

        # 全レイの方向ベクトル（ワールド座標系）
        ray_dirs_x = cos_yaw * self._local_cos - sin_yaw * self._local_sin
        ray_dirs_y = sin_yaw * self._local_cos + cos_yaw * self._local_sin

        # 線分との交差
        ranges = self._scan_edges(sx, sy, ray_dirs_x, ray_dirs_y, edges)

        # 円との交差
        if circles:
            ranges_circles = self._scan_circles(
                sx, sy, ray_dirs_x, ray_dirs_y, circles
            )
            ranges = np.minimum(ranges, ranges_circles)

        return ranges

    def _scan_edges(
        self,
        sx: float,
        sy: float,
        ray_dirs_x: np.ndarray,
        ray_dirs_y: np.ndarray,
        edges: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """レイ-セグメント交差（ベクトル化）"""
        if not edges:
            return np.full(self.num_rays, self.max_range)

        seg_starts = np.array([e[0] for e in edges])
        seg_ends = np.array([e[1] for e in edges])
        seg_vecs = seg_ends - seg_starts

        # ブロードキャスト用に形状調整
        ray_dx = ray_dirs_x[:, np.newaxis]  # (num_rays, 1)
        ray_dy = ray_dirs_y[:, np.newaxis]
        seg_vx = seg_vecs[:, 0]  # (num_edges,)
        seg_vy = seg_vecs[:, 1]

        # クロス積: ray_dir × seg_vec (num_rays, num_edges)
        cross = ray_dx * seg_vy - ray_dy * seg_vx

        # diff = seg_start - sensor_origin
        diff_x = seg_starts[:, 0] - sx
        diff_y = seg_starts[:, 1] - sy

        # t = (diff × seg_vec) / cross
        t_numer = diff_x * seg_vy - diff_y * seg_vx
        # u = (diff × ray_dir) / cross
        u_numer = diff_x[np.newaxis, :] * ray_dy - \
            diff_y[np.newaxis, :] * ray_dx

        cross_safe = np.where(np.abs(cross) < 1e-10, 1e-10, cross)
        t = t_numer / cross_safe  # (num_rays, num_edges)
        u = u_numer / cross_safe

        valid = (
            (t >= self.min_range)
            & (u >= 0) & (u <= 1)
            & (np.abs(cross) >= 1e-10)
        )

        t_valid = np.where(valid, t, self.max_range)
        ranges = np.min(t_valid, axis=1)
        return np.clip(ranges, self.min_range, self.max_range)

    def _scan_circles(
        self,
        sx: float,
        sy: float,
        ray_dirs_x: np.ndarray,
        ray_dirs_y: np.ndarray,
        circles: list[tuple[float, float, float]],
    ) -> np.ndarray:
        """レイ-円交差（ベクトル化）

        各レイについて、レイ原点(sx, sy) + t * (dx, dy) が円(cx, cy, r)と
        交差するtを二次方程式で求める。
        """
        if not circles:
            return np.full(self.num_rays, self.max_range)

        circles_arr = np.array(circles)  # (num_circles, 3)
        cx = circles_arr[:, 0]  # (num_circles,)
        cy = circles_arr[:, 1]
        cr = circles_arr[:, 2]

        # レイ原点から円中心へのベクトル
        # ocx[j] = sx - cx[j], ocy[j] = sy - cy[j]
        ocx = sx - cx  # (num_circles,)
        ocy = sy - cy

        # 二次方程式: a*t^2 + b*t + c = 0
        # a = dx^2 + dy^2 = 1（レイ方向は単位ベクトル）
        # b = 2 * (oc . ray_dir)
        # c = oc . oc - r^2

        # (num_rays, num_circles)
        dx = ray_dirs_x[:, np.newaxis]  # (num_rays, 1)
        dy = ray_dirs_y[:, np.newaxis]

        b = 2.0 * (ocx[np.newaxis, :] * dx + ocy[np.newaxis, :] * dy)
        c = (ocx * ocx + ocy * ocy - cr * cr)[np.newaxis, :]  # (1, num_circles)

        discriminant = b * b - 4.0 * c

        # 判別式が負の場合は交差なし
        has_intersection = discriminant >= 0
        disc_safe = np.where(has_intersection, discriminant, 0.0)
        sqrt_disc = np.sqrt(disc_safe)

        # t1 = (-b - sqrt(disc)) / 2, t2 = (-b + sqrt(disc)) / 2
        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0

        # 有効な交差: t >= min_range かつ交差あり
        # t1が正なら近い方の交差点を使う、t1が負ならt2を使う
        t_hit = np.where(t1 >= self.min_range, t1, t2)
        valid = has_intersection & (t_hit >= self.min_range)

        t_valid = np.where(valid, t_hit, self.max_range)
        ranges = np.min(t_valid, axis=1)
        return np.clip(ranges, self.min_range, self.max_range)

    def scan_to_points(
        self,
        sensor_x: float,
        sensor_y: float,
        sensor_yaw: float,
        ranges: np.ndarray,
    ) -> np.ndarray:
        """スキャン結果を点群に変換（可視化用）

        Returns:
            (N, 2) の点群配列。max_range未満のレイのみ含む。
        """
        cos_yaw = np.cos(sensor_yaw)
        sin_yaw = np.sin(sensor_yaw)

        sx = sensor_x + self.offset_x * cos_yaw - self.offset_y * sin_yaw
        sy = sensor_y + self.offset_x * sin_yaw + self.offset_y * cos_yaw

        valid_mask = ranges < self.max_range
        valid_ranges = ranges[valid_mask]
        valid_angles = self.angles[valid_mask]

        world_angles = sensor_yaw + valid_angles
        points_x = sx + valid_ranges * np.cos(world_angles)
        points_y = sy + valid_ranges * np.sin(world_angles)

        return np.column_stack([points_x, points_y])
