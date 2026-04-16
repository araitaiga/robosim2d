"""LiDARセンサーのテスト"""

import numpy as np
import pytest

from robosim2d.core.lidar import Lidar2D


class TestLidar2D:
    def test_empty_edges(self):
        lidar = Lidar2D(num_rays=10, max_range=30.0)
        ranges = lidar.scan(5.0, 5.0, 0.0, [])
        np.testing.assert_array_equal(ranges, np.full(10, 30.0))

    def test_wall_detection(self):
        """前方に壁がある場合、対応するレイが短くなる"""
        lidar = Lidar2D(num_rays=361, max_range=30.0, fov=2 * np.pi)
        # 前方10mに壁
        edges = [
            (np.array([10.0, -50.0]), np.array([10.0, 50.0])),
        ]
        ranges = lidar.scan(0.0, 0.0, 0.0, edges)
        # 正面方向（angle=0、中央付近のレイ）は約10mのはず
        center_idx = len(ranges) // 2
        assert ranges[center_idx] < 11.0
        assert ranges[center_idx] > 9.0

    def test_circle_detection(self):
        """円障害物の検出"""
        lidar = Lidar2D(num_rays=361, max_range=30.0, fov=2 * np.pi)
        # 正面5mに半径1mの円
        circles = [(5.0, 0.0, 1.0)]
        ranges = lidar.scan(0.0, 0.0, 0.0, [], circles)
        # 正面方向は約4m（中心5m - 半径1m）
        center_idx = len(ranges) // 2
        assert ranges[center_idx] < 5.0
        assert ranges[center_idx] > 3.0

    def test_combined_edges_and_circles(self):
        """辺と円の両方がある場合、近い方が検出される"""
        lidar = Lidar2D(num_rays=361, max_range=30.0, fov=2 * np.pi)
        # 前方10mに壁
        edges = [
            (np.array([10.0, -50.0]), np.array([10.0, 50.0])),
        ]
        # 前方5mに円（壁より手前）
        circles = [(5.0, 0.0, 1.0)]
        ranges = lidar.scan(0.0, 0.0, 0.0, edges, circles)
        center_idx = len(ranges) // 2
        assert ranges[center_idx] < 5.0  # 円の方が近い

    def test_scan_to_points(self):
        lidar = Lidar2D(num_rays=10, max_range=30.0)
        ranges = np.full(10, 30.0)
        ranges[0] = 5.0
        points = lidar.scan_to_points(0.0, 0.0, 0.0, ranges)
        assert points.shape[1] == 2
        assert len(points) == 1  # max_range未満は1つだけ

    def test_min_range(self):
        lidar = Lidar2D(num_rays=10, max_range=30.0, min_range=1.0)
        # 0.5m先に壁 → min_rangeでクリップされる
        edges = [
            (np.array([0.5, -10.0]), np.array([0.5, 10.0])),
        ]
        ranges = lidar.scan(0.0, 0.0, 0.0, edges)
        assert np.all(ranges >= 1.0)
