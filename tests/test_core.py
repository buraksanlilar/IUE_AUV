"""
Donanım/simülatör gerektirmeyen çekirdek mantık testleri.

    python tests/test_core.py        (pytest de çalışır)
"""
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "navigation"), str(ROOT / "vision"), str(ROOT / "webots/cable_track_world/gui")]

import cv2
import numpy as np

import mission2_buoy_orbit as m2
from pipe_generator import AREA_MAX, AREA_MIN, generate_random_pipe_map
from shape_detect import classify_shape


def test_mission2_never_enters_safety_circle():
    """Tüm görev boyunca (orbit çıkışı dahil) şamandıraya R - 0.5 m'den fazla yaklaşılmamalı."""
    m2.CONFIG.PLAYBACK_SPEED = 4.0
    for direction in (1, -1):
        m2.CONFIG.ORBIT_DIRECTION = direction
        mission = m2.MissionManager()
        for _ in range(20000):
            if mission.done:
                break
            mission.step()
        assert mission.state == m2.State.DONE, (direction, mission.state)
        assert mission._sim_time < m2.CONFIG.MAX_MISSION_SEC
        bn, be = mission._buoy
        closest = min(math.hypot(n - bn, e - be) for n, e in zip(mission.hist_n, mission.hist_e))
        assert closest >= m2.CONFIG.ORBIT_RADIUS - 0.5, (direction, closest)
        assert mission.safety_violations == 0
    m2.CONFIG.ORBIT_DIRECTION = 1


def test_orbit_waypoints_on_radius():
    wps = m2.build_orbit_waypoints(70, 50, 45, 10.0, 36, 1)
    assert len(wps) == 37
    assert all(abs(math.hypot(w.north - 70, w.east - 50) - 10.0) < 1e-9 for w in wps)


def test_pipe_map_inside_area():
    random.seed(0)
    for _ in range(20):
        data = generate_random_pipe_map()
        assert 1 <= len(data["borular"]) <= 30
        assert len(data["secili_baglanti_noktalari"]) <= 4
        for p in data["borular"]:
            x, y = p["merkez"]
            assert AREA_MIN - 1 <= x <= AREA_MAX + 1 and AREA_MIN - 1 <= y <= AREA_MAX + 1


def _canvas(draw):
    img = np.full((200, 200, 3), 255, np.uint8)
    draw(img)
    return img


def test_classify_shape():
    tri = np.array([[100, 20], [180, 180], [20, 180]], np.int32)
    hexa = np.array([[100 + 70 * math.cos(a), 100 + 70 * math.sin(a)]
                     for a in np.linspace(0, 2 * math.pi, 7)[:-1]], np.int32)
    cases = {
        "Ucgen": lambda i: cv2.fillPoly(i, [tri], (0, 0, 0)),
        "Kare": lambda i: cv2.rectangle(i, (40, 40), (160, 160), (0, 0, 0), -1),
        "Dikdortgen": lambda i: cv2.rectangle(i, (20, 60), (180, 140), (0, 0, 0), -1),
        "Altigen": lambda i: cv2.fillPoly(i, [hexa], (0, 0, 0)),
        "Daire": lambda i: cv2.circle(i, (100, 100), 70, (0, 0, 0), -1),
    }
    for want, draw in cases.items():
        assert classify_shape(_canvas(draw)) == want, want


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
