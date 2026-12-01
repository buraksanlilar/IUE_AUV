"""
TEKNOFEST 2026 - İnsansız Su Altı Sistemleri Yarışması
İleri Kategori: Otonom Navigasyon, İntikal ve Kontrollü Alan Geçişi

Görev akışı:
  1. INIT              : CONFIG.INIT_WAIT_SEC kadar bekle (thruster kapalı)
  2. DIVE              : Hedef derinliğe dal
  3. TRANSIT_TO_BUOY   : Şamandıranın güvenlik çemberine kadar ilerle
  4. ORBIT             : Çemberin TAM DIŞINDAN bir tur at  ← asla içine girme!
  5. TRANSIT_TO_END    : En kısa mesafede bitiş noktasına git
  6. SURFACE           : Yüzeye çık
  7. DONE              : Görev tamamlandı

Kurulum:
    pip install matplotlib numpy

Kullanım:
    python navigation/mission2_buoy_orbit.py

Tüm parametreler → CONFIG sınıfı
"""

import math
import time
import logging
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("AUV")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
class CONFIG:
    # --- Koordinat modu ---
    USE_GPS = False           # True → WGS-84, False → yerel NED (metre)

    # --- GPS koordinatları (USE_GPS=True ise) ---
    START_GPS = (36.8500, 36.1200)
    BUOY_GPS  = (36.8512, 36.1220)
    END_GPS   = (36.8520, 36.1205)

    # --- Yerel NED koordinatları (USE_GPS=False ise, metre) ---
    # (kuzey, doğu) — görseldeki düzene yakın:
    # iskele sol-alt, şamandıra üst-orta, bitiş sağ-alt
    START_NED = (0.0,  0.0)
    BUOY_NED  = (70.0, 50.0)
    END_NED   = (20.0, 90.0)

    # --- Derinlik (m, pozitif = su altı) ---
    DIVE_DEPTH    = 5.0
    SURFACE_DEPTH = 0.0

    # --- Orbit ---
    ORBIT_RADIUS    = 10.0   # güvenlik çemberi yarıçapı (m) — ASLA içine girme!
    ORBIT_WAYPOINTS = 36     # 360/36=10° adım → akıcı orbit
    ORBIT_DIRECTION = 1      # +1 = saat yönü, -1 = saat yönünün tersi

    # --- Toleranslar ---
    XY_TOLERANCE = 1.2       # m — bu kadar yaklaşınca WP geçildi sayılır
    Z_TOLERANCE  = 0.3       # m

    # --- Zamanlama ---
    INIT_WAIT_SEC   = 3.0    # başlangıç bekleme
    MAX_MISSION_SEC = 290.0  # şartname: 5 dk

    # --- Araç dinamiği ---
    AUV_SPEED      = 2.5     # m/s ileri hız
    AUV_TURN_RATE  = 30.0    # derece/sn maksimum dönüş
    AUV_DIVE_RATE  = 0.8     # m/s dalış/çıkış hızı

    # --- Simülasyon ---
    SIM_DT         = 0.05    # saniye (20 Hz kontrol)
    ANIM_INTERVAL  = 30      # ms animasyon frame süresi
    TRAIL_LENGTH   = 600     # iz hafıza uzunluğu
    PLAYBACK_SPEED = 2.0     # simülasyon hız katsayısı (1.0 = gerçek zaman)


# ─────────────────────────────────────────────────────────────────────────────
# VERİ TİPLERİ
# ─────────────────────────────────────────────────────────────────────────────
class State(Enum):
    INIT            = auto()
    DIVE            = auto()
    TRANSIT_TO_BUOY = auto()
    ORBIT           = auto()
    TRANSIT_TO_END  = auto()
    SURFACE         = auto()
    DONE            = auto()
    ABORT           = auto()


STATE_COLORS = {
    State.INIT:            "#888888",
    State.DIVE:            "#3b82f6",
    State.TRANSIT_TO_BUOY: "#22c55e",
    State.ORBIT:           "#f97316",
    State.TRANSIT_TO_END:  "#a855f7",
    State.SURFACE:         "#06b6d4",
    State.DONE:            "#16a34a",
    State.ABORT:           "#dc2626",
}

STATE_LABELS = {
    State.INIT:            "INIT — bekleniyor",
    State.DIVE:            "DIVE — derinliğe iniyor",
    State.TRANSIT_TO_BUOY: "TRANSIT → şamandıra",
    State.ORBIT:           "ORBIT — etrafında dönüyor",
    State.TRANSIT_TO_END:  "TRANSIT → bitiş",
    State.SURFACE:         "SURFACE — yüzeye çıkıyor",
    State.DONE:            "✓ GÖREV TAMAMLANDI",
    State.ABORT:           "✗ ABORT",
}


@dataclass
class Pose:
    north: float = 0.0
    east:  float = 0.0
    depth: float = 0.0
    yaw:   float = 0.0    # derece, 0=kuzey, saat yönü pozitif


@dataclass
class Waypoint:
    north: float
    east:  float
    depth: float
    label: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────────────────────────────────────
def haversine_to_ned(ref_lat, ref_lon, lat, lon):
    R = 6_371_000.0
    north = math.radians(lat - ref_lat) * R
    east  = math.radians(lon - ref_lon) * R * math.cos(math.radians(ref_lat))
    return north, east


def dist2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def bearing(fn, fe, tn, te) -> float:
    return math.degrees(math.atan2(te - fe, tn - fn)) % 360.0


def norm_angle(a: float) -> float:
    while a >  180: a -= 360
    while a <= -180: a += 360
    return a


def exit_clear(n, e, buoy, end) -> bool:
    """
    Orbit'ten bitişe düz çıkış güvenli mi?
    Çember üzerindeki (n, e) noktasından bitişe giden doğrultunun radyal bileşeni
    >= 0 ise (dışa veya teğet), düz hat güvenlik çemberine girmez.
    """
    return (end[0] - n) * (n - buoy[0]) + (end[1] - e) * (e - buoy[1]) >= 0.0


def build_orbit_waypoints(buoy_n, buoy_e, approach_bearing,
                           radius, n_points, direction) -> List[Waypoint]:
    """
    Şamandıra etrafında n_points waypoint üretir.

    Teğet giriş stratejisi:
      Araç şamandıraya doğrudan yönelmek yerine yaklaşma açısından
      90°*direction kaydırılmış noktayı hedef alır.
      Bu, güvenlik çemberini hiç kesmeden akıcı bir teğet giriş sağlar.

    Tüm waypoint'ler tam olarak 'radius' metre uzaklıktadır.
    Araç bu noktaları takip ederken her zaman çemberin DIŞINDA kalır.
    """
    # Teğet giriş: yaklaşma yönüne dik taraftan gir
    entry_rad = math.radians(approach_bearing - direction * 90.0)

    wps = []
    for i in range(n_points + 1):   # +1 → tam tur kapatılır
        angle = entry_rad + direction * (2.0 * math.pi * i / n_points)
        wps.append(Waypoint(
            north = buoy_n + radius * math.cos(angle),
            east  = buoy_e + radius * math.sin(angle),
            depth = CONFIG.DIVE_DEPTH,
            label = f"orbit_{i}",
        ))
    return wps


# ─────────────────────────────────────────────────────────────────────────────
# ARAÇ KİNEMATİK MODELİ
# ─────────────────────────────────────────────────────────────────────────────
class SimulatedVehicle:
    """
    Gerçekçi AUV kinematiği:
    - Gövde → NED koordinat dönüşümü
    - Dönüş hızı CONFIG.AUV_TURN_RATE ile sınırlı
    - Derinlik değişimi CONFIG.AUV_DIVE_RATE ile sınırlı
    - Yüzeyin altına çıkamaz (depth >= 0)

    Gerçek uygulamada bu sınıfı kendi DVL/IMU/thruster
    sürücülerinizle değiştirin.
    """
    def __init__(self, n, e):
        self.pose = Pose(north=n, east=e, depth=0.0, yaw=0.0)
        self._surge    = 0.0
        self._sway     = 0.0
        self._heave    = 0.0
        self._yaw_rate = 0.0

    def get_pose(self) -> Pose:
        return self.pose

    def set_thrust(self, surge, sway, heave, yaw_rate):
        self._surge    = surge
        self._sway     = sway
        self._heave    = heave
        self._yaw_rate = yaw_rate

    def all_stop(self):
        self._surge = self._sway = self._heave = self._yaw_rate = 0.0

    def step(self, dt: float):
        """dt saniyesi için fizik entegrasyonu."""
        p = self.pose
        p.yaw   = (p.yaw + self._yaw_rate * dt) % 360.0
        yr      = math.radians(p.yaw)
        p.north += (self._surge * math.cos(yr) - self._sway * math.sin(yr)) * dt
        p.east  += (self._surge * math.sin(yr) + self._sway * math.cos(yr)) * dt
        p.depth  = max(0.0, p.depth + self._heave * dt)


# ─────────────────────────────────────────────────────────────────────────────
# WAYPOINT TAKİP KONTROLCÜSÜ
# ─────────────────────────────────────────────────────────────────────────────
class WaypointController:
    """
    Bearing-tabanlı PD kontrolcü + adaptif surge:
      bearing_error < 20°  → tam hız
      20° - 90°            → doğrusal azalma
      > 90°                → sadece dön, ilerleme yok (keskin dönüş engeli)

    Bu davranış gerçek AUV'ların minimum dönüş yarıçapı kısıtlamasını
    yaklaşık olarak modellemektedir.
    """
    KP = 2.0    # yaw oransal kazanç
    KD = 0.4    # yaw türevsel kazanç

    def __init__(self):
        self._prev_err = 0.0

    def compute(self, pose: Pose, wp: Waypoint,
                speed, turn_max, dive_rate) -> Tuple[float,float,float,float]:
        dn  = wp.north - pose.north
        de  = wp.east  - pose.east
        des = math.degrees(math.atan2(de, dn)) % 360.0
        err = norm_angle(des - pose.yaw)

        # PD yaw komutu
        raw  = self.KP * err + self.KD * (err - self._prev_err)
        ycmd = max(-turn_max, min(turn_max, raw))
        self._prev_err = err

        # Adaptif surge (keskin dönüşte yavaşla)
        ae = abs(err)
        if   ae < 20.0: surge = speed
        elif ae < 90.0: surge = speed * (1.0 - (ae - 20.0) / 70.0)
        else:           surge = 0.0

        # Heave (derinlik)
        dz    = wp.depth - pose.depth
        heave = max(-dive_rate, min(dive_rate, dz))

        return surge, 0.0, heave, ycmd


# ─────────────────────────────────────────────────────────────────────────────
# GÖREV YÖNETİCİSİ
# ─────────────────────────────────────────────────────────────────────────────
class MissionManager:

    def __init__(self):
        self.state        = State.INIT
        self._sim_time    = 0.0
        self._state_start = 0.0
        self._orbit_wps:  List[Waypoint] = []
        self._orbit_idx   = 0
        self._lap_done    = False
        self._ctrl        = WaypointController()

        # Koordinat dönüşümü
        if CONFIG.USE_GPS:
            ref = CONFIG.START_GPS
            self._start = (0.0, 0.0)
            self._buoy  = haversine_to_ned(*ref, *CONFIG.BUOY_GPS)
            self._end   = haversine_to_ned(*ref, *CONFIG.END_GPS)
        else:
            self._start = CONFIG.START_NED
            self._buoy  = CONFIG.BUOY_NED
            self._end   = CONFIG.END_NED

        self.vehicle = SimulatedVehicle(*self._start)

        # Telemetri (animasyon için)
        self.hist_n:     List[float] = [self._start[0]]
        self.hist_e:     List[float] = [self._start[1]]
        self.hist_d:     List[float] = [0.0]
        self.hist_t:     List[float] = [0.0]
        self.hist_state: List[State] = [State.INIT]

        self.safety_violations = 0   # çembere girme sayacı

        log.info("Başlangıç : N=%.1f  E=%.1f", *self._start)
        log.info("Şamandıra : N=%.1f  E=%.1f", *self._buoy)
        log.info("Bitiş     : N=%.1f  E=%.1f", *self._end)

    def _transition(self, new_state: State):
        log.info("%.1fs  %s → %s",
                 self._sim_time, self.state.name, new_state.name)
        self.state        = new_state
        self._state_start = self._sim_time

    def _prepare_orbit(self, pose: Pose):
        appr = bearing(pose.north, pose.east, *self._buoy)
        self._orbit_wps = build_orbit_waypoints(
            buoy_n           = self._buoy[0],
            buoy_e           = self._buoy[1],
            approach_bearing = appr,
            radius           = CONFIG.ORBIT_RADIUS,
            n_points         = CONFIG.ORBIT_WAYPOINTS,
            direction        = CONFIG.ORBIT_DIRECTION,
        )
        self._orbit_idx = 0
        log.info("Orbit hazır: %d WP | r=%.1fm | %s",
                 len(self._orbit_wps), CONFIG.ORBIT_RADIUS,
                 "saat yönü" if CONFIG.ORBIT_DIRECTION == 1 else "saat tersi")

    def step(self):
        dt   = CONFIG.SIM_DT * CONFIG.PLAYBACK_SPEED
        pose = self.vehicle.get_pose()
        t    = self._sim_time

        # Zaman aşımı
        if t > CONFIG.MAX_MISSION_SEC and self.state not in (State.DONE, State.ABORT):
            log.warning("ZAMAN DOLDU!")
            self._transition(State.ABORT)

        # ── INIT ─────────────────────────────────────────────────────────────
        if self.state == State.INIT:
            self.vehicle.all_stop()
            if t - self._state_start >= CONFIG.INIT_WAIT_SEC:
                self._transition(State.DIVE)

        # ── DIVE ─────────────────────────────────────────────────────────────
        elif self.state == State.DIVE:
            dz = CONFIG.DIVE_DEPTH - pose.depth
            self.vehicle.set_thrust(
                0.0, 0.0,
                max(-CONFIG.AUV_DIVE_RATE, min(CONFIG.AUV_DIVE_RATE, dz)),
                0.0)
            if abs(dz) < CONFIG.Z_TOLERANCE:
                log.info("Derinlik: %.2f m", pose.depth)
                self._transition(State.TRANSIT_TO_BUOY)

        # ── TRANSIT_TO_BUOY ──────────────────────────────────────────────────
        elif self.state == State.TRANSIT_TO_BUOY:
            # Orbit henüz hazırlanmamışsa hazırla (teğet giriş noktasını bul)
            if not self._orbit_wps:
                self._prepare_orbit(pose)

            # İlk orbit WP'si = teğet giriş noktası
            wp = self._orbit_wps[0]
            s, sw, h, y = self._ctrl.compute(
                pose, wp, CONFIG.AUV_SPEED,
                CONFIG.AUV_TURN_RATE, CONFIG.AUV_DIVE_RATE)
            self.vehicle.set_thrust(s, sw, h, y)

            if dist2d((pose.north, pose.east), (wp.north, wp.east)) < CONFIG.XY_TOLERANCE:
                self._transition(State.ORBIT)

        # ── ORBIT ────────────────────────────────────────────────────────────
        elif self.state == State.ORBIT:
            if self._orbit_idx >= len(self._orbit_wps):
                log.info("Orbit tamamlandı.")
                self._lap_done  = True
                self._orbit_idx = 1   # wps[0] == wps[-1]; çıkış açısına kadar dönmeye devam

            if self._lap_done and exit_clear(pose.north, pose.east, self._buoy, self._end):
                log.info("Çıkış: bitiş hattı güvenlik çemberini kesmiyor.")
                self._transition(State.TRANSIT_TO_END)
            else:
                wp = self._orbit_wps[self._orbit_idx]
                s, sw, h, y = self._ctrl.compute(
                    pose, wp,
                    CONFIG.AUV_SPEED * 0.75,  # orbit'te daha kontrollü
                    CONFIG.AUV_TURN_RATE,
                    CONFIG.AUV_DIVE_RATE)
                self.vehicle.set_thrust(s, sw, h, y)

                if dist2d((pose.north, pose.east), (wp.north, wp.east)) < CONFIG.XY_TOLERANCE:
                    self._orbit_idx += 1

        # ── TRANSIT_TO_END ───────────────────────────────────────────────────
        elif self.state == State.TRANSIT_TO_END:
            wp = Waypoint(*self._end, CONFIG.DIVE_DEPTH)
            s, sw, h, y = self._ctrl.compute(
                pose, wp, CONFIG.AUV_SPEED,
                CONFIG.AUV_TURN_RATE, CONFIG.AUV_DIVE_RATE)
            self.vehicle.set_thrust(s, sw, h, y)
            if dist2d((pose.north, pose.east), self._end) < CONFIG.XY_TOLERANCE:
                log.info("Bitiş noktasına ulaşıldı.")
                self._transition(State.SURFACE)

        # ── SURFACE ──────────────────────────────────────────────────────────
        elif self.state == State.SURFACE:
            dz = CONFIG.SURFACE_DEPTH - pose.depth
            self.vehicle.set_thrust(
                0.0, 0.0,
                max(-CONFIG.AUV_DIVE_RATE, min(CONFIG.AUV_DIVE_RATE, dz)),
                0.0)
            if abs(dz) < CONFIG.Z_TOLERANCE:
                self._transition(State.DONE)

        # ── DONE / ABORT ─────────────────────────────────────────────────────
        elif self.state in (State.DONE, State.ABORT):
            self.vehicle.all_stop()

        # ── GÜVENLİK KONTROLÜ (her durumda) ─────────────────────────────────
        d_buoy = dist2d((pose.north, pose.east), self._buoy)
        if d_buoy < CONFIG.ORBIT_RADIUS - 0.5:
            self.safety_violations += 1
            log.warning("⚠ GÜVENLİK İHLALİ! %s d=%.2f m (min %.1f m)",
                        self.state.name, d_buoy, CONFIG.ORBIT_RADIUS)

        # Fizik adımı
        self.vehicle.step(dt)
        self._sim_time += dt

        # Telemetri kaydet
        p = self.vehicle.get_pose()
        self.hist_n.append(p.north)
        self.hist_e.append(p.east)
        self.hist_d.append(p.depth)
        self.hist_t.append(self._sim_time)
        self.hist_state.append(self.state)

    @property
    def done(self) -> bool:
        return self.state in (State.DONE, State.ABORT)


# ─────────────────────────────────────────────────────────────────────────────
# CANLI ANİMASYON
# ─────────────────────────────────────────────────────────────────────────────
def run_animated_simulation():
    """
    Matplotlib FuncAnimation ile gerçek zamanlı görselleştirme.

    Sol panel  → harita (Doğu–Kuzey üstten görünüm)
    Sağ üst    → derinlik–zaman grafiği
    Sağ alt    → şamandıraya mesafe grafiği (kırmızı çizgi = güvenlik sınırı)
    Alt bant   → durum, koordinat, zaman bilgisi
    """
    mission = MissionManager()

    # ─── Figür düzeni ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 8), facecolor="#0d1117")
    fig.suptitle("TEKNOFEST 2026 — AUV Otonom Navigasyon Simülasyonu",
                 color="white", fontsize=13, fontweight="bold", y=0.98)

    gs = fig.add_gridspec(
        3, 2,
        width_ratios=[2.3, 1],
        height_ratios=[2.5, 2.5, 0.6],
        hspace=0.10, wspace=0.28,
        left=0.06, right=0.97, top=0.94, bottom=0.04,
    )

    ax_map  = fig.add_subplot(gs[0:2, 0])   # sol — harita
    ax_dep  = fig.add_subplot(gs[0,   1])   # sağ üst — derinlik
    ax_dist = fig.add_subplot(gs[1,   1])   # sağ alt — mesafe
    ax_info = fig.add_subplot(gs[2,   :])   # alt bant — bilgi

    # Eksen stili
    BG   = "#0d1117"
    GRID = "#21262d"
    TICK = "#8b949e"
    for ax in (ax_map, ax_dep, ax_dist, ax_info):
        ax.set_facecolor(BG)
        for s in ax.spines.values():
            s.set_color("#30363d")
        ax.tick_params(colors=TICK, labelsize=7)

    # ─── Harita ──────────────────────────────────────────────────────────────
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("Doğu (m)", color=TICK, fontsize=9)
    ax_map.set_ylabel("Kuzey (m)", color=TICK, fontsize=9)
    ax_map.grid(True, color=GRID, lw=0.6, linestyle="--")

    start = mission._start
    buoy  = mission._buoy
    end   = mission._end

    # Güvenlik çemberi (kırmızı kesikli)
    theta   = np.linspace(0, 2 * math.pi, 360)
    circ_e  = buoy[1] + CONFIG.ORBIT_RADIUS * np.sin(theta)
    circ_n  = buoy[0] + CONFIG.ORBIT_RADIUS * np.cos(theta)
    ax_map.plot(circ_e, circ_n, "--", color="#ef4444", lw=1.2,
                alpha=0.8, zorder=3, label=f"Güvenlik çemberi r={CONFIG.ORBIT_RADIUS}m")

    # Yasak bölge dolgusu
    ax_map.fill(circ_e, circ_n, color="#ef4444", alpha=0.06, zorder=2)

    # Planlanan orbit WP'leri (soluk)
    appr_b  = bearing(start[0], start[1], buoy[0], buoy[1])
    plan_wps = build_orbit_waypoints(buoy[0], buoy[1], appr_b,
                                     CONFIG.ORBIT_RADIUS,
                                     CONFIG.ORBIT_WAYPOINTS,
                                     CONFIG.ORBIT_DIRECTION)
    pw_e = [w.east  for w in plan_wps]
    pw_n = [w.north for w in plan_wps]
    ax_map.plot(pw_e, pw_n, ".", color="#f97316", alpha=0.20,
                markersize=4, zorder=3)

    # Sabit noktalar
    ax_map.plot(start[1], start[0], "s", color="#22c55e",
                markersize=11, zorder=6, label="Başlangıç (İskele)")
    ax_map.plot(buoy[1],  buoy[0],  "^", color="#ef4444",
                markersize=11, zorder=6, label="Şamandıra")
    ax_map.plot(end[1],   end[0],   "*", color="#3b82f6",
                markersize=14, zorder=6, label="Bitiş")
    for txt, xy, col, off in [
        ("İskele",    (start[1], start[0]), "#22c55e", (5,  7)),
        ("Şamandıra", (buoy[1],  buoy[0]),  "#ef4444", (5,  7)),
        ("Bitiş",     (end[1],   end[0]),   "#3b82f6", (5, -13)),
    ]:
        ax_map.annotate(txt, xy, xytext=off,
                        textcoords="offset points",
                        color=col, fontsize=8, fontweight="bold")

    # Dinamik: iz çizgisi
    trail_line, = ax_map.plot([], [], "-", lw=1.5, alpha=0.75, zorder=4)
    # Dinamik: AUV noktası
    auv_dot,    = ax_map.plot([], [], "o", markersize=9, zorder=7)
    # Dinamik: yön vektörü
    auv_head    = ax_map.quiver([], [], [], [],
                                color="white", scale=7, width=0.005,
                                headwidth=4, headlength=5, zorder=8)
    # Güvenlik ihlali flaşı
    safety_circ = plt.Circle((buoy[1], buoy[0]), CONFIG.ORBIT_RADIUS,
                              color="#ef4444", alpha=0.0, zorder=5)
    ax_map.add_patch(safety_circ)

    ax_map.legend(loc="lower right", fontsize=7.5,
                  facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Eksen sınırları
    all_n = [start[0], buoy[0], end[0]]
    all_e = [start[1], buoy[1], end[1]]
    pad_n = (max(all_n) - min(all_n)) * 0.30 + CONFIG.ORBIT_RADIUS * 1.8
    pad_e = (max(all_e) - min(all_e)) * 0.30 + CONFIG.ORBIT_RADIUS * 1.8
    ax_map.set_xlim(min(all_e) - pad_e, max(all_e) + pad_e)
    ax_map.set_ylim(min(all_n) - pad_n, max(all_n) + pad_n)

    # ─── Derinlik grafiği ─────────────────────────────────────────────────────
    ax_dep.set_title("Derinlik (m)", color=TICK, fontsize=8, pad=3)
    ax_dep.set_xlabel("t (sn)", color=TICK, fontsize=7)
    ax_dep.set_ylim(CONFIG.DIVE_DEPTH * 1.4, -0.5)     # ters eksen
    ax_dep.axhline(CONFIG.DIVE_DEPTH, color="#3b82f6", lw=0.8,
                   ls=":", alpha=0.7, label=f"Hedef {CONFIG.DIVE_DEPTH}m")
    ax_dep.axhline(0, color="#22c55e", lw=0.8, ls=":", alpha=0.7, label="Yüzey")
    ax_dep.grid(True, color=GRID, lw=0.5, ls="--")
    ax_dep.legend(fontsize=6.5, facecolor="#161b22",
                  edgecolor="#30363d", labelcolor="#c9d1d9")
    dep_line, = ax_dep.plot([], [], "-", color="#3b82f6", lw=1.4)
    dep_dot,  = ax_dep.plot([], [], "o", color="white", markersize=5)

    # Derinlik dolgu (mavi yarı şeffaf alan)
    dep_fill = ax_dep.fill_between([], [], CONFIG.DIVE_DEPTH,
                                   color="#3b82f6", alpha=0.12)

    # ─── Mesafe grafiği ───────────────────────────────────────────────────────
    ax_dist.set_title(f"Şamandıraya Mesafe (m)", color=TICK, fontsize=8, pad=3)
    ax_dist.set_xlabel("t (sn)", color=TICK, fontsize=7)
    ax_dist.axhline(CONFIG.ORBIT_RADIUS, color="#ef4444", lw=1.0,
                    ls="--", alpha=0.9,
                    label=f"Güvenlik sınırı {CONFIG.ORBIT_RADIUS}m")
    ax_dist.grid(True, color=GRID, lw=0.5, ls="--")
    ax_dist.legend(fontsize=6.5, facecolor="#161b22",
                   edgecolor="#30363d", labelcolor="#c9d1d9")
    dist_line, = ax_dist.plot([], [], "-", color="#f97316", lw=1.4)
    dist_dot,  = ax_dist.plot([], [], "o", color="white", markersize=5)

    # ─── Bilgi bandı ─────────────────────────────────────────────────────────
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis("off")
    ax_info.add_patch(mpatches.FancyBboxPatch(
        (0, 0), 1, 1, boxstyle="square,pad=0",
        facecolor="#161b22", edgecolor="#30363d",
        transform=ax_info.transAxes, zorder=0))
    state_bar = ax_info.add_patch(mpatches.FancyBboxPatch(
        (0, 0), 0.004, 1, boxstyle="square,pad=0",
        facecolor="#22c55e",
        transform=ax_info.transAxes, zorder=1))

    info_state = ax_info.text(
        0.01, 0.65, "", color="white", fontsize=10, fontweight="bold",
        transform=ax_info.transAxes, va="center")
    info_data = ax_info.text(
        0.01, 0.22, "", color=TICK, fontsize=8,
        transform=ax_info.transAxes, va="center", family="monospace")
    warn_text = ax_info.text(
        0.99, 0.65, "", color="#ef4444", fontsize=10, fontweight="bold",
        transform=ax_info.transAxes, va="center", ha="right")

    # ─── Animasyon update ────────────────────────────────────────────────────
    _flash  = [0]
    _dist_h: List[float] = []   # mesafe geçmişi

    def update(frame):
        # Birden fazla fizik adımı / frame
        for _ in range(max(1, int(CONFIG.PLAYBACK_SPEED))):
            if not mission.done:
                mission.step()

        pose  = mission.vehicle.get_pose()
        state = mission.state
        t     = mission._sim_time

        col   = STATE_COLORS.get(state, "#888888")
        d_buoy = dist2d((pose.north, pose.east), mission._buoy)
        _dist_h.append(d_buoy)

        # ── İz ───────────────────────────────────────────────────────────────
        n_h = np.array(mission.hist_n[-CONFIG.TRAIL_LENGTH:])
        e_h = np.array(mission.hist_e[-CONFIG.TRAIL_LENGTH:])
        trail_line.set_data(e_h, n_h)
        trail_line.set_color(col)

        # ── AUV sembolü ──────────────────────────────────────────────────────
        auv_dot.set_data([pose.east], [pose.north])
        auv_dot.set_color(col)
        yr = math.radians(pose.yaw)
        auv_head.set_offsets([[pose.east, pose.north]])
        auv_head.set_UVC(np.array([math.sin(yr)]), np.array([math.cos(yr)]))

        # ── Güvenlik flaşı ───────────────────────────────────────────────────
        if d_buoy < CONFIG.ORBIT_RADIUS - 0.5:
            _flash[0] += 1
            a = 0.25 + 0.20 * math.sin(_flash[0] * 0.6)
            safety_circ.set_alpha(a)
            warn_text.set_text(
                f"⚠ İHLAL!  {d_buoy:.1f}m < {CONFIG.ORBIT_RADIUS}m")
        else:
            safety_circ.set_alpha(0.0)
            warn_text.set_text("")

        # ── Derinlik grafiği ─────────────────────────────────────────────────
        t_h = np.array(mission.hist_t[-CONFIG.TRAIL_LENGTH:])
        d_h = np.array(mission.hist_d[-CONFIG.TRAIL_LENGTH:])
        dep_line.set_data(t_h, d_h)
        dep_dot.set_data([t], [pose.depth])
        if len(t_h) > 1:
            ax_dep.set_xlim(max(0, t - 80), max(80, t + 5))

        # Derinlik dolgu yenile
        nonlocal dep_fill
        dep_fill.remove()
        dep_fill = ax_dep.fill_between(t_h, d_h, CONFIG.DIVE_DEPTH,
                                        color="#3b82f6", alpha=0.12)

        # ── Mesafe grafiği ───────────────────────────────────────────────────
        dist_arr = np.array(_dist_h[-CONFIG.TRAIL_LENGTH:])
        dist_line.set_data(t_h[-len(dist_arr):], dist_arr)
        dist_dot.set_data([t], [d_buoy])
        # Mesafe çizgisini kırmızıya döndür ihlal olursa
        dist_line.set_color(
            "#ef4444" if d_buoy < CONFIG.ORBIT_RADIUS else "#f97316")
        if len(t_h) > 1:
            ax_dist.set_xlim(max(0, t - 80), max(80, t + 5))
            ax_dist.set_ylim(0, max(CONFIG.ORBIT_RADIUS * 2.5,
                                     float(np.max(dist_arr)) * 1.1))

        # ── Bilgi bandı ──────────────────────────────────────────────────────
        info_state.set_text(f"DURUM:  {STATE_LABELS.get(state, state.name)}")
        info_state.set_color(col)
        state_bar.set_facecolor(col)

        orbit_prog = ""
        if state == State.ORBIT and mission._orbit_wps:
            pct = int(100 * mission._orbit_idx / len(mission._orbit_wps))
            orbit_prog = f"  |  Orbit: {pct}%"

        info_data.set_text(
            f"  N={pose.north:+8.2f}m   E={pose.east:+8.2f}m   "
            f"Derinlik={pose.depth:.2f}m   Yaw={pose.yaw:.1f}°   "
            f"Şamandıraya={d_buoy:.1f}m   "
            f"t={t:.1f}sn{orbit_prog}"
        )

        return (trail_line, auv_dot, auv_head, dep_line, dep_dot,
                dist_line, dist_dot, safety_circ,
                info_state, info_data, state_bar, warn_text)

    anim = FuncAnimation(
        fig, update,
        interval=CONFIG.ANIM_INTERVAL,
        blit=False,
        cache_frame_data=False,
    )

    plt.show()

    # Özet
    log.info("─" * 55)
    log.info("Son durum         : %s", mission.state.name)
    log.info("Simülasyon süresi : %.1f sn", mission._sim_time)
    log.info("Güvenlik ihlali   : %d kez", mission.safety_violations)
    log.info("─" * 55)
    return mission


# ─────────────────────────────────────────────────────────────────────────────
# STATİK ROTA ÖN İZLEMESİ
# ─────────────────────────────────────────────────────────────────────────────
def show_route_preview():
    """
    Animasyondan önce planlanan rotayı statik olarak gösterir.
    İpucu: pencereyi kapatınca canlı simülasyon başlar.
    """
    if CONFIG.USE_GPS:
        ref   = CONFIG.START_GPS
        start = (0.0, 0.0)
        buoy  = haversine_to_ned(*ref, *CONFIG.BUOY_GPS)
        end   = haversine_to_ned(*ref, *CONFIG.END_GPS)
    else:
        start = CONFIG.START_NED
        buoy  = CONFIG.BUOY_NED
        end   = CONFIG.END_NED

    appr = bearing(start[0], start[1], buoy[0], buoy[1])
    owps = build_orbit_waypoints(buoy[0], buoy[1], appr,
                                 CONFIG.ORBIT_RADIUS,
                                 CONFIG.ORBIT_WAYPOINTS,
                                 CONFIG.ORBIT_DIRECTION)

    fig, ax = plt.subplots(figsize=(9, 9), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_aspect("equal")
    ax.set_title("Planlanan Rota — Ön İzleme\n"
                 "(Bu pencereyi kapatınca canlı simülasyon başlar)",
                 color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("Doğu (m)", color="#8b949e", fontsize=9)
    ax.set_ylabel("Kuzey (m)", color="#8b949e", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.grid(True, color="#21262d", lw=0.6, ls="--")
    for s in ax.spines.values():
        s.set_color("#30363d")

    theta  = np.linspace(0, 2 * math.pi, 360)

    # Güvenlik çemberi + dolgu
    cx = buoy[1] + CONFIG.ORBIT_RADIUS * np.sin(theta)
    cn = buoy[0] + CONFIG.ORBIT_RADIUS * np.cos(theta)
    ax.fill(cx, cn, color="#ef4444", alpha=0.08)
    ax.plot(cx, cn, "--", color="#ef4444", lw=1.3, alpha=0.9,
            label=f"Güvenlik çemberi  r = {CONFIG.ORBIT_RADIUS} m")

    # Orbit WP'ler
    oe = [w.east  for w in owps]
    on = [w.north for w in owps]
    ax.plot(oe, on, "o-", color="#f97316", lw=1.6, markersize=5,
            alpha=0.85, label="Orbit rotası", zorder=4)

    # Orbit yön oku
    mi = len(owps) // 4
    ax.annotate("", xy=(owps[mi+1].east, owps[mi+1].north),
                xytext=(owps[mi].east, owps[mi].north),
                arrowprops=dict(arrowstyle="-|>", color="#f97316",
                                lw=1.8, mutation_scale=18))

    # Transit: başlangıç → orbit girişi
    ax.annotate("", xy=(owps[0].east, owps[0].north),
                xytext=(start[1], start[0]),
                arrowprops=dict(arrowstyle="-|>", color="#22c55e",
                                lw=1.8, mutation_scale=18))
    ax.plot([start[1], owps[0].east], [start[0], owps[0].north],
            "-", color="#22c55e", lw=1.5, alpha=0.8, label="Transit (gidiş)")

    # Orbit çıkış noktası: tam turdan sonra bitiş hattı çemberi kesmeyen ilk WP
    extra = []
    for w in owps[1:]:
        if exit_clear(w.north, w.east, buoy, end):
            break
        extra.append(w)
    owps = owps + extra
    if extra:
        ax.plot([w.east for w in [owps[-len(extra) - 1]] + extra],
                [w.north for w in [owps[-len(extra) - 1]] + extra],
                "o-", color="#f97316", lw=1.6, markersize=5, alpha=0.85, zorder=4)

    # Transit: orbit çıkışı → bitiş
    ax.annotate("", xy=(end[1], end[0]),
                xytext=(owps[-1].east, owps[-1].north),
                arrowprops=dict(arrowstyle="-|>", color="#a855f7",
                                lw=1.8, mutation_scale=18))
    ax.plot([owps[-1].east, end[1]], [owps[-1].north, end[0]],
            "-", color="#a855f7", lw=1.5, alpha=0.8, label="Transit (dönüş)")

    # Teğet giriş noktası işareti
    ax.plot(owps[0].east, owps[0].north, "D",
            color="#facc15", markersize=9, zorder=7,
            label="Teğet giriş noktası")
    ax.annotate("Giriş\n(teğet)", (owps[0].east, owps[0].north),
                xytext=(7, 7), textcoords="offset points",
                color="#facc15", fontsize=7)

    # Sabit noktalar
    ax.plot(start[1], start[0], "s", color="#22c55e", markersize=13, zorder=6)
    ax.plot(buoy[1],  buoy[0],  "^", color="#ef4444", markersize=13, zorder=6)
    ax.plot(end[1],   end[0],   "*", color="#3b82f6", markersize=17, zorder=6)
    ax.annotate("İskele\n(Başlangıç)", (start[1], start[0]),
                xytext=(6, 8), textcoords="offset points",
                color="#22c55e", fontsize=8, fontweight="bold")
    ax.annotate("Şamandıra\n(Dönme noktası)", (buoy[1], buoy[0]),
                xytext=(6, 8), textcoords="offset points",
                color="#ef4444", fontsize=8, fontweight="bold")
    ax.annotate("Bitiş\n(Yüzeye çıkış)", (end[1], end[0]),
                xytext=(6, -22), textcoords="offset points",
                color="#3b82f6", fontsize=8, fontweight="bold")

    ax.legend(loc="lower right", fontsize=8.5,
              facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Açıklama kutusu
    info = (
        f"Orbit yarıçapı : {CONFIG.ORBIT_RADIUS} m\n"
        f"Orbit yönü     : {'Saat yönü ↻' if CONFIG.ORBIT_DIRECTION == 1 else 'Saat tersi ↺'}\n"
        f"Waypoint sayısı: {CONFIG.ORBIT_WAYPOINTS}\n"
        f"AUV hızı       : {CONFIG.AUV_SPEED} m/s"
    )
    ax.text(0.015, 0.985, info, transform=ax.transAxes,
            color="#c9d1d9", fontsize=8, va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#161b22",
                      edgecolor="#30363d", alpha=0.9))

    plt.tight_layout()
    plt.savefig("auv_route_preview.png", dpi=150, facecolor="#0d1117")
    log.info("Rota ön izlemesi kaydedildi → auv_route_preview.png")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  TEKNOFEST 2026 — AUV Otonom Navigasyon Simülasyonu")
    print("=" * 60)
    print(f"  Başlangıç  : N={CONFIG.START_NED[0]:.0f}  E={CONFIG.START_NED[1]:.0f} m")
    print(f"  Şamandıra  : N={CONFIG.BUOY_NED[0]:.0f}  E={CONFIG.BUOY_NED[1]:.0f} m")
    print(f"  Bitiş      : N={CONFIG.END_NED[0]:.0f}  E={CONFIG.END_NED[1]:.0f} m")
    print(f"  Orbit r    : {CONFIG.ORBIT_RADIUS} m (iç sınır — asla geçilmez)")
    print(f"  Orbit yönü : {'Saat yönü ↻' if CONFIG.ORBIT_DIRECTION == 1 else 'Saat tersi ↺'}")
    print(f"  AUV hızı   : {CONFIG.AUV_SPEED} m/s  |  Hızlandırma: {CONFIG.PLAYBACK_SPEED}x")
    print("=" * 60)
    print()
    print("Adım 1/2 — Planlanan rota ön izlemesi (pencereyi kapat → devam)")
    print()

    show_route_preview()

    print()
    print("Adım 2/2 — Canlı animasyon başlıyor...")
    print()

    run_animated_simulation()