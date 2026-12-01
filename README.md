# IUE AUV — TEKNOFEST İnsansız Su Altı Sistemleri

IUE AUV takımının **TEKNOFEST İnsansız Su Altı Sistemleri Yarışması** için geliştirdiği yazılım deposu: otonom navigasyon, görüntü işleme (YOLOv8 + OpenCV), görev planlama ve Webots simülasyon dünyaları.

| Modül | Klasör | Ne yapar | Çalıştırmak için gereken |
|---|---|---|---|
| Otonom navigasyon | [`navigation/`](navigation) | Görev 2: dal → şamandıra etrafında güvenli tur → bitişe git → yüzeye çık. Durum makinesi + kinematik simülasyon + canlı grafik | Python, numpy, matplotlib |
| Görüntü işleme | [`vision/`](vision) | YOLOv8 şekil tespiti, kontur tabanlı şekil doğrulama, kablo/hat takibi | + opencv, ultralytics, kamera |
| Görev planlama | [`planning/`](planning) | "Kayıp Hazine Avı" görevi için 3B şamandıra yerleşimi ve rota animasyonu (Tkinter) | Python, numpy, matplotlib |
| Simülasyon | [`webots/`](webots) | İki Webots dünyası: şamandıra parkuru ve boru/kablo takip parkuru, GUI ile parkur üreticileri | Webots R2025a |
| Testler | [`tests/`](tests) | Donanımsız çekirdek mantık testleri | numpy, matplotlib, opencv |

---

## İçindekiler

1. [Klasör yapısı](#1-klasör-yapısı)
2. [Kurulum](#2-kurulum)
3. [Otonom navigasyon — Görev 2](#3-otonom-navigasyon--görev-2)
4. [Görüntü işleme](#4-görüntü-işleme)
5. [Görev planlama — Hazine Avı](#5-görev-planlama--hazine-avı)
6. [Webots simülasyonları](#6-webots-simülasyonları)
7. [Veri formatları (JSON)](#7-veri-formatları-json)
8. [Testler](#8-testler)
9. [Bilinen sınırlamalar ve yol haritası](#9-bilinen-sınırlamalar-ve-yol-haritası)
10. [Değişiklik geçmişi (yeniden yapılandırma)](#10-değişiklik-geçmişi-yeniden-yapılandırma)
11. [Lisans](#11-lisans)

---

## 1. Klasör yapısı

```
IUE_AUV/
├── README.md                         ← bu doküman
├── requirements.txt                  ← Python bağımlılıkları
├── LICENSE                           ← AGPL-3.0
├── .gitignore
│
├── docs/
│   └── mission2_route.png            ← Görev 2 planlanan rota görseli (README'de kullanılır)
│
├── navigation/                       ── OTONOM NAVİGASYON
│   └── mission2_buoy_orbit.py        ← Görev 2 durum makinesi + simülasyon + canlı animasyon
│
├── vision/                           ── GÖRÜNTÜ İŞLEME
│   ├── yolo_detect.py                ← YOLOv8 tespiti: fotoğraf / video / kamera (+ su altı ön işleme)
│   ├── shape_detect.py               ← YOLO kutusu + OpenCV kontur → şekil adı
│   ├── line_follow.py                ← Canny + Hough ile kablo/hat takibi, yön komutu
│   ├── models/                       (~115 MB, normal git dosyası)
│   │   ├── 45epoc.pt                 ← Şekil modeli (YOLOv8s, 5 sınıf) — varsayılan model
│   │   ├── best.pt                   ← Aynı eğitimin en iyi ağırlıkları
│   │   ├── last.pt                   ← Aynı eğitimin son epoch ağırlıkları
│   │   └── yolov8n.pt                ← Ön-eğitimli YOLOv8 Nano (COCO, 80 sınıf)
│   └── test_images/                  ← Örnek şekil görselleri (circle, hexagon, triangle, ...)
│
├── planning/                         ── GÖREV PLANLAMA
│   └── treasure_hunt_sim.py          ← Hazine Avı: şamandıra kareleri + 3B rota animasyonu (Tkinter GUI)
│
├── webots/                           ── WEBOTS SİMÜLASYONLARI (R2025a)
│   ├── buoy_world/                   ← Şamandıra parkuru (18 şamandıra)
│   │   ├── worlds/teknofest_ocean1.wbt
│   │   ├── protos/TyfTupURDF2.proto  ← Araç modeli (URDF'den dönüştürülmüş)
│   │   ├── controllers/
│   │   │   ├── auv_controller/       ← Araç: ön kamera görüntüsünü OpenCV penceresinde gösterir
│   │   │   └── buoy_controller/      ← Supervisor: positions.json değişince şamandıraları taşır
│   │   │       └── positions.json
│   │   └── gui/gui.py                ← Koordinat gir → 18 şamandıra pozisyonu üret → positions.json
│   │
│   └── cable_track_world/            ← Boru/kablo takip parkuru (30 boru + 8 şekil)
│       ├── worlds/teknofest_ocean2.wbt
│       ├── protos/TyfTupURDF2.proto
│       ├── controllers/
│       │   ├── auv_controller/       ← Araç: ön kamera görüntüsü
│       │   └── pipe_controller/      ← Supervisor: map_data.json değişince boruları/şekilleri yerleştirir
│       │       └── map_data.json
│       └── gui/
│           ├── pipe_generator.py     ← Rastgele dallanan boru haritası algoritması
│           └── pipe_gui.py           ← Harita üret + 4 şekil ata → map_data.json + önizleme
│
└── tests/
    └── test_core.py                  ← Navigasyon, boru üreteci ve şekil sınıflandırıcı testleri
```

> **Not:** Her Webots dünyası kendi `controllers/` ve `protos/` klasörünü içermek zorundadır (Webots bir dünyanın controller'ını yalnızca o projenin `controllers/` klasöründe arar). Bu yüzden `auv_controller.py` ve `TyfTupURDF2.proto` iki dünyada da birebir aynı kopyadır — birini değiştirirseniz diğerini de güncelleyin.

---

## 2. Kurulum

### 2.1 Depoyu klonlama

Model dosyaları (`*.pt`, toplam ~115 MB) Git LFS kullanılmadan, normal git dosyası olarak saklanır; ek kurulum gerekmez. En büyüğü `45epoc.pt` (65 MB) GitHub'ın 100 MB dosya sınırının altındadır.

```bash
git clone https://github.com/buraksanlilar/IUE_AUV.git
cd IUE_AUV
```

> Bu depo daha önce `.pt` dosyalarını Git LFS ile izliyordu; LFS kotası dolduğu için normal dosyaya geri dönüldü. Yeni modeller eklerken 100 MB sınırını aşmamaya dikkat edin.

### 2.2 Python ortamı

Python **3.10+** önerilir.

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

| Paket | Kullanan | Not |
|---|---|---|
| `numpy`, `matplotlib` | navigation, planning, webots/gui, tests | — |
| `opencv-python` | vision, Webots `auv_controller` | Sunucuda `opencv-python-headless` yeterli (pencere açmaz) |
| `ultralytics` | `yolo_detect.py`, `shape_detect.py` | PyTorch'u da kurar (~2 GB). Yalnızca navigasyon/planlama için gerekmez |
| `tkinter` | planning, `webots/buoy_world/gui` | Python ile birlikte gelir (Linux'ta `sudo apt install python3-tk`) |

### 2.3 Webots

- [Webots R2025a](https://cyberbotics.com/) kurun (dünyalar `#VRML_SIM R2025a` formatındadır; `TexturedBackground`, `UnevenTerrain`, `SolidPipe` PROTO'ları internetten çekilir — ilk açılışta internet gerekir).
- Python controller'lar `numpy` ve `opencv-python` ister. Webots'un kullandığı Python yorumlayıcısını **Tools → Preferences → Python command** altından, bu paketlerin kurulu olduğu ortama yönlendirin.

---

## 3. Otonom navigasyon — Görev 2

**Dosya:** [`navigation/mission2_buoy_orbit.py`](navigation/mission2_buoy_orbit.py)
**Görev:** İleri kategori — *Otonom Navigasyon, İntikal ve Kontrollü Alan Geçişi*. Araç iskeleden kalkar, dalar, şamandıranın etrafındaki güvenlik çemberine **hiç girmeden** bir tam tur atar, bitiş noktasına gidip yüzeye çıkar. Süre sınırı 5 dk.

```bash
python navigation/mission2_buoy_orbit.py
```

1. Önce planlanan rota statik olarak gösterilir ve `auv_route_preview.png` olarak kaydedilir.
2. Pencere kapatılınca canlı animasyon başlar: solda harita, sağda derinlik–zaman ve şamandıraya mesafe grafikleri, altta durum bandı.
3. Animasyon penceresi kapatılınca terminale özet basılır (son durum, süre, ihlal sayısı).

![Görev 2 planlanan rota](docs/mission2_route.png)

### 3.1 Durum makinesi

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> DIVE: INIT_WAIT_SEC doldu
    DIVE --> TRANSIT_TO_BUOY: |derinlik − hedef| < Z_TOLERANCE
    TRANSIT_TO_BUOY --> ORBIT: teğet giriş noktasına ulaşıldı
    ORBIT --> ORBIT: tam tur bitti ama bitiş hattı çemberi kesiyor
    ORBIT --> TRANSIT_TO_END: tam tur bitti VE çıkış güvenli
    TRANSIT_TO_END --> SURFACE: bitişe ulaşıldı
    SURFACE --> DONE: yüzeyde
    INIT --> ABORT: süre > MAX_MISSION_SEC
    DIVE --> ABORT
    TRANSIT_TO_BUOY --> ABORT
    ORBIT --> ABORT
    TRANSIT_TO_END --> ABORT
    SURFACE --> ABORT
```

| Durum | Davranış |
|---|---|
| `INIT` | Tüm itki sıfır, `INIT_WAIT_SEC` beklenir |
| `DIVE` | Sadece dikey (heave) itki, hız `AUV_DIVE_RATE` ile sınırlı |
| `TRANSIT_TO_BUOY` | Orbit waypoint'leri bir kez hesaplanır; araç ilk waypoint'e (teğet giriş noktası) gider |
| `ORBIT` | Çember üzerindeki 36 waypoint sırayla takip edilir, hız %75'e düşürülür. Tur bitince, bitişe giden düz hat çemberi kesmeyene kadar dönmeye devam edilir |
| `TRANSIT_TO_END` | Bitiş noktasına düz git, derinliği koru |
| `SURFACE` | Yüzeye çık |
| `DONE` / `ABORT` | Tüm itki sıfır |

### 3.2 Algoritmalar

**Teğet giriş.** Araç şamandıraya doğrudan yönelmez. Yaklaşma kerterizinden `90° × yön` kaydırılmış, çember üzerindeki noktayı hedefler; böylece çembere teğet girer ve sınırı kesmez (`build_orbit_waypoints`).

**Güvenli çıkış.** Tur tamamlandığında aracın çember üzerindeki konumu `p`, şamandıra `b`, bitiş `e` olsun. `(e − p) · (p − b) ≥ 0` ise bitişe giden doğrultu dışarı ya da teğet bakıyordur ve düz hat çembere girmez (`exit_clear`). Değilse araç orbit'e devam eder ve her waypoint'te tekrar kontrol eder.

**Waypoint kontrolcüsü** (`WaypointController`). Kerteriz hatasına PD kontrol (`KP=2.0`, `KD=0.4`), dönüş hızı `AUV_TURN_RATE` ile sınırlı. İleri hız hataya göre ayarlanır:

| Kerteriz hatası | İleri hız (surge) |
|---|---|
| < 20° | Tam hız |
| 20°–90° | Doğrusal azalır |
| > 90° | 0 (yerinde dön) |

**Araç modeli** (`SimulatedVehicle`). Gövde → NED dönüşümüyle 4 serbestlik dereceli kinematik model (surge, sway, heave, yaw); derinlik ≥ 0. Gerçek araçta bu sınıf DVL/IMU/itki sürücüleriyle değiştirilir (`get_pose`, `set_thrust`, `all_stop` arayüzü korunarak).

**Güvenlik izleme.** Her adımda, hangi durumda olursa olsun, şamandıraya mesafe `ORBIT_RADIUS − 0.5 m` altına inerse ihlal sayılır ve loglanır; animasyonda çember kırmızı yanıp söner.

**Koordinatlar.** Varsayılan yerel NED (metre). `USE_GPS = True` ile WGS-84 koordinatları girilir; başlangıç noktası referans alınarak eşdikdörtgen yaklaşımla NED'e çevrilir (`haversine_to_ned`).

### 3.3 Parametreler (`CONFIG` sınıfı)

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `USE_GPS` | `False` | `True` → `*_GPS` koordinatları, `False` → `*_NED` |
| `START_NED` / `BUOY_NED` / `END_NED` | (0,0) / (70,50) / (20,90) | (kuzey, doğu) metre |
| `START_GPS` / `BUOY_GPS` / `END_GPS` | — | (enlem, boylam) |
| `DIVE_DEPTH` | 5.0 m | Seyir derinliği |
| `ORBIT_RADIUS` | 10.0 m | Güvenlik çemberi yarıçapı |
| `ORBIT_WAYPOINTS` | 36 | Tur başına waypoint (10° adım) |
| `ORBIT_DIRECTION` | `1` | `1` saat yönü, `-1` saat yönü tersi |
| `XY_TOLERANCE` / `Z_TOLERANCE` | 1.2 m / 0.3 m | Waypoint / derinlik kabul toleransı |
| `INIT_WAIT_SEC` | 3.0 s | Başlangıç beklemesi |
| `MAX_MISSION_SEC` | 290 s | Aşılırsa `ABORT` (şartname 5 dk) |
| `AUV_SPEED` | 2.5 m/s | Seyir hızı |
| `AUV_TURN_RATE` | 30 °/s | Maks. dönüş hızı |
| `AUV_DIVE_RATE` | 0.8 m/s | Maks. dalış/çıkış hızı |
| `SIM_DT` | 0.05 s | Kontrol periyodu (20 Hz) |
| `PLAYBACK_SPEED` | 2.0 | Simülasyon hızlandırma katsayısı |
| `ANIM_INTERVAL` / `TRAIL_LENGTH` | 30 ms / 600 | Animasyon kare süresi / iz uzunluğu |

Varsayılan parametrelerle görev ~120 s (simülasyon zamanı) sürer; şamandıraya en yakın mesafe ~9.94 m'dir.

---

## 4. Görüntü işleme

Tüm scriptler `--help` destekler. Komutlar depo kök dizininden çalıştırılır; model yolları dosya konumuna göre çözülür, bu yüzden başka bir dizinden çalıştırmak da sorun olmaz.

### 4.1 Model kartı

| Model | Taban | Sınıflar | Eğitim |
|---|---|---|---|
| `45epoc.pt` (varsayılan), `best.pt`, `last.pt` | YOLOv8s | `circle`, `hexagon`, `pentagon`, `square`, `triangle` | Roboflow `shapeclassifier_group_9_ID_409` veri seti, `imgsz=800`, `epochs=50`, `batch=16`, Ultralytics 8.2.103 |
| `yolov8n.pt` | YOLOv8n | COCO 80 sınıf | Ön-eğitimli, değiştirilmemiş |

> Bilgiler `.pt` dosyalarının içine gömülü eğitim argümanlarından okunmuştur; üç dosya da aynı veri seti ve ayarlarla eğitilmiştir. (`45epoc.pt` 65 MB, `best.pt`/`last.pt` 22 MB). Yeni bir eğitim yaptığınızda bu tabloyu güncelleyin.

### 4.2 `yolo_detect.py` — nesne tespiti

```bash
python vision/yolo_detect.py --source vision/test_images/allShapes.jpg      # fotoğraf
python vision/yolo_detect.py --source 0                                      # webcam
python vision/yolo_detect.py --source kayit.mp4 --save sonuc.avi             # video → dosya
python vision/yolo_detect.py --source 0 --enhance --conf 0.4                 # su altı ön işleme
python vision/yolo_detect.py --source 0 --model vision/models/yolov8n.pt     # COCO modeli
```

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--source` | `0` | Görüntü yolu (`.jpg/.png/.bmp`), video yolu veya kamera indeksi |
| `--model` | `vision/models/45epoc.pt` | YOLO ağırlıkları |
| `--conf` | `0.5` | Güven eşiği |
| `--enhance` | kapalı | Su altı ön işleme: HSV parlaklığı ×0.7 → gri → CLAHE (clip 2.0, 8×8). Tespit işlenmiş karede yapılır, kutular orijinal kareye çizilir |
| `--save` | — | Çıktı dosyası (fotoğraf için `.jpg`, video/kamera için XVID `.avi`, 20 FPS) |

Video/kamerada ekranda FPS gösterilir; `q` ile çıkılır.

### 4.3 `shape_detect.py` — hibrit şekil tanıma

YOLO nesnenin yerini bulur, OpenCV şekli bağımsız olarak doğrular. Modelin yanlış sınıflandırdığı durumlarda ikinci bir görüş verir; `--no-yolo` ile model olmadan da çalışır.

```
kare ──► YOLO kutuları ──► her kutu kırpılır
                              │
                              ▼
          Gauss bulanıklığı ─► B, G, R kanallarında ayrı Canny ─► birleştir (max) ─► dilate
                              │
                              ▼
          en büyük kontur ─► approxPolyDP (ε = 0.04·çevre) ─► köşe sayısı
                              │
          3 → Ucgen   4 → Kare (en/boy 0.95–1.05) / Dikdortgen
          5 → Besgen  6 → Altigen   >6 → Daire
```

Kanal bazlı Canny, gri tonda aynı parlaklıkta kalan renk çiftlerinde (ör. zeytin zemin üzerinde mor daire) kenar kaybını önler.

```bash
python vision/shape_detect.py --source vision/test_images/hexagon.jpg
python vision/shape_detect.py --source 0
python vision/shape_detect.py --source vision/test_images/circle.jpg --no-yolo
```

### 4.4 `line_follow.py` — kablo/hat takibi

```bash
python vision/line_follow.py               # webcam
python vision/line_follow.py --source kayit.mp4
```

Gri → Gauss (5×5) → Canny (50/150) → `HoughLinesP` (eşik 50, min uzunluk 50 px, maks. boşluk 10 px). Bulunan tüm çizgilerin ortalama x-merkezi görüntü merkezinden `DEADBAND = 50 px`'den fazla sapıyorsa `Move Left` / `Move Right`, değilse `Move Forward` yazılır. `steer(frame)` fonksiyonu komutu döndürdüğü için doğrudan itki kontrolüne bağlanabilir.

---

## 5. Görev planlama — Hazine Avı

**Dosya:** [`planning/treasure_hunt_sim.py`](planning/treasure_hunt_sim.py) — *"ABRA — Kayıp Hazine Avı: Atlantis'in Peşinde"*

```bash
python planning/treasure_hunt_sim.py
```

Tkinter penceresine değerler girilip **Çiz**'e basılınca 3B sahne çizilir ve araç rotası animasyonla oynatılır.

| Girdi | Anlamı |
|---|---|
| `ix, jx, kx` | Başlangıç noktası X (x, y, z) |
| `iy, jy, ky` | Varış noktası Y (x, y, z) |
| `a` | Başlangıç karesi yarı kenarı; varıştaki ilk kare de bu boyuttadır |
| `b`, `c` | Varış noktası etrafındaki 2. ve 3. eş merkezli karenin yarı kenarları |
| `derinlik(k)` | Seyir derinliği. Z ekseni `[-20, 0]` aralığında çizildiği için **negatif** girin (ör. `-5`) |
| Animasyon Hızı | Kare başına ms (50–500) |

**Üretilen geometri:** başlangıç etrafında 4 şamandıra (kenar `2a`), varış etrafında 3 eş merkezli kare (12 şamandıra). Rota: başlangıçta dikey dalış → `x` ekseninde `2a` kadar ilerleyip başlangıç karesinden çık → varış karesine `y` ekseninde `2a` mesafeden yaklaş → varışa git → yüzeye çık. Her bölüm 20 ara noktayla doğrusal enterpole edilir; anlık konum pencerede gösterilir.

---

## 6. Webots simülasyonları

İki dünya da aynı araç modelini (`TyfTupURDF2`) kullanır: URDF'den dönüştürülmüş gövde, **6 sürekli dönen itki motoru** (`S3`–`S8`), servo ile döndürülen kamera kolu (`Servo_Kol_revolute`) ve `Test_Camera` adlı ön kamera. Araç `supervisor TRUE` ile tanımlıdır ve `WATER` (`Fluid`) düğümü içinde yüzer.

> **Araç 3B modelleri:** PROTO dosyası gövde parçalarını `protos/meshes/*.STL` yolundan yükler (ör. `base_link.STL`, `S3.STL`…`S8.STL`, `P3.STL`…`P8.STL`). STL dosyaları depoda yoktur; aracın görünmesi için URDF dışa aktarımındaki `meshes/` klasörünü her iki dünyanın `protos/` klasörüne kopyalayın. Mesh'ler olmadan simülasyon çalışır ama araç gövdesi görünmez.

Her dünya aynı desenle çalışır:

```
gui/*.py  ──yazar──►  controllers/<supervisor>/<veri>.json  ──izler (mtime)──►  Supervisor controller
                                                                                   │
                                                                                   ▼
                                                            DEF adlı düğümlerin translation/rotation alanları
```

Simülasyon çalışırken GUI'den yeni parkur üretildiğinde dünya **yeniden başlatmadan** güncellenir.

### 6.1 Şamandıra parkuru — `webots/buoy_world`

1. Webots'ta `webots/buoy_world/worlds/teknofest_ocean1.wbt` dosyasını açıp simülasyonu başlatın.
2. Ayrı bir terminalde: `python webots/buoy_world/gui/gui.py`
3. `ix, jx` (başlangıç merkezi), `iy, jy` (bitiş merkezi), `a, b, c` (kare yarı kenarları) girip **JSON'a Yaz**'a basın.

| Şamandıra (`DEF BALL_RED_n`) | Konum |
|---|---|
| 1–4 | Başlangıç karesi köşeleri `(ix±a, jx±a)` |
| 5–8 | Bitiş merkezi etrafında yarı kenarı `a` olan kare |
| 9–12 | Yarı kenarı `b` olan kare |
| 13–16 | Yarı kenarı `c` olan kare |
| 17 | Bitiş merkezi `(iy, jy)` |
| 18 | Başlangıç karesinin merkezi |

Tüm şamandıraların z değeri `gui.py` içinde `10.5` olarak sabittir (dünyanın su seviyesine göre ayarlanmış). `buoy_controller` her adımda `positions.json` dosyasının değişim zamanını kontrol eder ve değiştiyse 18 düğümü taşır.

### 6.2 Boru/kablo takip parkuru — `webots/cable_track_world`

1. Webots'ta `webots/cable_track_world/worlds/teknofest_ocean2.wbt` dosyasını açıp simülasyonu başlatın.
2. Ayrı bir terminalde: `python webots/cable_track_world/gui/pipe_gui.py`
3. Yeni rastgele harita `map_data.json`'a yazılır, matplotlib önizlemesi açılır ve Webots sahnesi güncellenir.

**Boru üretme algoritması** (`pipe_generator.generate_random_pipe_map`):

- 40 × 40 m alan, her boru 4 m. Tip `a` = dikey (y ekseni), tip `b` = yatay (x ekseni).
- İlk boru rastgele bir yerde dikey başlar; iki ucu "serbest uç" listesine eklenir.
- Her adımda rastgele bir serbest uç seçilir, rastgele tipte yeni boru o uca bağlanmaya çalışılır. Alan dışına taşan veya mevcut borularla (bağlandığı ebeveyn dışında) kesişen adaylar elenir.
- Aynı tipte iki boru art arda gelirse Webots'ta üst üste binmemeleri için 0.30 m yanal kaydırma (`OFFSET`) uygulanır.
- En fazla 30 boru (dünyada `PIPE_1`…`PIPE_30` düğümleri var). Bağlantı noktalarından 4 tanesi rastgele seçilir.

`pipe_gui.py` seçilen 4 bağlantı noktasına `üçgen, daire, altıgen, dikdörtgen, kare, yamuk, beşgen, elmas` arasından rastgele 4 farklı şekil atar.

**`pipe_controller`** boruları `z = -8` derinliğine, tipine göre sabit döndürmeyle yerleştirir. Şekiller `z = -7.7`'ye, Türkçe adın karşılığı olan DEF düğümüne taşınır:

| JSON `sekil` | Webots DEF |
|---|---|
| kare | `SQUARE` |
| dikdörtgen | `RECTANGLE` |
| üçgen | `TRIANGLE` |
| daire | `CIRCLE` |
| altıgen | `HEXAGON` |
| beşgen | `PENTAGON` |
| yamuk | `TRAPEZOID` |
| elmas | `DIAMOND` |

### 6.3 `auv_controller`

Her iki dünyada da araç controller'ı şu an yalnızca `Test_Camera` görüntüsünü (RGBA → BGR) 32 ms adımlarla bir OpenCV penceresinde gösterir; `ESC` ile kapanır. Otonom davranış (ör. `vision/line_follow.steer` ile kablo takibi, itki motorlarının sürülmesi) eklenecek yer burasıdır.

---

## 7. Veri formatları (JSON)

### `webots/buoy_world/controllers/buoy_controller/positions.json`

18 elemanlı `[x, y, z]` listesi; sıra §6.1 tablosundaki gibidir.

```json
[[-3, 3, 10.5], [3, 3, 10.5], [-3, -3, 10.5], [3, -3, 10.5], "... toplam 18 eleman"]
```

### `webots/cable_track_world/controllers/pipe_controller/map_data.json`

```json
{
  "borular": [
    { "tip": "a", "merkez": [12, 36] },
    { "tip": "b", "merkez": [14, 38] }
  ],
  "secili_baglanti_noktalari": [
    { "parent_index": 0, "child_index": 2, "connection_point": [12, 34], "sekil": "elmas" }
  ]
}
```

| Alan | Açıklama |
|---|---|
| `borular[i].tip` | `"a"` dikey, `"b"` yatay |
| `borular[i].merkez` | Boru merkezi `[x, y]` (m). `i`. boru Webots'taki `PIPE_{i+1}` düğümüne yerleşir |
| `parent_index` / `child_index` | Bağlantıdaki iki borunun `borular` içindeki indeksi |
| `connection_point` | Bağlantı noktası `[x, y]` |
| `sekil` | Bu noktaya konacak şekil (Türkçe ad, §6.2 tablosu) |

---

## 8. Testler

```bash
python tests/test_core.py      # ya da: pytest tests/
```

`ultralytics` veya Webots gerektirmez (`numpy`, `matplotlib`, `opencv` yeterli).

| Test | Doğruladığı |
|---|---|
| `test_mission2_never_enters_safety_circle` | Görev 2 her iki dönüş yönünde `DONE` ile ve süre sınırı içinde biter; **tüm görev boyunca** şamandıraya `ORBIT_RADIUS − 0.5 m`'den fazla yaklaşılmaz |
| `test_orbit_waypoints_on_radius` | Orbit waypoint'lerinin tamamı tam yarıçap üzerinde, tur kapalı (37 nokta) |
| `test_pipe_map_inside_area` | 20 rastgele haritada boru sayısı 1–30, en fazla 4 seçili bağlantı, tüm borular alan içinde |
| `test_classify_shape` | Sentetik üçgen, kare, dikdörtgen, altıgen ve daire doğru sınıflanır |

---

## 9. Bilinen sınırlamalar ve yol haritası

- **Navigasyon ile Webots bağlı değil.** `mission2_buoy_orbit.py` kendi kinematik modelini kullanır. Sonraki adım: `SimulatedVehicle` yerine Webots'taki aracın konumunu okuyup `S3`–`S8` motorlarını süren bir adaptör yazmak.
- **Görüntü işleme ile araç bağlı değil.** `auv_controller` şu an yalnızca kamerayı gösterir; `line_follow.steer` ve `shape_detect.classify_shape` fonksiyonları doğrudan çağrılabilecek şekilde ayrıldı.
- **Hidrodinamik yok.** Araç modeli akıntı, atalet ve sürüklenme içermez; gerçek araçta `WaypointController` kazançları (`KP`, `KD`) ve `XY_TOLERANCE` sahada yeniden ayarlanmalıdır.
- **Sabit derinlikler.** Webots'ta şamandıra `z = 10.5`, boru `z = -8`, şekil `z = -7.7` değerleri dünyaya göre koda gömülüdür; dünya değişirse güncellenmelidir.
- **Araç STL mesh'leri depoda yok** (bkz. §6).
- **Kontur sınıflandırıcı** tek, belirgin şekilli kırpıntılar için tasarlandı; karmaşık arka planda ilk (en büyük) kontur şekil olmayabilir.

---

## 10. Değişiklik geçmişi (yeniden yapılandırma)

Depo "final" yapıya getirilirken dosyalar `git mv` ile taşındı (geçmiş korunur, `git log --follow <dosya>` ile izlenebilir).

| Eski konum | Yeni konum |
|---|---|
| `AutonomousNavigation/Mission2.py` | `navigation/mission2_buoy_orbit.py` |
| `Object-Detection-Test/Model/` | `vision/models/` |
| `Object-Detection-Test/Test/` | `vision/test_images/` |
| `Object-Detection-Test/cable.py` | `vision/line_follow.py` |
| `Object-Detection-Test/objectMain.py` | `vision/yolo_detect.py` + `vision/shape_detect.py` (çalışan deneyler ayıklandı) |
| `simulation/treasurehuntsim.py` | `planning/treasure_hunt_sim.py` |
| `simulation/webots_simulations/webots_buoy/` | `webots/buoy_world/` |
| `simulation/webots_simulations/webots_CableTrack/` | `webots/cable_track_world/` |

**Kaldırılanlar:** boş `simulation/hardware.py` ve `simulation/underwater.py`; `simulation/cabletracking.py` (`pipe_generator.py`'nin eski kopyası); `tempCodeRunnerFile.py` (VS Code Code Runner artığı); `__pycache__`; `teknofest_ocean1.zip` (`.wbt`'nin yedeği); Webots'un kullanıcıya özel `.wbproj`/`.jpg` dosyaları (artık `.gitignore`'da). `objectMain.py` içindeki yorum satırına alınmış deneyler (bıçak/silah modelleri — depoda olmayan ağırlıklar, ekran yakalama vb.) `a8d4d4a` commit'inde duruyor.

**Düzeltilen hatalar:**

- **Görev 2 — güvenlik çemberi ihlali:** Orbit tamamlanınca araç doğrudan bitişe gidiyordu; varsayılan yerleşimde bu hat şamandıranın **0.97 m** yakınından geçiyordu (çemberin içi). İhlal sayacı yalnızca `ORBIT` durumunda çalıştığı için görünmüyordu. Artık çıkış yalnızca düz hat çemberi kesmiyorsa yapılıyor ve ihlal kontrolü tüm durumlarda çalışıyor (en yakın mesafe artık ~9.94 m).
- **Hazine Avı animasyonu oynamıyordu:** `FuncAnimation` nesnesine referans tutulmadığı için çöp toplayıcı tarafından siliniyordu.
- **Şekil sınıflandırıcı** `circle.jpg` ve `hexagon.jpg` test görsellerinde gri tonda kontrast olmadığı için `Bilinmiyor` dönüyordu → kanal bazlı Canny.
- **`pipe_controller`** `map_data.json` dosyasını çalışma dizinine göre arıyordu → dosya konumuna göre.
- **`positions.json`** boştu ve ilk açılışta JSON hatası veriyordu → `[]`.

---

## 11. Lisans

Bu proje **GNU Affero General Public License v3.0** (AGPL-3.0) ile lisanslanmıştır, tam metin [`LICENSE`](LICENSE) dosyasındadır.

Bu lisansın seçilme nedeni, görüntü işleme modülünün ve `vision/models/` altındaki modellerin AGPL-3.0 lisanslı [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) kullanmasıdır. Projeyi kullanabilir, değiştirebilir ve dağıtabilirsiniz. Değiştirilmiş bir sürümü dağıtırsanız ya da ağ üzerinden hizmet olarak sunarsanız, kaynak kodunu aynı lisansla açmanız gerekir.

`webots/*/protos/TyfTupURDF2.proto` dosyaları kendi başlıklarında belirtildiği gibi Apache License 2.0'dır.

---

**Depo:** https://github.com/buraksanlilar/IUE_AUV
