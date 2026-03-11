import random
import json
import matplotlib.pyplot as plt

# Alan sınırları (metre cinsinden)
AREA_MIN = 0
AREA_MAX = 40


def get_segment(pipe):
    """Verilen borunun kapladığı segmenti döndürür.
    Tip "a" (dikey): merkez (x,y) ile [y-2, y+2] arası.
    Tip "b" (yatay): merkez (x,y) ile [x-2, x+2] arası.
    """
    tip = pipe["tip"]
    x, y = pipe["merkez"]
    if tip == "a":
        return (x, y - 2, x, y + 2)
    else:
        return (x - 2, y, x + 2, y)


def segments_intersect(seg1, seg2):
    """İki axis-paralel segmentin kesişip kesişmediğini kontrol eder.
    Tek nokta kesişmesi durumunda, o noktayı döndürür; daha uzun kesişimler için None döner.
    seg = (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = seg1
    x3, y3, x4, y4 = seg2

    # Her iki segment de dikey ise:
    if x1 == x2 and x3 == x4:
        if x1 != x3:
            return False, None
        A_low, A_high = sorted([y1, y2])
        B_low, B_high = sorted([y3, y4])
        overlap_low = max(A_low, B_low)
        overlap_high = min(A_high, B_high)
        if overlap_low < overlap_high:
            return True, None
        elif overlap_low == overlap_high:
            return True, (x1, overlap_low)
        else:
            return False, None

    # Her iki segment yatay ise:
    elif y1 == y2 and y3 == y4:
        if y1 != y3:
            return False, None
        A_low, A_high = sorted([x1, x2])
        B_low, B_high = sorted([x3, x4])
        overlap_low = max(A_low, B_low)
        overlap_high = min(A_high, B_high)
        if overlap_low < overlap_high:
            return True, None
        elif overlap_low == overlap_high:
            return True, (overlap_low, y1)
        else:
            return False, None
    else:
        # Birisi dikey, diğeri yatay ise:
        if x1 == x2 and y3 == y4:
            A_low, A_high = sorted([y1, y2])
            B_low, B_high = sorted([x3, x4])
            pt = (x1, y3)
            if B_low <= x1 <= B_high and A_low <= y3 <= A_high:
                return True, pt
            else:
                return False, None
        elif y1 == y2 and x3 == x4:
            A_low, A_high = sorted([x1, x2])
            B_low, B_high = sorted([y3, y4])
            pt = (x3, y1)
            if A_low <= x3 <= A_high and B_low <= y1 <= B_high:
                return True, pt
            else:
                return False, None


def check_collision(new_pipe, pipes, connection_point, parent_index):
    """Yeni borunun, daha önceki borularla çakışıp çakışmadığını kontrol eder.
    Çakışma sadece, bağlantı noktasındaki temas (connection_point) ve ilgili parent pipe için izin verilir.
    """
    new_seg = get_segment(new_pipe)
    for i, old_pipe in enumerate(pipes):
        old_seg = get_segment(old_pipe)
        intersects, point = segments_intersect(new_seg, old_seg)
        if intersects:
            if i == parent_index and point is not None and point == connection_point:
                continue
            return True
    return False


# --- DALLANABİLEN (BRANCHING) BORU PARKURU ALGORİTMASI ---

pipes = []
# free_endpoints listesinde, her eleman:
# { "coord": (x, y), "parent_index": index, "parent_type": "a" veya "b" }
free_endpoints = []
# Bağlantı noktalarını kaydedeceğimiz liste.
# Her bağlantıda; hangi iki borunun bağlantısı olduğu ve bağlantı noktasının koordinatı saklanır.
connections = []

# İlk boru: tip "a" (dikey)
start_x = random.randint(0, AREA_MAX)  # x serbest
start_y = random.randint(2, AREA_MAX - 2)  # merkez y [2,38] arası
first_pipe = {"tip": "a", "merkez": [start_x, start_y]}
pipes.append(first_pipe)

# İlk borunun uçları (üst ve alt) kesinlikle alanda:
free_endpoints.append({"coord": (start_x, start_y + 2), "parent_index": 0, "parent_type": "a"})
free_endpoints.append({"coord": (start_x, start_y - 2), "parent_index": 0, "parent_type": "a"})

max_pipes = 30
while free_endpoints and len(pipes) < max_pipes:
    # Serbest uçlardan rastgele birini seçelim.
    idx = random.randrange(len(free_endpoints))
    ep = free_endpoints.pop(idx)
    cp = ep["coord"]  # Bağlantı noktası
    parent_index = ep["parent_index"]
    parent_type = ep["parent_type"]

    # Yeni boru tipini rastgele belirliyoruz:
    new_type = random.choice(["a", "b"])

    candidates = []
    # Yeni boru adaylarını hesaplayalım
    if new_type == "b":
        # Yeni boru yatay: sol ve sağ uç seçenekleri.
        cand_center1 = (cp[0] + 2, cp[1])
        cand_center2 = (cp[0] - 2, cp[1])
        for cand_center in [cand_center1, cand_center2]:
            cx, cy = cand_center
            if not (cx - 2 >= AREA_MIN and cx + 2 <= AREA_MAX and AREA_MIN <= cy <= AREA_MAX):
                continue
            candidate_pipe = {"tip": "b", "merkez": [cx, cy]}
            if check_collision(candidate_pipe, pipes, cp, parent_index):
                continue
            used_option = "left" if cand_center == cand_center1 else "right"
            candidates.append((candidate_pipe, used_option))
    else:
        # new_type == "a" (vertical): üst ve alt uç seçenekleri.
        cand_center1 = (cp[0], cp[1] + 2)
        cand_center2 = (cp[0], cp[1] - 2)
        for cand_center in [cand_center1, cand_center2]:
            cx, cy = cand_center
            if not (cy - 2 >= AREA_MIN and cy + 2 <= AREA_MAX and AREA_MIN <= cx <= AREA_MAX):
                continue
            candidate_pipe = {"tip": "a", "merkez": [cx, cy]}
            if check_collision(candidate_pipe, pipes, cp, parent_index):
                continue
            used_option = "bottom" if cand_center == cand_center1 else "top"
            candidates.append((candidate_pipe, used_option))
    if not candidates:
        continue
    chosen_pipe, used_option = random.choice(candidates)
    new_index = len(pipes)
    pipes.append(chosen_pipe)

    # Bağlantı noktasını kaydedelim.
    connections.append({
        "parent_index": parent_index,
        "child_index": new_index,
        "connection_point": cp
    })

    # Yeni eklenen borunun kullanılmayan uç noktasını free_endpoints listesine ekleyelim.
    if chosen_pipe["tip"] == "b":
        cx, cy = chosen_pipe["merkez"]
        if used_option == "left":
            new_free = (cx + 2, cy)
        else:
            new_free = (cx - 2, cy)
    else:
        cx, cy = chosen_pipe["merkez"]
        if used_option == "bottom":
            new_free = (cx, cy + 2)
        else:
            new_free = (cx, cy - 2)
    if AREA_MIN <= new_free[0] <= AREA_MAX and AREA_MIN <= new_free[1] <= AREA_MAX:
        free_endpoints.append({
            "coord": new_free,
            "parent_index": new_index,
            "parent_type": chosen_pipe["tip"]
        })

# Bağlantı noktalarından rastgele 4 tanesini seçelim.
if len(connections) >= 4:
    selected_connections = random.sample(connections, 4)
else:
    selected_connections = connections

# JSON çıktısı: Hem boru bilgileri, tüm bağlantı noktaları hem de rastgele seçilen 4 bağlantı noktası
result = {
    "borular": pipes,
    "secili_baglanti_noktalari": selected_connections
}
print(json.dumps(result, indent=2))

# Görselleştirme (Matplotlib)
fig, ax = plt.subplots(figsize=(6, 6))
# 40x40 alan sınırları
ax.plot([AREA_MIN, AREA_MAX, AREA_MAX, AREA_MIN, AREA_MIN],
        [AREA_MIN, AREA_MIN, AREA_MAX, AREA_MAX, AREA_MIN], 'k-')

# Boruları çizelim:
for pipe in pipes:
    tip = pipe["tip"]
    x, y = pipe["merkez"]
    if tip == "a":
        ax.plot([x, x], [y - 2, y + 2], color="blue", linewidth=2)
    else:
        ax.plot([x - 2, x + 2], [y, y], color="red", linewidth=2)

# Serbest uç noktalarını yeşil dairelerle gösterelim:
for ep in free_endpoints:
    x, y = ep["coord"]
    ax.plot(x, y, 'go', markersize=6)

# Tüm bağlantı noktalarını turuncu karelerle işaretleyelim:
for conn in connections:
    x, y = conn["connection_point"]
    ax.plot(x, y, marker="s", color="orange", markersize=8)

# Rastgele seçilen 4 bağlantı noktasını siyah elmas (diamond) ile vurgulayalım:
for sel in selected_connections:
    x, y = sel["connection_point"]
    ax.plot(x, y, marker="D", color="black", markersize=10)

ax.set_xlim(AREA_MIN - 1, AREA_MAX + 1)
ax.set_ylim(AREA_MIN - 1, AREA_MAX + 1)
ax.set_aspect('equal')
ax.set_title("Kablo Takibi")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.show()
