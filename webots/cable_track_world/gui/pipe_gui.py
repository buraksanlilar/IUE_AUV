from pipe_generator import generate_random_pipe_map
import matplotlib.pyplot as plt
import json
import random
import os

# Mevcut şekiller
shapes = ["üçgen", "daire", "altıgen", "dikdörtgen", "kare", "yamuk", "beşgen", "elmas"]

# Rastgele 4 tanesini seç
selected_shapes = random.sample(shapes, 4)

# Haritayı üret
data = generate_random_pipe_map()
pipes = data["borular"]
connections = data["secili_baglanti_noktalari"]

# Her bağlantı noktasına bir şekil ata
for i in range(min(4, len(connections))):
    connections[i]["sekil"] = selected_shapes[i]

# 🔧 JSON dosyası yolu (__file__ ile çözülmüş)
json_path = os.path.join(os.path.dirname(__file__), "..", "controllers", "pipe_controller", "map_data.json")
json_path = os.path.normpath(json_path)

# JSON olarak kaydet
with open(json_path, "w") as f:
    json.dump(data, f, indent=2)

# Görselleştirme
fig, ax = plt.subplots(figsize=(6, 6))

# Alan sınırı
ax.plot([0, 40, 40, 0, 0], [0, 0, 40, 40, 0], 'k-', linewidth=1)

# Boruları çiz
for pipe in pipes:
    x, y = pipe["merkez"]
    if pipe["tip"] == "a":
        ax.plot([x, x], [y - 2, y + 2], color="blue", linewidth=2)
    else:
        ax.plot([x - 2, x + 2], [y, y], color="red", linewidth=2)

# Bağlantı noktalarını ve şekillerini çiz
for conn in connections:
    x, y = conn["connection_point"]
    sekil = conn.get("sekil", "")
    ax.plot(x, y, marker="D", color="black", markersize=10)
    if sekil:
        ax.text(x + 0.5, y + 0.5, sekil, fontsize=9, color="green")

# Ayarlar
ax.set_xlim(-1, 41)
ax.set_ylim(-1, 41)
ax.set_aspect("equal")
plt.title("Rastgele Boru Haritası ve Şekil Atamaları")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.grid(True)
plt.tight_layout()
plt.show()
