from pipe_generator import generate_random_pipe_map
import matplotlib.pyplot as plt
import json

# Haritayı üret
data = generate_random_pipe_map()
pipes = data["borular"]
connections = data["secili_baglanti_noktalari"]

# Veriyi JSON olarak kaydet
with open("../controllers/pipe_controller/map_data.json", "w") as f:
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

# Tüm bağlantı noktalarını siyah elmas ile çiz
for conn in connections:
    x, y = conn["connection_point"]
    ax.plot(x, y, marker="D", color="black", markersize=10)

# Ayarlar
ax.set_xlim(-1, 41)
ax.set_ylim(-1, 41)
ax.set_aspect("equal")
plt.title("Rastgele Boru Haritası")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.grid(True)
plt.tight_layout()
plt.show()
