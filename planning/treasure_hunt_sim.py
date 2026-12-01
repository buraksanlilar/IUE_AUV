import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation


class Point3D:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def __repr__(self):
        return f"Point3D({self.x}, {self.y}, {self.z})"

    @staticmethod
    def plot(points_dict, frame):
        fig = plt.Figure(figsize=(8, 8))  # Büyük boyut
        ax = fig.add_subplot(111, projection='3d')

        for label, (points, color, marker) in points_dict.items():
            X, Y, Z = zip(*[(p.x, p.y, p.z) for p in points])
            ax.scatter(X, Y, Z, c=color, marker=marker, label=label)

        ax.set_xlabel('X Eksen', fontsize=12)
        ax.set_ylabel('Y Eksen', fontsize=12)
        ax.set_zlabel('Z Eksen', fontsize=12)
        ax.set_zlim(-20, 0)  # derinlik ekseni: 0 = yüzey, negatif = su altı
        # Legend ayarları
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fontsize=10,
            framealpha=0.5
        )

        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        return fig, ax, canvas


def draw_plot():
    try:
        ix, jx, kx = int(entry_ix.get()), int(entry_jx.get()), int(entry_kx.get())
        iy, jy, ky = int(entry_iy.get()), int(entry_jy.get()), int(entry_ky.get())
        a, b, c = int(entry_a.get()), int(entry_b.get()), int(entry_c.get())
        depth = int(entry_depth.get())  # Derinlik parametresi
    except ValueError:
        messagebox.showerror("Hata", "Lütfen tüm girişleri sayı olarak girin!")
        return

    xpoint = Point3D(ix, jx, kx)
    ypoint = Point3D(iy, jy, ky)

    initial_squares = [
        Point3D(ix - a, jx + a, kx), Point3D(ix + a, jx + a, kx),
        Point3D(ix - a, jx - a, kx), Point3D(ix + a, jx - a, kx)
    ]

    final_square_as = [
        Point3D(iy - a, jy + a, ky), Point3D(iy + a, jy + a, ky),
        Point3D(iy - a, jy - a, ky), Point3D(iy + a, jy - a, ky)
    ]
    final_square_bs = [
        Point3D(iy - b, jy + b, ky), Point3D(iy + b, jy + b, ky),
        Point3D(iy - b, jy - b, ky), Point3D(iy + b, jy - b, ky)
    ]
    final_square_cs = [
        Point3D(iy - c, jy + c, ky), Point3D(iy + c, jy + c, ky),
        Point3D(iy - c, jy - c, ky), Point3D(iy + c, jy - c, ky)
    ]

    m1 = int(((iy - ix) / abs(iy - ix)) * 2 * a) if ix != iy else 0
    m2 = int(((jy - jx) / abs(jy - jx)) * 2 * a) if jy != jx else 0
    y1point = Point3D(ix + m1, jx, kx)
    y2point = Point3D(iy, jy - m2, ky)

    final_squares = final_square_as + final_square_bs + final_square_cs
    points_dict = {
        "Başlangıç Noktası": ([xpoint], 'k', 'x'),
        "Varış Noktası": ([ypoint], 'r', 'x'),
        "Başlangıç Alanı Şamandıraları": (initial_squares, 'b', 'o'),
        "Varış Alanı Şamandıraları": (final_squares, 'r', 'o'),
        "Path Planning Noktaları": ([y1point, y2point], 'g', '^')
    }

    for widget in plot_frame.winfo_children():
        widget.destroy()

    fig, ax, canvas = Point3D.plot(points_dict, plot_frame)

    # Animasyon için yol noktaları
    path_points = [xpoint, y1point, y2point, ypoint]

    # Lineer interpolasyon
    num_intermediate = 20
    X, Y, Z = [], [], []

    # Başlangıç noktasından derinliğe inme
    X.extend(np.linspace(xpoint.x, xpoint.x, num_intermediate))
    Y.extend(np.linspace(xpoint.y, xpoint.y, num_intermediate))
    Z.extend(np.linspace(xpoint.z, depth, num_intermediate))

    # Normal hareket (derinlikte kalarak)
    for i in range(len(path_points) - 1):
        x_start, y_start, z_start = path_points[i].x, path_points[i].y, depth
        x_end, y_end, z_end = path_points[i + 1].x, path_points[i + 1].y, depth
        X.extend(np.linspace(x_start, x_end, num_intermediate))
        Y.extend(np.linspace(y_start, y_end, num_intermediate))
        Z.extend(np.linspace(z_start, z_end, num_intermediate))

    # Varış noktasından yüzeye çıkma
    X.extend(np.linspace(ypoint.x, ypoint.x, num_intermediate))
    Y.extend(np.linspace(ypoint.y, ypoint.y, num_intermediate))
    Z.extend(np.linspace(depth, 0, num_intermediate))

    line, = ax.plot([], [], [], 'g-', lw=2)
    point, = ax.plot([], [], [], 'go', markersize=8)

    def init():
        line.set_data([], [])
        line.set_3d_properties([])
        point.set_data([], [])
        point.set_3d_properties([])
        return line, point

    def update(frame):
        line.set_data(X[:frame], Y[:frame])
        line.set_3d_properties(Z[:frame])
        point.set_data([X[frame]], [Y[frame]])
        point.set_3d_properties([Z[frame]])
        position_label.config(text=f"Anlık Konum: ({X[frame]:.2f}, {Y[frame]:.2f}, {Z[frame]:.2f})")
        return line, point

    ani = FuncAnimation(
        fig,
        update,
        frames=len(X),
        init_func=init,
        blit=True,
        interval=int(speed_scale.get()),  # Animasyon hızını kaydırıcıdan al
        repeat=False
    )
    plot_frame.ani = ani  # referans tut: yoksa animasyon çöp toplayıcıya gider ve oynamaz

    canvas.draw()


root = tk.Tk()
root.title("ABRA - Kayıp Hazine Avı: Atlantis’in Peşinde")

# Stil ayarları
style = ttk.Style()
style.configure("TFrame", background="#f0f0f0")
style.configure("TLabel", background="#f0f0f0", font=("Helvetica", 20))  
style.configure("TButton", font=("Helvetica", 20), padding=5)  
style.configure("TEntry", font=("Helvetica", 20), padding=5)  

input_frame = ttk.Frame(root, padding="10")
input_frame.pack(side=tk.LEFT, padx=10, pady=10)
plot_frame = ttk.Frame(root, width=800, height=800)
plot_frame.pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.BOTH, expand=True)


def create_entry(label_text, row):
    label = ttk.Label(input_frame, text=label_text)
    label.grid(row=row, column=0, sticky=tk.W, pady=5)
    entry = ttk.Entry(input_frame)
    entry.grid(row=row, column=1, pady=5)
    return entry


entry_ix = create_entry("ix:", 0)
entry_jx = create_entry("jx:", 1)
entry_kx = create_entry("kx:", 2)
entry_iy = create_entry("iy:", 3)
entry_jy = create_entry("jy:", 4)
entry_ky = create_entry("ky:", 5)
entry_a = create_entry("a:", 6)
entry_b = create_entry("b:", 7)
entry_c = create_entry("c:", 8)
entry_depth = create_entry("derinlik(k):", 9)  

# Animasyon hızı kaydırıcısı
speed_label = ttk.Label(input_frame, text="Animasyon Hızı (ms):")
speed_label.grid(row=10, column=0, sticky=tk.W, pady=5)
speed_scale = ttk.Scale(input_frame, from_=50, to=500, orient=tk.HORIZONTAL)
speed_scale.set(200)  # Varsayılan hız
speed_scale.grid(row=10, column=1, pady=5)

# Anlık konum bilgisi etiketi
position_label = ttk.Label(input_frame, text="Anlık Konum: (0.00, 0.00, 0.00)", font=("Helvetica", 20))
position_label.grid(row=11, column=0, columnspan=2, pady=10)

draw_button = ttk.Button(input_frame, text="Çiz", command=draw_plot)
draw_button.grid(row=12, columnspan=2, pady=10)

root.mainloop()
