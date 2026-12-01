import tkinter as tk
from tkinter import ttk, messagebox
import json
import os

def export_positions_to_json(positions):
    # Z bileşenini 10 sabitle
    for pos in positions:
        pos[2] = 10.5

    # 18 pozisyon değilse uyarı ver
    if len(positions) != 18:
        messagebox.showerror("Hata", f"{len(positions)} pozisyon üretildi, 18 olmalı!")
        return

    # JSON'a yaz
    json_path = os.path.join(os.path.dirname(__file__), "..", "controllers", "buoy_controller", "positions.json")
    json_path = os.path.normpath(json_path)
    with open(json_path, "w") as f:
     json.dump(positions, f)
        

def submit():
    try:
        ix, jx = int(entry_ix.get()), int(entry_jx.get())
        iy, jy = int(entry_iy.get()), int(entry_jy.get())
        a, b, c = int(entry_a.get()), int(entry_b.get()), int(entry_c.get())
    except ValueError:
        messagebox.showerror("Hata", "Lütfen tüm girişleri sayı olarak girin!")
        return


    # 4 adet başlangıç noktası
    start_buoys = [
        [ix - a, jx + a, 10.5],  # 1
        [ix + a, jx + a, 10.5],  # 2
        [ix - a, jx - a, 10.5],  # 3
        [ix + a, jx - a, 10.5]   # 4
    ]

    # Bitirme alanları için kare fonksiyonu
    def square(cx, cy, cz, r):
        return [
            [cx - r, cy + r, 10.5],  # 5
            [cx + r, cy + r, 10.5],  # 6
            [cx - r, cy - r, 10.5],  # 7
            [cx + r, cy - r, 10.5]   # 8
        ]

    # 3 kare = 12 pozisyon
    finish_buoys = (
        square(iy, jy, 10.5, a) +  # 5-8
        square(iy, jy, 10.5, b) +  # 9-12
        square(iy, jy, 10.5, c)    # 13-16
    )

    # Başlangıç karesinin merkezi
    center_start_x = sum([pos[0] for pos in start_buoys]) / 4
    center_start_y = sum([pos[1] for pos in start_buoys]) / 4

    # 2 özel pozisyon: Merkezler
    extra1 = [iy, jy, 10.5]  # 17
    extra2 = [center_start_x, center_start_y, 10.5]  # 18: başlangıç karesinin tam ortası

    # Tüm pozisyonları sırayla birleştir
    all_positions = start_buoys + finish_buoys + [extra1, extra2]

    export_positions_to_json(all_positions)
    messagebox.showinfo("Tamam", f"{len(all_positions)} şamandıra JSON'a yazıldı.")

# GUI Kurulumu
root = tk.Tk()
root.title("Şamandıra Koordinatları")

style = ttk.Style()
style.configure("TLabel", font=("Helvetica", 16))
style.configure("TEntry", font=("Helvetica", 16))
style.configure("TButton", font=("Helvetica", 16), padding=10)

frame = ttk.Frame(root, padding=20)
frame.pack()

def create_entry(label_text, row):
    ttk.Label(frame, text=label_text).grid(row=row, column=0, sticky=tk.W, pady=5)
    entry = ttk.Entry(frame)
    entry.grid(row=row, column=1, pady=5)
    return entry

# Giriş alanları
entry_ix = create_entry("ix:", 0)
entry_jx = create_entry("jx:", 1)
entry_iy = create_entry("iy:", 2)
entry_jy = create_entry("jy:", 3)
entry_a = create_entry("a:", 4)
entry_b = create_entry("b:", 5)
entry_c = create_entry("c:", 6)


# Buton
ttk.Button(frame, text="JSON'a Yaz", command=submit).grid(row=9, columnspan=2, pady=20)
root.mainloop()
