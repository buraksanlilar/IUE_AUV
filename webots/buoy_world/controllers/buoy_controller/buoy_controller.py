from controller import Supervisor
import json
import os
import time

supervisor = Supervisor()
timestep = int(supervisor.getBasicTimeStep())

# JSON dosyasının tam yolu
filepath = os.path.join(os.path.dirname(__file__), "positions.json")

# Şamandıra node'larını al
balls = []
for i in range(1, 19):
    node = supervisor.getFromDef(f"BALL_RED_{i}")
    if node:
        print(f"✅ Bulundu: BALL_RED_{i}")
        balls.append(node)
    else:
        print(f"❌ BULUNAMADI: BALL_RED_{i}")

def update_positions():
    try:
        with open(filepath, "r") as f:
            positions = json.load(f)
        print(f"📂 JSON okundu, {len(positions)} pozisyon bulundu.")

        for i, pos in enumerate(positions):
            if i < len(balls):
                field = balls[i].getField("translation")
                field.setSFVec3f(pos)
                print(f"📍 BALL_RED_{i+1} konumu güncellendi: {pos}")
            else:
                print(f"⚠️ BALL_RED nesnesi yok: {i+1}")
    except Exception as e:
        print("❌ JSON okuma hatası:", e)

# İlk dosya zamanı
last_modified = 0

# Ana döngü
while supervisor.step(timestep) != -1:
    try:
        current_modified = os.path.getmtime(filepath)
        if current_modified != last_modified:
            print(f"🌀 Dosya değişti: {time.ctime(current_modified)}")
            update_positions()
            last_modified = current_modified
    except Exception as e:
        print("❌ Dosya izleme hatası:", e)
