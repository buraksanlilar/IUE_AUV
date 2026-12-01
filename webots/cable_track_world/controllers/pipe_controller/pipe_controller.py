import os
from controller import Supervisor
import json

supervisor = Supervisor()
timestep = int(supervisor.getBasicTimeStep())

json_file = os.path.join(os.path.dirname(__file__), "map_data.json")
last_modified_time = os.path.getmtime(json_file)

rotation_a = [0.983, 0.0915, 0.159, -1.59]
rotation_b = [-0.599841, -0.565769, 0.56577, 2.04586]
SABIT_Z = -8

# Şekil eşlemesi
sekil_mapping = {
    "kare": "SQUARE",
    "yamuk": "TRAPEZOID",
    "beşgen": "PENTAGON",
    "elmas": "DIAMOND",
    "daire": "CIRCLE",
    "üçgen": "TRIANGLE",
    "altıgen": "HEXAGON",
    "dikdörtgen": "RECTANGLE"
}

while supervisor.step(timestep) != -1:
    current_modified_time = os.path.getmtime(json_file)

    if current_modified_time != last_modified_time:
        with open(json_file, "r") as f:
            data = json.load(f)

        pipes = data["borular"]
        last_modified_time = current_modified_time

        # Boruları yerleştir
        for i, pipe in enumerate(pipes):
            x, y = pipe["merkez"]
            tip = pipe["tip"]
            node_name = f"PIPE_{i+1}"
            node = supervisor.getFromDef(node_name)
            if node is None:
                print(f"{node_name} not found")
                continue

            translation_field = node.getField("translation")
            rotation_field = node.getField("rotation")

            if tip == "a":
                translation_field.setSFVec3f([x, y, SABIT_Z])
                rotation_field.setSFRotation(rotation_a)
            elif tip == "b":
                translation_field.setSFVec3f([x, y, SABIT_Z])
                rotation_field.setSFRotation(rotation_b)

        # Şekilleri yerleştir
        if "secili_baglanti_noktalari" in data:
            for i, conn in enumerate(data["secili_baglanti_noktalari"]):
                x, y = conn["connection_point"]
                sekil_tr = conn.get("sekil", "").lower()
                sekil_def = sekil_mapping.get(sekil_tr)

                if not sekil_def:
                    print(f"Şekil eşlemesi bulunamadı: {sekil_tr}")
                    continue

                node = supervisor.getFromDef(sekil_def)
                if node is None:
                    print(f"{sekil_def} bulunamadı")
                    continue

                translation_field = node.getField("translation")
                translation_field.setSFVec3f([x, y, -7.7])
