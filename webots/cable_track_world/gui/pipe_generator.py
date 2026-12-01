import random

AREA_MIN = 0
AREA_MAX = 40

def get_segment(pipe):
    tip = pipe["tip"]
    x, y = pipe["merkez"]
    if tip == "a":
        return (x, y - 2, x, y + 2)
    else:
        return (x - 2, y, x + 2, y)

def segments_intersect(seg1, seg2):
    x1, y1, x2, y2 = seg1
    x3, y3, x4, y4 = seg2

    if x1 == x2 and x3 == x4:
        if x1 != x3: return False, None
        A_low, A_high = sorted([y1, y2])
        B_low, B_high = sorted([y3, y4])
        overlap = max(A_low, B_low), min(A_high, B_high)
        if overlap[0] < overlap[1]: return True, None
        if overlap[0] == overlap[1]: return True, (x1, overlap[0])
        return False, None

    if y1 == y2 and y3 == y4:
        if y1 != y3: return False, None
        A_low, A_high = sorted([x1, x2])
        B_low, B_high = sorted([x3, x4])
        overlap = max(A_low, B_low), min(A_high, B_high)
        if overlap[0] < overlap[1]: return True, None
        if overlap[0] == overlap[1]: return True, (overlap[0], y1)
        return False, None

    if x1 == x2 and y3 == y4:
        if x3 <= x1 <= x4 or x4 <= x1 <= x3:
            if y1 <= y3 <= y2 or y2 <= y3 <= y1:
                return True, (x1, y3)
    if y1 == y2 and x3 == x4:
        if y3 <= y1 <= y4 or y4 <= y1 <= y3:
            if x1 <= x3 <= x2 or x2 <= x3 <= x1:
                return True, (x3, y1)

    return False, None

def check_collision(new_pipe, pipes, connection_point, parent_index):
    new_seg = get_segment(new_pipe)
    for i, old_pipe in enumerate(pipes):
        old_seg = get_segment(old_pipe)
        intersects, point = segments_intersect(new_seg, old_seg)
        if intersects:
            if i == parent_index and point == connection_point:
                continue
            return True
    return False

def generate_random_pipe_map(max_pipes=30):
    pipes = []
    free_endpoints = []
    connections = []

    OFFSET = 0.30

    start_x = random.randrange(0, AREA_MAX + 1, 2)
    start_y = random.randrange(2, AREA_MAX - 1, 2)
    first_pipe = {"tip": "a", "merkez": [start_x, start_y]}
    pipes.append(first_pipe)
    free_endpoints += [
        {"coord": (start_x, start_y + 2), "parent_index": 0, "parent_type": "a"},
        {"coord": (start_x, start_y - 2), "parent_index": 0, "parent_type": "a"},
    ]

    while free_endpoints and len(pipes) < max_pipes:
        ep = free_endpoints.pop(random.randrange(len(free_endpoints)))
        cp, parent_index, parent_type = ep["coord"], ep["parent_index"], ep["parent_type"]
        new_type = random.choice(["a", "b"])
        candidates = []

        if new_type == "b":
            for dx in [2, -2]:
                cx, cy = cp[0] + dx, cp[1]
                if cx - 2 < AREA_MIN or cx + 2 > AREA_MAX:
                    continue
                candidate_pipe = {"tip": "b", "merkez": [cx, cy]}
                if not check_collision(candidate_pipe, pipes, cp, parent_index):
                    candidates.append((candidate_pipe, "left" if dx == 2 else "right"))
        else:
            for dy in [2, -2]:
                cx, cy = cp[0], cp[1] + dy
                if cy - 2 < AREA_MIN or cy + 2 > AREA_MAX:
                    continue
                candidate_pipe = {"tip": "a", "merkez": [cx, cy]}
                if not check_collision(candidate_pipe, pipes, cp, parent_index):
                    candidates.append((candidate_pipe, "bottom" if dy == 2 else "top"))

        if not candidates:
            continue

        chosen_pipe, used_option = random.choice(candidates)
        new_index = len(pipes)

        parent_tip = pipes[parent_index]["tip"]
        tip = chosen_pipe["tip"]
        x, y = chosen_pipe["merkez"]

        # ✅ Doğru yön & tip kontrolüyle offset uygula
        if tip == parent_tip:
            if tip == "a":
                if used_option == "top":
                    x -= OFFSET
                elif used_option == "bottom":
                    x += OFFSET
            elif tip == "b":
                if used_option == "left":
                    y -= OFFSET
                elif used_option == "right":
                    y += OFFSET

        chosen_pipe["merkez"] = [x, y]

        pipes.append(chosen_pipe)
        connections.append({
            "parent_index": parent_index,
            "child_index": new_index,
            "connection_point": cp
        })

        new_free = {
            "b": (x - 2, y) if used_option == "right" else (x + 2, y),
            "a": (x, y - 2) if used_option == "top" else (x, y + 2)
        }[tip]

        if AREA_MIN <= new_free[0] <= AREA_MAX and AREA_MIN <= new_free[1] <= AREA_MAX:
            free_endpoints.append({
                "coord": new_free,
                "parent_index": new_index,
                "parent_type": tip
            })

    selected = random.sample(connections, 4) if len(connections) >= 4 else connections
    return {"borular": pipes, "secili_baglanti_noktalari": selected}
