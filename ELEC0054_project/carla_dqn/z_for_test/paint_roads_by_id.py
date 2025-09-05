#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paint each road_id with a color such that adjacent road_ids use different colors.
Enhanced with:
  - Multiple labels along each road (every N waypoints) + labels at start & end
  - Colored outlines (AABB) around each road's waypoint cloud

Usage examples:
  python paint_roads_by_id_colored_plus.py --host 127.0.0.1 --port 2000 --town Town04 ^
      --mode lines --res 4 --line-step 2.5 --thickness 0.12 --life 30 --refresh 30 --label-step 25 --outline-pad 2

Notes:
- 'res' controls waypoint density for grouping/labels (smaller = denser, heavier).
- 'mode points' is lighter; 'mode lines' looks like colored roads.
"""

import argparse
import time
from collections import defaultdict

import carla

# ---------------------------- Color utils ----------------------------

def hsv_to_rgb(h, s, v):
    """h,s,v in [0,1] -> r,g,b in [0,255]"""
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = int(255 * v * (1.0 - s))
    q = int(255 * v * (1.0 - f * s))
    t = int(255 * v * (1.0 - (1.0 - f) * s))
    v = int(255 * v)
    i = i % 6
    if i == 0: r, g, b = v, t, p
    elif i == 1: r, g, b = q, v, p
    elif i == 2: r, g, b = p, v, t
    elif i == 3: r, g, b = p, q, v
    elif i == 4: r, g, b = t, p, v
    else: r, g, b = v, p, q
    return r, g, b

def make_palette(k: int):
    """Evenly spaced hues -> k distinct-ish colors."""
    palette = []
    for i in range(max(1, k)):
        h = (i / float(k)) % 1.0
        s = 0.8
        v = 0.95
        r, g, b = hsv_to_rgb(h, s, v)
        palette.append(carla.Color(r, g, b, 255))
    return palette

# ----------------------------- Drawing ------------------------------

def draw_label(world: carla.World, loc: carla.Location, text: str, color: carla.Color, life: float):
    try:
        world.debug.draw_string(loc + carla.Location(z=1.8), text, draw_shadow=False, color=color, life_time=life)
    except Exception:
        pass

def draw_point(world: carla.World, loc: carla.Location, color: carla.Color, size: float, life: float):
    try:
        world.debug.draw_point(loc + carla.Location(z=0.15), size=size, color=color, life_time=life)
    except Exception:
        pass

def draw_line(world: carla.World, a: carla.Location, b: carla.Location, color: carla.Color, thickness: float, life: float):
    try:
        world.debug.draw_line(a + carla.Location(z=0.05), b + carla.Location(z=0.05),
                              thickness=thickness, color=color, life_time=life)
    except Exception:
        pass

def draw_outline_aabb(world: carla.World, wps, color: carla.Color, pad: float, thickness: float, life: float):
    """Axis-aligned bounding box around a waypoint set, inflated by pad meters, drawn in 'color'."""
    if not wps:
        return
    xs = [wp.transform.location.x for wp in wps]
    ys = [wp.transform.location.y for wp in wps]
    zs = [wp.transform.location.z for wp in wps]
    minx, maxx = min(xs) - pad, max(xs) + pad
    miny, maxy = min(ys) - pad, max(ys) + pad
    z = (sum(zs) / len(zs)) if zs else 0.1
    a = carla.Location(minx, miny, z)
    b = carla.Location(maxx, miny, z)
    c = carla.Location(maxx, maxy, z)
    d = carla.Location(minx, maxy, z)
    draw_line(world, a, b, color, thickness, life)
    draw_line(world, b, c, color, thickness, life)
    draw_line(world, c, d, color, thickness, life)
    draw_line(world, d, a, color, thickness, life)

# ----------------------------- Core logic ---------------------------

def collect_waypoints(world: carla.World, res: float, only_driving: bool = True):
    m = world.get_map()
    # compatibility across CARLA versions
    try:
        wps = m.generate_waypoints(float(res))
    except TypeError:
        wps = m.generate_waypoints(distance=float(res))
    groups = defaultdict(list)   # road_id -> [wp,...]
    for wp in wps:
        if only_driving and wp.lane_type != carla.LaneType.Driving:
            continue
        groups[int(wp.road_id)].append(wp)
    # 保持更稳定的序（按 s 距离或 index 近似）：
    for rid in groups:
        groups[rid].sort(key=lambda w: (w.transform.location.x, w.transform.location.y))
    return groups

def build_adjacency_from_topology(world: carla.World):
    """
    Build an undirected graph between road_ids:
    If any edge in Map.get_topology() connects wpA->wpB where road_id(A)!=road_id(B),
    add an adjacency between those two road_ids.
    """
    m = world.get_map()
    adj = defaultdict(set)   # road_id -> set(neighbor road_ids)
    topo = m.get_topology()  # list of (wp_start, wp_end)
    for wp_a, wp_b in topo:
        ra = int(wp_a.road_id)
        rb = int(wp_b.road_id)
        if ra != rb:
            adj[ra].add(rb)
            adj[rb].add(ra)
    return adj

def greedy_color(adj: dict):
    """
    Greedy graph coloring.
    Returns: dict road_id -> color_index, and the number of colors used.
    """
    nodes = sorted(adj.keys(), key=lambda n: len(adj[n]), reverse=True)
    color_of = {}
    for n in nodes:
        used = {color_of[nb] for nb in adj[n] if nb in color_of}
        c = 0
        while c in used:
            c += 1
        color_of[n] = c
    num_colors = 0 if not color_of else (max(color_of.values()) + 1)
    return color_of, num_colors

# ---------- Label placement helpers ----------

def label_positions_along(wps, step: int):
    """Return multiple locations along the road for labels, including endpoints."""
    if not wps:
        return []
    locs = []
    # start & end
    locs.append(wps[0].transform.location)
    for i in range(step, len(wps), step):
        locs.append(wps[i].transform.location)
    if len(wps) > 1:
        locs.append(wps[-1].transform.location)
    return locs

# ----------------------------- Painters -----------------------------

def paint_points(world: carla.World, groups, color_map, sample_step: int, size: float, life: float,
                 palette, label_step: int, outline_pad: float, outline_thickness: float, draw_outline: bool):
    for rid, wps in groups.items():
        if not wps:
            continue
        color = palette[color_map.get(rid, 0) % len(palette)]

        # points along lane centers
        for i, wp in enumerate(wps):
            if i % max(1, sample_step) != 0:
                continue
            draw_point(world, wp.transform.location, color, size=size, life=life)

        # labels along the road (including endpoints)
        for lp in label_positions_along(wps, step=max(1, label_step)):
            draw_label(world, lp, f"road_id={rid}", color, life)

        # colored outline
        if draw_outline:
            draw_outline_aabb(world, wps, color, pad=outline_pad, thickness=outline_thickness, life=life)

def paint_lines(world: carla.World, groups, color_map, step: float, thickness: float, life: float,
                palette, label_step: int, outline_pad: float, outline_thickness: float, draw_outline: bool):
    for rid, wps in groups.items():
        if not wps:
            continue
        color = palette[color_map.get(rid, 0) % len(palette)]

        # short segments between wp and next(step)
        for wp in wps:
            nxt = wp.next(step)
            if not nxt:
                continue
            to = nxt[0].transform.location
            draw_line(world, wp.transform.location, to, color, thickness=thickness, life=life)

        # labels along the road (including endpoints)
        for lp in label_positions_along(wps, step=max(1, label_step)):
            draw_label(world, lp, f"road_id={rid}", color, life)

        # colored outline
        if draw_outline:
            draw_outline_aabb(world, wps, color, pad=outline_pad, thickness=outline_thickness, life=life)

# ----------------------------- CLI / Main ---------------------------

def main():
    ap = argparse.ArgumentParser(description="Paint road_ids with adjacent-different colors + dense labels + colored outlines.")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", type=str, default=None, help="If set, load this map before drawing (e.g., Town04)")
    ap.add_argument("--no-reload", action="store_true", help="Do not reload map even if --town is set")
    ap.add_argument("--mode", type=str, choices=["points", "lines"], default="points")
    ap.add_argument("--res", type=float, default=6.0, help="Waypoint sampling distance (meters)")
    ap.add_argument("--sample-step", type=int, default=2, help="Draw every N-th waypoint (points mode)")
    ap.add_argument("--size", type=float, default=0.12, help="Point size (points mode)")
    ap.add_argument("--line-step", type=float, default=2.5, help="Distance to next() when drawing lines (meters)")
    ap.add_argument("--thickness", type=float, default=0.08, help="Line thickness")
    ap.add_argument("--life", type=float, default=20000.0, help="Debug draw lifetime in seconds (0 = one frame)")
    ap.add_argument("--refresh", type=float, default=0.0, help="If >0, redraw every N seconds")
    ap.add_argument("--only-driving", action="store_true", default=True, help="Only paint driving lanes")
    ap.add_argument("--palette-mult", type=int, default=1, help="Multiply minimal color count for extra variety")
    # new options
    ap.add_argument("--label-step", type=int, default=2, help="Label every N waypoints plus endpoints")
    ap.add_argument("--outline", action="store_true", default=True, help="Draw colored AABB outlines around each road segment")
    ap.add_argument("--outline-pad", type=float, default=2.0, help="Padding (meters) added to the outline box")
    ap.add_argument("--outline-thickness", type=float, default=0.08, help="Outline line thickness")
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)

    if args.town and not args.no_reload:
        print(f"[INFO] Loading map: {args.town}")
        client.load_world(args.town)
        time.sleep(1.0)

    world = client.get_world()
    print("[INFO] Building adjacency graph from topology...")
    adj = build_adjacency_from_topology(world)

    # Collect waypoints (full set of road_ids)
    groups = collect_waypoints(world, res=args.res, only_driving=args.only_driving)
    for rid in groups.keys():
        adj.setdefault(rid, set())

    color_map, k = greedy_color(adj)
    palette = make_palette(max(3, k * max(1, args.palette_mult)))

    print(f"[INFO] Unique road_ids: {len(groups)} | adjacency nodes: {len(adj)} | colors used: {k} | palette size: {len(palette)}")

    def draw_all():
        if args.mode == "points":
            paint_points(world, groups, color_map,
                         sample_step=args.sample_step, size=args.size, life=args.life,
                         palette=palette, label_step=args.label_step,
                         outline_pad=args.outline_pad, outline_thickness=args.outline_thickness, draw_outline=args.outline)
        else:
            paint_lines(world, groups, color_map,
                        step=args.line_step, thickness=args.thickness, life=args.life,
                        palette=palette, label_step=args.label_step,
                        outline_pad=args.outline_pad, outline_thickness=args.outline_thickness, draw_outline=args.outline)

    draw_all()
    print("[READY] Painted with dense labels and outlines. Open manual_control.py to inspect. Ctrl+C to exit.")
    if args.refresh > 0:
        try:
            last = time.time()
            while True:
                world.wait_for_tick()
                if time.time() - last >= args.refresh:
                    draw_all()
                    last = time.time()
        except KeyboardInterrupt:
            print("\n[EXIT] KeyboardInterrupt received.")
    else:
        try:
            while True:
                world.wait_for_tick()
        except KeyboardInterrupt:
            print("\n[EXIT] KeyboardInterrupt received.")

if __name__ == "__main__":
    main()
