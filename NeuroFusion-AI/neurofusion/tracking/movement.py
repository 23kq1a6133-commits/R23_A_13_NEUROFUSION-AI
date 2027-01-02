import math


def analyze(points, min_move=4.0, window=5):
    """points: [(x, y, t), ...] oldest first. Image-space values (pixels, not metres)."""
    pts = list(points)[-window:]
    if len(pts) < 2:
        return {"step_px": 0.0, "net_px": 0.0, "direction": "unknown", "speed_px_s": 0.0}
    (x0, y0, t0), (x1, y1, t1) = pts[0], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    net = math.hypot(dx, dy)
    step = math.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])
    if net < min_move:
        direction = "stationary"
    elif abs(dx) >= abs(dy):
        direction = "right" if dx > 0 else "left"
    else:
        direction = "down" if dy > 0 else "up"  # image y grows downwards
    return {"step_px": step, "net_px": net, "direction": direction,
            "speed_px_s": net / (t1 - t0) if t1 > t0 else 0.0}
