import cv2
import numpy as np


def _colour(density):  # green -> yellow -> red (BGR)
    d = min(max(density, 0.0), 1.0)
    return (0, int(255 * min(1, 2 - 2 * d)), int(255 * min(1, 2 * d)))


def draw(image, analytics, regions):
    """In-place overlay: colour-coded grid, counts, flow arrow, legend."""
    h, w = image.shape[:2]
    by_name = {r["name"]: r for r in analytics.regions}
    for reg in regions.regions:
        info = by_name.get(reg.name)
        if not info:
            continue
        x1, y1, x2, y2 = reg.pixels(w, h)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = image[y1:y2, x1:x2]
        if info["count"]:
            cv2.addWeighted(roi, 0.78, np.full_like(roi, _colour(info["density"])), 0.22, 0, dst=roi)
        edge = (0, 0, 255) if info["congested"] else (160, 160, 160)
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), edge, 3 if info["congested"] else 1)
        cv2.putText(image, f"{reg.name}:{info['count']}", (x1 + 4, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if analytics.dominant_direction != "none":
        dx, dy = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}[analytics.dominant_direction]
        c = (w - 50, 60)
        cv2.arrowedLine(image, (c[0] - 25 * dx, c[1] - 25 * dy), (c[0] + 25 * dx, c[1] + 25 * dy), (255, 200, 0), 3)
    flags = [n for n, on in (("OVERCROWDED", analytics.overcrowded), ("CONGESTION", analytics.congestion),
                             ("UNUSUAL MOVEMENT?", analytics.unusual_movement)) if on]
    cv2.putText(image, "Legend: green=low red=crowded, red box=congested", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if flags:
        cv2.putText(image, " | ".join(flags), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return image
