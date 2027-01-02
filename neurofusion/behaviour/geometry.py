import math

import numpy as np


def centre(kps, idx, thr):
    """Mean (x, y) of the confident keypoints among idx, or None."""
    pts = [kps[i, :2] for i in idx if kps[i, 2] >= thr]
    return np.mean(pts, axis=0) if pts else None


def observe(kps, thr, cfg):
    """Single-frame geometry. Image y grows downwards; angle is torso tilt from vertical."""
    S, H = centre(kps, (5, 6), thr), centre(kps, (11, 12), thr)
    K, A = centre(kps, (13, 14), thr), centre(kps, (15, 16), thr)
    valid = int((kps[:, 2] >= thr).sum())
    obs = {"valid": valid, "angle": None, "hip_y": None if H is None else float(H[1]),
           "posture": "unknown", "k": None, "a": None}
    if valid < cfg.min_valid_keypoints or S is None or H is None:
        return obs
    dx, dy = H[0] - S[0], H[1] - S[1]
    length = math.hypot(dx, dy)
    if length < 4:
        return obs
    ang = math.degrees(math.atan2(abs(dx), dy))
    k = None if K is None else float((K[1] - H[1]) / length)
    a = None if A is None else float((A[1] - H[1]) / length)
    obs.update(angle=ang, k=k, a=a)
    if ang >= cfg.lying_angle:
        obs["posture"] = "lying"
    elif ang >= cfg.bend_angle:
        obs["posture"] = "bending"
    elif k is not None and abs(k) < 0.5:
        obs["posture"] = "sitting"
    elif k is not None and a is not None and k >= 0.5 and a < 1.2:
        obs["posture"] = "crouching"
    elif (a is not None and a >= 1.5) or (a is None and k is not None and k >= 0.9):
        obs["posture"] = "standing"
    return obs


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def associate(poses, tracks, min_iou=0.3):
    """Greedy one-to-one match of pose boxes to Module 3 track boxes -> {track_index: pose}."""
    pairs = sorted(((iou(p.bbox, t["bbox"]), pi, ti) for pi, p in enumerate(poses)
                    for ti, t in enumerate(tracks)), reverse=True)
    used_p, used_t, out = set(), set(), {}
    for score, pi, ti in pairs:
        if score < min_iou:
            break
        if pi not in used_p and ti not in used_t:
            used_p.add(pi), used_t.add(ti)
            out[ti] = poses[pi]
    return out
