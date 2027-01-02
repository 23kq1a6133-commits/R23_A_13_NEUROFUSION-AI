import cv2

from .pose import SKELETON


def draw(image, result, thr):
    for t in result.tracks:
        kps = t["keypoints"]
        for a, b in SKELETON:
            if kps[a, 2] >= thr and kps[b, 2] >= thr:
                cv2.line(image, (int(kps[a, 0]), int(kps[a, 1])), (int(kps[b, 0]), int(kps[b, 1])), (255, 160, 0), 2)
        for x, y, c in kps:
            if c >= thr:
                cv2.circle(image, (int(x), int(y)), 3, (0, 200, 255), -1)
        x1, y1, x2, y2 = (int(v) for v in t["bbox"])
        label = f"ID{t['track_id']} {t['posture']} kp{t['kp_conf']:.2f}"
        cv2.putText(image, label, (x1, min(image.shape[0] - 5, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255) if t["posture"] == "lying" else (255, 255, 0), 1)
    return image
