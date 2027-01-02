import cv2

from neurofusion.behaviour.action_recognition import (
    VideoMAEViolenceClassifier
)

video_path = (
    "data/scvd_dataset/SCVD_converted_sec_split/"
    "Test/Normal/Normal-Test001.avi"
)

print("Loading trained model...")

classifier = VideoMAEViolenceClassifier("models/scvd-three-class-optimized", device="cpu", clip_length=16)

print("Reading test video...")

cap = cv2.VideoCapture(video_path)
frames = []

while len(frames) < 100:
    success, frame = cap.read()

    if not success:
        break

    frames.append(frame)

cap.release()

if len(frames) < 2:
    raise RuntimeError("Could not read enough video frames.")

print("Frames loaded:", len(frames))

result = classifier.predict(frames)

print("\nMODEL PREDICTION")
print("Class:", result.label)
print("Confidence:", round(result.score, 4))
print("Source:", result.source)