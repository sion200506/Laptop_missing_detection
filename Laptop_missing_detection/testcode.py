import cv2
import time
from inference_sdk import InferenceHTTPClient

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="U5FYW4G5EXlAARbnXSIV"
)

cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

baseline_count = None
baseline_time = None
baseline_boxes = []

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    frame_resized = cv2.resize(frame, (640, 480))

    # Save frame
    cv2.imwrite("temp.jpg", frame_resized)

    # Inference
    result = CLIENT.infer("temp.jpg", model_id="laptop-dy332-vmbio/3")

    laptop_count = 0
    current_boxes = []

    # 🔍 DETECTION
    for pred in result["predictions"]:
        if pred["class"].lower() == "laptop" and pred["confidence"] > 0.3:

            laptop_count += 1

            x = int(pred["x"])
            y = int(pred["y"])
            w = int(pred["width"])
            h = int(pred["height"])

            current_boxes.append({"x": x, "y": y, "w": w, "h": h})

            # GREEN box (detected)
            cv2.rectangle(frame_resized,
                          (x - w//2, y - h//2),
                          (x + w//2, y + h//2),
                          (0, 255, 0), 2)

            cv2.putText(frame_resized, "Laptop",
                        (x - w//2, y - h//2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

    # 🔢 Show count
    cv2.putText(frame_resized, f"Current: {laptop_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255,255,0), 2)

    key = cv2.waitKey(1) & 0xFF

    # 🧠 SET BASELINE
    if key == ord('s') and laptop_count > 0:
        baseline_count = laptop_count
        baseline_time = time.strftime("%H:%M:%S")
        baseline_boxes = current_boxes.copy()

        print(f"✅ Baseline set → {baseline_count}")

    # 🚨 MISSING DETECTION
    if baseline_count is not None:

        missing_boxes = []

        for base in baseline_boxes:

            found = False

            for curr in current_boxes:
                dx = abs(curr["x"] - base["x"])
                dy = abs(curr["y"] - base["y"])

                if dx < 100 and dy < 100:
                    found = True
                    break

            if not found:
                missing_boxes.append(base)

        # Draw missing boxes
        for box in missing_boxes:
            x, y, w, h = box["x"], box["y"], box["w"], box["h"]

            cv2.rectangle(frame_resized,
                          (x - w//2, y - h//2),
                          (x + w//2, y + h//2),
                          (0, 0, 255), 3)

            cv2.putText(frame_resized, "MISSING",
                        (x - w//2, y - h//2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0,0,255), 2)

        # Show alert
        if len(missing_boxes) > 0:
            cv2.putText(frame_resized,
                        f"🚨 Missing: {len(missing_boxes)}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,0,255), 3)
        else:
            cv2.putText(frame_resized,
                        "All laptops present",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,255,0), 2)

        # Baseline info
        cv2.putText(frame_resized,
                    f"Baseline: {baseline_count} at {baseline_time}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255,255,0), 2)

    cv2.imshow("AI Detection + Monitoring", frame_resized)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()