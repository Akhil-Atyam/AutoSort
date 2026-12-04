from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import serial
from ultralytics import YOLO

try:
    ser = serial.Serial(port="COM4", baudrate=9600, timeout=1)
    time.sleep(2)
    print("Connected")
except Exception as e:
    print(f"COM4 unavailable ({e})")
    ser = None

# Model Libraries
MODELS = [
    "AlgaeCoral.pt",
    "Battery.pt",
    "Cube.pt",
    "Fruit.pt",
    "Ram.pt",
    "Bottle.pt",
    "yolo11n.pt",
    "obj365.pt",
]

MODEL_PRIORITY = {
    "Battery.pt": 3,
    "Bottle.pt": 5,
    "Fruit.pt": 4,
    "Cube.pt": 0,
    "Ram.pt": 6,
    "AlgaeCoral.pt": 1,
    "yolo11n.pt": 7,
    "obj365.pt": 8,
}

MODEL_CUTOFFS = {
    "AlgaeCoral.pt": 0.8,
    "Battery.pt": 0.8,
    "Cube.pt": 0.7,
    "Fruit.pt": 0.3,
    "Ram.pt": 0.5,
    "Bottle.pt": 0.7,
    "yolo11n.pt": 0.6,
    "obj365.pt": 0.6,
}

# Class libraries
ALIAS_MAP = {
    "batteries - v1 2023-02-21 10-20pm": "battery",
    "coral": "pvc pipe",
    "bottle-glass": "tin can",
    "bottle-plastic": "plastic bottle",
    "cup-disposable": "tin can",
    "cup-handle": "tin can",
    "glass-mug": "tin can",
    "glass-normal": "tin can",
    "glass-wine": "tin can",
    "gym bottle": "tin can",
    "tin can": "tin can",
    "remote": "cell phone",
    "non-valuabe waste: batteries": "battery",
    "canned": "tin can",
    "cup": "water bottle",
}

IGNORE_LIST = {
    "nothing",
    "algae",
    "person",
    "dog", "cat", "bird", "horse",
    "car", "bus", "truck", "motorcycle", "bicycle",
    "chair", "sofa", "bed", "table", "dining table", "desk",
    "cabinet/shelf", "tv", "monitor",
    "tree", "plant", "grass",
    "road", "building", "wall", "window", "door",
    "sky", "cloud",
    "backpack", "handbag", "suitcase",
    "balloon",
    "hat", "book", "sneakers", "other shoes", "lamp", "fan", "bench", "power outlet", "toilet", "bowl/basin","rubiks cube","plate"
}

WASTE_MAP = {
    "pvc pipe": "general",
    "battery": "hazard",
    "cube": "general",
    "banana": "compost",
    "plastic bottle": "recycle",
    "water bottle": "recycle",
    "tin can": "recycle",
    "apple": "compost",
    "cell phone": "hazard",
    "plastic bag": "general",
    "paper": "recycle",
    "cardboard": "recycle",
    "food container": "general",
    "styrofoam": "general",
    "glass bottle": "recycle",
    "wine bottle": "recycle",
    "aluminum can": "recycle",
    "can": "recycle",
    "banana peel": "compost",
    "orange": "compost",
    "apple core": "compost",
    "cup": "recycle",
    "fork": "general",
    "spoon": "general",
    "knife": "general",
    "laptop": "hazard",
    "remote control": "hazard",
    "keyboard": "hazard",
    "mouse": "hazard",
    "bottle": "recycle",
}


def sort_into_category(obj_name: str) -> str:
    normalized = obj_name.lower().strip()
    if normalized in IGNORE_LIST:
        return "none"

    mapped = WASTE_MAP.get(normalized, "general")

    match mapped:
        case "recycle":
            return "recycle"
        case "hazard":
            return "hazard"
        case "compost":
            return "compost"
        case "general":
            return "general"
        case _:
            return "none"

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)

def non_max_suppression(detections, thresh=0.45):
    detections = sorted(
        detections,
        key=lambda d: (d["priority"], d["confidence"]),
        reverse=True,
    )
    kept = []
    for d in detections:
        if not any(iou(d["box"], k["box"]) > thresh for k in kept):
            kept.append(d)
    return kept

loaded_models = []
for path in MODELS:
    try:
        loaded_models.append((path, YOLO(path)))
    except Exception as e:
        print(f"Skipping {path}: {e}")

def run_single_model(model_entry, frame):
    model_path, model = model_entry
    cutoff = MODEL_CUTOFFS.get(model_path, 0.4)
    priority = MODEL_PRIORITY.get(model_path, 0)
    results = model(frame, verbose=False)
    dets = []

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < cutoff:
                continue

            cls_id = int(box.cls[0])
            raw_name = model.names[cls_id].lower().strip()
            name = ALIAS_MAP.get(raw_name, raw_name).lower().strip()

            if name in IGNORE_LIST:
                continue

            category = sort_into_category(name)
            if category is None:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            dets.append({
                "object": name,
                "confidence": conf,
                "category": category,
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "priority": priority,
            })
    return dets

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("No Camera :(")
        return

    executor = ThreadPoolExecutor(max_workers=max(1, len(loaded_models)))
    last_sent = None
    last_sent_time = 0.0
    cooldown = 1.5

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            futures = [executor.submit(run_single_model, entry, frame) for entry in loaded_models]
            raw_detections = []
            for fut in futures:
                raw_detections.extend(fut.result())

            final_detections = non_max_suppression(raw_detections)

            detected_objects = [d["object"] for d in final_detections]
            active_category = "none"
            for obj in detected_objects:
                cat = sort_into_category(obj)
                if cat in ("recycle", "hazard", "general", "compost"):
                    active_category = cat
                    break

            now = time.time()
            if active_category != last_sent or (now - last_sent_time) > cooldown:
                payload = f"{active_category}\n".encode("utf-8")
                if ser and ser.is_open:
                    ser.write(payload)
                print(f"Detected {detected_objects} -> Sent to COM4: {active_category}")
                last_sent = active_category
                last_sent_time = now

            for d in final_detections:
                x1, y1, x2, y2 = d["box"]
                label = f"{d['object']} ({d['category']}) {d['confidence']*100:.0f}%"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            cv2.putText(
                frame,
                f"Category: {active_category}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
            )

            cv2.imshow("AutoSort v1.1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        executor.shutdown(wait=True)
        cap.release()
        cv2.destroyAllWindows()
        if ser and ser.is_open:
            ser.close()

if __name__ == "__main__":
    main()