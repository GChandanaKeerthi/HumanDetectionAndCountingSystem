import cv2
import numpy as np
from tkinter import Tk, Button, Label, filedialog
import threading

# File paths (Update these paths to match your environment)
YOLO_CONFIG = r"C:\Users\potti\Downloads\yolov4-tiny.cfg"
YOLO_WEIGHTS = r"C:\Users\potti\Downloads\yolov4-tiny.weights"
YOLO_CLASSES = r"C:\Users\potti\Downloads\coco.names"

# Load YOLO model
net = cv2.dnn.readNetFromDarknet(YOLO_CONFIG, YOLO_WEIGHTS)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# Load class labels
with open(YOLO_CLASSES, "r") as f:
    classes = f.read().strip().split("\n")


def detect(frame):
    """Detects people in a given frame and displays the count with consistent text size and position."""
    original_height, original_width = frame.shape[:2]

    # Resize the frame to YOLO's input size for processing
    blob = cv2.dnn.blobFromImage(
        frame, 1 / 255.0, (416, 416), swapRB=True, crop=False
    )
    net.setInput(blob)

    # Get YOLO output layer names
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    # Forward pass through YOLO
    detections = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in detections:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if class_id == 0 and confidence > 0.5:
                box = detection[:4] * np.array([original_width, original_height, original_width, original_height])
                center_x, center_y, w, h = box.astype("int")
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.5, nms_threshold=0.4)

    person_count = 0
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            person_count += 1
            label = f"Person {person_count}"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Display the total person count with consistent position and size
    cv2.putText(
        frame,
        f"Total Persons: {person_count}",
        (30, 70),  # Fixed position
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,  # Consistent font size
        (0, 0, 255),  # Font color (Red)
        3,  # Thickness
    )

    max_display_width = 800
    aspect_ratio = original_width / original_height
    display_width = min(max_display_width, original_width)
    display_height = int(display_width / aspect_ratio)

    resized_frame = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
    cv2.imshow("Human Detection", resized_frame)


def detectByWebcam():
    video = cv2.VideoCapture(0)
    print("Detecting... Press 'q' to quit.")

    while video.isOpened():
        ret, frame = video.read()
        if not ret:
            print("Failed to grab frame. Exiting...")
            break

        detect(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()


def detectByVideoFile(video_path):
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        print("Error: Could not open video file.")
        return

    print("Detecting... Press 'q' to quit.")
    while video.isOpened():
        ret, frame = video.read()
        if not ret:
            break

        detect(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()


def detectByImageFile(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not read image.")
        return

    detect(image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def start_webcam():
    threading.Thread(target=detectByWebcam).start()


def select_video():
    video_path = filedialog.askopenfilename(filetypes=[("Video files", ".mp4;.avi;*.mov")])
    if video_path:
        threading.Thread(target=detectByVideoFile, args=(video_path,)).start()


def select_image():
    image_path = filedialog.askopenfilename(filetypes=[("Image files", ".jpg;.png;*.jpeg")])
    if image_path:
        threading.Thread(target=detectByImageFile, args=(image_path,)).start()


def create_gui():
    root = Tk()
    root.title("Human Detection System")

    # Full-screen mode
    root.attributes("-fullscreen", True)

    # Background color and GUI style
    root.configure(bg="#2d3436")  # Dark background

    Label(root, text="Human Detection System", font=("Helvetica", 32, "bold"), fg="white", bg="#2d3436").pack(pady=20)

    Button(root, text="Start Webcam Detection", command=start_webcam, font=("Helvetica", 18), bg="#0984e3", fg="white", width=30, height=2).pack(pady=10)
    Button(root, text="Select Video File", command=select_video, font=("Helvetica", 18), bg="#00cec9", fg="white", width=30, height=2).pack(pady=10)
    Button(root, text="Select Image File", command=select_image, font=("Helvetica", 18), bg="#6c5ce7", fg="white", width=30, height=2).pack(pady=10)
    Button(root, text="Exit", command=root.quit, font=("Helvetica", 18), bg="#d63031", fg="white", width=30, height=2).pack(pady=20)

    root.mainloop()


if __name__ == "__main__":
    create_gui()
