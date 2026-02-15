from ultralytics import YOLO
import os

def train():
    # Load pretrained YOLOv8 nano
    model = YOLO('yolov8n.pt')

    # Train the model
    results = model.train(
        data='dataset/data.yaml',  # ✅ FIXED PATH
        epochs=10,
        imgsz=320,
        batch=4,
        project='runs',           # optional improvement
        name='pothole_v8_nano',
        exist_ok=True,
        device='cpu',
        workers=1
    )

    print("Training complete.")
    print("Best model saved at: runs/detect/pothole_v8_nano/weights/best.pt")


if __name__ == '__main__':
    train()
