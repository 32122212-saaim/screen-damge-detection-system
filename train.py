from ultralytics import YOLO
import yaml
import os

# Load pretrained YOLOv8 model (small version - works on basic laptop)
model = YOLO('yolov8s.pt')

# Path to your dataset
data_path = r"/content/Mobile-Damage-Diagnosis-7/data.yaml"

# Train the model
results = model.train(
    data=data_path,
    epochs=50,
    imgsz=640,
    batch=8,          # small batch for basic laptop
    name='phone_damage_detector',
    patience=10,      # stops early if no improvement
    device='0',     # using GPU if available
    workers=4,        # low workers for basic laptop
    verbose=True
)

print("Training Complete!")
print("Model saved at: runs/detect/phone_damage_detector")