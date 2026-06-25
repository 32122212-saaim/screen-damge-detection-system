# Step 1: Import YOLO tool
from ultralytics import YOLO

# Step 2: Load OUR trained model (not the generic one)
model = YOLO(r'C:\Users\ic\Desktop\machine learning project\models\best.pt')

# Step 3: Give it the image to test
image_path = r"C:\Users\ic\Downloads\images (2).jpg"
# Step 4: Run prediction on the image
results = model.predict(source=image_path, conf=0.25, save=True)

# Step 5: Print what damage was detected
for result in results:
    for box in result.boxes:
        class_id = int(box.cls)
        confidence = float(box.conf)
        class_name = result.names[class_id]
        print(f"Detected: {class_name} | Confidence: {confidence:.2f}")

import matplotlib.pyplot as plt
for result in results:
    img = result.plot()
    plt.imshow(img[:, :, ::-1])
    plt.axis('off')
    plt.title('Phone Damage Detection')
    plt.show()