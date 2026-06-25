import pandas as pd
import joblib
from ultralytics import YOLO

# Load trained models
price_model = joblib.load("xgboost_model.pkl")
yolo_model = YOLO(r'C:\Users\ic\Desktop\machine learning project\models\best.pt')

# -------- DAMAGE DETECTION --------
def detect_damage(image_path):
    results = yolo_model.predict(source=image_path, conf=0.25)

    damages = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls)
            class_name = result.names[class_id]
            damages.append(class_name)

    if "screen crack" in damages:
        return "screen crack"
    elif "dead pixel" in damages:
        return "dead pixel"
    elif "scratch" in damages:
        return "scratch"
    else:
        return "no damage"


# -------- MAIN --------

# Step 1: Image input
image_path = input("Enter image path: ").strip().replace('"', '')
damage = detect_damage(image_path)

print("Detected Damage:", damage)

# Step 2: User inputs specs
company = input("Enter Company Name: ")
model_name = input("Enter Model Name: ")
#processor = input("Enter Processor: ")

mobile_weight = float(input("Enter Mobile Weight: "))
ram = float(input("Enter RAM (GB): "))
year = int(input("Launched Year: "))
# Step 3: Create input dataframe
input_data = pd.DataFrame([{
    "Company Name": company,
    "Model Name": model_name,
    "Mobile Weight": mobile_weight,
    "RAM": ram,
    "Launched Year": year
}])

# Step 4: Convert categorical → numeric
input_data = pd.get_dummies(input_data)

# Step 5: Align columns with trained model
model_features = price_model.get_booster().feature_names
input_data = input_data.reindex(columns=model_features, fill_value=0)

# Step 6: Predict price
original_price = price_model.predict(input_data)[0]
#"C:\Users\ic\Downloads\1718882454-344905-img-20240618-wa0005.jpg"
# Step 7: Apply damage logic   streamlit run streamlit_front.py
if damage == "screen crack":
    condition = "Poor"
    final_price = original_price * 0.40

elif damage == "scratch":
    condition = "Fair"
    final_price = original_price * 0.70

elif damage == "dead pixel":
    condition = "Fair"
    final_price = original_price * 0.60

else:
    condition = "Good"
    final_price = original_price

# Output
print(f"\nOriginal Price: {original_price:.2f}")
print(f"Condition: {condition}")
print(f"Final Price: {final_price:.2f}")