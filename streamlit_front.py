import streamlit as st
import pandas as pd
from ultralytics import YOLO
from PIL import Image

# ------------------ LOAD MODELS ------------------
yolo_model = YOLO(r'C:\Users\ic\Desktop\machine learning project\models\best.pt')

# ------------------ LOAD DATA ------------------
df = pd.read_csv(
    r"C:\Users\ic\Desktop\machine learning project\Mobiles Dataset (2025).csv",
    encoding='latin1'
)

# Clean price column
df['Launched Price (Pakistan)'] = df['Launched Price (Pakistan)'].astype(str)\
    .str.replace('PKR', '').str.replace(',', '').str.strip()

df['Launched Price (Pakistan)'] = pd.to_numeric(
    df['Launched Price (Pakistan)'], errors='coerce'
)

df = df.dropna(subset=['Launched Price (Pakistan)'])

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Phone Price Predictor", layout="centered")

st.title("📱 Phone Price Predictor")

# ------------------ IMAGE UPLOAD ------------------
uploaded_file = st.file_uploader("➕ Upload phone image", type=["jpg", "png", "jpeg"])

damage = "no damage"

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, use_column_width=True)

    # Save temporarily for YOLO
    image = image.convert("RGB")
    image.save("temp.jpg")

    results = yolo_model.predict(source="temp.jpg", conf=0.25)

    damages = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls)
            class_name = result.names[class_id]
            damages.append(class_name)

    # -------- DAMAGE DECISION --------
    if "screen crack" in damages:
        damage = "screen crack"
    elif "dead pixel" in damages:
        damage = "dead pixel"
    elif "scratch" in damages:
        damage = "scratch"
    else:
        damage = "no damage"

    if len(damages) == 0:
        st.warning("⚠️ No visible damage detected")
    else:
        st.success(f"🔍 Detected Damage: {damage}")

# ------------------ MODEL SELECTION ------------------
st.subheader("📊 Select Phone Details")

# Company dropdown
company_list = sorted(df["Company Name"].dropna().unique())
selected_company = st.selectbox("Select Company", company_list)

# Model dropdown based on company
filtered_models = df[df["Company Name"] == selected_company]["Model Name"].dropna().unique()
selected_model = st.selectbox("Select Model", sorted(filtered_models))

# Year input
year = st.number_input("Enter Year of Use", min_value=2015, max_value=2026, value=2022)

# ------------------ PREDICTION ------------------
if st.button("💰 Predict Price"):

    phone = df[df["Model Name"] == selected_model].iloc[0]

    base_price = phone["Launched Price (Pakistan)"]
    launch_year = phone["Launched Year"]

    # -------- DEPRECIATION --------
    age = max(0, year - launch_year)
    price_after_age = base_price * (0.85 ** age)

    # -------- DAMAGE + CONDITION --------
    if damage == "screen crack":
        condition = "Poor"
        final_price = price_after_age * 0.40

    elif damage == "scratch":
        condition = "Fair"
        final_price = price_after_age * 0.70

    elif damage == "dead pixel":
        condition = "Fair"
        final_price = price_after_age * 0.60

    else:
        condition = "Good"
        final_price = price_after_age

    # ------------------ OUTPUT ------------------
    st.success(f"💰 Estimated Price: PKR {final_price:,.0f}")

    if condition == "Good":
        st.info(f"🟢 Condition: {condition}")
    elif condition == "Fair":
        st.warning(f"🟡 Condition: {condition}")
    else:
        st.error(f"🔴 Condition: {condition}")