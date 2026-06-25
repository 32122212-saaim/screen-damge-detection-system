from roboflow import Roboflow

# Initialize Roboflow with your API key
rf = Roboflow(api_key="hpG3zRuUwdqKTHtMFR4C")

# Access your project
project = rf.workspace("abhinavpoc").project("mobile-damage-diagnosis")

# Download the dataset
version = project.version(7)
dataset = version.download("yolov8")

print("Dataset downloaded successfully!")
print(f"Dataset location: {dataset.location}")
