!pip install roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="hpG3zRuUwdqKTHtMFR4C")
project = rf.workspace("abhinavpoc").project("mobile-damage-diagnosis")
version = project.version(7)
dataset = version.download("yolov8")
