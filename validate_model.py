
from ultralytics import YOLO

# Charger ton modèle entraîné
model = YOLO(
    r"C:\Users\Hp\runs\detect\train-3\weights\best.pt"
)

# Évaluer le modèle
metrics = model.val(
    data=r"C:\Users\Hp\Service_IA\venv\Lib\site-packages\ultralytics\cfg\datasets\construction-ppe.yaml"
)

# Afficher les résultats par classe
print("\nPRECISION :", metrics.box.p)
print("\nRECALL :", metrics.box.r)
print("\nmAP50 :", metrics.box.ap50)

# Afficher les noms des classes
print("\nCLASSES :", metrics.names)
