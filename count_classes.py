
from collections import Counter
from pathlib import Path

# Chemin vers les annotations d'entraînement
labels_dir = Path("datasets/construction-ppe/labels/train")

# Les classes définies dans data.yaml
class_names = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "none",
    6: "Person",
    7: "no_helmet",
    8: "no_goggle",
    9: "no_gloves",
    10: "no_boots"
}

counter = Counter()

# Parcourir tous les fichiers TXT
for file in labels_dir.glob("*.txt"):

    with open(file, "r") as f:

        for line in f:

            values = line.strip().split()

            if values:
                class_id = int(values[0])
                counter[class_id] += 1

# Afficher les résultats
print("Nombre d'objets annotés par classe :\n")

for class_id, name in class_names.items():
    print(f"{name}: {counter[class_id]}")
