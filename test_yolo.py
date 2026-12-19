from ultralytics import YOLO

model = YOLO(r"C:\Users\Hp\runs\detect\train-3\weights\best.pt")

results = model("image.png")

for result in results:

    print("detections : ")

    for box in result.boxes:
        class_id=int(box.cls[0])
        confidence=float(box.conf[0])

        if confidence<0.50:
            continue
        class_name=result.names[class_id]

        print(
            class_name,
            "canfiance :",
            round(confidence,2)
            
        )
        if class_name=="no_helmet":
            print("ALERTE : absence de casque potentiele a vérifier")
    result.save()


print("Analyse terminée")