import sys
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

MODELO_PATH = Path("modelo_tumores.pth")

if not MODELO_PATH.exists():
    print("No se encontró 'modelo_tumores.pth'. Espera a que termine 2_entrenar.py.")
    sys.exit(1)

# 1. Elegir una imagen con ventana de Windows (o desde la ruta en consola)
if len(sys.argv) > 1:
    ruta_imagen = Path(sys.argv[1])
else:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        archivo = filedialog.askopenfilename(
            title="Selecciona una resonancia magnética",
            initialdir="data/Testing",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png")],
        )
        root.destroy()
        if not archivo:
            print("No seleccionaste ninguna imagen.")
            sys.exit(0)
        ruta_imagen = Path(archivo)
    except Exception:
        ruta_imagen = Path(input("Escribe o pega la ruta de la imagen: ").strip('"'))

# 2. Cargar el modelo ya entrenado
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODELO_PATH, map_location=device, weights_only=True)
clases = checkpoint["classes"]
img_size = checkpoint["img_size"]

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(clases))
model.load_state_dict(checkpoint["model_state"])
model = model.to(device)
model.eval()

# 3. Preprocesar la imagen y hacer la predicción
transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

img = Image.open(ruta_imagen).convert("RGB")
tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

idx_pred = max(range(len(probs)), key=lambda i: probs[i])
clase_pred = clases[idx_pred]
confianza = probs[idx_pred] * 100

print(f"\nImagen: {ruta_imagen}")
print(f"Predicción: {clase_pred} ({confianza:.2f}% de confianza)\n")
for c, p in zip(clases, probs):
    print(f"  {c:<12}: {p*100:5.2f}%")

# 4. Mostrar resultado con barras de probabilidad
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
ax1.imshow(img)
ax1.set_title(f"Predicción: {clase_pred}\nConfianza: {confianza:.1f}%")
ax1.axis("off")

colores = ["#2ecc71" if i == idx_pred else "#95a5a6" for i in range(len(clases))]
ax2.barh(clases, [p * 100 for p in probs], color=colores)
ax2.set_xlim(0, 100)
ax2.set_xlabel("Probabilidad (%)")
ax2.set_title("Probabilidades por clase")
ax2.invert_yaxis()

plt.tight_layout()
plt.show()