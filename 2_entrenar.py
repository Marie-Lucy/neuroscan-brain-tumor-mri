from pathlib import Path
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# --- Configuración ---
DATA_DIR = Path("data")
IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

# --- 1. Transformaciones de las imágenes ---
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- 2. Cargar datos y separar 80% entrenamiento / 20% validación ---
train_base = datasets.ImageFolder(DATA_DIR / "Training", transform=train_transform)
val_base = datasets.ImageFolder(DATA_DIR / "Training", transform=eval_transform)
test_ds = datasets.ImageFolder(DATA_DIR / "Testing", transform=eval_transform)

clases = train_base.classes
print("Clases detectadas:", clases)

n_total = len(train_base)
n_val = int(0.2 * n_total)
n_train = n_total - n_val
indices = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()

train_ds = Subset(train_base, indices[:n_train])
val_ds = Subset(val_base, indices[n_train:])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Entrenamiento: {len(train_ds)} | Validación: {len(val_ds)} | Prueba (Testing): {len(test_ds)}")

# --- 3. Modelo preentrenado (Transfer Learning con MobileNetV2) ---
print("\nCargando modelo MobileNetV2 (la primera vez descarga ~14 MB)...")
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# Congelamos casi toda la red y solo entrenamos las últimas capas (rápido en CPU)
for param in model.parameters():
    param.requires_grad = False
for param in model.features[17:].parameters():
    param.requires_grad = True

model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(clases))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR
)

# --- 4. Entrenamiento ---
historial = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
mejor_val_acc = 0.0
inicio_total = time.time()

print("\nIniciando entrenamiento...\n")
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for paso, (imagenes, etiquetas) in enumerate(train_loader, start=1):
        imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)

        optimizer.zero_grad()
        salidas = model(imagenes)
        loss = criterion(salidas, etiquetas)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imagenes.size(0)
        preds = salidas.argmax(dim=1)
        correct += (preds == etiquetas).sum().item()
        total += etiquetas.size(0)

        if paso % 30 == 0 or paso == len(train_loader):
            print(f"  Época {epoch}/{EPOCHS} - Lote {paso}/{len(train_loader)}", end="\r")

    train_loss = running_loss / total
    train_acc = correct / total

    # Evaluación en validación
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for imagenes, etiquetas in val_loader:
            imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)
            salidas = model(imagenes)
            loss = criterion(salidas, etiquetas)
            val_loss += loss.item() * imagenes.size(0)
            val_correct += (salidas.argmax(dim=1) == etiquetas).sum().item()
            val_total += etiquetas.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total

    historial["train_loss"].append(train_loss)
    historial["val_loss"].append(val_loss)
    historial["train_acc"].append(train_acc)
    historial["val_acc"].append(val_acc)

    duracion = time.time() - t0
    print(
        f"Época {epoch}/{EPOCHS} ({duracion:.0f}s) | "
        f"Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%"
    )

    # Guardar el mejor modelo
    if val_acc > mejor_val_acc:
        mejor_val_acc = val_acc
        torch.save(
            {"model_state": model.state_dict(), "classes": clases, "img_size": IMG_SIZE},
            "modelo_tumores.pth",
        )

print(f"\nEntrenamiento terminado en {(time.time() - inicio_total)/60:.1f} minutos.")
print("Mejor modelo guardado como: modelo_tumores.pth")

# --- 5. Evaluación final en Testing (imágenes nunca vistas) ---
print("\nEvaluando en la carpeta Testing...")
checkpoint = torch.load("modelo_tumores.pth", map_location=device, weights_only=True)
model.load_state_dict(checkpoint["model_state"])
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for imagenes, etiquetas in test_loader:
        imagenes = imagenes.to(device)
        preds = model(imagenes).argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(etiquetas.tolist())

test_acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
print(f"\n=== PRECISIÓN FINAL EN TESTING: {test_acc*100:.2f}% ===\n")
print(classification_report(y_true, y_pred, target_names=clases))

# --- 6. Guardar gráficas ---
# Curvas de precisión
plt.figure(figsize=(7, 4))
epocas = range(1, EPOCHS + 1)
plt.plot(epocas, [a * 100 for a in historial["train_acc"]], marker="o", label="Entrenamiento")
plt.plot(epocas, [a * 100 for a in historial["val_acc"]], marker="o", label="Validación")
plt.title("Precisión por época")
plt.xlabel("Época")
plt.ylabel("Precisión (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("curvas_entrenamiento.png", dpi=120)

# Matriz de confusión
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases).plot(cmap="Blues", ax=ax)
plt.title(f"Matriz de Confusión (Testing: {test_acc*100:.1f}%)")
plt.tight_layout()
plt.savefig("matriz_confusion.png", dpi=120)

print("Gráficas guardadas: curvas_entrenamiento.png y matriz_confusion.png")
plt.show()