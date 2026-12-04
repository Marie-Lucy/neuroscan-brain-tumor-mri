from pathlib import Path
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# --- Configuración v2 ---
DATA_DIR = Path("data")
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

# --- 1. Transformaciones mejoradas ---
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- 2. Carga de datos con división estratificada 80/20 ---
train_base = datasets.ImageFolder(DATA_DIR / "Training", transform=train_transform)
val_base = datasets.ImageFolder(DATA_DIR / "Training", transform=eval_transform)
test_ds = datasets.ImageFolder(DATA_DIR / "Testing", transform=eval_transform)

clases = train_base.classes
print("Clases detectadas:", clases)

indices = list(range(len(train_base)))
train_idx, val_idx = train_test_split(
    indices, test_size=0.2, stratify=train_base.targets, random_state=42
)

train_ds = Subset(train_base, train_idx)
val_ds = Subset(val_base, val_idx)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Entrenamiento: {len(train_ds)} | Validación: {len(val_ds)} | Testing: {len(test_ds)}")

# --- 3. Modelo MobileNetV2 con más capas entrenables ---
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False
for param in model.features[14:].parameters():
    param.requires_grad = True

model.classifier[0] = nn.Dropout(p=0.3)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(clases))
model = model.to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(
    [
        {"params": model.features[14:].parameters(), "lr": 3e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ],
    weight_decay=1e-4,
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# --- 4. Entrenamiento ---
historial = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
mejor_val_acc = 0.0
inicio_total = time.time()

print("\nIniciando entrenamiento v2 (6 épocas a 224x224)...\n")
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
        correct += (salidas.argmax(dim=1) == etiquetas).sum().item()
        total += etiquetas.size(0)

        if paso % 20 == 0 or paso == len(train_loader):
            print(f"  Época {epoch}/{EPOCHS} - Lote {paso}/{len(train_loader)}", end="\r")

    scheduler.step()
    train_loss = running_loss / total
    train_acc = correct / total

    # Validación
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
    restante = duracion * (EPOCHS - epoch) / 60
    marca = ""
    if val_acc > mejor_val_acc:
        mejor_val_acc = val_acc
        torch.save(
            {
                "model_state": model.state_dict(),
                "classes": clases,
                "img_size": IMG_SIZE,
                "val_acc": mejor_val_acc,
            },
            "modelo_tumores_v2.pth",
        )
        marca = "  <-- Mejor guardado"

    print(
        f"Época {epoch}/{EPOCHS} ({duracion:.0f}s, ~{restante:.1f} min rest.) | "
        f"Train: {train_acc*100:.2f}% | Val: {val_acc*100:.2f}%{marca}"
    )

print(f"\nEntrenamiento v2 terminado en {(time.time() - inicio_total)/60:.1f} minutos.")

# --- 5. Evaluación final en Testing ---
print("\nEvaluando v2 en la carpeta Testing...")
checkpoint = torch.load("modelo_tumores_v2.pth", map_location=device, weights_only=True)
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
print(f"\n=== PRECISIÓN FINAL v2 EN TESTING: {test_acc*100:.2f}% ===\n")
print(classification_report(y_true, y_pred, target_names=clases))

# --- 6. Guardar gráficas v2 ---
plt.figure(figsize=(7, 4))
epocas = range(1, EPOCHS + 1)
plt.plot(epocas, [a * 100 for a in historial["train_acc"]], marker="o", label="Entrenamiento")
plt.plot(epocas, [a * 100 for a in historial["val_acc"]], marker="o", label="Validación")
plt.title("Precisión por época (v2 - 224x224)")
plt.xlabel("Época")
plt.ylabel("Precisión (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("curvas_entrenamiento_v2.png", dpi=120)

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases).plot(cmap="Blues", ax=ax)
plt.title(f"Matriz de Confusión v2 (Testing: {test_acc*100:.1f}%)")
plt.tight_layout()
plt.savefig("matriz_confusion_v2.png", dpi=120)

print("Gráficas guardadas: curvas_entrenamiento_v2.png y matriz_confusion_v2.png")
plt.show()