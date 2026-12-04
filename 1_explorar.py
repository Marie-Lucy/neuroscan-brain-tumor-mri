from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
EXTENSIONES = {".jpg", ".jpeg", ".png"}

# 1. Contar imágenes por clase en Training y Testing
for split in ["Training", "Testing"]:
    split_dir = DATA_DIR / split
    print(f"\n=== {split} ===")
    total = 0
    for clase_dir in sorted(split_dir.iterdir()):
        if clase_dir.is_dir():
            imagenes = [
                f for f in clase_dir.iterdir()
                if f.is_file() and f.suffix.lower() in EXTENSIONES
            ]
            total += len(imagenes)
            print(f"  {clase_dir.name:<12}: {len(imagenes)} imágenes")
    print(f"  {'TOTAL':<12}: {total} imágenes")

# 2. Mostrar una imagen de ejemplo de cada clase
train_dir = DATA_DIR / "Training"
clases = sorted([d for d in train_dir.iterdir() if d.is_dir()])

fig, axes = plt.subplots(1, len(clases), figsize=(12, 3))
for ax, clase_dir in zip(axes, clases):
    primera_img = next(
        f for f in sorted(clase_dir.iterdir())
        if f.is_file() and f.suffix.lower() in EXTENSIONES
    )
    img = Image.open(primera_img)
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{clase_dir.name}\n({img.size[0]}x{img.size[1]})")
    ax.axis("off")

plt.tight_layout()
plt.savefig("muestras_dataset.png", dpi=120)
print("\nImagen guardada como: muestras_dataset.png")
plt.show()
