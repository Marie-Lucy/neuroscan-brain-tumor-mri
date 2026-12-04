# NeuroScan — Clasificación de Tumores Cerebrales en Resonancias Magnéticas (MRI)
**Demo en vivo:** [Abrir aplicación web (NeuroScan MRI)](https://neuroscan-brain-mri.streamlit.app/)
Proyecto de visión por computadora y aprendizaje profundo (*Deep Learning*) para clasificar imágenes de resonancias magnéticas cerebrales en cuatro categorías clínicas (**Glioma**, **Meningioma**, **Tumor pituitario** y **Sin tumor**), con explicabilidad visual mediante **Grad-CAM** e interfaz web interactiva en **Streamlit**.

> **Aviso médico:** Este proyecto fue desarrollado exclusivamente con fines educativos y de investigación. No sustituye el criterio ni el diagnóstico de un médico especialista.

---

## Dataset

- **Fuente:** [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) de Masoud Nickparvar (agrega y limpia imágenes de *Figshare*, *SARTAJ* y *Br35H*).
- **Clases (4):** `glioma`, `meningioma`, `notumor`, `pituitary`.
- **Conjunto de prueba (`Testing`):** 1,600 imágenes balanceadas (400 por clase).

![Muestras del dataset](muestras_dataset.png)

---

## Arquitectura y evolución del modelo

Se aplicó **Transfer Learning** a partir de **MobileNetV2** preentrenado en ImageNet, desarrollando dos iteraciones para evaluar el impacto de la resolución, el ajuste fino (*fine-tuning*) y la regularización:

| Aspecto | Versión 1 (`2_entrenar.py`) | Versión 2 (`2_entrenar_v2.py`) |
| :--- | :--- | :--- |
| Arquitectura | MobileNetV2 | MobileNetV2 |
| Resolución de entrada | `160 × 160` | `224 × 224` |
| Capas entrenables | `features[17:]` + clasificador | `features[14:]` + clasificador |
| División Train / Val | Aleatoria 80 / 20 | Estratificada 80 / 20 |
| Optimizador y LR | Adam (`1e-3`) | AdamW con LR diferenciado (`3e-4` / `1e-3`) + `CosineAnnealingLR` |
| Regularización / Aumentación | Flip horizontal + rotación 10° | Flip, rotación 15°, `ColorJitter`, `Dropout(0.3)`, `label_smoothing=0.05` |
| Épocas | 5 | 6 |
| **Precisión en Validación** | **94.6%** | **97.23%** |
| **Precisión en Testing (1,600 imgs)** | **89.6%** | **92.75% (+3.15 pts)** |

---

## Resultados detallados en Testing (Versión 2)

| Clase | Precision | Recall | F1-Score | Imágenes |
| :--- | :---: | :---: | :---: | :---: |
| **glioma** | 1.00 | 0.76 | 0.86 | 400 |
| **meningioma** | 0.87 | 0.95 | 0.91 | 400 |
| **notumor** | 0.89 | 1.00 | 0.94 | 400 |
| **pituitary** | 0.98 | 0.99 | 0.99 | 400 |
| **Promedio / Accuracy** | **0.93** | **0.93** | **0.93** | **1,600** |

### Visualizaciones de desempeño

![Matriz de confusión v2](matriz_confusion_v2.png)

![Curvas de entrenamiento v2](curvas_entrenamiento_v2.png)

---

## Aplicación web e interpretabilidad (Grad-CAM)

La aplicación `app.py` (desarrollada en Streamlit con diseño claro clínico y adaptable a dispositivos móviles) incluye:

- **Predicción interactiva:** carga de imágenes propias o pruebas en 1 clic con muestras reales de `Testing`.
- **Selector de modelo:** comparación en vivo entre Versión 1 (`89.6%`) y Versión 2 (`92.75%`).
- **Explicabilidad Grad-CAM (`gradcam.py`):** genera mapas de calor sobre la última capa convolucional de MobileNetV2 para visualizar las regiones cerebrales que influyeron en la decisión, con selector de paleta (`turbo`, `jet`, `inferno`, `magma`) e intensidad ajustable.
- **Exportación de informe visual:** descarga de un reporte en formato PNG con la resonancia original, el mapa de atención Grad-CAM y la distribución de probabilidades.

---

## Instalación y ejecución (Windows PowerShell)

1. **Crear y activar el entorno virtual:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Instalar dependencias:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Ejecutar la aplicación web:**
   ```powershell
   streamlit run app.py
   ```
