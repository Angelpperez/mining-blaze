# INSTRUCCIONES PARA CODEX — mining-blaze-ssl-v0

## 0. Objetivo del repositorio

Crear un repositorio llamado **mining-blaze-ssl-v0** para implementar un primer experimento auto-supervisado, simple y ejecutable en una RTX 3060 de 6GB, usando una captura real de rocas obtenida con cámara ToF Basler Blaze.

Este MVP no busca construir todavía el gemelo digital hiperrealista completo. Su objetivo es demostrar un primer paso metodológico:

> pasar de imágenes aisladas de rocas a una escena experimental controlada con intensidad, confianza, geometría 3D y aprendizaje auto-supervisado visual.

El experimento debe ser defendible, pequeño y ejecutable en una noche.

---

## 1. Archivos de entrada

Copiar estos archivos a la carpeta `data/raw/blaze_sample/`:

```text
blaze-101-24425138-0000-intensity.tiff
blaze-101-24425138-0000-confidence.tiff
blaze-101-24425138-0000-points_color.ply
```

Significado:

```text
intensity.tiff   -> imagen 2D de intensidad del sensor ToF
confidence.tiff  -> mapa de confianza del sensor ToF
points_color.ply -> nube de puntos 3D de la escena
```

---

## 2. Crear el repositorio en GitHub

### Opción A: usando GitHub CLI

```bash
gh auth login
gh repo create mining-blaze-ssl-v0 --private --clone
cd mining-blaze-ssl-v0
```

### Opción B: si no está instalado `gh`

```bash
mkdir mining-blaze-ssl-v0
cd mining-blaze-ssl-v0
git init
```

Luego crear el repo manualmente en GitHub y conectar el remoto:

```bash
git remote add origin https://github.com/TU_USUARIO/mining-blaze-ssl-v0.git
```

---

## 3. Estructura del repositorio

Crear esta estructura:

```text
mining-blaze-ssl-v0/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── train_config.yaml
├── data/
│   ├── raw/
│   │   └── blaze_sample/
│   ├── processed/
│   │   ├── previews/
│   │   ├── masks/
│   │   └── depth/
│   └── ssl_dataset/
│       ├── images/
│       └── metadata.csv
├── scripts/
│   ├── inspect_blaze_sample.py
│   ├── build_ssl_dataset.py
│   ├── train_simclr.py
│   ├── visualize_embeddings.py
│   └── nearest_neighbors.py
├── mining_ssl/
│   ├── __init__.py
│   ├── io_utils.py
│   ├── augmentations.py
│   ├── models.py
│   ├── losses.py
│   └── plotting.py
├── checkpoints/
├── results/
│   ├── figures/
│   ├── embeddings/
│   └── metrics/
└── docs/
    └── thesis_note.md
```

---

## 4. Dependencias

Crear `requirements.txt` con:

```text
numpy
pandas
matplotlib
opencv-python
pillow
tifffile
scikit-learn
tqdm
pyyaml
torch
torchvision
plyfile
```

No usar todavía:

```text
DINOv2
Monodepth2
BlenderProc
Isaac Sim
Open3D
```

La razón: el objetivo es que corra esta noche en GPU limitada y que el experimento sea simple.

---

## 5. `.gitignore`

Crear `.gitignore`:

```gitignore
__pycache__/
*.pyc
.env
.venv/
venv/

data/raw/
data/ssl_dataset/
data/processed/
checkpoints/
results/

*.pt
*.pth
*.ckpt
.DS_Store
```

Importante: no subir al repo los datos pesados ni checkpoints grandes.

---

## 6. Script 1 — inspección de la muestra real

Crear `scripts/inspect_blaze_sample.py`.

Debe hacer:

1. Leer:
   - `intensity.tiff`
   - `confidence.tiff`
   - `points_color.ply`

2. Imprimir:
   - dimensiones de intensity
   - dimensiones de confidence
   - rango mínimo/máximo de intensity
   - rango mínimo/máximo de confidence
   - número de puntos en la nube PLY
   - rango de coordenadas X, Y, Z

3. Guardar visualizaciones en:

```text
data/processed/previews/intensity_preview.png
data/processed/previews/confidence_preview.png
data/processed/previews/pointcloud_xz_preview.png
```

4. Crear una máscara de confianza:

```text
confidence_mask = confidence > threshold
```

Guardar:

```text
data/processed/masks/confidence_mask.png
```

Argumentos CLI:

```bash
python scripts/inspect_blaze_sample.py \
  --raw_dir data/raw/blaze_sample \
  --out_dir data/processed
```

---

## 7. Script 2 — construir dataset auto-supervisado

Crear `scripts/build_ssl_dataset.py`.

Objetivo:
Generar muchas vistas aumentadas a partir de la captura real.

Entrada:

```text
data/raw/blaze_sample/blaze-101-24425138-0000-intensity.tiff
data/raw/blaze_sample/blaze-101-24425138-0000-confidence.tiff
```

Salida:

```text
data/ssl_dataset/images/img_000000.png
data/ssl_dataset/images/img_000001.png
...
data/ssl_dataset/metadata.csv
```

Cada imagen debe ser 128x128 por defecto.

Aumentos requeridos:

```text
- random crop
- resize a 128x128
- cambio de brillo
- cambio de contraste
- blur
- ruido gaussiano
- niebla/polvo sintético
- oclusión rectangular aleatoria
- rotación pequeña
```

La imagen base debe ser la intensidad normalizada. La máscara de confianza debe usarse para evitar entrenar solo con píxeles malos. Cuando se haga crop, preferir regiones donde la confianza promedio sea suficiente.

Columnas de `metadata.csv`:

```text
filename
crop_x
crop_y
crop_w
crop_h
brightness_factor
contrast_factor
dust_level
blur_kernel
occlusion
rotation_deg
mean_confidence
```

Comando esperado:

```bash
python scripts/build_ssl_dataset.py \
  --raw_dir data/raw/blaze_sample \
  --out_dir data/ssl_dataset \
  --num_images 3000 \
  --image_size 128 \
  --min_confidence 20
```

---

## 8. Modelo SimCLR pequeño

Crear estos archivos:

```text
mining_ssl/models.py
mining_ssl/losses.py
mining_ssl/augmentations.py
scripts/train_simclr.py
```

### Encoder

Usar una de estas opciones:

Opción preferida para 6GB VRAM:

```text
ResNet18 modificada para imágenes grayscale/1 canal
```

Alternativa más liviana:

```text
TinyCNN con 4 bloques convolucionales
```

Debe existir argumento:

```bash
--encoder resnet18
--encoder tinycnn
```

### Proyección

MLP:

```text
Linear(feature_dim, 256)
ReLU
Linear(256, 128)
```

### Loss

Implementar NT-Xent contrastive loss.

Cada batch debe producir dos vistas aumentadas de la misma imagen:

```text
x_i -> view_1
x_i -> view_2
```

No usar etiquetas humanas.

---

## 9. Entrenamiento

Crear `scripts/train_simclr.py`.

Argumentos:

```bash
python scripts/train_simclr.py \
  --data_dir data/ssl_dataset/images \
  --epochs 50 \
  --batch_size 64 \
  --image_size 128 \
  --encoder resnet18 \
  --lr 3e-4 \
  --temperature 0.5 \
  --amp \
  --device cuda
```

Requisitos:

1. Detectar si CUDA está disponible.
2. Usar mixed precision si se pasa `--amp`.
3. Guardar checkpoints:

```text
checkpoints/simclr_last.pt
checkpoints/simclr_best.pt
```

4. Guardar log de entrenamiento:

```text
results/metrics/training_log.csv
```

5. Guardar curva de pérdida:

```text
results/figures/loss_curve.png
```

Configuración recomendada para RTX 3060 6GB:

```text
image_size = 128
batch_size = 64
epochs = 50
encoder = resnet18 o tinycnn
amp = true
```

Si hay error de memoria CUDA, bajar en este orden:

```text
batch_size 64 -> 32 -> 16
encoder resnet18 -> tinycnn
epochs 50 -> 20
```

---

## 10. Visualización de embeddings

Crear `scripts/visualize_embeddings.py`.

Debe:

1. Cargar checkpoint.
2. Pasar imágenes por el encoder.
3. Extraer embeddings.
4. Reducir dimensionalidad con PCA o t-SNE.
5. Colorear puntos por:
   - `dust_level`
   - `mean_confidence`
   - `brightness_factor`
   - `occlusion`

Guardar:

```text
results/embeddings/embeddings.csv
results/figures/pca_by_dust.png
results/figures/pca_by_confidence.png
```

Comando:

```bash
python scripts/visualize_embeddings.py \
  --checkpoint checkpoints/simclr_best.pt \
  --data_dir data/ssl_dataset/images \
  --metadata data/ssl_dataset/metadata.csv \
  --method pca
```

---

## 11. Vecinos más cercanos

Crear `scripts/nearest_neighbors.py`.

Debe:

1. Cargar embeddings.
2. Elegir algunas imágenes query.
3. Buscar las imágenes más cercanas por distancia coseno.
4. Guardar una figura por query:

```text
results/figures/nearest_neighbors_query_000.png
results/figures/nearest_neighbors_query_001.png
```

Comando:

```bash
python scripts/nearest_neighbors.py \
  --embeddings results/embeddings/embeddings.csv \
  --image_dir data/ssl_dataset/images \
  --num_queries 8 \
  --k 5
```

Interpretación esperada:

```text
Si el encoder aprende algo útil, las imágenes cercanas deberían compartir estructura visual de roca, textura, iluminación o condición de polvo, aunque hayan sido generadas con aumentos diferentes.
```

---

## 12. README.md

Crear un `README.md` con esta estructura:

```markdown
# mining-blaze-ssl-v0

Primer experimento auto-supervisado visual para escenas de rocas capturadas con cámara ToF Basler Blaze.

## Objetivo

Este repositorio implementa un MVP de investigación para pasar de imágenes aisladas de rocas a una escena experimental controlada con intensidad, confianza y geometría 3D.

## Alcance

Este repositorio NO implementa todavía:
- gemelo digital hiperrealista completo
- Emotional AI
- validación con usuarios
- fractura física de roca
- Isaac Sim
- BlenderProc
- DINOv2
- Monodepth2

Este repositorio SÍ implementa:
- inspección de captura ToF real
- generación de vistas aumentadas
- entrenamiento SimCLR simple
- visualización de embeddings
- análisis de vecinos cercanos

## Pipeline

```text
intensity.tiff + confidence.tiff + points_color.ply
        ↓
inspección y visualización
        ↓
generación de vistas aumentadas
        ↓
entrenamiento SimCLR
        ↓
embeddings visuales
        ↓
análisis de similitud
```

## Comandos

```bash
python scripts/inspect_blaze_sample.py --raw_dir data/raw/blaze_sample --out_dir data/processed

python scripts/build_ssl_dataset.py --raw_dir data/raw/blaze_sample --out_dir data/ssl_dataset --num_images 3000 --image_size 128

python scripts/train_simclr.py --data_dir data/ssl_dataset/images --epochs 50 --batch_size 64 --image_size 128 --encoder resnet18 --amp --device cuda

python scripts/visualize_embeddings.py --checkpoint checkpoints/simclr_best.pt --data_dir data/ssl_dataset/images --metadata data/ssl_dataset/metadata.csv --method pca

python scripts/nearest_neighbors.py --embeddings results/embeddings/embeddings.csv --image_dir data/ssl_dataset/images --num_queries 8 --k 5
```

## Nota metodológica

Este MVP corresponde a una primera etapa experimental. No busca validar todavía el entrenador completo, sino demostrar que una captura real ToF de rocas puede transformarse en un conjunto de vistas aumentadas para entrenar un encoder auto-supervisado sin anotaciones humanas.
```

---

## 13. Documento metodológico para tesis

Crear `docs/thesis_note.md` con este texto:

```markdown
# Nota metodológica — experimento inicial de autosupervisión visual

Como primer experimento computacional, se utiliza una captura real de rocas obtenida mediante una cámara ToF Basler Blaze. La captura está compuesta por una imagen de intensidad, un mapa de confianza y una nube de puntos 3D.

A partir de esta escena controlada se generan múltiples vistas aumentadas mediante transformaciones de iluminación, contraste, ruido, desenfoque, polvo sintético, recortes y oclusiones. Estas transformaciones permiten construir un conjunto de entrenamiento sin anotaciones manuales.

El objetivo del experimento es entrenar un encoder visual mediante aprendizaje contrastivo tipo SimCLR, de modo que el modelo aprenda representaciones latentes de la escena rocosa invariantes a cambios visuales no estructurales.

Este experimento no pretende validar todavía el gemelo digital hiperrealista completo ni el módulo de Emotional AI. Su función dentro del proyecto doctoral es establecer una primera base experimental para estudiar mecanismos de autosupervisión visual en escenas mineras controladas.

La contribución inmediata consiste en desplazar el trabajo desde imágenes aisladas de rocas hacia una escena sensorizada con intensidad, confianza y geometría 3D, sobre la cual se pueden generar vistas, condiciones visuales y datos derivados para entrenamiento auto-supervisado.
```

---

## 14. Primer commit

Después de crear los archivos:

```bash
git add .
git commit -m "Initial MVP for Blaze ToF self-supervised mining scene experiment"
git branch -M main
git push -u origin main
```

Si todavía no hay remoto:

```bash
git remote add origin https://github.com/TU_USUARIO/mining-blaze-ssl-v0.git
git push -u origin main
```

---

## 15. Definition of Done para hoy

El trabajo de hoy se considera exitoso si existen estos archivos:

```text
data/processed/previews/intensity_preview.png
data/processed/previews/confidence_preview.png
data/processed/previews/pointcloud_xz_preview.png
data/ssl_dataset/images/*.png
checkpoints/simclr_best.pt
results/metrics/training_log.csv
results/figures/loss_curve.png
results/figures/pca_by_dust.png
results/figures/nearest_neighbors_query_000.png
docs/thesis_note.md
```

Y si se puede decir:

> Se implementó un primer experimento auto-supervisado usando una escena real ToF de rocas. La escena fue transformada en múltiples vistas aumentadas y utilizada para entrenar un encoder contrastivo inicial sin anotaciones humanas.

---

## 16. Advertencia metodológica

No afirmar todavía:

```text
ya existe un gemelo digital hiperrealista completo
ya se validó Emotional AI
ya se modeló fractura física
ya se evaluó con usuarios
```

Afirmar solamente:

```text
se desarrolló un primer experimento computacional de autosupervisión visual sobre una escena ToF real de rocas, como base inicial para el posterior desarrollo del entorno minero hiperrealista.
```
