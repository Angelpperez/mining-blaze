# mining-blaze-ssl-v0

Primer experimento auto-supervisado visual para escenas de rocas capturadas con camara ToF Basler Blaze.

## Objetivo

Este repositorio implementa un MVP de investigacion para pasar de imagenes aisladas de rocas a una escena experimental controlada con intensidad, confianza y geometria 3D.

Los datos reales se mantienen fuera del repositorio. Para la configuracion local esperada:

```text
raw_dir: D:/PCD
output_dir: D:/PCD/mining_blaze_outputs
```

No copies datasets grandes dentro del repo. Usa rutas absolutas por CLI o crea `configs/local_paths.yaml` a partir de `configs/local_paths.example.yaml`.

## Alcance

Este repositorio NO implementa todavia:

- gemelo digital hiperrealista completo
- Emotional AI
- validacion con usuarios
- fractura fisica de roca
- Isaac Sim
- BlenderProc
- DINOv2
- Monodepth2

Este repositorio implementa:

- inspeccion de captura ToF real
- generacion de vistas aumentadas
- entrenamiento SimCLR simple
- visualizacion de embeddings
- analisis de vecinos cercanos

## Pipeline

```text
intensity.tiff + confidence.tiff + points_color.ply
        |
inspeccion y visualizacion
        |
generacion de vistas aumentadas
        |
entrenamiento SimCLR
        |
embeddings visuales
        |
analisis de similitud
```

## Instalacion

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
```

## Comandos con rutas absolutas

```bash
python scripts/inspect_blaze_sample.py --raw_dir "D:/PCD" --out_dir "D:/PCD/mining_blaze_outputs"

python scripts/build_ssl_dataset.py --raw_dir "D:/PCD" --out_dir "D:/PCD/mining_blaze_outputs" --num_images 3000 --image_size 128 --min_confidence 20

python scripts/train_simclr.py --out_dir "D:/PCD/mining_blaze_outputs" --epochs 50 --batch_size 64 --image_size 128 --encoder resnet18 --amp --device cuda

python scripts/visualize_embeddings.py --out_dir "D:/PCD/mining_blaze_outputs" --method pca

python scripts/nearest_neighbors.py --out_dir "D:/PCD/mining_blaze_outputs" --num_queries 8 --k 5
```

Tambien puedes usar config local:

```bash
python scripts/inspect_blaze_sample.py --config configs/local_paths.yaml
```

## Salidas

Con `--out_dir "D:/PCD/mining_blaze_outputs"`, el MVP escribe:

```text
D:/PCD/mining_blaze_outputs/processed/previews/
D:/PCD/mining_blaze_outputs/processed/masks/
D:/PCD/mining_blaze_outputs/ssl_dataset/images/
D:/PCD/mining_blaze_outputs/checkpoints/
D:/PCD/mining_blaze_outputs/results/
```

## Nota metodologica

Este MVP corresponde a una primera etapa experimental. No busca validar todavia el entrenador completo, sino demostrar que una captura real ToF de rocas puede transformarse en un conjunto de vistas aumentadas para entrenar un encoder auto-supervisado sin anotaciones humanas.
