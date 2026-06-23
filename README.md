# TFG — Benchmark de Modelos Fundacionales y Paradigmas MIL para Clasificación de Neoplasmas Fusocelulares Cutáneos

Repositorio del Trabajo de Fin de Grado de Juan Marcos Cano Vás,
Grado en Ingeniería de Telecomunicación (Imagen y Sonido),
Universitat Politècnica de València (UPV), 2025.

**Tutoras:** Rocío del Amor y Pablo Meseguer  
**Grupo:** CVBLab — Computer Vision and Behaviour Analysis Lab  
**Dataset:** [AI4SkIN](https://doi.org/10.1038/s41597-025-05108-3)

---

## Descripción

Este trabajo evalúa tres paradigmas de aprendizaje para la clasificación 
automática de neoplasmas fusocelulares cutáneos (CSC) en imágenes 
histológicas de tipo WSI sobre el dataset AI4SkIN:

- **Paradigma 1** — Encoders fundacionales a nivel de parche + modelos MIL 
  entrenados desde cero (MISimpleShot, LR, ABMIL, TransMIL)
- **Paradigma 2** — Modelos fundacionales a nivel de slide preentrenados 
  de forma no supervisada (MADELEINE, TITAN, PRISM)
- **Paradigma 3** — MIL preentrenado de forma supervisada pancáncer 
  (FEATHER), comparado con la misma arquitectura con inicialización aleatoria

El mejor resultado obtenido es **CONCHv1.5 + FEATHER (BACC = 0.8812)**.

---

## Dependencias y repositorios externos

Este trabajo se apoya en dos repositorios externos que deben clonarse:

### 1. AI4SkIN Leaderboard (Paradigmas 1 y 2)
```bash
git clone https://github.com/cvblab/AI4SkIN_leaderboard
cd AI4SkIN_leaderboard
pip install -r requirements.txt
```

### 2. MIL-Lab (Paradigma 3)
```bash
git clone https://github.com/mahmoodlab/MIL-Lab
cd MIL-Lab
pip install -e .
```

---

## Instalación

```bash
pip install torch torchvision
pip install transformers timm
pip install scikit-learn numpy pandas matplotlib seaborn
pip install h5py omegaconf loguru
```

---

## Reproducción de experimentos

### Paradigma 1 — Patch-level con MIL desde cero

```bash
cd AI4SkIN_leaderboard

# MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder CONCH --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder CONCHv1.5 --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder UNI --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder UNI2 --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder HOptimus1 --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder VIRCHOW2 --model MISimpleShot

# Regresión logística (LR)
python main.py --folder /AI4SKIN/embeddings --encoder CONCH --model LR
python main.py --folder /AI4SKIN/embeddings --encoder CONCHv1.5 --model LR
python main.py --folder /AI4SKIN/embeddings --encoder UNI --model LR
python main.py --folder /AI4SKIN/embeddings --encoder UNI2 --model LR
python main.py --folder /AI4SKIN/embeddings --encoder HOptimus1 --model LR
python main.py --folder /AI4SKIN/embeddings --encoder VIRCHOW2 --model LR

# ABMIL (20 epochs)
python main.py --folder /AI4SKIN/embeddings --encoder CONCH --model ABMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder CONCHv1.5 --model ABMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder UNI --model ABMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder HOptimus1 --model ABMIL --epochs 20 --lr 1e-4

# TransMIL (20 epochs)
python main.py --folder /AI4SKIN/embeddings --encoder CONCH --model TransMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder CONCHv1.5 --model TransMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder UNI --model TransMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder UNI2 --model TransMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder HOptimus1 --model TransMIL --epochs 20 --lr 1e-4
python main.py --folder /AI4SKIN/embeddings --encoder VIRCHOW2 --model TransMIL --epochs 20 --lr 1e-4

# FM-SI y t-SNE
python main.py --folder /AI4SKIN/embeddings --encoder CONCH --model LR --get-fmsi
python main.py --folder /AI4SKIN/embeddings --encoder CONCHv1.5 --model LR --get-fmsi
python main.py --folder /AI4SKIN/embeddings --encoder UNI --model LR --get-fmsi
python main.py --folder /AI4SKIN/embeddings --encoder UNI2 --model LR --get-fmsi
python main.py --folder /AI4SKIN/embeddings --encoder HOptimus1 --model LR --get-fmsi
python main.py --folder /AI4SKIN/embeddings --encoder VIRCHOW2 --model LR --get-fmsi
```

### Paradigma 2 — Modelos fundacionales a nivel de slide

```bash
python main.py --folder /AI4SKIN/embeddings --encoder MADELEINE --model LR
python main.py --folder /AI4SKIN/embeddings --encoder MADELEINE --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder TITAN --model LR
python main.py --folder /AI4SKIN/embeddings --encoder TITAN --model MISimpleShot
python main.py --folder /AI4SKIN/embeddings --encoder PRISM --model LR
python main.py --folder /AI4SKIN/embeddings --encoder PRISM --model MISimpleShot
```

### Paradigma 3 — FEATHER (script propio)

Copia `abmil_comparison.py` en el directorio de AI4SkIN_leaderboard y 
asegúrate de que MIL-Lab está disponible en `/workspace/MIL-Lab/src/`.

```bash
cp abmil_comparison.py AI4SkIN_leaderboard/
cd AI4SkIN_leaderboard

python abmil_comparison.py --encoder UNI --epochs 20 --lr 1e-4
python abmil_comparison.py --encoder UNI2 --epochs 20 --lr 1e-4
python abmil_comparison.py --encoder CONCHv1.5 --epochs 20 --lr 1e-4
```

---

## Resultados principales

| Paradigma | Combinación | BACC |
|---|---|---|
| 1 — Patch-level MIL | VIRCHOW2 + LR | 0.8768 |
| 1 — Patch-level MIL | CONCHv1.5 + TransMIL | 0.8693 |
| 2 — Slide-level no supervisado | MADELEINE + LR | 0.8538 |
| 2 — Slide-level no supervisado | TITAN + LR | 0.8505 |
| **3 — MIL supervisado** | **CONCHv1.5 + FEATHER** | **0.8812** |

---

## Citación

Si usas este trabajo, por favor cita:

```bibtex
@mastersthesis{Canovas2025,
  author = {Cánovas, Juan Marcos},
  title  = {Desarrollo de un sistema de clasificación de cáncer de piel 
             en imágenes histológicas mediante modelos fundacionales y 
             aprendizaje múltiple por instancias},
  school = {Universitat Politècnica de València},
  year   = {2025}
}
```

---

## Referencias

- AI4SkIN dataset: del Amor et al., *Scientific Data* 2025. DOI: 10.1038/s41597-025-05108-3  
- FEATHER / MIL-Lab: Shao et al. 2025. DOI: 10.48550/arXiv.2506.09022  
- Benchmark previo: Meseguer et al. 2025. DOI: 10.1007/978-3-031-98688-8_2
