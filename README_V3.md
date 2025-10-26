# TrackNetV3 Pipeline - Standalone Implementation

Implementation standalone de TrackNetV3 pour la détection de balle et de rebonds dans des vidéos de tennis/padel, compatible avec votre infrastructure TrackNetV1 existante.

## 🎯 Vue d'ensemble

Cette implémentation est **totalement indépendante de V1** et suit la même structure pour faciliter l'intégration avec vos autres codes.

## ⚠️ IMPORTANT : Performance sur tennis/padel

**TrackNetV3 peut être MOINS performant que V1 sur vos vidéos !**

**Raison** : TrackNetV3 a été entraîné sur des **volants de badminton** 🏸, pas sur des balles de tennis 🎾.

➜ Voir `TROUBLESHOOTING_V3.md` pour comprendre pourquoi et comment optimiser.

➜ Utilisez `compare_v1_v3.py` pour tester V1 vs V3 sur vos vidéos.

### Différences clés V1 vs V3

| Aspect | TrackNetV1 | TrackNetV3 |
|--------|------------|------------|
| Architecture | VGG-style encoder-decoder | U-Net avec skip connections |
| Frames temporels | 3 frames | 8 frames (configurable) |
| Résolution | 640×360 | 512×288 |
| Input channels | 9 (3×RGB) | Variable selon bg_mode |
| Output | 256-channel heatmap | seq_len-channel heatmap |
| Background | ❌ | ✅ Estimation par médiane |
| Skip connections | ❌ | ✅ U-Net style |
| Taille modèle | ~43 MB | ~136 MB |

## 📁 Structure des fichiers

```
TracknetV1/
├── tracknet_v3.py           # Modèles TrackNetV3 et InpaintNet
├── ball_detector_v3.py      # Détecteur de balle V3
├── main_v3.py               # Pipeline complet V3
├── bounce_detector.py       # Réutilisé de V1 (inchangé)
├── TracknetV3/              # Repo original (pour référence)
│   └── ckpts/
│       ├── TrackNet_best.pt      # 136 MB
│       └── InpaintNet_best.pt    # 6 MB
└── weights/
    └── CTB_Regression_Bounce.cbm # Réutilisé de V1
```

## 🚀 Installation

### Dépendances

Les dépendances sont identiques à V1, déjà dans votre `pyproject.toml` :

```bash
# Déjà installé avec V1
source .venv/bin/activate
```

### Vérification des modèles

```bash
# Vérifier que les checkpoints TrackNetV3 sont présents
ls -lh TracknetV3/ckpts/
# Devrait afficher:
# TrackNet_best.pt      (136 MB)
# InpaintNet_best.pt    (6 MB)
```

## 💻 Usage

### ⚡ Quick Start : Comparer V1 vs V3

```bash
# Générer 4 vidéos de comparaison (V1 + 3 configs V3)
python compare_v1_v3.py \
  --input videos/input.mp4 \
  --max_frames 300

# Résultats dans output/:
# - comparison_v1.mp4 (baseline)
# - comparison_v3_nobg.mp4
# - comparison_v3_seq4.mp4
# - comparison_v3_subtract.mp4
```

### Usage basique (NON RECOMMANDÉ pour commencer)

```bash
# Essayez plutôt SANS background d'abord:
python main_v3.py \
  --input videos/input.mp4 \
  --output output/result_v3.mp4 \
  --bg_mode ''  # Pas de background
```

### Usage avancé

```bash
python main_v3.py \
  --input videos/input.mp4 \
  --output output/result_v3.mp4 \
  --ball_model TracknetV3/ckpts/TrackNet_best.pt \
  --bounce_model weights/CTB_Regression_Bounce.cbm \
  --seq_len 8 \
  --bg_mode concat \
  --bounce_threshold 0.45 \
  --batch_size 1000
```

### Traiter une portion de vidéo

```bash
python main_v3.py \
  --input videos/input.mp4 \
  --output output/test_v3.mp4 \
  --start_frame 100 \
  --max_frames 500
```

## 🎛️ Paramètres

### Paramètres du modèle

- `--ball_model`: Chemin vers le checkpoint TrackNetV3 (défaut: `TracknetV3/ckpts/TrackNet_best.pt`)
- `--bounce_model`: Chemin vers le modèle de rebonds (défaut: `weights/CTB_Regression_Bounce.cbm`)
- `--seq_len`: Longueur de la séquence temporelle (défaut: `8`)
- `--bg_mode`: Mode de background (défaut: `concat`)

### Modes de background

- `''` (vide) : Frames RGB uniquement, pas de background
- `'concat'` : RGB frames + background estimé (recommandé)
- `'subtract'` : Différence avec background (grayscale)
- `'subtract_concat'` : RGB + différence avec background

### Paramètres de traitement

- `--bounce_threshold`: Seuil de détection des rebonds (défaut: `0.45`)
- `--batch_size`: Nombre de frames par batch de lecture (défaut: `1000`)
- `--start_frame`: Frame de départ (défaut: `0`)
- `--max_frames`: Nombre max de frames à traiter (défaut: `None` = toute la vidéo)

## 🏗️ Architecture technique

### TrackNetV3 Model (`tracknet_v3.py`)

```python
# Encoder-decoder avec skip connections U-Net style
TrackNetV3(
    in_dim=seq_len*3,   # Pour bg_mode=''
    out_dim=seq_len      # Une heatmap par frame
)
```

**Flow:**
1. **Encoder**: 3 blocs de downsampling (64→128→256)
2. **Bottleneck**: 512 channels à 36×64 résolution
3. **Decoder**: 3 blocs de upsampling avec skip connections
4. **Output**: Sigmoid activation → (N, seq_len, 288, 512)

### BallDetectorV3 (`ball_detector_v3.py`)

**Fonctionnalités:**
- Estimation du background par médiane
- Support de multiples modes de background
- Preprocessing avec séquences temporelles
- Postprocessing avec Hough circles
- Filtrage temporel des outliers

**Méthodes:**
```python
detector = BallDetectorV3(
    path_model="TracknetV3/ckpts/TrackNet_best.pt",
    seq_len=8,
    bg_mode='concat',
    device='mps'  # ou 'cuda', 'cpu'
)

ball_track = detector.infer_model(frames)
# Returns: [(x1, y1), (x2, y2), ..., (xN, yN)]
```

### Pipeline complet (`main_v3.py`)

**3 passes:**
1. **Pass 1**: Chargement vidéo + détection balle (avec estimation background)
2. **Pass 2**: Détection des rebonds (CatBoost)
3. **Pass 3**: Génération vidéo annotée

## 🔧 Comparaison des performances

### Précision attendue (badminton dataset)

| Métrique | TrackNetV1 | TrackNetV3 |
|----------|------------|------------|
| Accuracy | ~95% | **97.51%** |
| Precision | ~99% | 97.79% |
| Recall | ~95% | **99.33%** |
| F1-Score | ~97% | **98.56%** |

### Vitesse (Mac M4 Pro)

- **TrackNetV1**: ~12 FPS
- **TrackNetV3**: TBD (à tester, attendu: ~10-15 FPS avec MPS)

**Facteurs affectant la vitesse:**
- Séquence plus longue (8 vs 3 frames)
- Modèle plus large (136 MB vs 43 MB)
- Estimation du background (one-time cost)
- Skip connections (plus de calculs)

## 🔬 Utilisation avancée

### Utiliser seulement le détecteur de balle

```python
from ball_detector_v3 import BallDetectorV3

detector = BallDetectorV3(
    path_model="TracknetV3/ckpts/TrackNet_best.pt",
    seq_len=8,
    bg_mode='concat',
    device='mps'
)

# Charger vidéo
frames = [...]  # Liste de frames

# Détecter balle
ball_track = detector.infer_model(frames)

# ball_track: [(x1, y1), (x2, y2), ...]
```

### Comparer V1 et V3 sur la même vidéo

```bash
# V1
python main.py \
  --input videos/test.mp4 \
  --output output/test_v1.mp4

# V3
python main_v3.py \
  --input videos/test.mp4 \
  --output output/test_v3.mp4

# Comparer visuellement les résultats
```

## 📊 Sortie vidéo

La vidéo de sortie contient:
- **Trajectoire de la balle**:
  - Bleu = passé (15 frames avant)
  - Rouge = position actuelle
  - Vert = futur (15 frames après)
- **Marqueurs de rebonds**: Cercles jaunes avec label "BOUNCE"
- **Overlay d'info**:
  - Numéro de frame
  - Nombre total de rebonds
  - Configuration TrackNetV3 (seq_len, bg_mode)

## 🐛 Troubleshooting

### Erreur: "checkpoint file not found"

```bash
# Vérifier que les checkpoints sont présents
ls TracknetV3/ckpts/

# Si manquants, télécharger depuis:
# https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view
```

### Erreur: "CUDA/MPS not available"

Le code détecte automatiquement le device:
- MPS (Apple Silicon) > CUDA (NVIDIA) > CPU

Sur Mac M4 Pro, MPS devrait être automatiquement utilisé.

### Performance lente

1. Réduire `seq_len` (de 8 à 4)
2. Utiliser `bg_mode=''` (pas de background)
3. Réduire `max_frames` pour tester
4. Augmenter `batch_size` si vous avez assez de RAM

### Erreur de mémoire

1. Réduire `batch_size` (ex: 500)
2. Traiter par segments avec `--start_frame` et `--max_frames`

## 🔮 Roadmap / Améliorations possibles

- [ ] **InpaintNet**: Intégrer le module de rectification de trajectoire
- [ ] **Temporal ensemble**: Implémenter le moyennage temporel des prédictions
- [ ] **Batch inference**: Optimiser avec batch processing GPU
- [ ] **Benchmark**: Comparer précision/vitesse V1 vs V3 sur vos vidéos
- [ ] **Video streaming**: Traiter en streaming sans charger toute la vidéo
- [ ] **Multi-ball**: Adapter pour plusieurs balles simultanées

## 📚 Références

- **TrackNetV3 paper**: [ACM MMSports 2023](https://dl.acm.org/doi/10.1145/3595916.3626370)
- **Repo original**: [github.com/qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3)
- **TrackNetV1** (votre implémentation): `main.py`, `tracknet.py`, `ball_detector.py`

## ✅ Checklist de test

Avant d'utiliser en production:

- [ ] Vérifier que les checkpoints sont chargés correctement
- [ ] Tester sur vidéo courte (100 frames)
- [ ] Comparer résultats V1 vs V3
- [ ] Mesurer FPS réel sur Mac M4 Pro
- [ ] Valider la détection de rebonds
- [ ] Tester différents `bg_mode`
- [ ] Vérifier qualité vidéo de sortie

## 🤝 Compatibilité avec V1

**Réutilise de V1:**
- ✅ `bounce_detector.py` (inchangé)
- ✅ Structure du code (même pattern que `main.py`)
- ✅ Même format de sortie vidéo
- ✅ Même dependencies

**Indépendant de V1:**
- ✅ Nouveaux fichiers séparés (`*_v3.py`)
- ✅ Pas de modification de V1
- ✅ Peut coexister avec V1

---

**Auteur**: Adaptation standalone de TrackNetV3
**Date**: 2025-10-09
**Version**: 1.0
**Device testé**: Mac M4 Pro (MPS)
