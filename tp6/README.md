# TP6 — Diffusion 3D contre GAN 3D sous contraintes de calcul

**Réalisé par :** Meriem EL OUALFI et Wafae BOUTARFA — 5IADATA1  
**Encadré par :** Pr. Mohammed El Hassouni

## Objectif

Comparer un **GAN 3D** et un **modèle de diffusion 3D** pour générer des formes voxelisées, dans un protocole équitable : mêmes données, même résolution, réseaux de même ordre de grandeur, même durée d'entraînement sur la même machine. On compare la **qualité**, la **diversité** et le **coût**.

## Contenu du notebook (`TP6_Diffusion3D_vs_GAN3D.ipynb`)

| Partie | Contenu |
|---|---|
| 0 | Configuration, utilitaires, entraînement chronométré avec cache (`runs/`) |
| A | **Préparation des voxels** : ModelNet10 (classe `chair`), échantillonnage de 20 000 points sur la surface, voxelisation |
| B | **GAN 3D** : perte hinge, normalisation spectrale, signes d'effondrement de modes |
| C | **Diffusion 3D** : U-Net 3D (32/64/128 canaux, GroupNorm, SiLU, embedding temporel, connexions de saut), DDPM (T = 1000) et sampling DDIM |
| D | **Évaluation** : MMD, COV, 1-NNA (distance de Chamfer sur 512 points), taux de formes vides |
| E | **Coût et frugalité** : temps, mémoire maximale, nombre d'évaluations du réseau par forme, qualité en fonction de la durée d'entraînement, stabilité vis-à-vis de la graine |
| — | Questions d'analyse, conclusion et livrable |

## Configuration

| Paramètre | Valeur |
|---|---|
| Jeu de données | ModelNet10, classe `chair` |
| Mode développement (`DEV_MODE = True`) | résolution 16³, quelques minutes par modèle |
| Protocole complet (`DEV_MODE = False`) | résolution 32³, 30 min / 1 h / 2 h par modèle |
| Batch GAN / diffusion | 32 / 12 |
| Learning rate | 2e-4 (AdamW) |
| Diffusion | T = 1000, DDPM et DDIM |

## Exécution

```bash
pip install torch torchvision numpy matplotlib jupyter torch-geometric
jupyter notebook TP6_Diffusion3D_vs_GAN3D.ipynb
```

Exécution conseillée sur **Google Colab** ou **Kaggle** avec GPU. Les entraînements sont mis en cache dans `runs/` : si la session se déconnecte, relancer le notebook reprend ce qui est déjà fait (`FORCE_RETRAIN = True` pour tout refaire).

> Données : ModelNet (https://modelnet.cs.princeton.edu), à utiliser dans un cadre académique ; les droits des modèles CAO restent à leurs auteurs.
