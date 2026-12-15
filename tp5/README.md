# TP5 — DDIM et modèles de diffusion à base de score

**Réalisé par :** Meriem EL OUALFI et Wafae BOUTARFA — 5IADATA1  
**Encadré par :** Pr. Mohammed El Hassouni

## Objectif

Accélérer le sampling d'un modèle de diffusion avec **DDIM**, puis passer à la vision **score matching / SDE** : apprendre le score ∇ₓ log p(x), et générer des images avec la SDE inverse, l'ODE de probabilité et le prédicteur–correcteur.

## Contenu du notebook (`TP5_DDIM_Score_Based.ipynb`)

| Partie | Contenu |
|---|---|
| 0 | Configuration, données (MNIST 32×32), U-Net conditionné par le temps |
| 0 bis | Modèle DDPM (T = 1000) : chargement de `ddpm_unet.pt` **ou** entraînement rapide s'il est absent |
| A | **Sampling DDIM** (10, 20, 50, 100 étapes), comparaison avec DDPM, tableau temps / qualité |
| B | **Déterminisme** (η = 0), **interpolation sphérique** (slerp) dans l'espace latent, **inversion** d'une image réelle |
| C | **Du bruit au score** : denoising score matching sur des données 2D (mélange de deux gaussiennes) |
| D | Entraînement d'un modèle **VE-SDE** sur images |
| E | **SDE inverse**, **ODE de probabilité**, **prédicteur–correcteur** (Langevin), comparaison à NFE égal |
| F | Questions d'analyse et discussion |

## Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Jeu de données | MNIST (redimensionné 28 → 32) |
| Batch | 128 |
| Époques DDPM / VE-SDE | 8 / 8 (1 époque en mode démo sur CPU) |
| Learning rate | 2e-4 (Adam) |
| DDPM | T = 1000, β linéaire de 10⁻⁴ à 0,02 |
| VE-SDE | σ_min = 0,01, σ_max = 50 |

## Exécution

```bash
pip install torch torchvision numpy matplotlib jupyter
jupyter notebook TP5_DDIM_Score_Based.ipynb
```

Le notebook est autonome et conçu pour **Google Colab** (GPU T4). Si tu as le fichier `ddpm_unet.pt` du TP4, upload-le dans Colab pour éviter de réentraîner le DDPM ; il doit avoir la même architecture et le même calendrier β.
