# TP7 — Diffusion latente et génération texte-image

**Réalisé par :** Meriem EL OUALFI et Wafae BOUTARFA — 5IADATA1  
**Encadré par :** Pr. Mohammed El Hassouni

## Objectif

Construire, brique par brique, un mini-modèle **texte-image dans un espace latent** : compresser les images avec un VAE, entraîner une diffusion dans l'espace latent, encoder le texte avec CLIP, conditionner un U-Net par **cross-attention**, appliquer le **Classifier-Free Guidance (CFG)**, puis explorer **Stable Diffusion** avec `diffusers`.

## Contenu du notebook (`TP7_Diffusion_Latente_Texte_Image.ipynb`)

| Partie | Contenu |
|---|---|
| 0 | Configuration, mode démo automatique sans GPU, cache dans `runs_tp7/` |
| A | **VAE** convolutionnel sur Fashion-MNIST 32×32 (latent 4×8×8), reconstructions, facteur de compression, PSNR, normalisation des latents (γ) |
| B | Descriptions textuelles par classe, encodage avec **CLIP** gelé et mis en cache |
| C | **U-Net conditionné** avec blocs de cross-attention à 8×8 et 4×4, inspection des dimensions de Q, K, V |
| D | **Entraînement latent conditionnel** (texte supprimé avec p = 0,1), EMA, points de contrôle et grilles d'échantillons |
| E | Génération **DDIM + CFG**, comparaison pour s ∈ {0, 1, 3, 7}, classifieur d'évaluation (conformité et diversité), coût de calcul |
| F | Exploration de **Stable Diffusion v1.5** : latents et embeddings, graine, nombre d'étapes, guidance, prompt négatif, anglais / français / arabe |
| — | Questions d'analyse, livrable et discussion |

## Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Jeu de données | Fashion-MNIST redimensionné en 32×32, valeurs dans [-1, 1] |
| Latent | 4×8×8 (compression ×4), λ_KL = 1e-6 |
| Texte | CLIP `openai/clip-vit-base-patch32`, 77 tokens × 512 |
| Diffusion | T = 1000, β linéaire de 1e-4 à 0,02, DDIM 50 pas (η = 0) |
| Entraînement | batch 256, AdamW, lr 2e-4, EMA ; 15 époques (VAE) et 40 époques (U-Net) sur GPU |
| Modèle pré-entraîné | `stable-diffusion-v1-5/stable-diffusion-v1-5` |

## Exécution

```bash
pip install torch torchvision numpy pandas matplotlib jupyter transformers diffusers accelerate safetensors
jupyter notebook TP7_Diffusion_Latente_Texte_Image.ipynb
```

Exécution conseillée sur **Google Colab (GPU)**. Sans GPU, le notebook passe en mode démo (entraînements très courts, partie F ignorée). La partie F télécharge plusieurs Go de poids ; sur `mps`, rester en `float32` en cas d'images noires ou de NaN.
