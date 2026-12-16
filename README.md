# TP_IA_Generative_Visuelle_EL-OUALFI_BOUTARFA_5IADATA1

Travaux pratiques du module **IA générative visuelle** — EMSI, 5ᵉ année Ingénierie IA & Data Science (5IADATA1).

**Auteures :** Meriem EL OUALFI et Wafae BOUTARFA  
**Encadrant :** Pr. Mohammed El Hassouni

## Contenu

| Dossier | Thème | Notebook(s) |
|---|---|---|
| [`tp1/`](tp1) | Introduction aux modèles génératifs (probabilistes, gaussiens, autorégressifs) | `TP1_Modeles_Generatifs.ipynb` |
| [`tp2/`](tp2) | Auto-encodeurs, VAE, CVAE et PixelCNN | `TP2_AE_VAE_CVAE_PixelCNN.ipynb` |
| [`tp3/`](tp3) | GAN, espace latent et StyleGAN | `TP3_GAN_Espace_Latent.ipynb`, `TP3_StyleGAN.ipynb` |
| [`tp4/`](tp4) | Modèles de diffusion (DDPM) | `TP4_DDPM_Diffusion.ipynb` |
| [`tp5/`](tp5) | DDIM et modèles de diffusion à base de score (score matching, SDE) | `TP5_DDIM_Score_Based.ipynb` |
| [`tp6/`](tp6) | Diffusion 3D contre GAN 3D sous contraintes de calcul (voxels, ModelNet10) | `TP6_Diffusion3D_vs_GAN3D.ipynb` |
| [`tp7/`](tp7) | Diffusion latente et génération texte-image (VAE, CLIP, cross-attention, CFG, Stable Diffusion) | `TP7_Diffusion_Latente_Texte_Image.ipynb` |

Chaque dossier contient son propre `README.md` (objectifs, contenu, exécution).

## Environnement

- Python 3.10+
- PyTorch, torchvision, NumPy, SciPy, scikit-learn, Matplotlib
- Exécution conseillée sur **Google Colab** avec GPU (*Exécution → Modifier le type d'exécution → GPU*)

```bash
pip install torch torchvision numpy scipy scikit-learn matplotlib jupyter
pip install torch-geometric   # TP6 (ModelNet10)
pip install transformers diffusers accelerate safetensors   # TP7 (CLIP, Stable Diffusion)
```

Les jeux de données (MNIST, Fashion-MNIST, digits, ModelNet10) sont téléchargés automatiquement au premier lancement.
