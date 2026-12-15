# TP4 — Modèles de diffusion débruiteurs probabilistes (DDPM)

**Réalisé par :** Meriem EL OUALFI et Wafae BOUTARFA — 5IADATA1  
**Encadré par :** Pr. Mohammed El Hassouni

## Objectif

De la diffusion directe au sampling inverse avec PyTorch : formaliser le processus direct, entraîner un réseau qui prédit le bruit, puis générer des images à partir de bruit pur.

## Contenu du notebook (`TP4_DDPM_Diffusion.ipynb`)

0. **Rappels mathématiques** : processus direct q(xₜ | xₜ₋₁), forme fermée q(xₜ | x₀), processus inverse.
1. **Configuration** et choix automatique du device (`cuda` > `mps` > `cpu`).
- **Partie A — Schedules de bruit** : calendrier linéaire de β (10⁻⁴ → 0,02), α, ᾱ ; comparaison T = 100 et T = 300.
- **Partie B — Diffusion directe** : Fashion-MNIST normalisé dans [-1, 1], visualisation d'une image bruitée à différents instants t.
- **Partie C — Réseau de débruitage** : petit **U-Net** conditionné par le temps (embeddings sinusoïdaux, blocs résiduels GroupNorm + SiLU, self-attention au centre, connexions de saut).
- **Partie D — Entraînement** : prédiction du bruit ε (MSE) avec moyenne exponentielle des poids (EMA).
- **Partie E — Sampling** : processus inverse de x_T ~ N(0, I) jusqu'à x₀.
- **Comparaison T = 100 vs T = 300**, courbes de loss, **benchmark des backends** (device courant vs CPU).
- **Discussion et questions d'analyse** (pourquoi prédire ε, effet de T, qualité des échantillons).

## Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Jeu de données | Fashion-MNIST |
| Batch | 128 |
| Époques (par valeur de T) | 8 |
| Learning rate | 2e-4 |
| T principal / T de comparaison | 300 / 100 |

## Exécution

```bash
pip install torch torchvision numpy matplotlib jupyter
jupyter notebook TP4_DDPM_Diffusion.ipynb
```

Exécuté sur Google Colab (GPU `cuda`). Sur Mac Apple Silicon, le device `mps` est sélectionné automatiquement ; `PYTORCH_ENABLE_MPS_FALLBACK=1` peut être utile pour certaines opérations.
