# TP2 — Auto-encodeurs, VAE, CVAE et PixelCNN

**Réalisé par :** Meriem EL OUALFI et Wafae BOUTARFA — 5IADATA1  
**Encadré par :** Pr. Mohammed El Hassouni

## Objectif

Comparer plusieurs familles de modèles génératifs basés sur l'apprentissage de représentations latentes, jusqu'aux modèles autorégressifs sur les pixels.

## Contenu du notebook (`TP2_AE_VAE_CVAE_PixelCNN.ipynb`)

| Bloc | Modèle | Données |
|---|---|---|
| **A** | Auto-encodeur dense, auto-encodeur convolutionnel, auto-encodeur débruiteur (DAE), interpolation latente | Fashion-MNIST |
| **B** | VAE (reparamétrisation, perte BCE + KL), génération, interpolation, effet de β (β-VAE) | Fashion-MNIST |
| **C** | CVAE (génération conditionnée par la classe), évaluation de la fidélité au conditionnement avec un classifieur CNN | MNIST |
| **D** | PixelCNN (convolutions masquées A/B), prédiction pixel à pixel, génération séquentielle | Fashion-MNIST |

Chaque bloc se termine par des **questions de réflexion** avec réponses (débruitage, AE conv vs dense, compromis KL/reconstruction, causalité du masquage, coût de génération, etc.).

## Configuration utilisée

Époques : AE/DAE = 10, VAE = 15, CVAE = 15, PixelCNN = 5 — batch = 128.
Dimensions latentes : AE dense = 128, AE conv = 64, VAE/CVAE = 16.
Ces valeurs sont réglables dans la cellule de configuration.

## Exécution

```bash
pip install torch torchvision numpy scikit-learn matplotlib jupyter
jupyter notebook TP2_AE_VAE_CVAE_PixelCNN.ipynb
```

GPU recommandé (Google Colab) pour l'entraînement, notamment pour le PixelCNN.
