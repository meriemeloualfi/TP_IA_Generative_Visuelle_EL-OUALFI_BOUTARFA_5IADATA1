# TP3 — GAN, espace latent et StyleGAN

Ce dossier regroupe deux notebooks complémentaires.

**Réalisé par :** Meriem EL OUALFI et Wafae BOUTARFA — 5IADATA1  
**Encadré par :** Pr. Mohammed El Hassouni

---

## 1. `TP3_GAN_Espace_Latent.ipynb` — GAN et espace latent

### Partie 1 — Generative Adversarial Networks
- GAN (MLP) sur jeux de données jouets : **points sur un cercle**, **demi-lunes**, **Swiss roll** (étude de l'effet de la dimension de l'espace latent).
- Boucle d'apprentissage avec perte saturante / **non saturante**.
- Visualisation des points générés et **décision du discriminateur**.
- **GAN conditionnel sur MNIST** (one-hot concaténé à z et à l'image) puis version **convolutive** (`ConvTranspose2d`).

### Partie 2 — Espace latent d'un DCGAN (MNIST, dim. latente 100)
- Fonction `code2image` : du code latent à l'image.
- **Qualité de la distribution apprise** : distribution des classes synthétiques (via LeNet5) et séparabilité des classes avec des SVM linéaires (réel vs synthétique).
- **Exploration** : effet de la norme de z, directions sémantiques entre classes (barycentres), **interpolation linéaire vs sphérique (slerp)**.

> Si les poids fournis par l'enseignant sont disponibles (`dcgan_generator.pth`, `lenet5.pth`), les placer à côté du notebook ; sinon, le notebook entraîne des modèles équivalents.

---

## 2. `TP3_StyleGAN.ipynb` — Mini-StyleGAN

Notebook structuré question par question (Q1 à Q20) :

| Partie | Contenu |
|---|---|
| A | Du GAN classique à StyleGAN, éthique et usages responsables (Q1–Q2) |
| B | Configuration du device (`mps` → `cuda` → `cpu`) et chargement de Fashion-MNIST (Q3–Q4) |
| C | Mini-StyleGAN : réseau de mapping, **AdaIN**, injection de bruit, bloc de synthèse stylisé, générateur, discriminateur (Q5–Q10) |
| D | Entraînement (Adam, BCE avec label smoothing, perte non saturante) et courbes de pertes (Q11–Q12) |
| E | Exploration : **troncature**, interpolation dans Z vs W, **style mixing**, rôle du **bruit stochastique**, projection **t-SNE** de Z et W (Q13–Q17) |
| F | Discussion : lien avec StyleGAN2 et compte rendu (Q18–Q20) |

Pour un test rapide, régler `EPOCHS = 2` et `MAX_BATCHES = 100` dans la cellule d'entraînement.

## Exécution

```bash
pip install torch torchvision numpy scikit-learn matplotlib jupyter
jupyter notebook
```

GPU recommandé (Google Colab).
