# TP1 — Introduction aux modèles génératifs

**Réalisé par :** Wafae BOUTARFA et Meriem EL OUALFI — 5IADATA1
**Encadré par :** Pr. Mohammed El Hassouni

## Objectif

Découvrir les bases de la modélisation générative : estimer une distribution à partir de données, puis en tirer de nouveaux échantillons.

## Contenu du notebook (`TP1_Modeles_Generatifs.ipynb`)

### Partie 1 — Modèles probabilistes explicites
- **1.1 Bernoulli** : estimation du paramètre par descente de gradient sur la log-vraisemblance négative.
- **1.2 Gaussienne univariée** puis **multivariée** : estimation de μ et Σ (paramétrisation par matrice triangulaire inférieure), comparaison des matrices de corrélation vraie et estimée (heatmaps).
- **1.3 Mélange de gaussiennes (GMM) + algorithme EM**.
- **1.4 GMM 2D** sur un jeu de données en forme de sinusoïde (scikit-learn).

### Partie 2 — Génération d'images par modèle gaussien et variable latente
- **2.1** Modèle gaussien ajusté sur les chiffres manuscrits 8×8 (`load_digits`).
- **2.2** Variation d'une coordonnée latente (composantes principales) et observation de l'effet sur les images générées.

### Partie 3 — Modèles autorégressifs sur séquences
- **3.1** Chaîne de Markov sur du texte.
- **3.2** Modèle autorégressif catégoriel d'ordre 1 (lissage de Laplace).
- **3.3** Extension à l'ordre 2.

## Exécution

```bash
pip install numpy scipy scikit-learn matplotlib torch jupyter
jupyter notebook TP1_Modeles_Generatifs.ipynb
```

Le notebook s'exécute rapidement sur CPU.
