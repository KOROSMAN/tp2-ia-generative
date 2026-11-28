# TP2 — IA générative sur MNIST

Exploration des principales familles de modèles génératifs avec **PyTorch**, sur le jeu de données
**MNIST** (chiffres manuscrits en 28 × 28 pixels) : du classifieur jusqu'aux modèles de diffusion.

Tout le travail se trouve dans le notebook [`tp2IAGENERATIVE.ipynb`](tp2IAGENERATIVE.ipynb).

## Contenu du notebook

| Partie | Modèle | Ce qu'il apprend | Résultat |
|---|---|---|---|
| 1 | **Classifieur** (MLP 784 → 128 → 10) | reconnaître le chiffre d'une image | **96,23 %** d'exactitude sur le test (3 époques) |
| 2 | **Autoencodeur** (latent de dimension 2) | compresser puis reconstruire une image | reconstructions + visualisation de l'espace latent |
| 3 | **VAE** (autoencodeur variationnel, latent 2D) | un espace latent **continu** dont on peut échantillonner | génération de nouveaux chiffres, exploration de l'espace latent |
| 4 | **GAN** (générateur + discriminateur) | produire des images que le discriminateur ne distingue pas des vraies | 20 époques, images enregistrées à chaque époque |
| 5 | **Diffusion** (petit U-Net, T = 200) | prédire le bruit ajouté à une image | MSE du bruit : 0,1148 → 0,0415 en 20 époques |

### 1. Classifieur
Réseau dense entraîné avec l'entropie croisée et Adam. L'exactitude est calculée à la main puis
avec `torcheval` (`MulticlassAccuracy`) : les deux donnent **96,23 %**.

### 2. Autoencodeur
- **Encodeur** 784 → 128 → 32 → 2, **décodeur** 2 → 32 → 128 → 784 (sigmoïde), perte MSE.
- L'espace latent n'a que **2 dimensions**, ce qui permet de l'afficher : les chiffres s'y regroupent par classe.
- Une fonction `generer_chiffre` décode le **vecteur latent moyen** d'un chiffre pour en produire une image « type ».
- Limite : l'espace latent comporte des « trous », donc décoder un point au hasard donne souvent une image incohérente.

### 3. VAE (Variational Autoencoder)
- L'encodeur produit une **moyenne μ** et une **log-variance** : chaque image correspond à une distribution, pas à un point.
- **Astuce de reparamétrisation** : `z = μ + σ · ε`, avec ε ~ N(0, 1), pour que l'échantillonnage reste dérivable.
- Perte = **reconstruction** (entropie croisée binaire) + **divergence KL**, qui rapproche l'espace latent d'une loi normale.
- Après 20 époques : perte 142,74 (reconstruction 136,31 + KL 6,43).
- On peut alors tirer `z ~ N(0, 1)` pour **générer de nouveaux chiffres**, et parcourir une grille de l'espace
  latent (de −3 à 3) pour voir les chiffres se transformer continûment les uns en les autres.

### 4. GAN (Generative Adversarial Network)
- **Générateur** : bruit (100 dimensions) → 256 → 512 → 784, sortie `tanh` (pixels dans [−1, 1]).
- **Discriminateur** : 784 → 512 → 256 → 1 (score réel / faux), perte `BCEWithLogitsLoss`.
- Les deux réseaux s'entraînent **en alternance**, avec Adam (lr = 2e-4, β₁ = 0,5) pendant 20 époques.
- Un même **bruit fixe** est utilisé à chaque époque pour suivre la progression du générateur.
- Les poids du générateur entraîné sont sauvegardés dans `generator_mnist.pt`.

| Époque 1 | Époque 20 | Nouveaux chiffres générés |
|---|---|---|
| ![Époque 1](images_generees/epoch_001.png) | ![Époque 20](images_generees/epoch_020.png) | ![Nouveaux chiffres](images_generees/nouveaux_chiffres.png) |

À l'époque 1, le générateur ne produit que du bruit ; à l'époque 20, des formes de chiffres
reconnaissables apparaissent (avec encore du bruit et quelques chiffres mal formés).

### 5. Modèle de diffusion
- **Processus direct** : on ajoute progressivement du bruit gaussien à une image sur T = 200 étapes,
  avec un *cosine schedule* pour les coefficients β.
- **Modèle** : un petit **U-Net** (encodeur 28 → 14 → 7, décodeur avec connexions de saut), qui reçoit
  aussi l'étape `t` grâce à un **encodage temporel sinusoïdal**.
- **Entraînement** : à partir d'une image bruitée à une étape aléatoire, le modèle apprend à **prédire le bruit**
  ajouté (perte MSE). La MSE passe de 0,1148 à 0,0415 en 20 époques.

## Comparaison des approches
| Modèle | Idée principale | Point fort | Limite |
|---|---|---|---|
| Autoencodeur | compresser puis reconstruire | simple, espace latent visualisable | espace latent non continu : mauvais générateur |
| VAE | espace latent probabiliste | génération et interpolation fluides | images souvent floues |
| GAN | duel générateur / discriminateur | images plus nettes | entraînement instable |
| Diffusion | apprendre à retirer le bruit étape par étape | meilleure qualité (base des modèles actuels) | génération lente (T étapes) |

## Structure
| Fichier / dossier | Contenu |
|---|---|
| `tp2IAGENERATIVE.ipynb` | Notebook complet, avec les sorties |
| `images_generees/` | Images du GAN à chaque époque + nouveaux chiffres générés |
| `generator_mnist.pt` | Poids du générateur du GAN entraîné |
| `pyproject.toml`, `uv.lock` | Dépendances (torch, torchvision, torcheval, matplotlib) |

## Installation et exécution
    uv sync

Puis ouvrir `tp2IAGENERATIVE.ipynb` avec le kernel `.venv` et exécuter les cellules dans l'ordre.
Le dataset MNIST est téléchargé automatiquement dans `data/` au premier lancement (dossier non versionné).
L'ensemble tourne sur CPU.
