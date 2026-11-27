# Activité 2 — Modèles génératifs avec PyTorch

Notebook réalisé dans le cadre du cours du Pr. Mohamed YOUSSFI (ENSET, Université Hassan II de Casablanca).

Toutes les expériences utilisent le même jeu de données, **MNIST** (chiffres manuscrits 28 × 28), afin de comparer plusieurs familles de modèles.

## Contenu

| Partie | Sujet | Idée principale |
|---|---|---|
| I | Classifieur (modèle discriminatif) | Apprendre P(y\|x) |
| II | Autoencodeur (AE) | Compresser puis reconstruire une image, espace latent 2D |
| III | Variational Autoencoder (VAE) | Espace latent régularisé (KL) et reparameterization trick, génération par échantillonnage |
| IV | GAN | Générateur contre discriminateur |
| V | Modèle de diffusion | U-Net qui prédit le bruit, génération par débruitage progressif |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook activite_2_modeles_generatifs_pytorch.ipynb
```

MNIST est téléchargé automatiquement dans le dossier `data/` à la première exécution.
L'entraînement fonctionne sur CPU ; un GPU CUDA, s'il est disponible, est utilisé automatiquement.

## Fichiers générés à l'exécution

- `data/` : jeu de données MNIST
- `images_generees/` : grilles d'images produites par le GAN à chaque époque
- `generator_mnist.pt` : poids du générateur du GAN

Ces fichiers sont ignorés par Git (voir `.gitignore`).
