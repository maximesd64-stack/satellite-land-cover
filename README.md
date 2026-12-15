# satellite-land-cover — Reconnaître l'occupation du sol sur des images satellites

![CI](https://github.com/maximesd64-stack/satellite-land-cover/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Ce projet de **vision par ordinateur** classe des images satellites Sentinel-2 en 10 types d'occupation du sol : forêt, autoroute, zone industrielle, rivière, cultures… Le modèle est un **ResNet18 pré-entraîné sur ImageNet, adapté par fine-tuning** (*transfer learning*). Il atteint **97,4 % de précision** sur 5 400 images de test jamais vues, après **10 minutes d'entraînement sur un processeur**, sans GPU.

Chaque prédiction est accompagnée d'une carte **Grad-CAM** qui montre les zones de l'image qui ont compté, et une **démo web** permet d'essayer le modèle.

![Prédictions et cartes Grad-CAM sur des images de test](docs/gradcam.png)

## Données

[EuroSAT](https://github.com/phelber/EuroSAT) contient 27 000 images RGB de 64 × 64 pixels, prises par le satellite Sentinel-2 au-dessus de l'Europe. Elles sont réparties en 10 classes d'environ 2 000 à 3 000 images.

Le découpage est **stratifié** (chaque classe garde ses proportions) et reproductible : 70 % pour l'entraînement, 10 % pour la validation et 20 % pour le test.

## Méthode

| Étape | Choix | Pourquoi |
|---|---|---|
| Modèle | ResNet18 pré-entraîné, nouvelle couche finale à 10 classes | Les filtres appris sur ImageNet (bords, textures) servent aussi pour les images satellites : on converge vite avec peu de calcul. |
| Augmentation | Retournements, rotations de 90°, légère variation de luminosité | Vu du ciel, un champ tourné de 90° reste un champ. Le modèle apprend cette invariance. |
| Optimisation | AdamW, taux d'apprentissage *one-cycle*, 3 époques | Une convergence rapide et stable avec un petit budget de calcul. |
| Régularisation | *Label smoothing* (0,1), *weight decay* | Le modèle évite d'être trop sûr de lui. Ses probabilités tournent donc autour de 90 % plutôt que de 100 %. |
| Sélection | Meilleure époque sur la validation | Le jeu de test ne sert qu'une fois, à la fin. |

## Résultats

| Époque | Précision validation |
|---|---|
| 1 | 88,9 % |
| 2 | 96,3 % |
| 3 | **97,4 %** |

**Sur le jeu de test (5 400 images) : 97,4 % de précision.** Le F1 va de 0,955 (pâturage) à 0,994 (mer ou lac).

![Matrice de confusion](docs/confusion_matrix.png)

Les erreurs les plus fréquentes sont **cohérentes avec ce qu'on voit** :

| Erreur | Nombre | Explication probable |
|---|---|---|
| Rivière → Autoroute | 13 | Deux bandes longues et fines qui traversent l'image |
| Cultures permanentes → Végétation herbacée | 13 | Textures végétales proches à 10 m par pixel |
| Pâturage → Végétation herbacée | 10 | Même difficulté : de l'herbe vue de haut |
| Cultures annuelles → Cultures permanentes | 10 | Parcelles agricoles dans les deux cas |
| Zone industrielle → Zone résidentielle | 8 | Bâti dense dans les deux cas |

## Grad-CAM : à quoi le modèle fait attention

Grad-CAM calcule le gradient du score de la classe prédite par rapport aux cartes de caractéristiques de la dernière couche de convolution. Il les pondère, et en tire une carte de chaleur : rouge = zone importante.

**Une limite, à connaître :** avec des images de 64 × 64 pixels, la dernière couche de ResNet18 ne fait que 2 × 2 cases. La carte est donc très grossière. Sur l'exemple d'autoroute, elle pointe la zone en bas à droite plutôt que la route elle-même. Pour des explications plus fines, il faudrait agrandir les images en entrée ou utiliser une couche plus tôt dans le réseau. Cette limite est une bonne raison de ne pas prendre une carte Grad-CAM pour une preuve.

## Démo web

![Démo web](docs/demo.jpg)

```bash
landcover serve        # http://127.0.0.1:8000
```

Dépose une image : la page affiche les 3 classes les plus probables et la carte Grad-CAM. L'API refuse les fichiers de plus de 5 Mo, les fichiers qui ne sont pas des images et les « bombes de décompression ». Des images d'exemple, tirées de la partie test, sont dans [`examples/`](examples/).

## Installation

```bash
git clone https://github.com/maximesd64-stack/satellite-land-cover.git
cd satellite-land-cover
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # version CPU, plus légère
pip install -e ".[dev]"
```

Pour utiliser le modèle entraîné (45 Mo), télécharge-le depuis la [release v1.0](https://github.com/maximesd64-stack/satellite-land-cover/releases/tag/v1.0) et place-le dans `models/` :

```bash
mkdir models
curl -L -o models/landcover_resnet18.pt https://github.com/maximesd64-stack/satellite-land-cover/releases/download/v1.0/landcover_resnet18.pt
landcover predict examples/Highway.jpg --gradcam cam.png
```

Ou ré-entraîne-le toi-même (EuroSAT est téléchargé automatiquement, 90 Mo) :

```bash
landcover train --epochs 3      # environ 10 minutes sur un processeur récent
```

## Tests

```bash
pytest     # 10 tests, sans téléchargement : modèle non pré-entraîné et fausses images
```

Les tests couvrent le découpage stratifié, la boucle d'entraînement (elle garde bien la meilleure époque), les métriques, la matrice de confusion, Grad-CAM, la sauvegarde et le rechargement du modèle (`weights_only=True`, aucun code exécuté au chargement), et l'API de la démo.

## Pistes

- Utiliser les 13 bandes spectrales de Sentinel-2 (proche infrarouge, etc.) au lieu des 3 bandes RGB : la végétation se distingue bien mieux dans l'infrarouge.
- Agrandir les images en entrée pour des cartes Grad-CAM plus fines.
- Exporter le modèle en ONNX pour une démo plus légère, sans PyTorch.

## Licence et données

Code sous licence MIT. EuroSAT : Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification* (2019), publié sous licence MIT. Images Copernicus Sentinel-2.
