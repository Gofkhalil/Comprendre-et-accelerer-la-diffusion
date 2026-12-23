# FastDiffusion AI Studio

Génération conditionnelle d’images avec DDPM et DDIM.

![Interface de génération](assets/studio.png)

## Sommaire

- [Présentation](#présentation)
- [Architecture](#architecture)
- [Données et entraînement](#données-et-entraînement)
- [Génération et guidance](#génération-et-guidance)
- [Évaluation et résultats](#évaluation-et-résultats)
- [Application](#application)
- [Installation et utilisation](#installation-et-utilisation)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Limites et références](#limites-et-références)

## Présentation

FastDiffusion AI Studio est un laboratoire de génération conditionnelle d’images qui étudie le compromis entre vitesse, qualité statistique, respect de classe et diversité. Un U-Net compact est entraîné de zéro sur Fashion-MNIST, puis les mêmes poids sont utilisés avec DDPM et DDIM. Une application web locale permet de visualiser le débruitage et de comparer les configurations.

| Qualité statistique optimale | Accélération maximale | Respect de classe maximal |
| :---: | :---: | :---: |
| **2,93 FD** | **13,53×** | **99,8 %** |
| DDPM 200 | DDIM 10 | DDIM 25, guidance 3 |

## Architecture

```mermaid
flowchart TD
 A[Fashion-MNIST] --> B[Préparation et bruitage]
 B --> C[Entraînement U-Net]
 C --> D[Validation et poids EMA]
 D --> E[Checkpoint diffusion.pt]
 E --> F[Moteur DDPM / DDIM]
 G[Interface web] --> H[FastAPI]
 H --> F
 F --> I[Images et trajectoires]
 I --> J[CNN indépendant]
 I --> K[Galerie et exports]
 J --> L[Respect de classe et caractéristiques]
 L --> M[Benchmark : FD et diversité]
 F --> N[Temps et accélération]
```

## Données et entraînement

Fashion-MNIST : images en niveaux de gris de 28 × 28 pixels, normalisées entre −1 et 1.

| Classe | Train | Validation | Test |
|---|---:|---:|---:|
| T-shirt | 3 000 | 300 | 200 |
| Pantalon | 3 000 | 300 | 200 |
| Basket | 3 000 | 300 | 200 |
| Sac | 3 000 | 300 | 200 |
| Bottine | 3 000 | 300 | 200 |
| **Total** | **15 000** | **1 500** | **1 000** |

<p align="center"><img src="assets/dataset.png" width="650" alt="Exemples Fashion-MNIST" /></p>

### Diffusion directe

Le calendrier cosinus contrôle la quantité de bruit gaussien ajoutée à l’image. Le U-Net apprend à prédire ce bruit à partir de l’image bruitée, du timestep et de la classe.

![Diffusion directe](assets/forward-diffusion.png)

### Configuration du modèle

| Paramètre | Valeur |
|---|---|
| Architecture | U-Net conditionnel, 903 777 paramètres |
| Époques | 30 |
| Optimiseur | AdamW |
| Learning rate | 0,0003 |
| Batch size | 64 |
| EMA | 0,995 |
| Masquage de classe | 15 % |
| Précision | FP16 mixte |
| Fonction de perte | MSE sur le bruit |

La MSE de validation passe de 0,1685 à 0,0598. Les poids EMA sont sélectionnés sur la validation.

![Courbes d’apprentissage](assets/training-loss.png)

## Génération et guidance

- **DDPM** : débruitage progressif en 200 étapes, avec composante aléatoire.
- **DDIM** : transitions entre timesteps espacés ; dans cette implémentation, aucun bruit supplémentaire n’est ajouté pendant la génération.
- **Classifier-Free Guidance** : combinaison des prédictions conditionnelle et non conditionnelle du même U-Net.

`epsilon_guidé = epsilon_sans_classe + w × (epsilon_avec_classe − epsilon_sans_classe)`

Une guidance de 0 ignore la classe, 1 suit la condition normale, et 3 renforce son influence. Une guidance plus élevée peut réduire la diversité.

## Évaluation et résultats

Sept configurations, 500 images générées chacune (100 par classe), comparées à 500 images réelles. Le CNN indépendant atteint 98,1 % sur 1 000 images réelles et extrait des vecteurs de 64 dimensions.

- **Feature FD** : distance de Fréchet entre distributions de caractéristiques du CNN (différente du FID Inception standard).
- **Respect de classe** : proportion des images reconnues dans la classe demandée.
- **Diversité** : ratio des distances moyennes intra-classe générées/réelles ; cible proche de 1.
- **Temps et accélération** : médiane de trois essais après préchauffage, lots de 16, référence DDPM 200.

| Méthode | ms/image ↓ | Gain ↑ | FD ↓ | Classe ↑ | Diversité ≈ 1 |
|---|---:|---:|---:|---:|---:|
| DDPM 200 | 52,20 | 1,00× | **2,93** | 96,4 % | **0,924** |
| DDIM 200 | 47,02 | 1,11× | 10,73 | 92,0 % | 1,127 |
| DDIM 100 | 27,21 | 1,92× | 11,26 | 92,8 % | 1,123 |
| DDIM 50 | 16,54 | 3,16× | 12,35 | 92,0 % | 1,120 |
| DDIM 25 | 6,95 | 7,51× | 14,35 | 91,2 % | 1,136 |
| DDIM 10 | **3,86** | **13,53×** | 26,75 | 87,2 % | 1,183 |
| DDIM 25 G3 | 8,72 | 5,99× | 13,37 | **99,8 %** | 0,748 |

Mesures sur NVIDIA RTX 5070 Ti Laptop. Guidance 1 sauf G3. Les temps en lot ne représentent pas la latence d’une image isolée dans le studio.

![Exemples générés par les sept configurations](assets/generated-samples.png)

## Application

### Studio de génération

Choix de la classe, de la graine, de la guidance et du nombre d’étapes. Visualisation de la trajectoire et prédiction de classe après génération.


### Comparaison DDPM / DDIM

![Comparaison](assets/comparison.png)

### Benchmark

![Benchmark](assets/benchmark.png)

### Galerie et exports

Historique des créations et export PNG, GIF ou ZIP.

![Galerie](assets/gallery.png)

### Modèle et GPU

![Gestion du modèle](assets/model.png)

## Installation et utilisation

Prérequis : Windows, Python, PyTorch compatible avec le GPU CUDA pour l’accélération, et checkpoint compatible `diffusion.pt`.

Depuis le dossier de l’application, lancer le script Windows fourni :

```bat
DEMARRER.bat
```

Ouvrir l’adresse locale indiquée par le serveur. Charger le checkpoint ou une archive de résultats compatible depuis le studio, puis choisir les paramètres de génération.

Pour reproduire l’entraînement, ouvrir le notebook du projet, activer un environnement GPU et exécuter les cellules dans l’ordre : préparation des données, entraînement, évaluation et export des résultats. La compatibilité Colab/Kaggle reste à confirmer par une exécution effective.

## Organisation du dépôt

Structure proposée du dépôt :

```text
FastDiffusion-AI/
├── README.md
├── assets/       # Images du README
├── notebooks/    # Entraînement et évaluation
├── src/          # Code réutilisable
├── configs/      # Paramètres des expériences
├── data/         # Scripts et documentation des données
├── results/      # Métriques et figures
├── demo/         # Studio et vidéo
├── report/       # Rapport final
└── docs/         # Licences, fiche modèle et éthique
```

Les données lourdes et checkpoints volumineux doivent être distribués séparément plutôt que versionnés directement dans Git.

## Limites et références

L’étude porte sur cinq classes, des images 28 × 28 et un seul entraînement complet. Les métriques dépendent du CNN et la mémorisation n’a pas été testée. Les perspectives incluent plusieurs graines d’entraînement, des images plus complexes et des mesures répétées de latence interactive. Les images générées doivent être identifiées comme synthétiques.

- Ho et al. (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
- Song et al. (2020), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
- Ho et Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- Xiao et al. (2017), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).

