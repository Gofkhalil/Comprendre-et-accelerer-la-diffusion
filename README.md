# FastDiffusion AI Studio

Projet 4 — Comprendre et accélérer la diffusion | EMSI · 5IASDR G4

Rafik Mohamed Khalil · Ilias Farah · Taha Akajjaj

Un U-Net conditionnel compact (903 777 paramètres), entraîné sur cinq classes de Fashion-MNIST. Le studio permet de générer une image, de visualiser le débruitage, de comparer DDPM et DDIM à bruit initial commun, et d'étudier l'effet de la guidance.

## Démarrer l'application

1. Installer Python 3.12 64 bits (3.11 ou 3.13 également pris en charge) sous Windows.
2. Exécuter `DEMARRER.bat` : le lanceur crée le venv local et installe les dépendances. Option CPU : `DEMARRER.bat -CPU`.
3. Ouvrir http://127.0.0.1:7860.
4. Dans **Modèle & données**, importer l'archive de poids de référence locale `FastDiffusion_resultats_local_RTX5070Ti.zip`, ou celle de Colab `FastDiffusion_resultats_colab_T4.zip`. Les deux archives sont à récupérer dans les assets de la Release du dépôt (à publier par l'équipe avec ces noms). Ne charger que des poids de confiance.
5. Choisir Basket, DDIM 25, guidance 3, seed 42, puis générer.

Le graphique Benchmark intégré au Studio affiche les résultats historiques de la RTX 5070 Ti. Les mesures en direct dépendent du checkpoint et du GPU réellement chargés. Voir [README_STUDIO.md](README_STUDIO.md).

## Résultats mesurés

| Mesure | RTX 5070 Ti Laptop | Colab Tesla T4 |
|---|---:|---:|
| MSE validation, époque 30 | 0,0598 | 0,0603 |
| CNN, accuracy sur test réel | 98,1 % | 98,1 % |
| DDPM 200, ms/image | 52,20 | 47,35 |
| DDIM 10, ms/image | 3,86 | 3,38 |
| Accélération DDIM 10 | ×13,53 | ×14,01 |
| Meilleure Feature FD (DDPM 200) | 2,93 | 2,77 |
| Respect de classe (DDIM 25/g3) | 99,8 % | 99,6 % |
| Pic mémoire réservée PyTorch, entraînement | 278 Mio | 270 Mio |

Les temps correspondent à un lot de 16, après préchauffage et synchronisation CUDA, médiane de trois essais. La Feature FD se calcule dans l'espace du CNN indépendant. À faible nombre de pas, la vitesse augmente tandis que la qualité statistique peut diminuer. Une guidance plus forte peut réduire la diversité. La mémoire réservée par PyTorch ne représente pas toute la VRAM utilisée.

## Reproduire les expériences

- **Option A** : ouvrir `FastDiffusion_Projet4_Complet.ipynb` dans Jupyter ou Colab, activer un GPU, exécuter les cellules dans l'ordre. Le notebook autonome écrit les sources et télécharge Fashion-MNIST. Le calcul de référence utilise 15 000 images train, 1 500 validation, 1 000 test, 200 pas de diffusion, 30 époques U-Net et 8 époques CNN. L'allocateur CUDA est plafonné à 11 Gio lorsqu'un GPU plus grand est disponible. L'exécution Colab fournie utilise un T4 de 14,563 Gio, avec un pic réservé PyTorch de 270 Mio.
- **Option B** : exécuter les notebooks 01 à 05 dans le même environnement, dans l'ordre. Les résultats d'une nouvelle exécution peuvent remplacer les fichiers de travail à la racine `results/`. Les deux dossiers de référence doivent être conservés séparément.
- Notebooks 06 et 07 : copies originales des exécutions sauvegardées. Le notebook 07 a été enregistré pendant l'évaluation, alors que le ZIP Colab exporté ensuite contient les sept lignes de benchmark final et les checkpoints. Les résultats complets sont disponibles dans `results/colab_t4/`.

## Organisation

- `notebooks/` : préparation, baseline, entraînement, benchmark, démo et preuves d'exécution.
- `src/` : modèle et fonctions expérimentales. `configs/` : hyperparamètres.
- `data/` : fiche et script de téléchargement du dataset.
- `results/local_rtx5070ti/` et `results/colab_t4/` : résultats complets, figures, environnement et paramètres.
- `studio/` : API, moteur d'inférence, interface web et tests.
- `demo/` : démo alternative Gradio et scénario vidéo (vidéo à ajouter).
- `docs/` : fiche modèle et éthique. `report/` : rapport PDF et source LaTeX. `presentation/` : présentation HTML, compléter avec l'export PowerPoint.

Voir [docs/MODEL_CARD.md](docs/MODEL_CARD.md) pour les limites et la provenance des résultats. Les données brutes et les checkpoints restent hors de Git.

## Tests

Après installation, `python -m unittest discover -s studio/tests -v` exécute les tests API et les contrôles numériques si PyTorch est disponible. La génération réelle nécessite les checkpoints ci-dessus.
