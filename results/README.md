# Résultats et provenance

- Les fichiers à la racine conservent le benchmark historique RTX 5070 Ti utilisé dans les visuels et le rapport.
- `local_rtx5070ti/` : export complet des mesures de l'exécution locale, issu du dossier FastDiffusion_run/results.
- `colab_t4/` : export complet des mesures Colab sur Tesla T4, issu de FastDiffusion_resultats.zip.
- Chaque dossier contient les CSV bruts, les informations d'environnement et les images. Le fichier intermédiaire benchmark_partial.csv n'est pas nécessaire, car le benchmark final contient les sept configurations.
- Le notebook 07 sauvegardé inclut 30 époques et le début des résultats du benchmark. Le ZIP téléchargé ensuite contient les sept expériences et les poids. Les sorties manquantes n'ont pas été inventées.
- Aucun des benchmarks n'a été recalculé lors de la préparation du dépôt. La VRAM réservée mesurée ne couvre pas le contexte CUDA.

Télécharger séparément les archives de poids associées depuis la Release du dépôt lorsqu'elle aura été publiée.
