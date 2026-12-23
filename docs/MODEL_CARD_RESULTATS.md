# FastDiffusion — fiche de l'expérience de référence
- U-Net conditionnel : 903 777 paramètres, calendrier cosinus, 200 étapes, 30 époques, EMA 0,995, 15 % dropout de condition. Fashion-MNIST : 15 000 train, 1 500 validation, 1 000 test, 5 classes.
- Exécution fournie : RTX 5070 Ti Laptop, PyTorch 2.11.0+cu128, CUDA 12.8. Validation MSE finale 0,0598 ; CNN 98,1 % sur le test réel.
- DDPM 200 guidance 1 : Feature FD 2,93, accuracy 96,4 %, diversité 0,924.
- DDIM 10 guidance 1 : accélération max ×13,53, Feature FD 26,75, accuracy 87,2 %.
- DDIM 25 guidance 3 : accélération ×5,99, accuracy 99,8 %, Feature FD 13,37, diversité 0,748.
- Mesures de vitesse historiques : lot de 16, médiane de 3 essais, CUDA synchronisé. Les mesures de l'application interactive incluent les captures d'états et portent sur une image.
- VRAM réservée par l'allocateur PyTorch : 278 Mio lors de l'entraînement ; ne couvre pas la mémoire totale du GPU.
- Limites : faible résolution, cinq classes, une exécution locale de référence (une seconde exécution T4 est documentée dans results/colab_t4), scores dépendants du CNN, absence de test de mémorisation. Ne pas considérer la confiance du CNN comme une mesure exhaustive de réalisme. Indiquer l'origine synthétique des images.
- Les poids de l'expérience ne sont pas contenus dans le notebook exécuté : importer les fichiers originaux de l'utilisateur. Les données sont distribuées par Fashion-MNIST (MIT). Les licences du code de l'équipe restent à définir avant publication.
