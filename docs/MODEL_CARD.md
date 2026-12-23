# Fiche du modèle

## Usage
Prototype pédagogique de diffusion d'images 28 × 28 en niveaux de gris, conditionné sur cinq catégories. U-Net compact, 903 777 paramètres, calendrier cosinus, 200 pas d'entraînement, EMA 0,995 et dropout de condition 0,15. DDPM et DDIM déterministe réutilisent les mêmes poids. CNN indépendant pour l'évaluation.

## Données
Fashion-MNIST (MIT), voir [DATA_CARD](../data/DATA_CARD.md). Les sous-ensembles train, validation et test sont distincts. CNN entraîné sur données réelles.

## Évaluation
Protocole et valeurs dans le README et les dossiers results/local_rtx5070ti et results/colab_t4. Modèles de référence évalués séparément sur chaque GPU. Limite de l'allocateur à 11 Gio, pic mesuré PyTorch de 278 Mio (RTX) et 270 Mio (Colab). Le contexte CUDA est exclu.

## Limites et réflexion éthique
La résolution basse et les cinq classes restreignent l'usage. La distance de Fréchet dans l'espace du CNN est un indicateur de proximité statistique, et non une mesure exhaustive du réalisme. Le taux de respect de classe dépend du classifieur. Aucune étude exhaustive de mémorisation ni des biais n'a été réalisée. Les données générées doivent être identifiées comme synthétiques. Ne pas utiliser ce prototype pour des décisions sensibles ni pour simuler des photos authentiques. Les images ne représentent pas des personnes identifiables.

## Licences
Dataset : Fashion-MNIST sous licence MIT, https://github.com/zalandoresearch/fashion-mnist.
Code et checkpoints du groupe : la licence de redistribution reste à décider par les auteurs avant une publication publique. Pour le rendu académique, un dépôt privé partagé avec l'enseignant reste possible. Les bibliothèques tierces conservent leurs licences respectives.
