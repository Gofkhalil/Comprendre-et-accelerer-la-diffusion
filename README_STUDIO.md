# FastDiffusion Studio

Application locale complète, en remplacement de l'interface Gradio initiale. Elle utilise **le même U-Net conditionnel** et **les mêmes algorithmes DDPM/DDIM** du projet 4. Les poids ne sont pas inclus dans l'archive (le notebook exécuté contient les résultats, pas les tenseurs du checkpoint).

## Démarrer sous Windows sans réentraîner

1. Extraire le ZIP, par exemple dans `D:\projects\FastDiffusion_Studio` (à côté de l'ancien projet).
2. Double-cliquer sur `DEMARRER.bat`. Le script crée automatiquement le dossier `venv` dans ce projet, installe PyTorch/torchvision CUDA 12.8 et les dépendances de l'application et des notebooks. Python 3.12 64 bits est recommandé (3.11 ou 3.13 également acceptés). La première installation nécessite Internet et plusieurs Go disponibles.
3. Ouvrir http://127.0.0.1:7860 si le navigateur ne s'ouvre pas. Si Gradio fonctionne déjà sur le port 7860, l'arrêter (Ctrl+C) avant de lancer le nouveau studio.
4. Le studio recherche le checkpoint dans les dossiers de résultats usuels, y compris l'ancien projet voisin. Si le modèle n'est pas détecté, cliquer « Importer le modèle » et choisir :
   - `D:\projects\FastDiffusion_AI\FastDiffusion_run\FastDiffusion_resultats.zip` (recommandé : contient aussi le CNN) ;
   - ou `D:\projects\FastDiffusion_AI\FastDiffusion_run\results\diffusion.pt`.
   Les fichiers sont conservés dans `studio_data/models/`. N'importer que des fichiers de confiance.
5. Choisir Basket, DDIM, 25 étapes, guidance 3, seed 42 et cliquer « Générer une image ».

### Commandes manuelles avec le venv local

```powershell
cd D:\projects\FastDiffusion_Studio
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\python.exe -m pip install -r requirements-studio.txt -r requirements.txt ipykernel
.\venv\Scripts\python.exe app.py
```

Le lanceur utilise CUDA 12.8 par défaut (RTX 50 compatible), vérifie le GPU et le calcul de test. Il est possible de préparer le venv sans lancer le serveur avec `DEMARRER.bat -InstallOnly`, ou de demander une installation CPU avec `DEMARRER.bat -CPU`. Le studio utilise CUDA lorsque disponible, sinon CPU (plus lent). Voir https://pytorch.org/get-started/previous-versions/ pour les distributions PyTorch. Pour les notebooks VS Code, sélectionner `venv\Scripts\python.exe` comme kernel.

## Fonctionnalités

- **Studio** : paramètres pilotables, génération réelle, états intermédiaires capturés pendant l'échantillonnage, PNG, animation GIF et ZIP avec métadonnées. Les images natives restent 28 × 28 ; l'affichage agrandi n'est pas de la super-résolution.
- **Comparaison** : DDPM (toutes les étapes de diffusion) vs DDIM (nombre réglable), même classe, seed et guidance. Temps live avec captures pour une seule image ; à distinguer du benchmark historique en lot de 16.
- **Galerie** : historique local persistant, export et aperçu des générations.
- **Benchmark** : les sept expériences mesurées dans le notebook exécuté fourni, graphiques et tableau. Les résultats sont historiques et ne sont pas recalculés automatiquement après import d'un autre checkpoint.
- **Modèle & données** : import ZIP/PT, détection du GPU, informations du checkpoint, architecture de référence, dataset.
- **CNN indépendant** : si classifier.pt est présent et compatible, une classe et une confiance du classifieur sont affichées (pas une garantie de qualité).

## Structure technique

```
app.py                 # lancement local FastAPI/Uvicorn
studio/server.py       # API, jobs, import sécurisé, historique
studio/engine.py       # chargement et utilisation réelle du modèle
studio/web/            # application HTML/CSS/JS, figures du notebook
src/core.py            # U-Net, DDPM/DDIM, CNN ; callback de progression ajouté
src/experiment.py      # entraînement et évaluation d'origine
notebooks/             # notebooks pédagogiques + exécution de référence
studio_data/           # créé au lancement : modèles et générations
```

Le serveur écoute uniquement 127.0.0.1, il n'est pas conçu pour être exposé en public sans authentification ni quotas. Un seul job est autorisé à la fois. Aucun appel à une API de génération. Les figures archivées sont clairement indiquées lorsque le modèle n'est pas chargé.

Pour entraîner de zéro (seulement si nécessaire), utiliser le notebook complet d'origine ou les notebooks numérotés, puis importer le nouveau checkpoint. Les métriques historiques restent celles de l'exécution fournie. Le rapport et la présentation précédents concernent les mêmes résultats de recherche ; remplacer les anciennes captures Gradio par le nouveau studio.

## Captures pour la soutenance

1. Studio après génération réelle DDIM 25, guidance 3, Basket, seed 42.
2. Comparaison DDPM vs DDIM 25, guidance 1, Basket, seed 42.
3. Benchmark (graphiques et table).
4. Galerie avec quelques générations.
5. Modèle & données (checkpoint chargé + GPU).

## Tests

`python -m unittest discover -s studio/tests -v` (dépendances de test : httpx). Les tests API utilisent un moteur de test isolé, jamais livré comme modèle de production. Le test numérique optionnel nécessite PyTorch installé et utilise un réseau aléatoire uniquement pour vérifier le trajet de calcul, pas la qualité des images.
