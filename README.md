# PAO Poids Plume - Classification d'Oiseaux par Vidéo

## Résumé : Utilisation rapide

Pour faire une prédiction sur une vidéo d'oiseau avec notre modèle pré-entraîné, suivez ces étapes :

1. **Installation des dépendances**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prédiction sur une vidéo**
   ```bash
   cd modèle_pytorch
   python pred.py --video /chemin/vers/video.mp4 --model chemin/vers/modele.pth --config ./config/config.yaml
   ```

Le modèle identifiera l'espèce d'oiseau présente dans la vidéo et affichera les résultats avec le niveau de confiance.

---

## Traitement des données

### Génération de splits avec liens symboliques

Le script `scripts/generate_symlink_splits.py` permet de générer des splits train/validation/test à partir d'un fichier d'annotations TSV. Au lieu de copier les fichiers, ce script crée des liens symboliques pour économiser de l'espace disque et organise les données par espèce d'oiseau.

#### Utilisation de base

```bash
python scripts/generate_symlink_splits.py --annotations-file chemin/vers/annotations.tsv --videos-directory /chemin/vers/videos
```

Par défaut, le script :
- Charge les annotations depuis le fichier TSV spécifié
- Filtre les espèces selon le nombre minimum de vidéos requis
- Divise les données par année (test: 2022, validation: 2021, entrainement: autres années) ou de manière stratifiée
- Crée les liens symboliques dans un dossier `./bird_dataset` organisés par split et par espèce
- Peut générer un rapport d'analyse détaillé avec des visualisations et statistiques

#### Options principales

- `--annotations-file PATH` : Chemin vers le fichier d'annotations TSV (requis)
- `--videos-directory PATH` : Répertoire contenant les vidéos MP4 (requis)
- `--output-directory PATH` : Répertoire de sortie pour les liens symboliques (défaut: "./bird_dataset")
- `--add-date` : Ajouter la date du jour au nom du répertoire de sortie
- `--max-species-count N` : Nombre maximum d'espèces à inclure (défaut: 100)
- `--min-species-count N` : Nombre minimum d'espèces à inclure (défaut: 10)
- `--min-videos-per-species N` : Nombre minimum de vidéos requis par espèce (défaut: 500)
- `--max-train-samples-per-species N` : Nombre maximum de vidéos par espèce pour l'entraînement (0=pas de limite)
- `--max-train-samples-total N` : Nombre maximum total d'échantillons dans l'ensemble d'entraînement (0=pas de limite)
- `--test-year YEAR` : Année spécifique à utiliser pour l'ensemble de test (défaut: 2022)
- `--validation-year YEAR` : Année spécifique à utiliser pour l'ensemble de validation (défaut: 2021)
- `--stratified` : Utiliser une division stratifiée au lieu de la division par année
- `--train-split N` : Pourcentage de l'ensemble d'entraînement en mode stratifié (défaut: 0.7)
- `--val-split N` : Pourcentage de l'ensemble de validation en mode stratifié (défaut: 0.15)
- `--test-split N` : Pourcentage de l'ensemble de test en mode stratifié (défaut: 0.15)
- `--config-file PATH` : Chemin vers le fichier de configuration (défaut: "./modèle_pytorch/config/config.yaml")
- `--skip-data-prep` : Ignorer l'étape de préparation des données et mettre uniquement à jour la configuration
- `--generate-report` : Générer un rapport d'analyse détaillé du dataset avec statistiques et visualisations
- `--report-dir PATH` : Répertoire pour sauvegarder le rapport (par défaut dans un sous-dossier 'rapport')

#### Scripts utilitaires

Deux scripts shell sont fournis pour une utilisation simplifiée :

1. **generate_dataset.sh** : Génère un dataset avec division par année
   ```bash
   ./scripts/generate_dataset.sh
   ```

2. **generate_stratified_dataset.sh** : Génère un dataset avec division stratifiée
   ```bash
   ./scripts/generate_stratified_dataset.sh
   ```

Ces scripts configurent automatiquement tous les paramètres nécessaires et exécutent le processus en arrière-plan avec `nohup`.

#### Exemple d'utilisation avancée

```bash
python scripts/generate_symlink_splits.py \
  --annotations-file /chemin/vers/annotations.tsv \
  --videos-directory /media/dd4to/videos/data \
  --output-directory ./bird_dataset_30sp \
  --add-date \
  --max-species-count 30 \
  --min-videos-per-species 300 \
  --max-train-samples-per-species 500 \
  --stratified \
  --train-split 0.7 \
  --val-split 0.15 \
  --test-split 0.15 \
  --generate-report \
  --config-file ./modèle_pytorch/config/config.yaml
```

Cette commande va :
1. Charger les annotations depuis le fichier TSV
2. Sélectionner jusqu'à 30 espèces d'oiseaux ayant au moins 300 vidéos chacune
3. Limiter à 500 vidéos maximum par espèce dans l'ensemble d'entraînement
4. Diviser les données de manière stratifiée (70% train, 15% validation, 15% test)
5. Créer des liens symboliques dans un dossier daté `./bird_dataset_30sp_YYYY-MM-DD`
6. Mettre à jour le fichier de configuration avec ces paramètres
7. Générer un rapport d'analyse détaillé avec des statistiques et visualisations

#### Rapport d'analyse du dataset

Le rapport généré inclut :

- Statistiques globales (nombre d'échantillons, nombre d'espèces)
- Distribution détaillée par espèce et par split (train/val/test)
- Graphiques de visualisation :
  - Distribution des échantillons par espèce
  - Proportions relatives des espèces
  - Comparaison de la taille des différents splits
  - Distribution temporelle des espèces (si disponible)
  - Exemples d'images extraites des vidéos
- Analyse et recommandations pour l'entraînement

Le rapport HTML peut être consulté dans un navigateur web et contient des informations précieuses pour comprendre les caractéristiques du dataset généré.

#### Structure du dataset généré

Le résultat sera une structure de dossiers organisée par split et par espèce :
```
bird_dataset/
├── train/
│   ├── Espèce1/
│   │   ├── mangeoire1_2019_01_01_video1.mp4 -> /chemin/vers/videos/mangeoire1/2019/01/01/xxhxxmxxs.mp4
│   │   └── ...
│   ├── Espèce2/
│   └── ...
├── val/
│   ├── Espèce1/
│   └── ...
├── test/
│   ├── Espèce1/
│   └── ...
├── species_mapping.txt
└── rapport/
    ├── rapport_dataset.html
    ├── distribution_par_espece.png
    ├── proportions_especes.png
    ├── comparaison_splits.png
    ├── distribution_temporelle.png
    └── exemples_especes.png
```

Le fichier `species_mapping.txt` contient la correspondance entre les indices de classe et les noms d'espèces.

## Modèle PyTorch de Classification Vidéo

Le projet implémente un modèle de réseau de neurones 3D CNN pour la classification de vidéos d'oiseaux. Le modèle est développé avec PyTorch et permet de classifier des vidéos d'oiseaux parmi différentes espèces.

### Architecture du modèle

Le modèle `VideoClassifier` est basé sur une architecture 3D CNN avec des caractéristiques spécifiques :

- **Convolutions 2Plus1D** : Décompose les convolutions 3D en convolutions spatiales (2D) suivies de convolutions temporelles (1D) pour une meilleure efficacité.
- **Blocs résiduels** : Utilise des connexions résiduelles pour favoriser l'apprentissage de réseaux profonds.
- **Redimensionnement progressif** : Réduit progressivement les dimensions spatiales à travers le réseau.

```
VideoClassifier
├── Convolution initiale (Conv2Plus1D)
├── Bloc résiduel 1 (16 canaux)
├── Bloc résiduel 2 (32 canaux)
├── Bloc résiduel 3 (64 canaux)
├── Bloc résiduel 4 (128 canaux)
└── Classification (Pooling + Linear)
```

### Configuration et entraînement

La configuration du modèle est définie dans `config/config.yaml` :

```yaml
data:
  dataset_path: ../notebooks_de_tests/Bird_dataset_subset
  n_frames: 10                 # Nombre de frames extraites par vidéo
  frame_height: 224            # Hauteur des frames
  frame_width: 224             # Largeur des frames
  batch_size: 8                # Taille du batch

model:
  num_classes: 10              # Nombre d'espèces d'oiseaux
  height: 224                  # Hauteur des images en entrée
  width: 224                   # Largeur des images en entrée
  input_frames: 10             # Nombre de frames en entrée

training:
  epochs: 75                   # Nombre maximal d'époques
  learning_rate: 1e-4          # Taux d'apprentissage
  weight_decay: 1e-5           # Régularisation L2
  patience: 15                 # Patience pour early stopping
  optimizer: "adam"            # Optimiseur (adam, sgd)
```

Pour lancer l'entraînement :

```bash
cd modèle_pytorch
python train.py --config ./config/config.yaml
```

### Évaluation du modèle

Pour évaluer un modèle entraîné sur l'ensemble de test :

```bash
python eval.py --config ./config/config.yaml --model ./logs/[NOM_RUN]/best_model.pth
```

Cette commande génère des métriques d'évaluation, une matrice de confusion et un rapport de classification détaillé.

### Comparaison de plusieurs modèles

Pour comparer les performances de plusieurs modèles et identifier celui qui généralise le mieux sur les données de test :

```bash
python compare_models.py --models chemin/vers/dossier/modeles --dataset chemin/vers/dataset --config ./config/config.yaml --output ./logs/rapport_comparaison [--fast]
```

Cette commande :
1. Évalue tous les modèles (fichiers .pth/.pt) présents dans le dossier spécifié
2. Calcule les métriques principales (accuracy, F1-score, précision, rappel) pour chaque modèle
3. Génère des visualisations comparatives (matrices de confusion, graphiques de performances)
4. Produit un rapport HTML complet classant les modèles du meilleur au moins performant

Options disponibles :
- `--models PATH` : Chemin vers le dossier contenant les modèles à comparer (requis)
- `--dataset PATH` : Chemin vers le dataset principal contenant les sous-dossiers 'train', 'val' et 'test' (si non spécifié, utilise le chemin du dataset dans la config)
- `--config PATH` : Chemin vers le fichier de configuration (défaut: ./config/config.yaml)
- `--output PATH` : Dossier où sauvegarder le rapport et les visualisations (défaut: ./logs/model_comparison)
- `--fast` : Mode rapide qui n'utilise que 10% des données de test, sélectionnées aléatoirement

Le rapport HTML généré contient :
- Un tableau de classement des modèles basé sur le F1-score pondéré
- Des graphiques comparatifs des métriques globales et par classe
- Les matrices de confusion pour chaque modèle
- Des métriques détaillées par classe pour chaque modèle

Le script vérifie automatiquement :
- L'existence du dataset spécifié
- La présence d'un répertoire 'test' dans le dataset
- La présence de modèles à évaluer dans le dossier spécifié

Exemple d'utilisation :
```bash
# Évaluation complète avec le dataset par défaut
python compare_models.py --models ./modèles_a_evaluer --output ./logs/rapport_comparaison

# Évaluation rapide avec un dataset spécifique 
# Note: indiquer le chemin du dossier principal qui contient le sous-dossier 'test'
python compare_models.py --models ./modèles_a_evaluer --dataset ./stratified_bird_dataset_2025-05-04 --fast
```

### Inférence sur des vidéos avec pred.py

Pour utiliser un modèle entraîné afin de prédire l'espèce d'oiseau dans une vidéo, le script `pred.py` offre une interface simple et efficace :

```bash
python pred.py --video /chemin/vers/video.mp4 --model /chemin/vers/modele.pth --config ./config/config.yaml
```

#### Fonctionnalités principales

- **Prédiction précise** : Garantit l'utilisation du même ordre de classes que celui utilisé lors de l'entraînement
- **Visualisation interactive** : Affiche les frames extraites et un graphique des top-5 prédictions
- **Sauvegarde des résultats** : Option pour sauvegarder les visualisations et résultats détaillés

#### Options disponibles

- `--video PATH` : Chemin vers la vidéo à analyser (requis)
- `--model PATH` : Chemin vers le modèle pré-entraîné (requis)
- `--config PATH` : Chemin vers le fichier de configuration (défaut: ./config/config.yaml)
- `--dataset PATH` : Chemin vers le dataset pour obtenir les noms des classes (facultatif, utilise le chemin dans la config par défaut)
- `--output PATH` : Chemin où sauvegarder la visualisation et les résultats textuels (facultatif)
- `--no-display` : Option pour ne pas afficher la visualisation (utile en mode script)

#### Exemple d'utilisation

```bash
# Prédiction simple avec affichage
python pred.py --video /videos/carduelis_2020_02_20_10h38m33s.mp4 --model ../modèles_a_evaluer/best_model_epoch32_loss0.2435.pth

# Prédiction avec sauvegarde des résultats
python pred.py --video /videos/upupa_2022_03_24_15h04m45s.mp4 --model ../modèles_a_evaluer/best_model_epoch32_loss0.2435.pth --dataset ../stratified_bird_dataset_2025-05-04 --output ./inference_results/upupa_prediction
```

#### Sorties générées

Le script `pred.py` génère deux types de sortie quand l'option `--output` est utilisée :

1. **Visualisation graphique** (.png) : Montre les frames extraites et un graphique des top-5 prédictions
2. **Rapport textuel** (.txt) : Contient la prédiction principale, le niveau de confiance et les top-5 prédictions avec leurs scores

### Résultats des entraînements

Les résultats des différents entraînements sont disponibles dans le dossier `logs/`. Chaque entraînement génère un dossier nommé selon le format `[ARCHITECTURE]_lr[LR]_bs[BATCH]_[OPTIM]_ep[EPOCHS]_[DATE]` contenant :

- Checkpoints du modèle (`best_model.pth`)
- Courbes d'apprentissage
- Matrices de confusion
- Logs TensorBoard
- Résumé des performances (`training_summary.json`)

Les meilleurs modèles atteignent une précision de validation d'environ 32.4% sur l'ensemble de validation.
