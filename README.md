# Reconnaissance temps réel de gestes de la main

Projet de vision par ordinateur et d'apprentissage automatique classique.
La webcam fournit une région d'intérêt (ROI) centrée; la main est isolée par soustraction
du fond puis transformée en silhouette normalisée de 64 x 64 pixels. Les images sont ensuite
classées avec des pixels bruts ou des descripteurs HOG à l'aide de k-NN ou d'une SVM.

Ce projet n'utilise ni MediaPipe, ni YOLO, ni détecteur pré-entraîné, ni réseau de neurones.

```text
webcam -> ROI 300 x 300 -> niveaux de gris -> flou gaussien
       -> soustraction du fond -> seuillage -> ouverture/fermeture
       -> plus grand contour -> silhouette normalisée 64 x 64
       -> pixels bruts ou HOG -> k-NN / SVM -> geste -> commande
```

## Gestes disponibles

| Geste | Commande |
|---|---|
| `fist` | Mettre en pause |
| `one_finger` | Sélectionner |
| `two_fingers` | Slide suivant |
| `open_hand` | Lecture automatique |
| `thumbs_up` | Valider |

Si aucune main valide n'est détectée dans la ROI, l'état est `no hand`.

## Installation

Python 3 et une webcam sont requis. Depuis la racine du projet:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Sur Windows, activez l'environnement virtuel avec
`.venv\Scripts\activate`.

## Structure du projet

```text
.
├── preprocessing.py     # ROI, fond, segmentation, contour et normalisation
├── features.py          # Pixels bruts, HOG et chargement du dataset
├── collect_data.py      # Capture interactive des silhouettes
├── check_dataset.py     # Comptages, avertissements et feuilles de contact
├── train.py             # Entraînement des modèles M1-M4
├── evaluate.py          # Évaluation, temps d'inférence et figures
├── app.py               # Application webcam et slideshow
├── dataset/             # Silhouettes organisées par participant
├── models/              # Modèles M1-M4 et modèle final
└── report/figures/      # Résultats, matrices et visualisations
```

## Description des modules

| Fichier | Rôle |
|---|---|
| `preprocessing.py` | Capture de la ROI, modèle du fond, seuillage, morphologie, plus grand contour et silhouette 64 x 64. |
| `features.py` | Extraction des pixels bruts (4096 valeurs) et des HOG (1764 valeurs), chargement du dataset. |
| `collect_data.py` | Enregistrement des silhouettes dans `dataset/participant_XX/<geste>/`. |
| `check_dataset.py` | Comptage par participant/geste et génération des feuilles de contact. |
| `train.py` | Entraîne M1-M4 et sélectionne ou conserve le modèle final. |
| `evaluate.py` | Calcule les métriques, les temps d'inférence et les matrices de confusion. |
| `app.py` | Reconnaissance en temps réel avec stabilisation et slideshow de démonstration. |

## Protocole expérimental

- Participants 01 et 02 : données d'entraînement.
- Participant 03 : données de test conservées comme ensemble jamais utilisé pour la sélection.
- Chaque image est une silhouette 64 x 64 normalisée.
- k-NN : `n_neighbors=5`.
- SVM : noyau RBF, `C=10`, `gamma='scale'`.
- HOG : 9 orientations, cellules de 8 x 8, blocs de 2 x 2, normalisation `L2-Hys`.
- Dimensions : 4096 descripteurs pour les pixels, 1764 pour les HOG.
- Mode fixe : M4 est choisi à l'avance.
- Mode recherche : `--tune` choisit le modèle par validation leave-one-session-out sur les participants 01 et 02.

## Modèles évalués

Les quatre modèles sont évalués sur le participant 03, entièrement tenu à l'écart de l'entraînement.

| Modèle | Descripteur | Classificateur | Accuracy | Précision macro | Rappel macro | F1 macro | Temps ms/image |
|---|---|---|---:|---:|---:|---:|---:|
| M1 | pixels | k-NN | 0.8533 | 0.8789 | 0.8487 | 0.8459 | 4.180 |
| M2 | pixels | SVM | 0.9498 | 0.9572 | 0.9482 | 0.9486 | 1.460 |
| M3 | HOG | k-NN | 0.9537 | 0.9552 | 0.9534 | 0.9539 | 3.040 |
| M4 | HOG | SVM | 0.9768 | 0.9800 | 0.9764 | 0.9771 | 1.459 |

M4 est le meilleur modèle : **97,68 % d'accuracy**, **97,71 % de F1 macro** et
**1,459 ms/image**. Il est enregistré dans `models/final_model.joblib`.

Le tableau détaillé est disponible dans [report/figures/results.md](report/figures/results.md).

## Utilisation

### 1. Régler et figer la segmentation

```bash
python preprocessing.py
```

- `b` : capturer le fond lorsqu'il n'y a aucune main dans la ROI;
- `+` / `-` : augmenter ou diminuer le seuil ;
- `s` : enregistrer une capture du pipeline ;
- `q` : quitter.

Paramètres par défaut définis dans `preprocessing.py` :

| Paramètre | Valeur |
|---|---:|
| Taille du noyau gaussien | 5 |
| Seuil de différence | 15 |
| Taille du noyau morphologique | 3 |
| Aire minimale du contour | 4000 pixels |
| Taille de la ROI | 300 x 300 |
| Taille de sortie | 64 x 64 |

Après réglage, laissez les paramètres inchangés pendant toute la collecte, l'entraînement
et l'évaluation. Utilisez les mêmes options lors de la collecte et dans l'application.

### 2. Collecter les données

```bash
python collect_data.py --participant 1 --session 1
```

Touches disponibles :

- `1` à `5` : choisir le geste ;
- `b` : capturer ou refaire la calibration du fond ;
- `espace` : enregistrer une image ;
- `a` : activer/désactiver la capture automatique ;
- `q` : quitter.

Les fichiers sont enregistrés sous
`dataset/participant_XX/<geste>/pXX_sSESSION_<geste>_NNNN.png`.
Une capture trop proche de la précédente est automatiquement rejetée.

Récoltez plusieurs sessions pour chaque participant. Pour les expériences actuelles,
les participants 01 et 02 servent à l'entraînement et le participant 03 au test.

### 3. Vérifier le dataset

```bash
python check_dataset.py
```

La commande affiche les comptages par participant et classe, signale les classes
sous-représentées et crée une feuille de contact par geste dans `report/figures/`.

### 4. Générer la visualisation HOG

```bash
python features.py
```

Cette commande génère `report/figures/hog_visualization.png`.

### 5. Entraîner les modèles

Mode fixe, avec M4 comme modèle final :

```bash
python train.py
```

Mode sélection avec validation :

```bash
python train.py --tune
```

Le mode `--tune` réalise une validation leave-one-session-out sur les participants
d'entraînement uniquement. Le modèle choisi est ensuite entraîné sur toutes les données
des participants 01 et 02.

### 6. Évaluer sur le participant 03

```bash
python evaluate.py
```

Cette commande génère :

- `report/figures/results.csv`;
- `report/figures/results.md`;
- `report/figures/confusion_all.png`;
- une matrice de confusion individuelle par modèle ;
- `report/figures/misclassified.png` pour les silhouettes mal classées du modèle final.

Le temps d'inférence mesure l'extraction du descripteur puis la prédiction, pour chaque
image et pour tous les modèles.

### 7. Lancer la reconnaissance temps réel

```bash
python app.py
```

Avec un dossier d'images personnalisé pour le slideshow :

```bash
python app.py --images dossier_images/
```

Au démarrage, appuyez sur `b` avec une ROI vide pour capturer le fond, puis placez la main
dans le cadre vert.

La prédiction est stabilisée sur les 5 dernières décisions : trois votes identiques suffisent
pour confirmer un geste. Une commande est exécutée une seule fois avant que le geste ne soit
répété; elle devient à nouveau disponible dès que la main quitte la ROI.

## Options de caméra et de segmentation

Les scripts `preprocessing.py`, `collect_data.py` et `app.py` acceptent les options communes
suivantes :

```text
--camera INDICE
--lock-exposure
--threshold VALEUR
--blur 3|5
--morph 3|5
--min-area VALEUR
```

Exemple :

```bash
python app.py --camera 0 --threshold 15 --blur 5 --morph 3 --min-area 4000
```

## Conditions expérimentales

- Caméra fixe et cadrage stable.
- Fond clair ou peu texturé.
- Une seule main dans la ROI.
- Poignet visible.
- Un éclairage stable, sans contre-jour fort.
- Webcam en vue miroir pour la collecte et l'application.
- Recalibrage avec `b` après chaque modification du fond ou de l'éclairage.

## Données et confidentialité

Le dataset contient des silhouettes collectées auprès des participants avec leur consentement.
Les données brutes ne sont pas publiées. Si le dataset ou les modèles sont distribués,
utilisez un lien privé et respectez les règles de confidentialité applicables au projet.

## Auteur

(Noms de tous les membres du groupe)
