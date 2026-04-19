# Projet 2 IA2 - Application Web CBIR

## Présentation du projet

Dans ce projet, j’ai développé une application web de recherche d’images basée sur le contenu (**CBIR**). Le but est de téléverser une image, prédire sa classe, puis afficher les images les plus similaires du dataset.

Le fonctionnement du projet se fait en deux grandes parties :

1. **Classification** : l’application extrait les caractéristiques de l’image requête puis prédit sa classe avec un modèle entraîné.
2. **Recherche CBIR** : après la prédiction, la recherche des images similaires se fait seulement dans la classe prédite, ce qui rend la recherche plus logique.

L’interface a été réalisée avec **Streamlit**.

---

## Étapes de développement

### 1. Préparation du dataset

Le dataset a été organisé dans un dossier nommé `dataset`. Chaque sous-dossier représente une classe d’animaux, par exemple : `cat`, `dog`, `butterfly`, `horse`, etc.

Cette organisation permet de lier chaque image à sa classe pendant l’extraction et la classification.

### 2. Extraction des caractéristiques

J’ai utilisé plusieurs descripteurs pour représenter le contenu visuel des images :

- **GLCM**
- **Haralick**
- **BiT**
- **Concat** : combinaison des trois descripteurs

Le fichier `extraction.py` parcourt toutes les images du dataset, extrait les caractéristiques et sauvegarde les résultats dans le dossier `resultats`.

### 3. Classification

Le fichier `Classification.py` charge les caractéristiques extraites et compare plusieurs modèles de classification :

- **Decision Tree**
- **Random Forest**
- **SVM**

Pour chaque descripteur, le programme sépare les données en ensemble d’entraînement et ensemble de test. Ensuite, il calcule les mesures suivantes :

- Accuracy
- Precision
- Recall
- F1-score

Le meilleur modèle est sauvegardé dans le dossier `modeles`.

### 4. Recherche d’images similaires

Dans `app.py`, l’utilisateur téléverse une image. Ensuite :

1. les caractéristiques de l’image sont extraites ;
2. sa classe est prédite ;
3. la recherche se limite aux images de cette classe ;
4. les distances sont calculées ;
5. les images les plus similaires sont affichées.

Les distances utilisées sont :

- **Distance euclidienne**
- **Distance Canberra**
- **Distance cosinus**

### 5. Interface web et authentification

L’application web a été développée avec **Streamlit**.

Elle contient :

- un système simple de **login** ;
- un système simple de **sign up** ;
- le téléversement d’image ;
- le choix du descripteur ;
- le choix de la distance ;
- le choix du nombre d’images similaires.

Les utilisateurs sont sauvegardés dans le fichier `users.json`.

---

## Choix techniques

### Python

J’ai utilisé **Python** parce que c’est le langage utilisé dans le cours et qu’il est bien adapté au traitement d’images et à la classification.

### Streamlit

J’ai choisi **Streamlit** pour créer l’interface web, car il permet de faire une application simple sans écrire du code front-end compliqué.

### OpenCV

**OpenCV** est utilisé pour :

- lire les images ;
- redimensionner les images ;
- préparer les données avant l’extraction des caractéristiques.

### Scikit-learn

**Scikit-learn** est utilisé pour :

- séparer les données en train/test ;
- entraîner les modèles ;
- faire les prédictions ;
- calculer les performances.

### Mahotas

**Mahotas** est utilisé pour les caractéristiques **Haralick**.

### Numpy et Pandas

- **Numpy** sert à manipuler les tableaux de données.
- **Pandas** sert à enregistrer les résultats dans des fichiers `.csv`.

---

## Structure du projet

```text
Projet2_IA2/
│
├── app.py
├── extraction.py
├── Classification.py
├── descripteurs.py
├── BiT.py
├── requirements.txt
├── README.md
├── users.json
│
├── dataset/
├── resultats/
└── modeles/
```

### Rôle des fichiers

- `app.py` : application Streamlit
- `extraction.py` : extraction des caractéristiques
- `Classification.py` : entraînement et comparaison des modèles
- `descripteurs.py` : descripteurs et distances
- `BiT.py` : descripteur BiT
- `users.json` : utilisateurs pour login/sign up
- `resultats/` : fichiers de caractéristiques, résultats, matrices
- `modeles/` : modèles sauvegardés

---

## Résultat obtenu

Après les tests comparatifs, le meilleur résultat obtenu est :

- **Meilleur descripteur : concat**
- **Meilleur modèle : RandomForest**
- **Accuracy : 0.4375**

Ce résultat montre que la concaténation des descripteurs donne une meilleure représentation des images que les autres essais dans ce projet.

---

## Instructions pour exécuter l’application

### 1. Ouvrir le projet

Ouvrir le dossier du projet dans VS Code ou dans un terminal.

### 2. Créer l’environnement virtuel

Dans le terminal, taper :

```bash
py -3.11 -m venv env_IA2_P2
env_IA2_P2\Scripts\activate
```

### 3. Installer les bibliothèques

```bash
pip install -r requirements.txt
```

### 4. Vérifier le dataset

Le dataset doit être placé dans le dossier `dataset`, avec un sous-dossier pour chaque classe.

### 5. Lancer l’extraction

```bash
python extraction.py
```

Les fichiers générés seront sauvegardés dans le dossier `resultats`.

### 6. Lancer la classification

```bash
python Classification.py
```

Les modèles seront sauvegardés dans le dossier `modeles`.

### 7. Lancer l’application web

```bash
streamlit run app.py
```

L’application s’ouvrira automatiquement dans le navigateur.

---

## Utilisation de l’application

1. créer un compte ou se connecter ;
2. téléverser une image ;
3. choisir un descripteur ;
4. choisir une distance ;
5. choisir le nombre d’images similaires ;
6. lancer la recherche.

Pour les meilleurs résultats, il est conseillé d’utiliser :

- **descripteur : concat**
- **modèle : RandomForest**

---

## Difficultés rencontrées

Pendant le développement, j’ai rencontré quelques difficultés :

- installation de certaines bibliothèques comme `mahotas` ;
- gestion des chemins d’images dans Streamlit ;
- amélioration de l’accuracy ;
- choix du meilleur descripteur et du meilleur modèle.

Pour améliorer les résultats, j’ai fait des ajustements simples, comme le redimensionnement des images et l’ajustement de quelques paramètres du modèle Random Forest.

---

## Conclusion

Ce projet m’a permis de mieux comprendre :

- l’extraction de caractéristiques d’images ;
- la classification d’images ;
- la comparaison de modèles ;
- la recherche d’images basée sur le contenu ;
- la création d’une petite application web avec authentification.

Le projet final combine donc la **classification** et la **recherche CBIR** dans une seule application simple et fonctionnelle.
