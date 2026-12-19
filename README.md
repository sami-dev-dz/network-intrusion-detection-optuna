# Détection d'intrusions réseau (NIDS) — Optimisation des hyperparamètres

Projet de Data Mining (4e année Génie Logiciel, Université de Béjaïa) portant sur la détection d'intrusions réseau sur le jeu de données **UNSW-NB15** (classification binaire Normal / Attaque, puis multi-classes sur les 9 familles d'attaques).

## Principe du travail

1. **Nettoyage et préparation** (`UNSW_NB15_training-set.parquet`, 175 341 lignes — source officielle [UNSW-NB15 / ACCS](https://research.unsw.edu.au/projects/unsw-nb15-dataset)) : suppression de `id`, `attack_cat` et des 82 984 doublons → 92 357 flux uniques (52,9 % normal, 47,1 % attaque). Découpage stratifié 80 % entraînement (73 885) / 20 % test (18 472) avec `random_state=42`. Encodage One-Hot, standardisation et sélection de variables ajustés uniquement sur le train.
2. **Baselines** : évaluation de 6 algorithmes par défaut (Régression logistique, SVM, KNN, Arbre de décision, Random Forest, XGBoost), puis ajout de LightGBM, Extra Trees et HistGradientBoosting.
3. **Optimisation des hyperparamètres** : comparaison de 4 méthodes (Grid Search, Random Search, Optuna TPE, Algorithme génétique DEAP) en validation croisée stratifiée.
4. **Évaluation finale et interprétabilité** : test sur le holdout isolé (18 472 flux) et sur la partition externe `UNSW_NB15_testing-set.parquet` (48 353 flux uniques), réglage du seuil de décision pour réduire les faux positifs, et analyse SHAP (*TreeExplainer*).

## Résultats principaux

### 1. Étude initiale (validation croisée 5 plis, 46 variables)

| Modèle | Méthode | Accuracy | Précision | Rappel | F1 | Temps (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost | Random Search | 0,9205 | 0,8920 | 0,9455 | 0,9180 | 168,99 |
| XGBoost | Optuna (TPE) | 0,9202 | 0,8896 | 0,9480 | 0,9179 | 103,80 |
| XGBoost | Grid Search | 0,9199 | 0,8895 | 0,9475 | 0,9176 | 115,26 |
| Random Forest | Random Search | 0,9194 | 0,8943 | 0,9399 | 0,9165 | 1 772,49 |
| XGBoost | DEAP (GA) | 0,9187 | 0,8899 | 0,9441 | 0,9162 | 124,95 |
| XGBoost | Défaut | 0,9185 | 0,8947 | 0,9370 | 0,9154 | 6,67 |
| Random Forest | Défaut | 0,9142 | 0,8885 | 0,9349 | 0,9111 | 29,98 |
| SVM (RBF) | Défaut | 0,8956 | 0,8220 | 0,9934 | 0,8996 | 1 121,75 |
| Arbre CART | Défaut | 0,8972 | 0,8933 | 0,8875 | 0,8904 | 7,33 |
| KNN (k=5) | Défaut | 0,8839 | 0,8498 | 0,9151 | 0,8812 | 23,47 |
| Régression log. | Défaut | 0,8701 | 0,8126 | 0,9409 | 0,8720 | 22,57 |

Sur le jeu de test isolé (18 472 flux), XGBoost Random Search obtient **91,99 %** d'accuracy, **0,9175** de F1, **94,66 %** de rappel, **0,9824** de ROC-AUC et **10,38 %** de FPR (~2,3 µs/flux).

### 2. Extension (LightGBM, HistGradientBoosting, Extra Trees, budget égal 24 essais, CV 2×5 plis)

Trois nouveaux algorithmes ont été ajoutés aux baselines sur le jeu enrichi (ratios réseau `tcp_handshake_ratio`, `bytes_ratio`, `load_ratio`, `log1p`, 60 variables retenues) :

| Modèle ajouté (Baseline, CV 5 plis) | Accuracy | Précision | Rappel | F1 (moy. ± std) | ROC-AUC | Temps (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM | 0,9183 | 0,8866 | 0,9476 | 0,9161 ± 0,0021 | 0,9809 | 3,91 |
| HistGradientBoosting | 0,9173 | 0,8853 | 0,9471 | 0,9151 ± 0,0022 | 0,9804 | 10,81 |
| Extra Trees | 0,9118 | 0,8911 | 0,9259 | 0,9081 ± 0,0021 | 0,9727 | 11,29 |

À budget égal (24 évaluations par méthode sur XGBoost et LightGBM), la comparaison sur 10 plis (validation croisée répétée 2×5) retient **LightGBM (Optuna TPE)** (`F1 = 0,9185 ± 0,0028`, équivalent à l'Ensemble Soft-Voting XGB+LGBM à `0,9184 ± 0,0026`). Le réglage apporte un **gain réel mais faible** par rapport à XGBoost par défaut (`0,9153`) et XGBoost optimisé (`0,9170`–`0,9171`) ; les p-values de Wilcoxon ($p < 0,05$) restent indicatives car les plis d'une validation croisée répétée se chevauchent et tendent à rendre le test optimiste.

**Analyse de généralisation (holdout vs partition externe) :** l'écart entre le jeu holdout (**92,42 %** d'accuracy, `FPR = 9,55 %` au seuil `0,50` ; `91,84 %` et `FPR = 4,69 %` au seuil `0,66`) et la partition externe officielle (**82,05 %** et `FPR = 24,32 %` au seuil `0,50`) met en évidence un **décalage de distribution** (65,4 % normal sur la partition externe contre 52,9 % sur le train). Le seuil SOC calibré sur CV ($\tau = 0,66$) atténue nettement cet effet en remontant l'accuracy externe à **87,48 %** (`F1 = 0,8284`) tout en réduisant le FPR de moitié (**12,42 %**, encore notable en production).

| Jeu de test (LightGBM Optuna TPE) | Seuil | Accuracy | Précision | Rappel | F1 | FPR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Holdout (18 472 flux) | 0,50 | 92,42 % | 0,8980 | 0,9463 | 0,9215 | 9,55 % | 0,9837 |
| Holdout (18 472 flux) | 0,66 | 91,84 % | 0,9434 | 0,8794 | 0,9103 | 4,69 % | 0,9837 |
| Partition externe (48 353 flux) | 0,50 | 82,05 % | 0,6721 | 0,9408 | 0,7840 | 24,32 % | 0,9595 |
| Partition externe (48 353 flux) | 0,66 | 87,48 % | 0,7883 | 0,8729 | 0,8284 | 12,42 % | 0,9595 |

En multi-classes (10 classes : Normal + 9 familles `attack_cat`), LightGBM atteint **85,74 %** d'accuracy (`Weighted-F1 = 0,8535`, `Macro-F1 = 0,6290`). Les variables les plus influentes d'après SHAP sont `ackdat`, `tcp_handshake_ratio`, `dload` et `tcprtt`.

![Convergence HPO](figures/figure_pub_hpo_convergence.png)
![Courbes ROC et PR](figures/figure_pub_roc_pr_thresholds.png)
![SHAP](figures/figure_pub_shap_summary.png)

## Structure du projet

```text
├── data/                                    # Données UNSW-NB15 (parquet)
├── figures/                                 # Graphiques générés (PNG)
├── models/                                  # Modèles sauvegardés (.joblib)
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb            # Exploration et nettoyage
│   ├── 02_preprocessing_and_baselines.ipynb # Étude initiale (11 expériences + SHAP)
│   └── 03_publication_extension.ipynb       # Extension LightGBM, Wilcoxon, seuil, multi-classes
├── report/
│   └── Rapport_DataMining_NIDS.pdf          # Rapport final (PDF)
├── run_publication_experiments.py           # Script de l'extension expérimentale
├── results_publication.json                 # Résultats sauvegardés
├── predict.py                               # Script de prédiction
└── requirements.txt                         # Dépendances Python
```

## Exécution

Installer les dépendances (ou utiliser Anaconda) :
```bash
pip install -r requirements.txt
```

Ouvrir les notebooks avec Jupyter (`jupyter lab` ou depuis Anaconda Navigator), ou tester une prédiction directement :
```bash
python predict.py
python predict.py --mode soc
python predict.py --file data/UNSW_NB15_testing-set.parquet --mode soc
```

## Auteurs

GHOUL Sami & BELGHACHE Walid — 4e année Génie Logiciel, Université de Béjaïa (2026).
