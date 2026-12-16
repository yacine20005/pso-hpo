# Optimisation des hyperparamètres d'un réseau de neurones par méthode hybride PSO – Recherche Locale

**Université Paris 8 — UFR MITSIC — Département ITN — Master 1 CSSD**  
**Unité d'enseignement : Optimisation et Théorie de la Décision — Projet n° 11**  
**Étudiant : Yacine HAMADOUCHE**  
**Livrable : Outil d'optimisation automatique des hyperparamètres (`pso-hpo`)**

Le sujet 11 traité ici est le réglage d'hyperparamètres par PSO et recherche locale (*Projet.pdf*, p. 9–10). Le protocole suit les critères généraux des p. 12–13 : meilleure solution et moyenne, temps, convergence, stabilité et exploration/exploitation, comparés à conditions identiques.

---

## 1. Introduction et étude bibliographique

### 1.1 Contexte et problématique

Les performances d'un modèle d'apprentissage automatique, en particulier d'un perceptron multicouche (*Multi-Layer Perceptron*, MLP), dépendent fortement du réglage de ses **hyperparamètres** (taux d'apprentissage, régularisation $L_2$, profondeur, largeur des couches, taille des mini-lots). Contrairement aux poids internes appris par rétropropagation, ces hyperparamètres doivent être fixés *avant* l'entraînement.

D'un point de vue mathématique, l'optimisation des hyperparamètres (*Hyperparameter Optimization*, HPO) est un problème difficile pour trois raisons majeures (en lien direct avec le cours *Descente du gradient et Moindres Carrés*) :

1. **Fonction objectif boîte noire non dérivable** : la qualité de généralisation mesurée par validation croisée n'admet pas de gradient analytique par rapport aux hyperparamètres ;
2. **Espace mixte et hétérogène** : il combine des variables continues à échelle logarithmique (taux d'apprentissage sur plusieurs ordres de grandeur) et des variables entières discrètes (nombre de couches, neurones par couche) ;
3. **Coût d'évaluation élevé** : chaque appel à la fonction objectif nécessite une validation croisée complète sur plusieurs plis, ce qui impose de travailler sous un **budget d'évaluations strict et limité**.

### 1.2 État de l'art des méthodes comparées

- **Recherche aléatoire (*Random Search*, Bergstra & Bengio, 2012)** : plutôt que de discrétiser une grille régulière (*Grid Search*, victime de la malédiction de la dimensionnalité), le tirage uniforme (ou log-uniforme) explore plus efficacement les dimensions les plus influentes, sans toutefois exploiter l'historique des évaluations passées.
- **Optimisation par Essaim Particulaire (*Particle Swarm Optimization*, PSO — Kennedy & Eberhart, 1995 ; Shi & Eberhart, 1998)** : métaheuristique à population inspirée du déplacement collectif. Un poids d'inertie décroissant vise à favoriser l'exploration au départ puis la convergence vers les meilleures régions. Clerc & Kennedy (2002) étudient la stabilité de l'essaim et proposent une variante à constriction.
- **Recherche locale par coordonnées (*Pattern Search* / *Hooke-Jeeves*, 1961)** : méthode d'exploitation sans dérivée qui sonde tour à tour chaque coordonnée à pas adaptatif ($\pm \delta$) et réduit le pas ($\delta \leftarrow \delta / 2$) lorsqu'aucune amélioration n'est trouvée. À la différence des méthodes de gradient continu ou de Nelder-Mead, elle gère naturellement les paliers discrets.
- **Hybridation mémétique (Moscato, 1989 ; hybridation PSO + recherche locale)** : combiner une métaheuristique populationnelle globale (PSO) avec un raffinement local de la meilleure solution courante (*lamarckisme* avec réinjection dans l'essaim) vise à accélérer l'exploitation des régions prometteuses.
- **Optimisation Bayésienne par *Tree-structured Parzen Estimator* (TPE — Bergstra et al., 2011 ; Optuna — Akiba et al., 2019)** : référence industrielle actuelle en HPO séquentiel, qui modélise probabilistement les zones prometteuses à partir de l'historique des essais.

---

## 2. Modélisation mathématique

### 2.1 Variables de décision et codage normalisé $[0, 1]^d$

Les cinq hyperparamètres retenus pour le modèle `MLPClassifier` couvrent exactement les variables demandées dans l'énoncé :

| Indice $j$ | Hyperparamètre | Type | Domaine réel $\Omega_j$ | Décodage $\phi_j(u_j)$ depuis $u_j \in [0, 1]$ |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `learning_rate_init` ($\eta$) | Continu log | $[10^{-4},\; 10^{-1}]$ | $10^{-4 + 3 u_1}$ |
| 2 | `alpha` ($\lambda_{L_2}$) | Continu log | $[10^{-5},\; 10^{-1}]$ | $10^{-5 + 4 u_2}$ |
| 3 | `n_layers` ($L$) | Entier (pas $1$) | $\{1, 2, 3\}$ | $\text{clip}\big(\text{round}(1 + 2 u_3),\, 1,\, 3\big)$ |
| 4 | `n_neurons` ($H$) | Entier (pas $8$) | $\{16, 24, \dots, 128\}$ | $\text{clip}\big(16 + 8\,\text{round}((112 u_4)/8),\, 16,\, 128\big)$ |
| 5 | `batch_size` ($B$) | Entier (pas $16$) | $\{16, 32, \dots, 256\}$ | $\text{clip}\big(16 + 16\,\text{round}((240 u_5)/16),\, 16,\, 256\big)$ |

Faire évoluer les particules dans l'hypercube normalisé $u \in [0, 1]^5$ résout deux difficultés : les vitesses du PSO sont isotropes entre variables d'ordres de grandeur différents, et l'échelle logarithmique sur $\eta$ et $\alpha$ consacre autant de volume de recherche à $[10^{-4}, 10^{-3}]$ qu'à $[10^{-2}, 10^{-1}]$.

### 2.2 Fonction objectif et contraintes

On formule le problème d'optimisation sous contraintes de bornes :

$$\min_{u \in [0, 1]^5} Z(u) = 1 - \frac{1}{K} \sum_{k=1}^{K} \text{Accuracy}_{\text{val}}^{(k)}\big(\phi(u)\big)$$

où les $K$ plis sont construits exclusivement à partir de $X_{\text{train}}$ selon le protocole du jeu de données : plis stratifiés pour Vehicle et Car, fenêtres chronologiques expansives pour F1 dans le pilote révisé. Une graine d'évaluation fixe (`eval_seed = 42`) rend $Z(u)$ déterministe pour une configuration donnée. Le jeu de test $X_{\text{test}}$ reste strictement isolé jusqu'à l'évaluation finale.

### 2.3 Équations du PSO et schéma mémétique hybride

À l'itération courante, chaque particule $i \in \{1, \dots, N\}$ met à jour sa vitesse $V_i$ et sa position $X_i \in [0, 1]^5$ selon :

$$V_i^{(t+1)} = \text{clip}\Big( w(t) V_i^{(t)} + c_1 r_1 \odot \big(P_i - X_i^{(t)}\big) + c_2 r_2 \odot \big(P_g - X_i^{(t)}\big),\; -v_{\max},\; v_{\max} \Big)$$

$$X_i^{(t+1)} = \text{clip}\big(X_i^{(t)} + V_i^{(t+1)},\; 0,\; 1\big), \qquad w(t) = w_{\max} - (w_{\max} - w_{\min})\frac{\text{evals}}{\text{max\_evals}}$$

avec $N = 12$, $w_{\max} = 0{,}9$, $w_{\min} = 0{,}4$, $c_1 = c_2 = 1{,}5$, $v_{\max} = 0{,}25$. Une composante de vitesse est mise à zéro si la position proposée franchit une borne. L'inertie est fixée au début de chaque tour ; les particules sont évaluées en séquence et une amélioration de $P_g$ est immédiatement visible par les suivantes.

Dans l'**algorithme hybride mémétique (`Hybrid PSO + Pattern Search`)** :

1. **Déclenchement sur stagnation** : si la meilleure solution globale $P_g$ n'a pas progressé pendant `stagnation_patience = 2` itérations consécutives, une recherche locale *Pattern Search* (budget maximal `12` évaluations, pas initial $\delta = 0{,}08$) explore opportunément les coordonnées $\pm \max(\delta, \text{step\_unit}_j)$ autour de $P_g$. Pour les hyperparamètres entiers (`n_layers`, `n_neurons`, `batch_size`), ce pas vaut au moins un intervalle de grille avant projection ; la projection aux bornes peut néanmoins produire un candidat décodé déjà visité.
2. **Réinjection lamarckienne** : si la recherche locale améliore $P_g$, la nouvelle solution raffinée remplace la particule dont le meilleur score personnel est le moins bon (position et mémoire $P_i$ mises à jour, vitesse réinitialisée à $0$).
3. **Polissage final** : un budget terminal réservé (`16` évaluations, $\delta_{\text{init}} = 0{,}04$) affine une dernière fois $P_g$ en fin de course, tout en respectant strictement le plafond global `max_evals = 120`.

---

## 3. Jeux de données et architecture logicielle

### 3.1 Trois instances réelles du domaine automobile et sport automobile

Afin d'évaluer l'optimiseur sur des paysages variés et concrets (non triviaux), trois jeux de données publics ont été préparés hors-ligne dans `data/` :

| Instance | Source | Taille | Variables | Cible & Split | CV ($K$) |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`vehicle`** | UCI Statlog *Vehicle Silhouettes* (OpenML #54) | 846 × 18 | Numériques (géométrie 2D) | 4 classes (*bus, saab, opel, van*), split stratifié 80/20 (676 / 170) | 5 |
| **`car`** | UCI *Car Evaluation* (OpenML #21) | 1 728 × 6 | Catégorielles (encodage One-Hot) | 4 classes (*unacc, acc, good, vgood*), split stratifié 80/20 (1 382 / 346) | 5 |
| **`f1`** | Archives `f1db` (Formule 1, ère hybride 2018–2024) | 2 979 × 14 | Variables disponibles avant la course | Classement dans le top 10 (1 490 / 1 489), **split temporel** : 2018–2023 (2 500) / 2024 (479) | 3 |

Sur le jeu **`f1`**, un soin particulier a été porté contre le *data leakage* : toutes les statistiques historiques de forme pilote (`driver_rolling5_points`, `driver_rolling5_pos`, `driver_rolling5_dnf_rate`, `driver_circuit_avg_pos`) et d'écurie (`constructor_rolling5_points`, `constructor_rolling5_dnf_rate`) sont calculées strictement par décalage temporel `.shift(1)` après tri chronologique (et agrégation par course avant décalage pour les écuries, afin qu'un pilote ne voie jamais la performance de son coéquipier sur la course courante). La validation interne est également chronologique : trois fenêtres expansives entraînent sur 2018–2020 puis valident sur 2021, entraînent jusqu'en 2021 puis valident sur 2022, et entraînent jusqu'en 2022 puis valident sur 2023.

Le test 2024 simule des prédictions course par course : les résultats des courses déjà disputées peuvent alimenter l'historique des suivantes, sans réentraîner le modèle. La CV chronologique réduit le décalage entre réglage et test : aucun pli d'entraînement ne contient une saison postérieure à sa saison de validation.

### 3.2 Prévention du *data leakage* et architecture du code

Le `MLPClassifier` (`max_iter=100`, `tol=1e-3`, `n_iter_no_change=8`, `early_stopping=False`) est encapsulé dans un `Pipeline` scikit-learn dont le prétraitement est ajusté à l'intérieur de chaque pli : `SimpleImputer` puis `StandardScaler` pour `vehicle` et `f1`, `OneHotEncoder` pour `car`.

Le dépôt est structuré de manière modulaire et sobre sous `src/pso_hpo/` :

- `search_space.py` : spécification des paramètres et décodage normalisé $[0, 1]^d \to \Omega$ ;
- `datasets.py` : chargeurs hors-ligne, splits anti-leakage et construction des pipelines ;
- `evaluation.py` : évaluation CV, cache mémoïsé (préservant la comptabilisation stricte du budget) et test final sur $X_{\text{test}}$ ;
- `optimizers.py` : implémentations NumPy de `Random Search`, `PSO`, `Pattern Search`, `Hybrid PSO+LS`, plus le wrapper `Optuna TPE` ;
- `benchmark.py` : exécution parallèle multi-graines (`joblib`), statistiques et tests appariés de Wilcoxon ;
- `plots.py`, `cli.py` et `app.py` : visualisation Matplotlib, interface ligne de commande `pso-hpo` et application Streamlit d'exploration des résultats enregistrés, sans entraînement de modèle.

---

## 4. Protocole expérimental et résultats

Cette section présente la campagne initiale, le pilote révisé et l'étude d'ablation à 120 appels. Les fichiers `results/`, `results/revised/` et `results/extended/` conservent respectivement ces trois campagnes. Les scores F1 des campagnes initiale et révisées ne sont pas directement comparables car leurs plis diffèrent ; le pilote a en outre un budget inférieur.

### 4.1 Campagne initiale — protocole

La campagne initiale compare **Random Search**, **PSO**, **Hybrid PSO + Pattern Search** et **Optuna (TPE)** :

- **Plafond commun** : `120` appels de la fonction objectif $Z(u)$ par exécution ; chaque accès au cache consomme aussi un appel.
- **Répétitions** : dix graines (`0..9`) par méthode et jeu de données.
- **Référence** : `MLPClassifier` aux valeurs par défaut, évalué une fois par jeu de données.
- **Tests** : Wilcoxon bilatéral apparié par graine ; les p-valeurs de cette campagne sont nominales, sans correction multiple.

Les plis F1 de cette campagne étaient stratifiés et mélangés sur 2018–2023. La campagne révisée, décrite au §4.4, corrige ce point et ajoute les ablations.

### 4.2 Tableau récapitulatif des performances

« Meilleure acc. CV » est le maximum des dix scores CV finaux, tandis que « Moy. acc. CV » est leur moyenne. L'AUC de convergence est la moyenne des meilleures erreurs courantes au fil des évaluations et des graines (plus faible = courbe d'erreur plus basse). Le temps est celui de l'optimisation, hors réentraînement et test finaux. Pour le MLP de référence, un seul score CV est reporté et le score de test n'est pas une moyenne.

| Dataset | Méthode | Meilleure Acc. CV | Moy. Acc. CV ± Écart-type | AUC conv. ($\downarrow$) | Acc. `X_test` moy. ± Écart-type | Temps moy. (s) | Évals uniques |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vehicle`** | *MLP par défaut* | — | 79,29 % | — | 78,82 % | — | — |
| | Random Search | 85,35 % | 84,67 % ± 0,45 % | 0,1566 | 83,59 % ± 2,81 % | 65,5 s | 120,0 |
| | PSO | 85,50 % | 84,97 % ± 0,36 % | 0,1549 | 83,94 % ± 1,86 % | 73,3 s | 120,0 |
| | **Hybrid PSO+LS** | **85,65 %** | **85,21 % ± 0,41 %** | **0,1537** | **84,35 % ± 2,42 %** | **64,1 s** | **103,3** |
| | Optuna (TPE) | 85,35 % | 85,03 % ± 0,18 % | 0,1557 | 82,47 % ± 2,49 % | 68,9 s | 120,0 |
| **`car`** | *MLP par défaut* | — | 95,37 % | — | 97,40 % | — | — |
| | Random Search | 99,93 % | 99,70 % ± 0,13 % | 0,0046 | **100,00 % ± 0,00 %** | 89,0 s | 120,0 |
| | PSO | **100,00 %** | **99,85 % ± 0,08 %** | **0,0034** | **100,00 % ± 0,00 %** | 67,2 s | 120,0 |
| | **Hybrid PSO+LS** | **100,00 %** | 99,82 % ± 0,11 % | 0,0035 | 99,94 % ± 0,12 % | **62,8 s** | **110,0** |
| | Optuna (TPE) | 99,93 % | 99,84 % ± 0,07 % | 0,0038 | 99,91 % ± 0,20 % | 80,7 s | 120,0 |
| **`f1`** | *MLP par défaut* | — | 77,12 % | — | **84,97 %** | — | — |
| | Random Search | 77,56 % | 77,30 % ± 0,19 % | 0,2291 | 83,95 % ± 0,65 % | 104,5 s | 120,0 |
| | PSO | 77,76 % | **77,59 % ± 0,16 %** | 0,2279 | 84,18 % ± 0,35 % | 68,7 s | 120,0 |
| | **Hybrid PSO+LS** | 77,84 % | 77,51 % ± 0,18 % | 0,2281 | 84,09 % ± 0,31 % | **61,2 s** | **110,2** |
| | Optuna (TPE) | 77,84 % | 77,56 % ± 0,26 % | **0,2274** | 84,32 % ± 0,40 % | 70,4 s | 120,0 |

### 4.3 Tests statistiques de Wilcoxon appariés (`Hybrid PSO+LS` vs concurrents)

| Dataset | Comparaison | Erreur moy. Hybride | Erreur moy. Concurrent | Statistique $W$ | $p$-valeur | $p < 0{,}05$ nominal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`vehicle`** | Hybride vs Random | 0,1479 | 0,1533 | 7,0 | **0,0371** | **Oui** |
| | Hybride vs PSO | 0,1479 | 0,1503 | 7,0 | 0,1484 | Non |
| | Hybride vs Optuna | 0,1479 | 0,1497 | 16,0 | 0,2754 | Non |
| **`car`** | Hybride vs Random | 0,0018 | 0,0030 | 3,0 | **0,0391** | **Oui** |
| | Hybride vs PSO | 0,0018 | 0,0015 | 6,0 | 0,4063 | Non |
| | Hybride vs Optuna | 0,0018 | 0,0016 | 9,5 | 0,2656 | Non |
| **`f1`** | Hybride vs Random | 0,2249 | 0,2270 | 9,0 | 0,0645 | Non |
| | Hybride vs PSO | 0,2249 | 0,2241 | 16,0 | 0,4961 | Non |
| | Hybride vs Optuna | 0,2249 | 0,2244 | 22,0 | 0,6250 | Non |

Les deux résultats inférieurs à 0,05 sont exploratoires. Aucun ne passe, par exemple, le seuil de Bonferroni pour les neuf tests ($0{,}05/9 \approx 0{,}0056$). Un test non significatif ne démontre pas l'équivalence des méthodes.

### 4.4 Pilote révisé — validation temporelle et ablations

Pour répondre aux limites précédentes sans relancer une campagne longue, un pilote a été exécuté avec un plafond de `30` appels et `3` graines (`0..2`) pour six méthodes. Sur F1, la validation utilise des fenêtres expansives : entraînement 2018–2020 / validation 2021, entraînement jusqu'en 2021 / validation 2022, puis jusqu'en 2022 / validation 2023. Le test 2024 reste inchangé. Pour Vehicle et Car, les plis stratifiés restent ceux de la campagne initiale.

| Jeu | Méthode | Acc. CV moyenne ± écart-type | Acc. test moyenne ± écart-type | Temps (s) | Évals uniques / appels |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Vehicle** | MLP par défaut | 79,29 % | 78,82 % | — | — |
| | Random Search | 84,22 ± 0,59 % | 83,33 ± 0,90 % | 17,8 | 30,0 / 30 |
| | PSO | 84,32 ± 0,44 % | 83,14 ± 1,22 % | 17,2 | 30,0 / 30 |
| | PSO + LS à stagnation | 84,32 ± 0,44 % | 83,14 ± 1,22 % | 17,1 | 30,0 / 30 |
| | PSO + polissage final | 84,81 ± 0,74 % | 84,51 ± 2,90 % | 14,9 | 25,3 / 30 |
| | **Hybride complet** | **84,81 ± 0,74 %** | **84,51 ± 2,90 %** | **14,9** | **25,3 / 30** |
| | Optuna (TPE) | 84,42 ± 0,34 % | 80,78 ± 3,24 % | 23,0 | 30,0 / 30 |
| **Car** | MLP par défaut | 95,37 % | 97,40 % | — | — |
| | Random Search | 99,40 ± 0,18 % | 100,00 ± 0,00 % | 23,5 | 30,0 / 30 |
| | PSO | 99,52 ± 0,08 % | 100,00 ± 0,00 % | 17,0 | 30,0 / 30 |
| | PSO + LS à stagnation | 99,52 ± 0,08 % | 100,00 ± 0,00 % | 16,4 | 30,0 / 30 |
| | PSO + polissage final | 99,52 ± 0,04 % | 99,90 ± 0,17 % | 16,1 | 27,0 / 30 |
| | **Hybride complet** | **99,52 ± 0,04 %** | **99,90 ± 0,17 %** | **16,5** | **27,0 / 30** |
| | Optuna (TPE) | 99,64 ± 0,07 % | 100,00 ± 0,00 % | 20,6 | 30,0 / 30 |
| **F1** | MLP par défaut | 78,11 % | **84,97 %** | — | — |
| | Random Search | 78,69 ± 0,44 % | 83,58 ± 0,43 % | 29,8 | 30,0 / 30 |
| | PSO | 78,76 ± 0,31 % | 83,79 ± 0,12 % | 26,9 | 30,0 / 30 |
| | PSO + LS à stagnation | 78,76 ± 0,31 % | 83,79 ± 0,12 % | 25,9 | 30,0 / 30 |
| | PSO + polissage final | 78,76 ± 0,37 % | 83,92 ± 0,21 % | 18,9 | 27,7 / 30 |
| | **Hybride complet** | **78,76 ± 0,37 %** | **83,92 ± 0,21 %** | **19,2** | **27,7 / 30** |
| | Optuna (TPE) | 78,81 ± 0,04 % | 83,92 ± 0,21 % | 18,5 | 30,0 / 30 |

#### Comparaisons appariées du pilote

L'écart est « hybride moins concurrent » en points d'accuracy CV ; une valeur positive favorise l'hybride. Les intervalles sont des bootstrap appariés à 95 %. Holm est appliqué aux 15 comparaisons de la campagne.

| Jeu | Concurrent | Écart (pts) | IC bootstrap 95 % | $p$ nominale | $p$ Holm |
| :--- | :--- | ---: | :---: | ---: | ---: |
| Vehicle | Random | +0,590 | [0,440 ; 0,740] | 0,250 | 1,000 |
| | PSO | +0,493 | [0,149 ; 0,740] | 0,250 | 1,000 |
| | PSO + LS à stagnation | +0,493 | [0,149 ; 0,740] | 0,250 | 1,000 |
| | PSO + polissage final | 0,000 | [0,000 ; 0,000] | 1,000 | 1,000 |
| | Optuna | +0,391 | [−0,588 ; 0,881] | 0,500 | 1,000 |
| Car | Random | +0,120 | [−0,000 ; 0,289] | 0,500 | 1,000 |
| | PSO | −0,000 | [−0,072 ; 0,072] | 0,750 | 1,000 |
| | PSO + LS à stagnation | −0,000 | [−0,072 ; 0,072] | 0,750 | 1,000 |
| | PSO + polissage final | 0,000 | [0,000 ; 0,000] | 1,000 | 1,000 |
| | Optuna | −0,121 | [−0,145 ; −0,072] | 0,250 | 1,000 |
| F1 | Random | +0,076 | [0,000 ; 0,152] | 0,500 | 1,000 |
| | PSO | 0,000 | [−0,076 ; 0,076] | 1,000 | 1,000 |
| | PSO + LS à stagnation | 0,000 | [−0,076 ; 0,076] | 1,000 | 1,000 |
| | PSO + polissage final | 0,000 | [0,000 ; 0,000] | 1,000 | 1,000 |
| | Optuna | −0,051 | [−0,455 ; 0,227] | 1,000 | 1,000 |

Ce pilote **n'est pas une preuve statistique** : trois graines donnent des intervalles et des tests très peu informatifs. Avec 30 appels, le budget principal du PSO hybride est de 14 appels, dont 12 pour l'initialisation. La recherche locale déclenchée par stagnation ne s'est déclenchée dans aucun des neuf runs hybrides ; les scores « hybride complet » et « polissage final » sont identiques. Ce test court valide la chaîne d'expérimentation, mais **ne permet pas d'estimer l'apport de la recherche locale à stagnation**. L'étude suivante utilise 120 appels.

Les traces, versions des dépendances, graines, paramètres et sommes SHA-256 des fichiers d'entrée sont enregistrés dans `results/revised/*/runs.json`.

### 4.5 Étude d'ablation à 120 appels

L'étude `results/extended/` compare quatre variantes PSO sur chacun des trois jeux, avec dix graines appariées (`0..9`) et 120 appels par exécution, soit 120 exécutions. F1 utilise les fenêtres chronologiques du pilote et le test 2024 ; Vehicle et Car utilisent leurs plis stratifiés. Random Search et Optuna ne font pas partie de cette campagne. Les temps sont mesurés en parallèle avec dix tâches et ne permettent pas d'isoler la cause des différences de vitesse.

| Jeu | Méthode | Accuracy CV moyenne ± écart-type | Accuracy test moyenne ± écart-type | Temps moyen (s) | Évals uniques moy. |
| :--- | :--- | :---: | :---: | ---: | ---: |
| Vehicle | PSO | 84,97 ± 0,36 % | 83,94 ± 1,86 % | 81,6 | 120,0 |
| | PSO + LS à stagnation | 85,19 ± 0,28 % | 84,65 ± 2,06 % | 70,2 | 106,1 |
| | PSO + polissage final | 85,15 ± 0,41 % | 83,47 ± 1,76 % | 75,6 | 115,9 |
| | Hybride complet | 85,21 ± 0,41 % | 84,35 ± 2,42 % | 65,5 | 103,3 |
| Car | PSO | 99,85 ± 0,08 % | 100,00 ± 0,00 % | 68,0 | 120,0 |
| | PSO + LS à stagnation | 99,84 ± 0,10 % | 99,97 ± 0,09 % | 68,1 | 115,6 |
| | PSO + polissage final | 99,86 ± 0,07 % | 100,00 ± 0,00 % | 68,2 | 116,2 |
| | Hybride complet | 99,82 ± 0,11 % | 99,94 ± 0,12 % | 63,5 | 110,0 |
| F1 | PSO | 79,02 ± 0,26 % | 84,38 ± 0,55 % | 66,7 | 120,0 |
| | PSO + LS à stagnation | 79,05 ± 0,20 % | 84,15 ± 0,39 % | 58,9 | 111,4 |
| | PSO + polissage final | 79,02 ± 0,26 % | 84,34 ± 0,52 % | 63,0 | 115,6 |
| | Hybride complet | 79,05 ± 0,19 % | 84,20 ± 0,36 % | 56,8 | 108,6 |

Le MLP de référence atteint respectivement 78,82 %, 97,40 % et 84,97 % sur les tests Vehicle, Car et F1 ; il est évalué une seule fois. La recherche locale sur stagnation intervient dans 10/10 runs hybrides sur Vehicle, 8/10 sur Car et 8/10 sur F1 ; ces mêmes nombres valent pour la variante sans polissage final. Les traces ne garantissent pas qu'une intervention améliore nécessairement la solution.

Les neuf tests de Wilcoxon sont appariés par graine et corrigés ensemble par Holm : toutes les valeurs corrigées valent **1,0**. Face au PSO seul, les écarts moyens de CV de l'hybride sont respectivement de +0,236, −0,029 et +0,038 point sur Vehicle, Car et F1 (valeurs $p$ nominales : 0,148, 0,406 et 0,625). Les intervalles bootstrap appariés à 95 % et les autres comparaisons figurent dans `results/extended/wilcoxon.csv` : ils ne sont pas corrigés pour comparaisons multiples et leur désaccord éventuel avec Wilcoxon ne constitue pas une confirmation. **Aucune supériorité statistiquement significative n'est établie**, et l'absence de significativité ne démontre pas l'équivalence. Dix graines restent une taille limitée.

### 4.6 Visualisations des résultats

#### Campagne initiale

![Courbe de convergence de la campagne initiale sur Vehicle Silhouettes](../results/figures/convergence_vehicle.png)

![Recherche locale et exploration sur F1 dans la campagne initiale](../results/figures/exploration_exploitation_f1.png)

![Paysage exploré sur Vehicle Silhouettes dans la campagne initiale](../results/figures/landscape_vehicle.png)

#### Pilote révisé

![Convergence sur Vehicle Silhouettes dans le pilote révisé](../results/revised/figures/convergence_vehicle.png)

![Généralisation sur les jeux de test du pilote révisé](../results/revised/figures/test_generalization.png)

#### Étude d'ablation à 120 appels

![Convergence des quatre variantes PSO sur Vehicle](../results/extended/figures/convergence_vehicle.png)

![Diversité et recherches locales sur F1 dans l'étude d'ablation](../results/extended/figures/exploration_exploitation_f1.png)

---

## 5. Analyse et discussion critique

### 5.1 Campagne initiale — efficacité et vitesse

- **Gains observés, selon la métrique** : dans la campagne initiale, l'hybride gagne 5,53 points d'accuracy moyenne en test sur `vehicle` et 2,54 sur `car` par rapport au MLP de référence. Face à Random Search, il réduit l'erreur CV moyenne sur les trois jeux ; les deux valeurs p nominales sous 0,05 ne survivent pas à une correction pour comparaisons multiples. Sur `car`, Random Search et PSO pur obtiennent cependant 100 % en moyenne sur le test, contre 99,94 % pour l'hybride.
- **Temps d'optimisation mesuré** : l'hybride affiche le temps moyen le plus bas dans cette campagne sur les trois jeux (`64,1 s`, `62,8 s`, `61,2 s`), soit un temps réduit de 41 % par rapport à Random Search sur `f1`. Il calcule la CV pour `103,3` à `110,2` configurations uniques en moyenne sur `120` appels, grâce aux réponses du cache. Les mesures n'isolent pas la contribution du cache ni celle du coût d'entraînement des architectures visitées.

### 5.2 Compromis exploration / exploitation

Les figures de la campagne initiale illustrent la dynamique de recherche :

- **Exploration** : sur le tracé `f1` (graine 2), la diversité de l'essaim, mesurée par la distance moyenne au centroïde dans $[0,1]^5$, passe de 0,55 après l'initialisation à 0,25 à la 36e évaluation, puis fluctue. La projection 2D de `vehicle` (graine 0) montre les points évalués sur deux axes, sans établir une couverture de l'espace à cinq dimensions.
- **Exploitation** : les repères verticaux du tracé `f1` (48e et 96e évaluations) marquent la fin de recherches locales ayant amélioré $P_g$. Sur les dix exécutions par jeu, polissage final inclus, la recherche locale a amélioré $P_g$ dans **10 / 26** épisodes sur `vehicle`, **4 / 21** sur `car` et **12 / 22** sur `f1`.
- **Compromis de budget** : PSO seul fait neuf tours complets après l'initialisation de 12 particules. Dans l'hybride, la réserve de 16 appels laisse au plus sept tours complets après l'initialisation, et les déclenchements locaux intermédiaires peuvent encore réduire ce nombre. Le benchmark ne mesure pas séparément l'effet de cette réserve.

### 5.3 Comparaison critique avec Optuna (TPE)

Dans la campagne initiale, sous un plafond de `120` appels :

- En validation croisée, **Hybrid PSO+LS fait jeu égal voire légèrement mieux qu'Optuna TPE** sur `vehicle` (85,21 % contre 85,03 %, meilleure généralisation test `84,35 %` contre `82,47 %`), tout en étant légèrement plus rapide (`64,1 s` vs `68,9 s`).
- Optuna reste toutefois plus régulier en écart-type CV sur `vehicle` (± 0,18 % vs ± 0,41 %) et a la plus faible AUC de convergence sur `f1`. Les comparaisons Wilcoxon entre l'hybride et Optuna ne passent pas le seuil nominal. Le benchmark parallélise les exécutions indépendantes, pas les particules : une variante synchrone de PSO pourrait évaluer les particules en lot, mais modifierait l'ordre de mise à jour de $P_g$.

### 5.4 Observation scientifique sur la généralisation temporelle en Formule 1

Dans la campagne initiale sur `f1`, tous les optimiseurs améliorent l'accuracy CV **moyenne** par rapport au score de référence de 77,12 % : leurs moyennes vont de 77,30 % (Random Search) à 77,59 % (PSO pur). L'hybride atteint 77,51 % en moyenne ; son meilleur score sur dix graines s'arrondit à 77,84 %, comme celui d'Optuna. En test sur 2024, le MLP de référence obtient **84,97 %**, au-dessus des moyennes des modèles optimisés (83,95 % à 84,32 %).

La CV sur des plis mélangés ne garantit donc pas un meilleur score sur une saison future. Le pilote révisé utilise trois plis chronologiques, mais ses trois graines et son plafond de 30 appels sont insuffisants pour établir si cette modification améliore la généralisation.

### 5.5 Limites du pilote d'ablation

Dans le pilote à 30 appels, la recherche sur stagnation ne s'est pas déclenchée et l'hybride reproduit le polissage final. À 120 appels (§4.5), elle se déclenche effectivement, mais les comparaisons sur dix graines ne permettent toujours pas d'établir un avantage statistique. Une campagne plus large et indépendante serait nécessaire pour mieux estimer les effets.

---

## 6. Conclusion et perspectives

Ce projet livre un outil d'optimisation automatique des hyperparamètres (`pso-hpo`) combinant **PSO à inertie décroissante** et **recherche locale adaptative**, évalué sur trois jeux. La campagne initiale suggère des gains face au MLP par défaut, sans établir de supériorité générale sur PSO ou Optuna. L'étude d'ablation à 120 appels et dix graines utilise une validation F1 chronologique et déclenche la recherche sur stagnation, mais aucun de ses neuf tests corrigés ne démontre de supériorité de l'hybride. Sur F1, l'hybride obtient 84,20 % en moyenne sur le test 2024, contre 84,97 % pour le MLP de référence. Les trois campagnes restent distinctes.

**Perspectives d'évolution** :

1. Étendre l'ablation à au moins 30 graines et à d'autres jeux pour mieux estimer la variabilité ;
2. Étendre l'évaluation F1 par une validation glissante sur davantage de saisons et conserver une saison finale indépendante ;
3. Étendre la fonction objectif au cadre multi-objectif (compromis *Accuracy* vs *temps d'inférence / taille mémoire* pour systèmes embarqués automobiles via NSGA-II ou PSO multi-objectif).

---

## Annexe A — Fil conducteur pour l'oral

1. **Poser le problème.** Montrer les cinq hyperparamètres du §2.1 ; expliquer pourquoi le taux d'apprentissage se règle sur une échelle logarithmique et pourquoi les couches et les lots sont discrets. L'optimiseur minimise $1-\text{accuracy CV}$, sans consulter le test.
2. **Expliquer l'hybride.** Décrire comment les particules suivent leurs meilleurs points personnels et le meilleur point global. Dans la campagne initiale Vehicle, graine `0`, montrer les interventions locales enregistrées aux évaluations 48, 84 et 120. Le pilote de 30 appels ne déclenche pas la recherche sur stagnation : ne pas confondre ces deux démonstrations.
3. **Montrer la comparaison.** Dans l'application, choisir « Ablation PSO » : comparer les quatre variantes à 120 appels, afficher leurs scores et inspecter les interventions locales enregistrées. La campagne initiale conserve Random Search et Optuna séparément.
4. **Conclure sur F1.** L'ablation valide chronologiquement 2021–2023 et teste sur 2024. Son hybride obtient 84,20 % en moyenne contre 84,97 % pour la référence ; les tests corrigés ne démontrent pas de supériorité. L'application consulte uniquement des résultats enregistrés.

---

## Références bibliographiques

1. Kennedy, J., & Eberhart, R. (1995). *Particle swarm optimization*. Proceedings of ICNN'95 — International Conference on Neural Networks, pp. 1942–1948.
2. Shi, Y., & Eberhart, R. (1998). *A modified particle swarm optimizer*. IEEE International Conference on Evolutionary Computation, pp. 69–73.
3. Hooke, R., & Jeeves, T. A. (1961). *Direct search solution of numerical and statistical problems*. Journal of the ACM, 8(2), 212–229.
4. Moscato, P. (1989). *On evolution, search, optimization, genetic algorithms and martial arts: Towards memetic algorithms*. Caltech Concurrent Computation Program, Report 826.
5. Bergstra, J., & Bengio, Y. (2012). *Random search for hyper-parameter optimization*. Journal of Machine Learning Research, 13, 281–305.
6. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A next-generation hyperparameter optimization framework*. Proceedings of ACM SIGKDD, pp. 2623–2631.
7. Siebert, J. P. (1987). *Vehicle recognition using rule based methods*. Turing Institute Research Memorandum TIRM-87-018. Jeu de données : [UCI Statlog Vehicle Silhouettes, OpenML #54](https://www.openml.org/d/54), consulté le 7 décembre 2026.
8. Bohanec, M., & Rajkovic, V. (1988). *Knowledge acquisition and explanation for multi-attribute decision making*. 8th International Workshop on Expert Systems. Jeu de données : [UCI Car Evaluation, OpenML #21](https://www.openml.org/d/21), consulté le 7 décembre 2026.
9. Projet F1DB. [*F1DB — Formula 1 Database*](https://github.com/f1db/f1db). Archive `f1db-csv.zip` (dernière version) téléchargée le 7 décembre 2026 ; saisons 2018–2024 utilisées.
10. Daachi, B. (2026). *Supports de cours et TP — Optimisation et Théorie de la Décision (PSO, Recuit Simulé, Recherche Tabou, Algorithmes Génétiques, Gradient)*. Université Paris 8, Master 1 CSSD.
11. Clerc, M., & Kennedy, J. (2002). *The particle swarm — explosion, stability, and convergence in a multidimensional complex space*. IEEE Transactions on Evolutionary Computation, 6(1), 58–73.
12. Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). *Algorithms for hyper-parameter optimization*. Advances in Neural Information Processing Systems, 24.
13. Université Paris 8 (28 novembre 2026). *Optimisation et Théorie de la Décision — Énoncé de projet*, `Projet.pdf`, p. 1, 9–10 et 12–13. Document local consulté le 15 décembre 2026.
