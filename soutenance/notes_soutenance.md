# Fiche Soutenance — Projet 11 (`pso-hpo`)

**Timing :** 11 min slides + 3 min démo Streamlit  
**Avant :** `soutenance.pdf` plein écran · `uv run streamlit run app.py` déjà ouvert · **jamais de `benchmark` en live**

---

## Slides (`1` → `13`)

### `1` Titre *(20s)*
- **Sujet 11** — `MLPClassifier` · PSO + recherche locale
- Protocole reproductible, **budget égal** (`120` appels)

### `2` Problème & objectif *(45s)*
- Hyperparamètres fixés **avant** entraînement ≠ poids (gradient)
- Boîte noire, sans gradient, coût = $K$ plis CV
- Minimiser $1 - \text{Acc}_{\text{CV}}$ · ⚠️ **$X_{\text{test}}$ jamais touché**

### `3` Espace mixte $[0, 1]^5$ *(45s)*
- **Log :** `lr` ($10^{-4}\text{–}10^{-1}$) · `alpha` ($10^{-5}\text{–}10^{-1}$)
- **Discret :** couches `1–3` (pas 1) · neurones `16–128` (pas 8) · lots `16–256` (pas 16)
- Cube $[0,1]^5$ → vitesses isotropes + échelle log uniforme

### `4` PSO vs TP du S7 *(50s)*
- **12 particules** · $c_1=c_2=1{,}5$ · $w: \mathbf{0{,}9 \to 0{,}4}$ · $v_{\max}=0{,}25$
- **Projet :** vitesses init aléatoires · bords absorbants · arrêt **budget**
- **TP :** vitesses nulles · $w$ fixe · arrêt stagnation

### `5` Cycle hybride mémétique *(1m15)*
- **01 Essaim** (12 part.) → **02 Stagnation** (`2` tours, $<10^{-12}$) → **03 Pattern Search** ($\le 12$ appels, $\delta=0{,}08$) → **04 Réinjection** lamarckienne (pire part., $V\leftarrow 0$) → **05 Polissage** (`16` réservés, $\delta=0{,}04$)
- ⚠️ **Cache hits comptés** dans le plafond `120`

### `6` 3 jeux & anti-leakage *(1m)*
- **Vehicle** : 846×18, 4 classes, 80/20, 5 plis
- **Car** : 1 728×6 cat., 4 classes déséquilibrées, 80/20, 5 plis
- **F1** : 2 979×14, top-10, train `2018–23` / test **`2024`**
- **Anti-fuite :** `Pipeline` par pli · `.shift(1)` + agrégat écurie
- ⚠️ F1 chrono (`2021–23`) = pilote + ablation, **pas** campagne initiale

### `7` Campagne initiale — **TEST ($X_{\text{test}}$)** *(1m15)*
- 10 graines · 120 appels · **métrique = TEST**
- **Vehicle :** Hybride **84,35 %** ($\pm 2{,}42$) vs MLP **78,82 %** (**+5,53 pts**) · PSO 83,94 % · Optuna 82,47 %
- **Car :** Random/PSO **100 %** · Hybride 99,94 % (F1-macro : 93,93 % → 99,71 %)
- **F1 :** MLP **84,97 %** > optimiseurs (83,95–84,32 %)
- ⚠️ Distinguer **+5,53 vs MLP** et **+0,41 vs PSO** · Holm non signif. (`0,334`)
- *→ Transition : « On passe du TEST à la **VALIDATION CV** avec F1 chronologique. »*

### `8` Ablation — **VALIDATION CV** *(1m)*
- 4 variantes PSO · 10 graines · 120 appels · **métrique = CV**
- **Vehicle :** Hybride **85,21 %** vs PSO **84,97 %** (`+0,24 pt`)
- **Car :** Polissage **99,86 %** · Hybride 99,82 %
- **F1 :** Stagnation & Hybride **79,05 %** vs PSO 79,02 %
- Stagnation déclenchée : **10/10 · 8/10 · 8/10**
- ⚠️ **Holm = `1,0`** : **2–8 ex-æquo / 10** → rejet mathématiquement impossible · non-signif. ≠ équivalence

### `9` Convergence Vehicle *(45s)*
- Moyenne $\pm 1$ écart-type (10 graines)
- Chute rapide sous MLP défaut (**`0,2071`**)
- Bandes chevauchantes → gain serré (`+0,24 pt` vs PSO)

### `10` Hybride F1 — graine 0 *(1m)*
- Bleu = diversité · Orange = meilleure erreur CV
- **Bandeaux verts `[37..48]` `[73..84]`** = épisodes locaux avec gain (trait = **fin**)
- **Bandeau gris `[105..120]`** = polissage sans gain → intervention pas toujours utile

### `11` Paradoxe F1 2024 *(1m)*
- CV chrono : Hybride **79,05 %** > MLP **78,11 %**
- Test 2024 : MLP **84,97 %** > Hybride **84,20 %**
- ***Regime shift* 2024 :** `grid <= 10` passe **74,8 % → 83,7 %** (`corr` `−0,562 → −0,697`, NaN circuit → `5,2 %`) → sur-adaptation au bruit `2018–23`

### `12` Bilan & perspectives *(45s)*
- Package `pso-hpo` + **94 tests verts** + viewer lecture seule
- **8–14 % de cache hits** locaux (dès $\delta < 1/15$) = auto-handicap budgétaire
- **Suites :** sauter clés en cache · **30+ graines** · F1 multi-saisons

### `13` Sources & transparence IA *(20s)*
- Cours (`Projet.pdf`, TP PSO) + PSO / Hooke-Jeeves / Random / Optuna
- **Antigravity + Copilot** déclarés + prompts en **Annexe IA**

---

## Démo Streamlit *(3 min)*

1. **Campagne :** `Ablation PSO · 10 graines · 120 appels` → **Jeu :** `Vehicle Silhouettes`
2. **Courbe moyenne :** montrer chute sous `0,2071` + paliers
3. **Toggle `Inspecter les recherches locales`** (graine `0`) → **`48` = `Oui` (vert)** vs **`84` = `Non` (gris)**
4. **Métriques :** **`+5,53 pts` vs MLP** (carte) ≠ **`+0,24 pt` CV vs PSO** (tableau)
5. **Switch `Formule 1` :** montrer `validation chronologique expansive` + test `84,20 %` vs `84,97 %`
6. **Expander `Tests statistiques et figures` :** montrer Holm `1,0` + figure archivée (zéro calcul live)

---

## Anti-sèche Jury *(1 ligne = 1 réponse)*

- **Pourquoi PSO vs gradient ?** → Score CV non dérivable + variables discrètes à paliers (boîte noire).
- **Slide 10 : traits verts à droite des baisses ?** → Trait = **fin** de l'épisode (`eval_idx`) ; gain *pendant* le bandeau vert.
- **Pourquoi Holm = `1,0` ?** → Trajectoires partagées → **2–8 ex-æquo / 10** ($n_{\text{eff}} \le 8 \implies p_{\text{Holm,min}} \ge 0{,}0703$).
- **Pourquoi hybride plus rapide (`64,1s`) ?** → **8–14 % cache hits** ($\delta < 1/15$ fige le pas discret, revisites comptées = auto-handicap).
- **Car à `100 %` malgré déséquilibre ?** → F1-macro test confirmé : MLP `93,93 %` → PSO `100 %` / Hybride `99,71 %`.
- **Pourquoi MLP `max_iter=100` ?** → Sujet 11 impose ces 5 HP ; `max_iter=100` (`n_iter_no_change=8`) borne le coût `120 × 10`.
- **Optuna TPE ?** → Modélise bonnes vs autres configs ($l(x), g(x)$), maximise $l(x)/g(x)$.
- **Part perso vs IA ?** → Choix sujet/données/protocole, lancement campagnes, audit anti-fuite & `94` tests ; Antigravity + Copilot = assistants (Annexe IA).
