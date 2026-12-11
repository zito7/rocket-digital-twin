# Jumeau numérique de fusée 🚀

*English summary below.*

Un simulateur n'a de valeur que s'il colle au réel. Ce projet prend **de vraies données d'altimètre** de deux fusées
étudiantes, **identifie** la traînée et la poussée réelles par moindres carrés, puis **prédit l'apogée avant qu'elle n'arrive**,
à partir des premières secondes de vol.

**▶ Démo en ligne : [https://zito7.github.io/rocket-digital-twin/](https://zito7.github.io/rocket-digital-twin/)**

La démo tourne **entièrement dans ton navigateur** : Python compilé en WebAssembly ([stlite](https://github.com/whitphx/stlite)),
servi par GitHub Pages. Pas de serveur, donc rien qui s'endort : elle est toujours en ligne. Le premier chargement prend
~20 s (le temps de télécharger Python), ensuite c'est instantané.

![Le jumeau en direct sur le vol Bella Lui](docs/jumeau-bella-lui.png)

## Résultats sur les vols réels

| Vol | Apogée réelle | Ajustement complet | Erreur moyenne (RMS) | Prédiction anticipée |
|---|---|---|---|---|
| **Bella Lui**, EPFL Rocket Team, 2020 (AeroTech K828FJ, Mach 0,25) | 459 m | Cd = 0,397 ± 0,028, poussée × 1,007 | 1,7 m | à 1,2 % près avec 4,5 s de données, **6 s avant l'apogée** |
| **NDRT 2020**, Notre Dame Rocketry Team (Cesaroni L1395, Mach 0,51) | 1 320 m | Cd = 0,269 ± 0,003, poussée × 0,913 | 3,1 m | à 2,8 % près avec 7,5 s de données, **10 s avant l'apogée** |

Le graphique de convergence de l'application montre l'erreur de prédiction qui fond à mesure que les données arrivent.

## Le modèle

- **Dynamique** : point matériel dans le plan vertical, `m·dv/dt = k·T(t)·û − ½ρv²·Cd·A·û − m·g·ẑ`, rampe de lancement imposée.
- **Moteur** : courbe de poussée certifiée (format RASP `.eng`), masse qui diminue au prorata de l'impulsion délivrée.
- **Air** : atmosphère standard (ISA) depuis l'altitude du site.
- **Identification** : `Cd`, `k` (poussée réelle / certifiée) et un décalage d'horloge `t0`, par `scipy.optimize.least_squares`,
  avec un *a priori* de ±3 % sur la poussée. Les incertitudes (±1σ) viennent du jacobien.

## Ce que j'ai appris des données

- À Mach 0,25 (Bella Lui), la traînée pèse moins de 5 % de la poussée : une erreur de 0,3 % sur la poussée ressemble à une
  erreur de 8 % sur Cd. Le test sur données synthétiques le montre, d'où l'incertitude de ±0,03 sur Cd.
- À Mach 0,5 (NDRT), Cd est déterminé à ±0,003, mais le meilleur ajustement demande ~9 % de poussée en moins que la courbe
  certifiée. Piste : un Cd qui varie avec le Mach et le retard du baromètre, absents de ce modèle.

## Validation (11 tests, `pytest`)

- Densité ISA et impulsion totale des deux moteurs (à 3 % de la certification).
- Sans traînée, la phase balistique suit exactement `v² = 2·g·h`.
- **Données synthétiques** (vrais paramètres connus + 1,5 m de bruit) : chaque paramètre est retrouvé dans ±2σ, et l'erreur
  résiduelle égale le bruit.
- La traînée est mieux identifiée sur le vol le plus rapide.
- Reproduction des deux vols réels (RMS < 3 m et < 5 m) et prédictions anticipées de l'apogée.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py      # version classique
python -m http.server               # version navigateur : ouvrir http://localhost:8000
pytest -q
python scripts/convergence.py   # recalcule le graphique de convergence
```

## Données et crédits

Les enregistrements de vol, les masses et les fichiers moteurs viennent du dépôt open source
[RocketPy](https://github.com/RocketPy-Team/RocketPy) (licence MIT), qui les publie avec l'accord de l'**EPFL Rocket Team**
et du **Notre Dame Rocketry Team**. Le simulateur et l'identification de ce dépôt sont écrits de zéro.

---

## English summary

A rocket digital twin: a point-mass flight model whose drag coefficient, thrust scale and clock offset are identified by
nonlinear least squares on **real altimeter data** from two student rockets (EPFL's Bella Lui and NDRT 2020). It reproduces
both flights to 1.7 m and 3.1 m RMS and predicts apogee within ~1–3 % using only the first seconds of flight, 6 to 10 s
before apogee. Parameter uncertainties come from the Jacobian, and a synthetic-data test checks that true parameters are
recovered within ±2σ. Bilingual FR / EN Streamlit interface. Flight data courtesy of RocketPy (MIT).

Lenz Joseph, Polytechnique Montréal. MIT license.
