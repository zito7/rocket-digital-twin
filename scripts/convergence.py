"""Précalcule comment la prédiction d'apogée converge à mesure que les données arrivent.

Écrit data/flights/convergence.json : le graphique de convergence et le curseur de l'appli s'en
servent, ce qui rend la démo instantanée même quand Python tourne dans le navigateur.
Utilisation : python scripts/convergence.py   (compte quelques minutes, va te chercher un café)
"""
import json
import numpy as np
from rocket_twin.model import DATA, fit, flights, load_flight

out = {}
for key in flights():
    r, t, z = load_flight(key)
    t_apo = float(t[np.argmax(z)])
    cuts = np.arange(round(r.motor.burn_time + 0.5, 1), t_apo + 0.01, 0.5)
    rows = []
    for c in cuts:
        f = fit(r, t, z, until_s=float(c))
        rows.append({"until_s": round(float(c), 2), "apogee_pred": round(f.apogee_pred, 2),
                     "cd": round(f.cd, 5), "k_thrust": round(f.k_thrust, 5), "t0": round(f.t0, 4),
                     "sigma": [round(x, 5) for x in f.sigma], "rmse": round(f.rmse, 3), "n": f.n_points})
        print(key, c, round(f.apogee_pred, 1))
    out[key] = {"apogee_real": float(z.max()), "t_apogee": t_apo, "rows": rows}
(DATA / "convergence.json").write_text(json.dumps(out, indent=1))
