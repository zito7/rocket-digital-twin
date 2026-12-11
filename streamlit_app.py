"""Jumeau numérique de fusée : l'interface Streamlit (FR / EN)."""
from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from rocket_twin.model import DATA, fit, flights, load_flight, simulate

st.set_page_config(page_title="Jumeau numérique de fusée", page_icon="🚀", layout="wide")

TXT = {
    "fr": {
        "title": "Jumeau numérique de fusée",
        "intro": ("Un simulateur n'a de valeur que s'il colle au réel. Ici, mon modèle de vol est **identifié sur de vraies données "
                  "d'altimètre** de deux fusées étudiantes : il retrouve la traînée et la poussée réelles, puis **prédit l'apogée "
                  "avant qu'elle n'arrive**."),
        "flight": "Vol réel", "tab_live": "Le jumeau en direct", "tab_play": "Jouer avec le modèle", "tab_how": "Comment ça marche",
        "until": "Données d'altimètre reçues jusqu'à t = (s)", "real": "Altitude mesurée", "received": "Données reçues",
        "twin": "Prédiction du jumeau", "apo_pred": "Apogée prédite", "apo_real": "Apogée réelle", "err": "Erreur",
        "before": "Prédite {s:.1f} s avant l'apogée", "cd": "Coefficient de traînée Cd", "k": "Poussée réelle / certifiée",
        "conv_t": "Convergence : erreur sur l'apogée selon les données reçues", "conv_x": "Données reçues jusqu'à (s)", "conv_y": "Erreur (%)",
        "fitting": "Le jumeau s'ajuste aux données…", "t": "Temps (s)", "z": "Altitude au-dessus de la rampe (m)",
        "play_cd": "Cd", "play_k": "Facteur de poussée", "play_res": "Apogée simulée : **{a:.0f} m** (réelle : {r:.0f} m, écart {e:+.1f} %).",
        "sim": "Simulation", "nominal": "Valeurs de conception : Cd = {cd:.2f}, poussée certifiée",
        "team": "Équipe", "motor": "Moteur", "mass": "Masse au décollage", "vmax": "Vitesse max",
        "how": """
**Le modèle**

- Point matériel dans le plan vertical : `m·dv/dt = T·k·û − ½ρv²·Cd·A·û − m·g·ẑ`, rampe de lancement imposée, angle d'attaque nul ensuite.
- Poussée : courbe certifiée du moteur (format RASP `.eng`), mise à l'échelle par `k`. La masse baisse au prorata de l'impulsion délivrée.
- Air : atmosphère standard (ISA) à partir de l'altitude du site de lancement.

**L'identification**

Trois inconnues, `Cd`, `k` et un petit décalage d'horloge `t0`, sont trouvées par **moindres carrés non linéaires** (SciPy)
sur l'altitude mesurée jusqu'à l'apogée. Un *a priori* dit qu'un moteur certifié livre sa poussée nominale à ±3 % près.
L'incertitude (±1σ) vient du jacobien : elle reflète le bruit des mesures, pas les simplifications du modèle.

**Ce que montrent les données**

- Bella Lui (Mach 0,25) : à cette vitesse la traînée pèse moins de 5 % de la poussée, donc Cd est moins bien déterminé (±0,03).
- NDRT 2020 (Mach 0,5) : la traînée compte davantage et Cd est déterminé à ±0,003. Le meilleur ajustement demande ~9 % de poussée
  en moins que la courbe certifiée, ou un modèle plus riche (Cd variant avec Mach, retard du baromètre).

**Validé par 11 tests automatisés** : densité ISA, impulsion des moteurs, solution exacte sans traînée, données synthétiques
dont les vrais paramètres sont retrouvés dans ±2σ, et prédictions sur les deux vols réels.

**Données** : vols publiés dans le dépôt open source RocketPy (licence MIT) par l'EPFL Rocket Team et le Notre Dame Rocketry Team.
""",
    },
    "en": {
        "title": "Rocket digital twin",
        "intro": ("A simulator is only worth something if it matches reality. Here my flight model is **identified on real altimeter "
                  "data** from two student rockets: it recovers the real drag and thrust, then **predicts apogee before it happens**."),
        "flight": "Real flight", "tab_live": "The live twin", "tab_play": "Play with the model", "tab_how": "How it works",
        "until": "Altimeter data received up to t = (s)", "real": "Measured altitude", "received": "Data received",
        "twin": "Twin prediction", "apo_pred": "Predicted apogee", "apo_real": "Real apogee", "err": "Error",
        "before": "Predicted {s:.1f} s before apogee", "cd": "Drag coefficient Cd", "k": "Real / certified thrust",
        "conv_t": "Convergence: apogee error vs. data received", "conv_x": "Data received up to (s)", "conv_y": "Error (%)",
        "fitting": "The twin is fitting the data…", "t": "Time (s)", "z": "Altitude above the pad (m)",
        "play_cd": "Cd", "play_k": "Thrust factor", "play_res": "Simulated apogee: **{a:.0f} m** (real: {r:.0f} m, off by {e:+.1f} %).",
        "sim": "Simulation", "nominal": "Design values: Cd = {cd:.2f}, certified thrust",
        "team": "Team", "motor": "Motor", "mass": "Lift-off mass", "vmax": "Max speed",
        "how": """
**The model**

- Point mass in the vertical plane: `m·dv/dt = T·k·û − ½ρv²·Cd·A·û − m·g·ẑ`, constrained on the launch rail, zero angle of attack afterwards.
- Thrust: the motor's certified curve (RASP `.eng` format), scaled by `k`. Mass drops in proportion to the impulse delivered.
- Air: International Standard Atmosphere from the launch-site elevation.

**Identification**

Three unknowns, `Cd`, `k` and a small clock offset `t0`, are found by **nonlinear least squares** (SciPy) on the measured
altitude up to apogee. A prior says a certified motor delivers its nominal thrust within ±3 %.
The uncertainty (±1σ) comes from the Jacobian: it reflects measurement noise, not the model's simplifications.

**What the data shows**

- Bella Lui (Mach 0.25): at that speed drag is under 5 % of thrust, so Cd is less certain (±0.03).
- NDRT 2020 (Mach 0.5): drag matters more and Cd is pinned to ±0.003. The best fit needs ~9 % less thrust than the
  certified curve, or a richer model (Mach-dependent Cd, barometer lag).

**Checked by 11 automated tests**: ISA density, motor impulse, exact drag-free solution, synthetic data whose true parameters
are recovered within ±2σ, and predictions on both real flights.

**Data**: flights published in the open-source RocketPy repository (MIT license) by EPFL Rocket Team and Notre Dame Rocketry Team.
""",
    },
}

c_title, c_lang = st.columns([6, 1])
with c_lang:
    lang = st.segmented_control("lang", ["FR", "EN"], default="FR", label_visibility="collapsed") or "FR"
L = TXT[lang.lower()]
with c_title:
    st.title(L["title"])
st.markdown(L["intro"])

F = flights()
key = st.radio(L["flight"], list(F), horizontal=True, format_func=lambda k: f"{F[k]['name']} · {F[k]['team']} · {F[k]['date']}")
rocket, t_data, z_data = load_flight(key)
info = F[key]
conv = json.loads((DATA / "convergence.json").read_text())[key]
t_apo = conv["t_apogee"]

nominal = simulate(rocket, rocket.cd_nominal)
c1, c2, c3, c4 = st.columns(4)
c1.metric(L["team"], info["team"])
c2.metric(L["motor"], rocket.motor.name)
c3.metric(L["mass"], f"{rocket.liftoff_mass:.1f} kg")
c4.metric(L["vmax"], f"{nominal.max_speed:.0f} m/s (Mach {nominal.mach.max():.2f})")

LAYOUT = dict(paper_bgcolor="#0b111c", plot_bgcolor="#0f1726", font=dict(color="#e6edf3"), margin=dict(l=10, r=10, t=40, b=10),
              legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"))


@st.cache_data(show_spinner=False, max_entries=128)
def fit_until(key, until):
    """Ajustement précalculé si dispo (instantané, même dans le navigateur), sinon calcul en direct."""
    from rocket_twin.model import Fit
    r, t, z = load_flight(key)
    pre = {row["until_s"]: row for row in json.loads((DATA / "convergence.json").read_text())[key]["rows"]}
    row = pre.get(round(until, 2))
    if row and "t0" in row:
        f = Fit(row["cd"], row["k_thrust"], row["t0"], row["rmse"], tuple(row["sigma"]), row["apogee_pred"], float(z.max()), row["n"])
    else:
        f = fit(r, t, z, until_s=until)
    tr = simulate(r, f.cd, f.k_thrust)
    return f, tr.t + f.t0, tr.z


tab_live, tab_play, tab_how = st.tabs([L["tab_live"], L["tab_play"], L["tab_how"]])

with tab_live:
    lo = float(conv["rows"][0]["until_s"])
    until = st.slider(L["until"], lo, float(round(t_apo, 1)), float(round(min(lo + 2.0, t_apo), 1)), 0.5)
    with st.spinner(L["fitting"]):
        f, tt, zz = fit_until(key, float(until))
    err = (f.apogee_pred - f.apogee_real) / f.apogee_real
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(L["apo_pred"], f"{f.apogee_pred:.0f} m", f"{err:+.1%} " + L["err"].lower(), delta_color="off")
    m2.metric(L["apo_real"], f"{f.apogee_real:.0f} m", L["before"].format(s=max(t_apo - until, 0)), delta_color="off")
    m3.metric(L["cd"], f"{f.cd:.3f} ± {f.sigma[0]:.3f}")
    m4.metric(L["k"], f"{f.k_thrust:.3f} ± {f.sigma[1]:.3f}")

    asc = t_data <= t_apo + 3
    rec = t_data <= until
    fig = go.Figure()
    fig.add_scatter(x=t_data[asc], y=z_data[asc], mode="markers", name=L["real"], marker=dict(color="#3a4658", size=4))
    fig.add_scatter(x=t_data[rec], y=z_data[rec], mode="markers", name=L["received"], marker=dict(color="#4DA3FF", size=5))
    fig.add_scatter(x=tt, y=zz, mode="lines", name=L["twin"], line=dict(color="#FF8A3D", width=3))
    fig.add_vline(x=until, line=dict(color="#4DA3FF", dash="dot"))
    fig.add_hline(y=f.apogee_real, line=dict(color="#5FD3B0", dash="dash"), annotation_text=L["apo_real"], annotation_font_color="#5FD3B0")
    fig.update_layout(height=460, xaxis_title=L["t"], yaxis_title=L["z"], **LAYOUT)
    st.plotly_chart(fig, width="stretch")

    xs = [r["until_s"] for r in conv["rows"]]
    ys = [100 * (r["apogee_pred"] - conv["apogee_real"]) / conv["apogee_real"] for r in conv["rows"]]
    cf = go.Figure()
    cf.add_hrect(y0=-2, y1=2, fillcolor="#5FD3B0", opacity=0.12, line_width=0)
    cf.add_scatter(x=xs, y=ys, mode="lines+markers", line=dict(color="#FF8A3D"), name=L["err"])
    cf.add_vline(x=until, line=dict(color="#4DA3FF", dash="dot"))
    cf.update_layout(title=L["conv_t"], height=300, xaxis_title=L["conv_x"], yaxis_title=L["conv_y"], showlegend=False, **LAYOUT)
    st.plotly_chart(cf, width="stretch")

with tab_play:
    cA, cB = st.columns(2)
    cd = cA.slider(L["play_cd"], 0.10, 1.00, float(rocket.cd_nominal), 0.01)
    k = cB.slider(L["play_k"], 0.85, 1.15, 1.00, 0.01)
    st.caption(L["nominal"].format(cd=rocket.cd_nominal))
    tr = simulate(rocket, cd, k)
    st.markdown(L["play_res"].format(a=tr.apogee, r=z_data.max(), e=100 * (tr.apogee - z_data.max()) / z_data.max()))
    fig = go.Figure()
    asc = t_data <= t_apo + 3
    fig.add_scatter(x=t_data[asc], y=z_data[asc], mode="markers", name=L["real"], marker=dict(color="#4DA3FF", size=4))
    fig.add_scatter(x=tr.t, y=tr.z, mode="lines", name=L["sim"], line=dict(color="#FF8A3D", width=3))
    fig.update_layout(height=440, xaxis_title=L["t"], yaxis_title=L["z"], **LAYOUT)
    st.plotly_chart(fig, width="stretch")

with tab_how:
    st.markdown(L["how"])
