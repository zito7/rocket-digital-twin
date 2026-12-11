"""Le « jumeau numérique » d'une fusée : un modèle de vol dont on règle les inconnues sur un vrai vol.

Le modèle (plan vertical, x vers l'aval, z vers le haut) :
    m(t) dv/dt = T(t) * u - D * u - m g z_chapeau,      D = 1/2 rho(z) |v|² Cd A
avec u le vecteur unitaire de la vitesse (incidence nulle une fois sortie de la rampe), une rampe
qui impose la direction au départ, l'air ISA à partir de l'altitude du site, et une masse qui baisse
au prorata de l'impulsion déjà livrée.

Trois paramètres sont identifiés sur le vol : le coefficient de traînée ``cd``, un facteur de poussée
``k_thrust`` (un vrai moteur s'écarte de quelques % de sa courbe certifiée) et un petit décalage
``t0`` entre l'horloge de l'altimètre et l'allumage. Bref : on laisse les données parler.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

G = 9.80665
def _find_data() -> Path:
    here = Path(__file__).resolve()
    for cand in (here.parents[2] / "data" / "flights", here.parents[1] / "data" / "flights", Path.cwd() / "data" / "flights"):
        if (cand / "flights.json").exists():
            return cand
    return here.parents[2] / "data" / "flights"


DATA = _find_data()


# ---------------------------------------------------------------- atmosphère
def isa_density(h_m: float) -> float:
    t = 288.15 - 0.0065 * h_m
    p = 101325.0 * (t / 288.15) ** 5.25588
    return p / (287.05 * t)


# ---------------------------------------------------------------- moteur
@dataclass
class Motor:
    """Un moteur à poudre lu depuis un fichier RASP ``.eng`` (le format de thrustcurve.org, vieux mais increvable)."""

    name: str
    t: np.ndarray
    thrust: np.ndarray
    impulse_cum: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.t[0] > 0:
            self.t = np.r_[0.0, self.t]
            self.thrust = np.r_[0.0, self.thrust]
        seg = 0.5 * (self.thrust[1:] + self.thrust[:-1]) * np.diff(self.t)
        self.impulse_cum = np.r_[0.0, np.cumsum(seg)]

    @property
    def total_impulse(self) -> float:
        return float(self.impulse_cum[-1])

    @property
    def burn_time(self) -> float:
        return float(self.t[-1])

    def force(self, t: float) -> float:
        return float(np.interp(t, self.t, self.thrust, left=0.0, right=0.0))

    def burned_fraction(self, t: float) -> float:
        return float(np.interp(t, self.t, self.impulse_cum, left=0.0, right=self.total_impulse)) / self.total_impulse

    @classmethod
    def from_eng(cls, path: Path) -> "Motor":
        rows, name = [], None
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            parts = line.split()
            if name is None:
                name = parts[0]
                continue
            rows.append((float(parts[0]), float(parts[1])))
        t, f = np.array(rows).T
        return cls(name, t, f)


# ---------------------------------------------------------------- fusée et vol
@dataclass
class Rocket:
    name: str
    dry_mass: float          # kg, fusée sans moteur
    motor_dry: float         # kg, carcasse du moteur
    propellant: float        # kg, la poudre
    radius: float            # m
    motor: Motor
    rail: float              # m, longueur de rampe
    inclination: float       # degrés par rapport à l'horizontale
    elevation: float         # m, altitude du site de lancement
    cd_nominal: float

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    @property
    def liftoff_mass(self) -> float:
        return self.dry_mass + self.motor_dry + self.propellant


@dataclass
class Trajectory:
    t: np.ndarray
    z: np.ndarray       # altitude au-dessus de la rampe, m
    x: np.ndarray       # distance horizontale, m
    v: np.ndarray       # vitesse, m/s
    mach: np.ndarray
    apogee: float
    t_apogee: float
    max_speed: float
    rail_exit_speed: float


def simulate(r: Rocket, cd: float, k_thrust: float = 1.0, t_end: float = 60.0) -> Trajectory:
    th = math.radians(r.inclination)
    ux, uz = math.cos(th), math.sin(th)

    def mass(t):
        return r.dry_mass + r.motor_dry + r.propellant * (1 - r.motor.burned_fraction(t))

    def rhs(t, y):
        x, z, vx, vz = y
        v = math.hypot(vx, vz)
        m = mass(t)
        thrust = k_thrust * r.motor.force(t)
        rho = isa_density(r.elevation + max(z, 0.0))
        drag = 0.5 * rho * v * v * cd * r.area
        on_rail = (x * ux + z * uz) < r.rail
        if on_rail:
            a = (thrust - drag) / m - G * uz
            a = max(a, 0.0)
            return [vx, vz, a * ux, a * uz]
        ex, ez = (vx / v, vz / v) if v > 1e-6 else (ux, uz)
        return [vx, vz, (thrust - drag) * ex / m, (thrust - drag) * ez / m - G]

    def ground(t, y):
        return y[1] + 1.0 if t > 1.0 else 1.0
    ground.terminal, ground.direction = True, -1

    def apogee(t, y):
        return y[3] if t > 0.5 else 1.0
    apogee.terminal, apogee.direction = False, -1

    # on intègre 4 s après l'apogée : sinon les derniers points mesurés n'ont rien en face
    # et l'ajustement les punit pour rien (bug vécu, d'où ce commentaire)
    first = solve_ivp(rhs, (0, t_end), [0, 0, 0, 0], events=(apogee, ground), max_step=0.02, rtol=1e-7, atol=1e-6)
    t_stop = min(first.t_events[0][0] + 4.0, t_end) if first.t_events[0].size else first.t[-1]
    sol = solve_ivp(rhs, (0, t_stop), [0, 0, 0, 0], max_step=0.02, rtol=1e-7, atol=1e-6)
    t = sol.t
    x, z, vx, vz = sol.y
    v = np.hypot(vx, vz)
    a_snd = np.sqrt(1.4 * 287.05 * (288.15 - 0.0065 * (r.elevation + np.maximum(z, 0))))
    s_rail = x * ux + z * uz
    i_rail = int(np.argmax(s_rail >= r.rail)) if (s_rail >= r.rail).any() else len(t) - 1
    return Trajectory(t, z, x, v, v / a_snd, float(z.max()), float(t[np.argmax(z)]), float(v.max()), float(v[i_rail]))


# ---------------------------------------------------------------- données et ajustement
@lru_cache(maxsize=None)
def flights() -> dict:
    return json.loads((DATA / "flights.json").read_text(encoding="utf-8"))


def load_flight(key: str) -> tuple[Rocket, np.ndarray, np.ndarray]:
    f = flights()[key]
    motor = Motor.from_eng(DATA / f["motor"])
    r = Rocket(f["name"], f["dry_mass_kg"], f["motor_dry_kg"], f["propellant_kg"], f["radius_m"], motor,
               f["rail_m"], f["inclination_deg"], f["elevation_m"], f["cd_nominal"])
    import csv
    rows = list(csv.DictReader(open(DATA / f["data"], encoding="utf-8")))
    t = np.array([float(x["t_s"]) for x in rows])
    z = np.array([float(x["alt_m"]) for x in rows])
    return r, t, z


def ascent_window(t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Indices du décollage à l'apogée. La descente se fait sous parachute : hors sujet ici."""
    return np.arange(0, int(np.argmax(z)) + 1)


def predict_altitude(r: Rocket, cd: float, k: float, t0: float, t_query: np.ndarray) -> np.ndarray:
    tr = simulate(r, cd, k)
    return np.interp(t_query - t0, tr.t, tr.z, left=0.0, right=np.nan)


@dataclass
class Fit:
    cd: float
    k_thrust: float
    t0: float
    rmse: float
    sigma: tuple          # incertitude à 1 sigma sur (cd, k_thrust, t0), tirée du jacobien
    apogee_pred: float
    apogee_real: float
    n_points: int


def fit(r: Rocket, t: np.ndarray, z: np.ndarray, until_s: float | None = None) -> Fit:
    """Identifie (cd, k_thrust, t0) par moindres carrés non linéaires sur l'altitude mesurée.

    Avec ``until_s``, on ne garde que les données reçues avant cet instant : le jumeau doit alors
    *prédire* la suite du vol, apogée comprise. C'est là que ça devient intéressant.
    """
    idx = ascent_window(t, z)
    tt, zz = t[idx], z[idx]
    if until_s is not None:
        keep = tt <= until_s
        tt, zz = tt[keep], zz[keep]

    def res(p):
        cd, k, t0 = p
        zp = predict_altitude(r, cd, k, t0, tt)
        err = np.where(np.isfinite(zp), zp - zz, 50.0)
        # a priori : un moteur certifié livre son impulsion nominale à quelques % près (1 sigma = 3 %).
        # Poids : comme 10 points d'altimètre à 2 m de bruit. Sans ça, Cd et k se renvoient la balle.
        prior = (k - 1.0) / 0.03 * 2.0 * math.sqrt(10)
        return np.r_[err, prior]

    sol = least_squares(res, x0=[r.cd_nominal, 1.0, 0.0], bounds=([0.1, 0.85, -0.6], [1.5, 1.15, 0.6]),
                        x_scale=[0.1, 0.05, 0.1], diff_step=1e-3)
    cd, k, t0 = sol.x
    tr = simulate(r, cd, k)
    rmse = float(np.sqrt(np.mean(sol.fun[:-1] ** 2)))
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * rmse ** 2
        sigma = tuple(float(x) for x in np.sqrt(np.clip(np.diag(cov), 0, None)))
    except np.linalg.LinAlgError:
        sigma = (float("nan"),) * 3
    return Fit(float(cd), float(k), float(t0), rmse, sigma, tr.apogee, float(z.max()), len(tt))
