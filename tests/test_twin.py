import math

import numpy as np
import pytest

from rocket_twin.model import Motor, DATA, fit, isa_density, load_flight, simulate


def test_isa_density():
    assert isa_density(0) == pytest.approx(1.225, rel=1e-3)
    assert isa_density(1000) == pytest.approx(1.1117, rel=2e-3)


@pytest.mark.parametrize("fname, impulse", [("AeroTech_K828FJ.eng", 2072), ("Cesaroni_4895L1395-P.eng", 4895)])
def test_motor_total_impulse_matches_certification(fname, impulse):
    m = Motor.from_eng(DATA / fname)
    assert m.total_impulse == pytest.approx(impulse, rel=0.03)


def test_vacuum_vertical_flight_matches_closed_form():
    """Sans traînée, après extinction, la phase balistique suit exactement v² = 2 g h. Physique de 5e secondaire."""
    r, _, _ = load_flight("ndrt_2020")
    tr = simulate(r, cd=0.0)
    i_bo = np.searchsorted(tr.t, r.motor.burn_time)
    h_extra = tr.v[i_bo] ** 2 / (2 * 9.80665)
    assert tr.apogee == pytest.approx(tr.z[i_bo] + h_extra, rel=2e-3)


def test_more_drag_lowers_apogee():
    r, _, _ = load_flight("bella_lui_2020")
    assert simulate(r, 0.6).apogee < simulate(r, 0.4).apogee < simulate(r, 0.2).apogee


def test_fit_recovers_known_parameters_from_synthetic_data():
    """Faux vol aux paramètres connus (traînée, poussée, décalage d'horloge) + 1,5 m de bruit d'altimètre.

    Chaque vraie valeur doit tomber dans les ±2 sigma annoncés par l'ajustement, et le résidu doit
    valoir le bruit. Si le jumeau ment sur des données qu'on a fabriquées, il mentira sur les vraies.
    """
    r, _, _ = load_flight("bella_lui_2020")
    true = (0.47, 0.97, 0.10)
    tr = simulate(r, true[0], true[1])
    t = np.arange(0, tr.t_apogee + true[2], 0.05)
    z = np.interp(t - true[2], tr.t, tr.z, left=0.0)
    z = z + np.random.default_rng(0).normal(0, 1.5, t.size)
    f = fit(r, t, z)
    for est, sig, val in zip((f.cd, f.k_thrust, f.t0), f.sigma, true):
        assert abs(est - val) < 2 * sig + 1e-3
    assert f.k_thrust == pytest.approx(true[1], rel=0.01)
    assert f.rmse == pytest.approx(1.5, rel=0.15)
    assert f.apogee_pred == pytest.approx(tr.apogee, rel=0.005)


def test_drag_is_better_identified_on_the_faster_flight():
    """À Mach 0,5 (NDRT), la traînée pèse plus qu'à Mach 0,25 (Bella Lui) : son incertitude relative est plus petite."""
    rel = {}
    for key in ("bella_lui_2020", "ndrt_2020"):
        r, _, _ = load_flight(key)
        tr = simulate(r, 0.45, 1.0)
        t = np.arange(0, tr.t_apogee, 0.05)
        z = np.interp(t, tr.t, tr.z) + np.random.default_rng(1).normal(0, 1.5, t.size)
        f = fit(r, t, z)
        rel[key] = f.sigma[0] / f.cd
    assert rel["ndrt_2020"] < rel["bella_lui_2020"]


@pytest.mark.parametrize("key, max_rmse", [("bella_lui_2020", 3.0), ("ndrt_2020", 5.0)])
def test_twin_reproduces_real_flights(key, max_rmse):
    r, t, z = load_flight(key)
    f = fit(r, t, z)
    assert f.rmse < max_rmse
    assert f.apogee_pred == pytest.approx(z.max(), rel=0.01)


def test_twin_predicts_bella_lui_apogee_6_s_early():
    r, t, z = load_flight("bella_lui_2020")
    f = fit(r, t, z, until_s=4.5)          # la vraie apogée arrive à 10,5 s
    assert f.apogee_pred == pytest.approx(z.max(), rel=0.02)


def test_twin_predicts_ndrt_apogee_10_s_early():
    r, t, z = load_flight("ndrt_2020")
    f = fit(r, t, z, until_s=7.5)          # la vraie apogée arrive à 17,1 s
    assert f.apogee_pred == pytest.approx(z.max(), rel=0.035)
