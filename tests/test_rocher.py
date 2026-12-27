import numpy as np
import pytest

from bleau import config, rocher
from bleau.physique import SIGMA, ZERO_K, es_kpa

CFG = config.charger()
P, S = rocher.parametres(CFG), rocher.parametres_score(CFG)
# (t, hr, soleil absorbé, vent, eau en mm, durée en h) : chiffres de référence de la formule W / E,
# à l'équilibre thermique et avec un rayonnement net imposé.
FORMULE = [(8, 75, 0, 1, 0.2, 7.5), (8, 50, 0, 1, 0.2, 3.6), (8, 95, 0, 1, 0.2, 38), (8, 75, 150, 1, 0.2, 1.4),
           (8, 75, 0, 1, 0.1, 3.7), (8, 75, 0, 1, 0.5, 19), (8, 75, 0, 0.2, 0.2, 12), (8, 75, 0, 3, 0.2, 4),
           (2, 75, 0, 1, 0.2, 9.5), (15, 75, 0, 1, 0.2, 5.9), (8, 75, 150, 0.2, 0.2, 1.4),
           (8, 75, 150, 3, 0.2, 1.2), (8, 95, 0, 0.2, 0.2, 59), (8, 95, 0, 3, 0.2, 20)]
CAS = [(5, 75, 450), (5, 75, 30), (8, 50, 0), (22, 50, 450), (32, 30, 800)]
VENTS = (0.2, 0.5, 1, 2, 3.5, 5, 8, 15)


def duree(t, hr, sw, u, dt=60.0):
    return rocher.duree_sechage(float(t), float(hr), float(sw), float(u), dt, P, S, 0.9)


@pytest.mark.parametrize("t,hr,net,u,eau,attendu", FORMULE)
def test_temps_de_sechage_de_la_formule(t, hr, net, u, eau, attendu):
    # Roche sans inertie ni infrarouge : seuls restent le rayonnement imposé, l'air et l'évaporation.
    p = P._replace(C1=2e3, K=0.0, eps=0.0, albedo=0.0, Wmax=eau)
    ts, td, w, n = float(t), float(t), float(eau), 0
    while w > 0:
        ts, td, w, _, _ = rocher.pas(ts, td, w, float(net), 0.0, float(t), es_kpa(t) * 10 * hr, float(u), 0.0, 5.0, p)
        n += 1
    assert n * 5 / 3600 == pytest.approx(attendu, rel=0.05)


@pytest.mark.parametrize("t,hr,sw", CAS)
def test_pas_de_10_min(t, hr, sw):
    for u in VENTS:
        exact = duree(t, hr, sw, u)
        assert abs(duree(t, hr, sw, u, CFG["rocher"]["pas_s"]) - exact) <= max(0.25, 0.05 * exact)


def test_nuit_claire_le_vent_decide_du_signe():
    """Roche mouillée et déjà refroidie, sous un ciel froid : elle condense à 1 m/s et sèche à 3 m/s."""
    def eau_evaporee(u):
        p = P._replace(K=0.0, Wmax=1.0)                             # à l'équilibre avec l'air et le ciel
        ts, td, w = 8.0, 8.0, 0.5
        for _ in range(12 * 6):
            ts, td, w, e, _ = rocher.pas(ts, td, w, 0.0, 280.0, 8.0, es_kpa(8.0) * 750, u, 0.0, 600.0, p)
        return e
    assert eau_evaporee(1.0) < 0 < eau_evaporee(3.0)


@pytest.mark.parametrize("t,hr,sw", CAS)
def test_plus_de_vent_seche_plus_vite(t, hr, sw):
    d = [duree(t, hr, sw, u) for u in VENTS]
    assert (np.diff(d) < 0).all()


def _aleatoire(n=3000):
    g = np.random.default_rng(0)
    for _ in range(n):
        t = g.uniform(-8, 30)
        yield dict(Ts=t + g.uniform(-10, 15), Td=t + g.uniform(-5, 5),
                   W=g.choice([0, g.uniform(0, P.Wmax)]),
                   sw=g.uniform(0, 900), lw=g.uniform(200, 420), t_air=t,
                   ea=es_kpa(t) * 1000 * g.uniform(0.2, 1), u=g.uniform(0.2, 10),
                   pluie=g.choice([0, 0, g.uniform(0, 20)]), dt=g.choice([60.0, 600.0]))


def test_conservation_eau_et_energie():
    for c in _aleatoire():
        ts, td, w, e, r = rocher.pas(*c.values(), P)
        dt = c["dt"]
        assert w - c["W"] == pytest.approx(c["pluie"] * dt / 3600 - e * dt - r, abs=1e-10)
        assert 0 <= w <= P.Wmax and r >= 0
        assert e * dt <= c["W"] + c["pluie"] * dt / 3600 + 1e-12
        # Énergie : stock des deux couches = flux échangés, avec l'infrarouge linéarisé du schéma.
        tk = c["Ts"] + ZERO_K
        emis = SIGMA * tk**4 + 4 * SIGMA * tk**3 * (ts - c["Ts"])
        flux = ((1 - P.albedo) * c["sw"] + P.eps * (c["lw"] - emis)
                - (P.h0 + P.h1 * c["u"]) * (ts - c["t_air"]) - P.L * e)
        stock = P.C1 * (ts - c["Ts"]) + P.C2 * (td - c["Td"])
        assert stock == pytest.approx(flux * dt, abs=1e-3)


def test_equilibre_sans_flux():
    """Roche sèche, sans soleil, ciel à la température de l'air : rien ne bouge."""
    ts, td, w, e, _ = rocher.pas(10.0, 10.0, 0.0, 0.0, SIGMA * 283.15**4, 10.0, 600.0, 2.0, 0.0, 600.0, P)
    assert ts == pytest.approx(10) and td == pytest.approx(10) and e == 0


def test_condensation_score_nul():
    ea = es_kpa(9.0) * 970
    ts, td, w, e, _ = rocher.pas(0.0, 0.0, 0.0, 0.0, SIGMA * 282.15**4, 9.0, ea, 1.0, 0.0, 600.0, P)
    assert e < 0 and w > 0
    assert rocher.score_v1(0.0, 0.0, ea, S) == 0
    assert rocher.score_v1(ts, w, ea, S) == 0


def test_score_ideal_et_mouille():
    ea = 700.0
    assert rocher.score_v1(5.0, 0.0, ea, S) == pytest.approx(1)
    assert rocher.score_v1(5.0, 0.1, ea, S) == 0
    assert rocher.score_v1(30.0, 0.0, ea, S) == pytest.approx(1)     # la chaleur ne compte pas


def test_heure_groupee_identique_au_pas_a_pas():
    e = np.random.default_rng(1).uniform(0, 0.1, (3, 5, 7))
    ref, un = e.copy(), np.ones(7)
    f = np.ones((5, 7))
    rocher.avancer_heure(e, 200 * f, 300 * f, 5 * un, 7 * un, 600 * un, 700 * un, 2 * f, 0.3 * f, 6, P)
    etat = ref[:, 2, 3]
    for k in range(6):
        x = (k + 0.5) / 6
        etat = rocher.pas(*etat[:3], 200.0, 300.0, 5 + 2 * x, 600 + 100 * x, 2.0, 0.3, 600.0, P)
    np.testing.assert_allclose(e[:, 2, 3], etat[:3])


def test_marge_de_rosee_ne_change_que_le_score():
    from bleau import config
    cfg = config.charger()
    s = rocher.parametres_score(cfg)
    ea = rocher.es_pa(5.0)                                        # point de rosée à 5 °C
    cond = [rocher.composantes(5 + d, 0.0, ea, s)[1] for d in (0, 0.5, 1, 2)]
    np.testing.assert_allclose(cond, [0, 0.25, 0.5, 1], atol=1e-3)
    assert not rocher.est_sec(1.0, 0.4 / s.marge_rosee, s, 0.9)
    assert rocher.est_sec(1.0, 0.5 / s.marge_rosee, s, 0.9)
