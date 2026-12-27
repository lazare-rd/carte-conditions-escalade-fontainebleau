import numpy as np
import pytest

from bleau import config, rocher
from bleau.physique import SIGMA, ZERO_K, es_kpa

CFG = config.charger()
P, S = rocher.parametres(CFG), rocher.parametres_score(CFG)
TABLEAU = [(5, 75, 450, 3.5, 1.8), (5, 75, 450, 0.2, 3.3), (5, 75, 30, 3.5, 5.3),
           (5, 75, 30, 0.2, 14.8), (22, 50, 450, 3.5, 0.7)]


def duree(t, hr, sw, u, dt=60.0):
    return rocher.duree_sechage(float(t), float(hr), float(sw), float(u), dt, P, S, 0.9)


@pytest.mark.parametrize("t,hr,sw,u,attendu", TABLEAU)
def test_tableau_sechage(t, hr, sw, u, attendu):
    assert duree(t, hr, sw, u) == pytest.approx(attendu, rel=0.15)


@pytest.mark.parametrize("t,hr,sw,u,_", TABLEAU)
def test_pas_de_10_min(t, hr, sw, u, _):
    assert abs(duree(t, hr, sw, u, CFG["rocher"]["pas_s"]) - duree(t, hr, sw, u)) <= 0.25


@pytest.mark.parametrize("t,hr,sw", sorted({l[:3] for l in TABLEAU}))
def test_plus_de_vent_seche_plus_vite(t, hr, sw):
    d = [duree(t, hr, sw, u) for u in (0.2, 0.5, 1, 2, 3.5, 5, 8)]
    assert (np.diff(d) < 0).all()


def _aleatoire(n=3000):
    g = np.random.default_rng(0)
    for _ in range(n):
        t = g.uniform(-8, 30)
        yield dict(Ts=t + g.uniform(-10, 15), Td=t + g.uniform(-5, 5),
                   W=g.choice([0, g.uniform(0, P.Wmax)]), M=g.choice([0, P.Mmax, g.uniform(0, P.Mmax)]),
                   sw=g.uniform(0, 900), lw=g.uniform(200, 420), t_air=t,
                   ea=es_kpa(t) * 1000 * g.uniform(0.2, 1), u=g.uniform(0.2, 10),
                   pluie=g.choice([0, 0, g.uniform(0, 20)]), dt=g.choice([60.0, 600.0]))


def test_conservation_eau_et_energie():
    for c in _aleatoire():
        ts, td, w, m, e, r = rocher.pas(*c.values(), P)
        dt = c["dt"]
        assert w + m - c["W"] - c["M"] == pytest.approx(c["pluie"] * dt / 3600 - e * dt - r, abs=1e-10)
        assert 0 <= w <= P.Wmax and 0 <= m <= P.Mmax + 1e-12 and r >= 0
        assert e * dt <= c["W"] + c["M"] + c["pluie"] * dt / 3600 + 1e-12
        # Énergie : stock des deux couches = flux échangés, avec l'infrarouge linéarisé du schéma.
        tk = c["Ts"] + ZERO_K
        emis = SIGMA * tk**4 + 4 * SIGMA * tk**3 * (ts - c["Ts"])
        flux = ((1 - P.albedo) * c["sw"] + P.eps * (c["lw"] - emis)
                - (P.h0 + P.h1 * c["u"]) * (ts - c["t_air"]) - P.L * e)
        stock = P.C1 * (ts - c["Ts"]) + P.C2 * (td - c["Td"])
        assert stock == pytest.approx(flux * dt, abs=1e-3)


def test_equilibre_sans_flux():
    """Roche sèche, sans soleil, ciel à la température de l'air : rien ne bouge."""
    ts, td, w, m, e, _ = rocher.pas(10.0, 10.0, 0.0, 0.0, 0.0, SIGMA * 283.15**4, 10.0, 600.0, 2.0, 0.0, 600.0, P)
    assert ts == pytest.approx(10) and td == pytest.approx(10) and e == 0


def test_condensation_score_nul():
    ea = es_kpa(9.0) * 970
    ts, td, w, m, e, _ = rocher.pas(0.0, 0.0, 0.0, 0.0, 0.0, SIGMA * 282.15**4, 9.0, ea, 1.0, 0.0, 600.0, P)
    assert e < 0 and w + m > 0
    assert rocher.score_v1(0.0, 0.0, 0.0, ea, P, S) == 0
    assert rocher.score_v1(ts, w, m, ea, P, S) == 0


def test_score_ideal_et_mouille():
    ea = 700.0
    assert rocher.score_v1(5.0, 0.0, 0.0, ea, P, S) == pytest.approx(1)
    assert rocher.score_v1(5.0, 0.1, 0.0, ea, P, S) == 0
    assert rocher.score_v1(5.0, 0.0, 1.0, ea, P, S) == 0
    assert rocher.score_v1(30.0, 0.0, 0.0, ea, P, S) == pytest.approx(1)     # la chaleur ne compte pas


def test_heure_groupee_identique_au_pas_a_pas():
    e = np.random.default_rng(1).uniform(0, 0.1, (4, 5, 7))
    ref, un = e.copy(), np.ones(7)
    f = np.ones((5, 7))
    rocher.avancer_heure(e, 200 * f, 300 * f, 5 * un, 7 * un, 600 * un, 700 * un, 2 * f, 0.3 * f, 6, P)
    etat = ref[:, 2, 3]
    for k in range(6):
        x = (k + 0.5) / 6
        etat = rocher.pas(*etat[:4], 200.0, 300.0, 5 + 2 * x, 600 + 100 * x, 2.0, 0.3, 600.0, P)
    np.testing.assert_allclose(e[:, 2, 3], etat[:4])


def test_marge_de_rosee_ne_change_que_le_score():
    from bleau import config
    cfg = config.charger()
    p, s = rocher.parametres(cfg), rocher.parametres_score(cfg)
    ea = rocher.es_pa(5.0)                                        # point de rosée à 5 °C
    cond = [rocher.composantes(5 + d, 0.0, 0.0, ea, p, s)[2] for d in (0, 0.5, 1, 2)]
    np.testing.assert_allclose(cond, [0, 0.25, 0.5, 1], atol=1e-3)
    assert not rocher.est_sec(1.0, 1.0, 0.4 / s.marge_rosee, s, 0.9)
    assert rocher.est_sec(1.0, 1.0, 0.5 / s.marge_rosee, s, 0.9)
