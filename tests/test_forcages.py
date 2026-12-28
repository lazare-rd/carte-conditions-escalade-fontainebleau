import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio.transform import from_origin

from bleau import config, forcages as fo, rocher, simulation, terrain
from bleau.physique import SIGMA, es_kpa

CFG = config.charger()
P, S = rocher.parametres(CFG), rocher.parametres_score(CFG)
DESSUS, NORD, EST, SUD, OUEST = range(5)


OUVERT = np.log(50) / np.log(100 / 0.03)             # vent à 1,5 m / vent à 100 m sans arbres
HIVER, ETE = "2026-01-15", "2026-07-15"


def lieu(local=0.0, amont=0.0, horizon=0.0, type_=terrain.OUVERT, relief=1.0, deviation=0.0, hiver=OUVERT, ete=OUVERT,
         pente_hiver=0.0, pente_ete=0.0):
    bandes = lambda v, n: np.broadcast_to(np.asarray(v, float).reshape(-1, 1), (n, 1)).copy()
    h = bandes(horizon, 36)
    return {"couvert_local": np.array([local]), "couvert_amont": bandes(amont, 8), "horizon": h,
            "svf": terrain.ciel_visible(h), "type": np.array([type_]), "altitude": np.array([100.0]),
            "f_relief": bandes(relief, 24), "deviation": bandes(deviation, 24),
            "couvert_hiver": bandes(hiver, 24), "couvert_ete": bandes(ete, 24),
            "pente_hiver": bandes(pente_hiver, 24), "pente_ete": bandes(pente_ete, 24)}


def vent_de(origine, force=5.0, l=None, date=HIVER):
    a = np.radians(origine)
    return fo.vent(np.array([-force * np.sin(a)]), np.array([-force * np.cos(a)]), l or lieu(), date, CFG)


# --- Vent ---

def test_vent_d_ouest_expose_la_face_ouest():
    v = fo.vent(np.array([5.0]), np.array([0.0]), lieu(), HIVER, CFG)       # u > 0 : vient de l'ouest
    assert v["origine"][0] == pytest.approx(270)
    u = v["u_loc"][:, 0]
    assert u[OUEST] == u.max() == pytest.approx(5 * OUVERT) and u[EST] == pytest.approx(2.5 * OUVERT)
    assert u[NORD] == u[SUD] == pytest.approx(4 * OUVERT)


def test_relief_et_couvert_pris_du_cote_du_vent():
    a_l_ouest = np.arange(24) == 18
    l = lieu(relief=np.where(a_l_ouest, 1.6, 1), hiver=np.where(a_l_ouest, 0.1, OUVERT))
    ouest, est = vent_de(270, l=l), vent_de(90, l=l)
    assert ouest["f_relief"][0] == pytest.approx(1.6) and est["f_relief"][0] == 1
    assert ouest["f_couvert"][0] == pytest.approx(0.1) and est["f_couvert"][0] == pytest.approx(OUVERT)
    assert vent_de(262.5, l=l)["f_relief"][0] == pytest.approx(1.3)          # à mi-chemin de deux cartes


def test_vent_selon_la_saison():
    l = lieu(hiver=0.2, ete=0.05)
    f = lambda d: vent_de(270, l=l, date=d)["f_couvert"][0]
    assert f(HIVER) == pytest.approx(0.2) and f(ETE) == pytest.approx(0.05)
    assert f("2026-04-16") == pytest.approx(0.1) == f("2026-11-16")          # moyenne géométrique


def test_vent_pousse_par_la_pente():
    """S'ajoute en carré au vent sous les arbres, du seul côté du vent ; les saisons se mélangent sur le carré."""
    au_sud = np.arange(24) == 12
    l = lieu(relief=0.8, hiver=0.05, ete=0.05, pente_hiver=np.where(au_sud, 0.3, 0), pente_ete=np.where(au_sud, 0.1, 0))
    v = vent_de(180, l=l)
    assert v["u_site"][0] == pytest.approx(5 * np.hypot(0.04, 0.3))
    assert v["u_site"][0] == pytest.approx(5 * 0.8 * 0.05 * v["f_pente"][0]) and v["u_loc"][SUD, 0] == v["u_site"][0]
    assert vent_de(180, l=l, date=ETE)["u_site"][0] == pytest.approx(5 * np.hypot(0.04, 0.1))
    assert vent_de(180, l=l, date="2026-04-16")["u_site"][0] == pytest.approx(5 * np.sqrt(0.04**2 + (0.3**2 + 0.1**2) / 2))
    assert vent_de(0, l=l)["f_pente"][0] == 1 and vent_de(0, l=l)["u_site"][0] == pytest.approx(5 * 0.04)


def test_deviation_change_la_face_exposee():
    v = vent_de(270, l=lieu(deviation=40.0))                                  # vient de 310° sur place
    assert v["origine"][0] == pytest.approx(270) and v["origine_locale"][0] == pytest.approx(310)
    u = v["u_loc"][:, 0]
    assert u[NORD] > u[SUD] and u[OUEST] > u[NORD]
    p = fo.pluie_faces(np.array([2.0]), 0.2, v, CFG)[:, 0]
    assert p[NORD] > p[SUD] == pytest.approx(0.4)


def test_vent_continu_et_plancher():
    u = np.array([vent_de(a)["u_loc"][:, 0] for a in range(0, 361)])
    assert np.abs(np.diff(u, axis=0)).max() < 0.03
    assert (vent_de(0, 0.0)["u_loc"] == 0.2).all()


def test_face_au_vent_seche_avant_la_face_sous_le_vent():
    u = vent_de(270)["u_loc"][:, 0]
    d = lambda f: rocher.duree_sechage(5.0, 75.0, 30.0, u[f], 60.0, P, S, 0.9)
    assert d(OUEST) < d(NORD) < d(EST)


# --- Soleil ---

def test_solstice_rapport_face_sud():
    d = pd.Timestamp("2026-12-21 12:20")           # midi solaire à 2,6 °E
    h, a = fo.soleil(d, 48.4, 2.6)
    assert h == pytest.approx(18.2, abs=0.2) and a == pytest.approx(180, abs=5)
    r = fo.rayonnement(np.array([250.0]), h, 180.0, d, lieu(), CFG)
    direct = r["direct_normal"][0]
    c = np.radians(h)
    assert direct * np.cos(c) / (direct * np.sin(c)) == pytest.approx(3.05, abs=0.05)
    diffus = (r["sw"][DESSUS, 0] - direct * np.sin(c)) * 0.5 + 0.1 * r["sw"][DESSUS, 0]
    assert r["sw"][NORD, 0] == pytest.approx(diffus)               # aucun direct au nord
    assert (r["sw"][SUD, 0] - diffus) / (direct * np.sin(c)) == pytest.approx(3.05, abs=0.05)


def test_face_est_le_matin():
    r = fo.rayonnement(np.array([300.0]), 25.0, 110.0, pd.Timestamp("2026-04-20 08:00"), lieu(), CFG)
    sw = r["sw"][:, 0]
    assert sw[EST] > sw[SUD] > sw[OUEST] and sw[OUEST] == pytest.approx(sw[NORD])


def test_relief_masque_le_direct():
    d = pd.Timestamp("2026-12-21 12:20")
    libre = fo.rayonnement(np.array([250.0]), 18.0, 180.0, d, lieu(), CFG)
    ombre = fo.rayonnement(np.array([250.0]), 18.0, 180.0, d, lieu(horizon=25.0), CFG)
    assert libre["soleil_visible"][0] and not ombre["soleil_visible"][0]
    assert ombre["direct_normal"][0] == 0 and 0 < ombre["sw"][SUD, 0] < libre["sw"][SUD, 0] / 3


def test_separation_conserve_le_global_et_reste_bornee():
    for h in (-1, 0.5, 2, 5, 20, 60):
        dni, dif = fo.separer(np.array([0.0, 30.0, 300.0]), h, "2026-03-01", 87)
        np.testing.assert_allclose(dni * max(0, np.sin(np.radians(h))) + dif, [0, 30, 300])
        assert (dni >= 0).all() and (dif >= 0).all()
        assert h >= 3 or (dni == 0).all()


def test_couvert_et_saison():
    assert fo.feuillage("2026-01-10") == 0 and fo.feuillage("2026-07-01") == 1
    assert fo.feuillage("2026-04-16") == pytest.approx(0.5) == fo.feuillage("2026-11-16")
    ete, hiver = (fo.rayonnement(np.array([500.0]), 30.0, 180.0, pd.Timestamp(d),
                                 lieu(0.9, type_=terrain.FEUILLU), CFG) for d in ("2026-07-01", "2026-02-01"))
    assert ete["tau_diffus"][0] == pytest.approx(1 - 0.9 * (1 - np.exp(-4.5)))
    assert hiver["tau_diffus"][0] > 2 * ete["tau_diffus"][0]


def test_infrarouge():
    lw = fo.infrarouge(np.array([250.0]), np.array([5.0]), lieu())
    plein = SIGMA * 278.15**4
    assert lw[DESSUS, 0] == pytest.approx(250) and lw[SUD, 0] == pytest.approx((250 + plein) / 2)
    assert fo.infrarouge(np.array([250.0]), np.array([5.0]), lieu(1.0))[0, 0] == pytest.approx(plein)


# --- Pluie ---

def test_interception_conserve_l_eau():
    l, r, tot = lieu(1.0, type_=terrain.RESINEUX), np.zeros(1), 0.0
    for _ in range(4):
        sol, r = fo.sous_couvert(np.array([0.4]), r, np.zeros(1), l, "2026-01-01", CFG)
        tot += sol[0]
    assert tot == pytest.approx(1.6 - 1.0) and r[0] == pytest.approx(1.0)
    _, r = fo.sous_couvert(np.zeros(1), r, np.array([0.3]), l, "2026-01-01", CFG)
    assert r[0] == pytest.approx(0.7)
    sol, _ = fo.sous_couvert(np.array([0.4]), np.zeros(1), np.zeros(1), lieu(0.0), "2026-01-01", CFG)
    assert sol[0] == pytest.approx(0.4)


def test_pluie_battante():
    p, c = np.array([2.0]), CFG["pluie"]["capture"]
    r = fo.pluie_faces(p, fo.derive(p, lieu(), HIVER, CFG), vent_de(270), CFG)[:, 0]
    assert r[DESSUS] == 2 and r[EST] == pytest.approx(0.4) == r[NORD]
    assert r[OUEST] == pytest.approx(c * 0.222 * 5 * OUVERT * 2**0.88 + 0.4)      # sans arbres : formule de Lacy


def test_derive_des_gouttes_sous_les_arbres():
    d = lambda pluie, date=HIVER, **l: fo.derive(np.array([pluie]), lieu(**l), date, CFG)[0]
    feuillu = dict(local=1.0, type_=terrain.FEUILLU)
    assert d(0.2) > d(2.0) > d(20.0)                                # la bruine dérive plus que l'averse
    assert d(0.5) > d(0.5, **feuillu) > d(0.5, ETE, **feuillu) > CFG["pluie"]["derive_egouttage"]
    assert d(0.5, local=1.0, type_=terrain.RESINEUX) == d(0.5, ETE, local=1.0, type_=terrain.RESINEUX)
    assert np.isfinite(d(0.0))


# --- Chaîne complète sur un point ---

def _serie(n=48, pluie_h=(3, 4), t=6.0, hr=75.0):
    heures = pd.date_range("2026-02-10", periods=n, freq="h")
    lat, lon = np.array([48.3, 48.5]), np.array([2.5, 2.8])
    f = lambda v: (("heure", "lat", "lon"), np.broadcast_to(np.asarray(v, float).reshape(-1, 1, 1), (n, 2, 2)).copy())
    h = heures.hour.values
    return xr.Dataset({"t2m": f(t), "hr": f(hr), "u10": f(6.0), "v10": f(0.0), "u100": f(10.0), "v100": f(0.0),
                       "pluie": f(np.isin(np.arange(n), pluie_h) * 3.0),
                       "ssrd": f(np.clip(350 * np.sin((h - 7) / 10 * np.pi), 0, None)), "strd": f(280.0),
                       "alt": (("lat", "lon"), np.full((2, 2), 100.0))},
                      coords={"heure": heures, "lat": lat, "lon": lon})


def _couches(l):
    e = (669000, 6811750, 674000, 6816750)
    g = {k: np.broadcast_to(v[..., None], (*v.shape[:-1], 200, 200)) for k, v in l.items()}
    return {**g, "emprise": e, "transform": from_origin(e[0], e[3], 25, 25)}


def test_point_mouille_puis_sec():
    ds = simulation.simuler_point(CFG, _serie(), _couches(lieu()), 48.42, 2.62)
    assert (ds.score_min[4] == 0).all()                            # il pleut
    assert ds.score_min.sel(face="ouest").isel(heure=slice(24, 48)).max() > 0.7
    assert not bool(ds.incertain[-1].any()), "les deux départs se rejoignent"
    r = ds.temps_sechage.sel(face="sud").values
    k = np.flatnonzero(r > 0)[-1]
    assert 0 < r[k] <= 1 or np.isnan(r).any()
    assert (ds.W <= P.Wmax + 1e-12).all() and (ds.score_v0[4] == 0)


def test_pluie_recue_par_face():
    """Averse par vent d'ouest, puis vent de sud : l'origine reste celle du vent pendant la pluie."""
    s = _serie(72)
    s["u100"][10:], s["v100"][10:] = 0.0, 10.0
    ds = simulation.simuler_point(CFG, s, _couches(lieu()), 48.42, 2.62)
    r = simulation.pluie_recue(ds, CFG)
    k = 30
    np.testing.assert_allclose(r["cumul"][k], ds.pluie_face[1:k + 1].sum("heure"))
    assert r["cumul"][k, OUEST] > r["cumul"][k, SUD] == pytest.approx(0.2 * 6)
    assert r["origine"][k, OUEST] == pytest.approx(270) and np.isnan(r["origine"][k, SUD])
    assert r["poussee"][k, OUEST] == pytest.approx(1 - 1.2 / r["cumul"][k, OUEST]) and r["poussee"][k, SUD] < 1e-9
    assert (r["fin"][k] == 4).all() and (r["fin"][2] == -1).all()
    assert (r["fin"][60] == -1).all() and (r["cumul"][60] < 1e-9).all()      # plus de 48 h après


def test_point_hors_zone_et_serie_trouee():
    c = _couches(lieu())
    with pytest.raises(ValueError, match="hors de la zone"):
        simulation.simuler_point(CFG, _serie(), c, 48.30, 2.62)
    s = _serie()
    s.t2m[10] = np.nan
    with pytest.raises(ValueError, match="incomplète"):
        simulation.simuler_point(CFG, s, c, 48.42, 2.62)


def test_calcul_arrete_sans_vent_a_100m():
    s = _serie()
    s["v100"][20] = np.nan
    with pytest.raises(ValueError, match="100 m absent.*telecharger"):
        simulation.simuler_point(CFG, s, _couches(lieu()), 48.42, 2.62)


def test_score_depend_du_vent_a_100m():
    s, c = _serie(), _couches(lieu())
    fort = simulation.simuler_point(CFG, s, c, 48.42, 2.62)
    s["u100"][:] = 1.0
    faible = simulation.simuler_point(CFG, s, c, 48.42, 2.62)
    assert float(fort.score_min.mean()) > float(faible.score_min.mean())
    np.testing.assert_array_equal(fort.score_v0, faible.score_v0)             # V0 garde le vent à 10 m


def test_air_sous_les_arbres():
    n = 3
    l = {"couvert_local": np.array([0.0, 1.0, 1.0]), "couvert_amont": np.tile([0.0, 1.0, 1.0], (8, 1)),
         "type": np.array([terrain.OUVERT, terrain.RESINEUX, terrain.FEUILLU])}
    t = np.full((2, n), 15.0)
    met = {"t": t, "ea": 0.7 * es_kpa(t), "ssrd": np.array([[np.nan] * n, [600.0] * n])}
    hiver = fo.air_foret(met, pd.to_datetime(["2026-01-10T00:00", "2026-01-10T12:00"]), l, CFG)
    ete = fo.air_foret(met, pd.to_datetime(["2026-07-10T00:00", "2026-07-10T12:00"]), l, CFG)
    np.testing.assert_allclose(hiver["f_foret"][0], [0, 1 - np.exp(-1.25), 1 - np.exp(-0.35)])
    np.testing.assert_array_equal(hiver["t"][0], 15.0)                        # rien la nuit
    np.testing.assert_allclose(hiver["t"][1], 15 - 2 * hiver["f_foret"][1])
    np.testing.assert_allclose(es_kpa(15.0) - hiver["ea"][0],
                               0.3 * es_kpa(15.0) * (1 - 0.3 * hiver["f_foret"][0]))
    assert ete["f_foret"][0, 2] > hiver["f_foret"][0, 2]                      # feuilles
    assert ete["f_foret"][0, 1] == hiver["f_foret"][0, 1]
    # Air presque saturé et plein soleil : ni sursaturation, ni perte de vapeur.
    met["ea"] = 0.98 * es_kpa(t)
    a = fo.air_foret(met, pd.to_datetime(["2026-07-10T00:00", "2026-07-10T12:00"]), l, CFG)
    assert (a["ea"] <= es_kpa(a["t"]) + 1e-12).all()
    np.testing.assert_allclose(a["ea"][1, 0], met["ea"][1, 0])
