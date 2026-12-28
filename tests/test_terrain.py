import numpy as np
import pytest

from bleau import terrain as t, vent


def _type_mixte(c, e, r):
    return np.full((round((e[3] - e[1]) / r), round((e[2] - e[0]) / r)), t.MIXTE, "uint8")


def _horizon(mnt, res=5.0, z0=None):
    c = mnt.shape[0] // 2
    p = np.array([float(c)])
    z = np.array([mnt[c, c] if z0 is None else z0], "float64")
    return t.calcul_horizon(mnt.astype("float32"), res, p, p, z, 36, 15.0, 800.0)[:, 0]


def test_horizon_plat():
    h = _horizon(np.full((401, 401), 100.0))
    assert (h == 0).all() and t.ciel_visible(h) == 1


def test_horizon_mur_a_l_est():
    mnt = np.zeros((401, 401))
    mnt[:, 200 + 40:] = 50.0                       # falaise de 50 m, 200 m à l'est
    h = _horizon(mnt)
    assert h[9] == pytest.approx(np.degrees(np.arctan(50 / 200)), abs=0.4)      # azimut 90°
    assert h[27] == 0 and h[0] == 0 and h[18] == 0


def test_horizon_nord_est_la_ligne_zero():
    mnt = np.zeros((401, 401))
    mnt[:160] = 50.0
    h = _horizon(mnt)
    assert h[0] > 10 and h[18] == 0


def test_ciel_visible_cuvette():
    assert t.ciel_visible(np.full(36, 30.0)) == pytest.approx(0.75)


def test_couvert_secteurs_et_rayon():
    arbre = np.zeros((301, 301), bool)
    arbre[:, 151:] = True                          # forêt à l'est
    p = np.array([150.0])
    local, amont = t.calcul_couvert(arbre, np.ones_like(arbre), 1.0, p, p, 20.0, 100.0)
    a = amont[:, 0]                                # N NE E SE S SO O NO
    assert local[0] == pytest.approx(0.5, abs=0.03)
    np.testing.assert_allclose(a[[1, 2, 3]], 1, atol=0.01)
    np.testing.assert_allclose(a[[5, 6, 7]], 0, atol=0.01)
    np.testing.assert_allclose(a[[0, 4]], 0.5, atol=0.02)


def test_couvert_ignore_les_vides():
    arbre = np.ones((301, 301), bool)
    valide = np.zeros_like(arbre)
    p = np.array([150.0])
    assert np.isnan(t.calcul_couvert(arbre, valide, 1.0, p, p, 20.0, 100.0)[0][0])


@pytest.mark.parametrize("code,attendu", [
    ("FF1-09-09", t.FEUILLU), ("FF1G01-01", t.FEUILLU), ("FF2-52-52", t.RESINEUX), ("FF32", t.MIXTE),
    ("FF0", t.OUVERT), ("FO3", t.MIXTE), ("FP", t.FEUILLU), ("LA4", t.OUVERT)])
def test_categories(code, attendu):
    assert t.categorie(code) == attendu


def test_chaine_et_reprise(cfg, monkeypatch):
    """Chaîne complète sur sources simulées : géoréférencement, puis reprise après coupure."""
    cfg["terrain"]["pilote"] = [600000, 6800000, 602000, 6801000]
    appels = []

    def raster(cfg, couche, e, res):
        appels.append(couche)
        x = np.arange(e[0] + res / 2, e[2], res)
        y = np.arange(e[3] - res / 2, e[1], -res)
        if "MNT" in couche:
            return np.broadcast_to(((x - 600000) / 100)[None], (len(y), len(x))).astype("float32").copy()
        if "602600" in map(str, e) and "panne" in etat:
            raise t.ErreurTerrain("coupure")
        return np.broadcast_to(np.where(y > 6800500, 10.0, 0.0)[:, None], (len(y), len(x))).astype("float32").copy()

    etat = {"panne"}
    monkeypatch.setattr(t, "lire_raster", raster)
    monkeypatch.setattr(t, "lire_type", _type_mixte)
    monkeypatch.setattr(t, "dates_vol", lambda c, e: {("2024-01-27", "2024-03-20"): 2})
    with pytest.raises(t.ErreurTerrain):
        t.construire(cfg)
    etat.clear()
    appels.clear()
    d = t.construire(cfg)
    # Les deux tuiles sont demandées ensemble : seule la première peut déjà être faite.
    assert 1 <= len(appels) <= 2 and not any("MNT" in a for a in appels), "le MNT n'est pas repris"
    assert not list(d.glob("travail_*"))
    c = t.charger(cfg)
    assert c["altitude"].shape == (40, 80) and c["horizon"].shape == (36, 40, 80)
    assert c["altitude"][0, 0] == pytest.approx(0.125, abs=0.01)
    assert c["altitude"][0, -1] == pytest.approx(19.875, abs=0.01)
    assert c["couvert_local"][0, 5] == 1 and c["couvert_local"][-1, 5] == 0       # nord couvert
    assert (c["type"] == t.MIXTE).all()
    # Vent : pente régulière donc relief neutre, forêt au nord, plaine au sud.
    assert c["f_relief"].shape == (24, 40, 80) and abs(c["f_relief"] - 1).max() < 0.02
    hiver, ete = c["couvert_hiver"][:, 2].mean(), c["couvert_ete"][:, 2].mean()
    assert ete < hiver < 0.2 and c["couvert_ete"][12, -3].mean() == pytest.approx(0.482, abs=0.005)
    assert c["pente_hiver"].shape == (24, 40, 80) and c["pente_hiver"].max() < 0.02
    assert "sans feuilles pour 2 dalles sur 2" in (d / "vol_lidar.txt").read_text()
    # Réglage changé : refusé tant que les couches ne sont pas refaites, sans rien retélécharger.
    cfg["vent"]["relief"]["abri"] = 0.3
    with pytest.raises(t.ErreurTerrain, match="Réglages du vent modifiés"):
        t.charger(cfg)
    appels.clear()
    vent.construire(cfg, "pilote")
    assert not appels and t.charger(cfg)["altitude"].shape == (40, 80)


def test_saison_du_vol():
    assert "en feuilles" in t.signaler_vol({("2024-07-01", "2024-07-02"): 3})
    assert "inconnues" in t.signaler_vol({})


def test_canopee():
    mnh = np.zeros((300, 300), "float32")
    mnh[:, 150:] = 20.0
    mnh[:, 290:] = np.nan
    h, fc, pix = t.calcul_canopee(mnh, 1.0, 100, 10, 10, 10, 25.0, 3.0)
    assert h[0, 0] == 0 and h[0, 9] == pytest.approx(20.05, abs=0.06) and fc[0, 0] == 0 and fc[0, 9] == 1
    assert pix[0].tolist() == [0] * 5 + [1] * 5
    assert fc[0, 4] == pytest.approx(1 - fc[0, 5], abs=0.01) and 0.3 < fc[0, 4] < 0.5


def test_lidar_absent_a_l_est(cfg, monkeypatch):
    """Altitude reprise de RGE ALTI ; sans hauteur d'arbres, le pixel n'est pas calculé."""
    from bleau import grille, simulation
    cfg["terrain"]["pilote"] = [600000, 6800000, 602000, 6801000]
    cfg["terrain"]["portee_horizon"] = 500

    def raster(c, couche, e, res):
        a = np.zeros((round((e[3] - e[1]) / res), round((e[2] - e[0]) / res)), "float32")
        if couche == c["terrain"]["couche_mnt_secours"]:
            a += 7
        else:
            bord = max(0, round((601000 - e[0]) / res))
            a[:, bord:] = np.nan
            if "MNT" in couche and bord < a.shape[1]:
                a[:, max(0, bord - 1)] = -692                        # mélange fait par le serveur
        return a

    monkeypatch.setattr(t, "lire_raster", raster)
    monkeypatch.setattr(t, "lire_type", _type_mixte)
    monkeypatch.setattr(t, "dates_vol", lambda c, e: {("2024-01-27", "2024-03-20"): 2})
    t.construire(cfg)
    c = t.charger(cfg)
    assert (c["altitude"][:, :38] == 0).all() and c["altitude"].min() >= 0 and (c["altitude"][:, 40:] == 7).all()
    col = grille.actifs(c, cfg) % 80
    assert col.max() < 44 and set(range(37)) <= set(col)
    with pytest.raises(ValueError, match="hauteur des arbres"):
        simulation.lieu_au_point(c, 601800, 6800500)


def test_altitude_absente_partout_refusee(cfg, monkeypatch):
    cfg["terrain"]["pilote"] = [600000, 6800000, 601000, 6801000]
    monkeypatch.setattr(t, "lire_raster", lambda c, k, e, r: np.full(
        (round((e[3] - e[1]) / r), round((e[2] - e[0]) / r)), np.nan, "float32"))
    with pytest.raises(t.ErreurTerrain, match="Altitude absente"):
        t.construire(cfg)
