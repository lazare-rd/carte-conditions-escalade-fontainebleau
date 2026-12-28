from pathlib import Path

import numpy as np
import pytest
from pyproj import Transformer

from bleau import grille, simulation, terrain
from bleau.meteo import archive

from .test_forcages import _couches, _serie, lieu


@pytest.fixture
def monde(cfg, monkeypatch):
    """Petite zone hétérogène et série synthétique en guise d'archive."""
    g = np.random.default_rng(3)
    c = _couches(lieu())
    c = {k: (np.array(v[..., :8, :12]) if k in terrain.COUCHES else v) for k, v in c.items()}
    c["couvert_local"] = g.uniform(0, 1, (8, 12))
    c["couvert_amont"] = g.uniform(0, 1, (8, 8, 12))
    c["horizon"] = g.uniform(0, 12, (36, 8, 12))
    c["f_relief"], c["deviation"] = g.uniform(0.3, 1.5, (24, 8, 12)), g.uniform(-20, 20, (24, 8, 12))
    c["couvert_ete"] = g.uniform(0.03, 0.2, (24, 8, 12))
    c["couvert_hiver"] = c["couvert_ete"] * 2
    c["pente_hiver"], c["pente_ete"] = g.uniform(0, 0.4, (24, 8, 12)), g.uniform(0, 0.2, (24, 8, 12))
    c["type"] = g.integers(0, 4, (8, 12)).astype("uint8")
    c["altitude"] = g.uniform(70, 140, (8, 12))
    c["svf"] = terrain.ciel_visible(c["horizon"])
    s = _serie(96, pluie_h=(3, 4, 30, 55), hr=85.0)
    s["strd_estime"] = ("heure", np.zeros(96, bool))
    s["pluie_source"] = ("heure", np.zeros(96, "int8"))
    monkeypatch.setattr(terrain, "charger", lambda *_: c)
    monkeypatch.setattr(archive, "lister", lambda *_, **k: [Path(__file__)])
    monkeypatch.setattr(archive, "lire", lambda _: type("R", (), {"alt": None, "attrs": {"run": "2026-02-12T06:00"}}))
    monkeypatch.setattr(archive, "serie", lambda *_, **k: s)
    return c, s


def _lire(cfg):
    m, r = grille.dernier(cfg)
    ny, nx = m["forme"]
    assert len(r["actifs"]) == ny * nx                 # petite zone : tout est près d'un arbre
    return m, {k: np.array(v).reshape(*v.shape[:-1], ny, nx) for k, v in r.items() if k != "actifs"}


def test_grille_identique_au_point(cfg, monde):
    c, s = monde
    grille.calculer(cfg)
    m, r = _lire(cfg)
    lat, lon = grille.points(c, 2154)
    for i, j in ((0, 0), (3, 7), (7, 11)):
        d = simulation.simuler_point(cfg, s, c, lat[i * 12 + j], lon[i * 12 + j]).sel(
            heure=np.array(m["heures"], "datetime64[ns]"))
        np.testing.assert_allclose(r["score_min"][:, :, i, j] / 200, d.score_min, atol=0.006)
        np.testing.assert_allclose(r["score_max"][:, :, i, j] / 200, d.score_max, atol=0.006)
        np.testing.assert_allclose(r["score_v0"][:, i, j] / 200, d.score_v0, atol=0.006)
        np.testing.assert_allclose(r["vent"][:, :, i, j] / 20, d.u_loc_face, atol=0.03)


def test_blocs_et_reprise_sans_effet_sur_le_resultat(cfg, monde):
    grille.calculer(cfg)
    m1, r1 = _lire(cfg)
    assert m1["repris_de"] is None
    grille.calculer(cfg)
    m2, r2 = _lire(cfg)
    assert m2["repris_de"] == "2026-02-11T00:00:00"
    cfg["grille"]["bloc_points"] = 37
    grille.calculer(cfg, reprendre=False)
    _, r3 = _lire(cfg)
    for k in r1:
        assert np.abs(r1[k].astype(int) - r2[k]).max() <= 1, k      # états en float32
        assert np.abs(r1[k].astype(int) - r3[k]).max() <= 1, k


def test_reprise_refusee_si_meteo_ou_parametres_changent(cfg, monde):
    _, s = monde
    grille.calculer(cfg)
    s.t2m[5] += 1                                                    # passé corrigé
    assert grille.calculer(cfg)["repris_de"] is None
    assert grille.calculer(cfg)["repris_de"] is not None
    cfg["rocher"]["Wmax"] = 0.3
    assert grille.calculer(cfg)["repris_de"] is None


def test_arret_si_le_vent_a_100m_manque(cfg, monde):
    _, s = monde
    grille.calculer(cfg)
    s.u100[7] += 1                                                   # le vent passé compte dans la reprise
    assert grille.calculer(cfg)["repris_de"] is None
    s.u100[-3:] = np.nan
    with pytest.raises(ValueError, match="100 m absent.*3, de 13/02 21:00 à 13/02 23:00"):
        grille.calculer(cfg)
    # Trou plus ancien que l'historique utile : la série est seulement raccourcie.
    s.u100[-3:], s.u100[5] = 5.0, np.nan
    cfg["amorcage"]["jours"] = 2
    assert grille.calculer(cfg)["debut_simulation"] == "2026-02-10T06:00:00"


def test_segment_apres_le_dernier_trou():
    s = _serie(48)
    s.pluie[0] = np.nan
    assert len(grille.segment_continu(s).heure) == 48
    s.pluie[10] = np.nan
    assert grille.segment_continu(s).heure.values[0] == s.heure.values[10]
    s.t2m[20] = np.nan
    assert grille.segment_continu(s).heure.values[0] == s.heure.values[21]


def test_seuls_la_foret_et_ses_abords_sont_calcules(cfg, monde):
    c, _ = monde
    c["type"][:] = terrain.OUVERT
    c["type"][0, 0] = terrain.FEUILLU
    cfg["grille"]["marge_foret"] = 50                                # 2 pixels
    grille.calculer(cfg)
    m, r = grille.dernier(cfg)
    assert sorted(r["actifs"]) == [0, 1, 2, 12, 13, 24]
    assert r["score_min"].shape == (len(m["heures"]), 5, 6)


def test_cartes_d_une_ancienne_formule_refusees(cfg, monde, monkeypatch):
    grille.calculer(cfg)
    monkeypatch.setattr(grille, "SCORE", grille.SCORE + 1)
    with pytest.raises(ValueError, match="version précédente"):
        grille.dernier(cfg)
