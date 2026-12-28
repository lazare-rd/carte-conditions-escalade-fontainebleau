import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bleau import api, grille, observations as ob

from .test_grille import monde  # noqa: F401

M = pd.Timestamp("2026-12-27T12:00")


def _ajouter(cfg, **k):
    return ob.ajouter(cfg, **{**dict(lat=48.42, lon=2.62, heure="2026-02-13T10:00", face="sud", etat="sec",
                                     vent="faible", adherence=4, maintenant=M), **k})


def test_heure_de_paris_en_utc():
    assert ob.heure_utc("2026-07-01T10:00") == pd.Timestamp("2026-07-01T08:00")
    assert ob.heure_utc("2026-12-01T10:00") == pd.Timestamp("2026-12-01T09:00")


def test_ajout_liste_suppression(cfg):
    i = _ajouter(cfg, note="  bloc du fond ")
    j = _ajouter(cfg, adherence=None, etat="mouille")
    l = ob.lister(cfg)
    assert [o["id"] for o in l] == [j, i] and l[1]["note"] == "bloc du fond" and l[0]["adherence"] is None
    assert l[0]["heure"] == "2026-02-13T09:00:00"
    assert ob.supprimer(cfg, i) and not ob.supprimer(cfg, i) and len(ob.lister(cfg)) == 1


@pytest.mark.parametrize("k", [{"heure": "2027-01-01T10:00"}, {"heure": "hier"}, {"heure": ""}, {"face": "bas"},
                               {"etat": "gras"}, {"vent": "x"}, {"adherence": 6}, {"note": "x" * 1001}])
def test_saisie_refusee(cfg, k):
    with pytest.raises(ValueError):
        _ajouter(cfg, **k)
    assert ob.lister(cfg) == []


def test_comparaison(cfg, monde):  # noqa: F811
    c, s = monde
    lat, lon = grille.points(c, 2154)
    p = dict(lat=lat[40], lon=lon[40])
    fin = pd.Timestamp(s.heure.values[-1]).tz_localize("UTC").tz_convert("Europe/Paris")
    _ajouter(cfg, **p, heure=f"{fin:%Y-%m-%dT%H:%M}")
    _ajouter(cfg, **p, heure="2026-02-10T12:00")          # trop peu d'historique
    _ajouter(cfg, **p, heure="2026-03-10T12:00")          # hors archive
    df = ob.comparer(cfg)
    b = ob.bilan(df)
    assert b["total"] == 3 and b["n"] == 1 and len(b["ecartees"]) == 2 and not b["concluant"]
    d = grille.simulation.simuler_point(cfg, s, c, **p).isel(heure=-1).sel(face="sud")
    ok = df[df.motif == ""].iloc[0]
    assert ok.score_v1 == pytest.approx(float(d.score_min)) and ok.score_v0 == pytest.approx(float(d.score_v0))
    assert "NON CONCLUANT" in ob.texte(b)
    assert not ok.mesuree and "mesure" not in b


def test_effet_de_la_pluie_mesuree(cfg, monde, monkeypatch):  # noqa: F811
    """La même note, avec la pluie mesurée (averse à la fin) et avec la seule pluie prévue (rien)."""
    c, s = monde
    averse = s.copy(deep=True)
    averse["pluie"][-3:] = 5.0
    averse["pluie_source"][-3:] = 1
    monkeypatch.setattr(ob.archive, "serie", lambda *_, mesures=True, **k: averse if mesures else s)
    lat, lon = grille.points(c, 2154)
    fin = pd.Timestamp(s.heure.values[-1]).tz_localize("UTC").tz_convert("Europe/Paris")
    _ajouter(cfg, lat=lat[40], lon=lon[40], heure=f"{fin:%Y-%m-%dT%H:%M}", face="dessus", etat="mouille")
    df = ob.comparer(cfg)
    assert df.mesuree[0] and df.sec_v1[0] == 0
    b = ob.bilan(df)
    assert b["mesure"]["n"] == 1 and b["mesure"]["avec"] == 0
    assert "avec la pluie mesurée" in ob.texte(b)


def _table(n, sec_v1, sec_v0, etat, adherence):
    return pd.DataFrame({
        "id": range(n), "heure": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%dT%H:%M:%S"),
        "lat": 48.4, "lon": 2.6, "face": "nord", "vent": "nul", "motif": "", "etat": etat, "adherence": adherence,
        "sec_v1": sec_v1, "sec_v0": sec_v0, "score_v1": sec_v1, "score_v0": sec_v0, "sec_film": 1.0,
        "sec_cond": 1.0, "vent_modele": 0.4})


def test_brier_rang_et_conclusion():
    n = 30
    sec = np.arange(n) % 2 == 0
    v1 = np.where(sec, 0.9, 0.1)
    b = ob.bilan(_table(n, v1, np.full(n, 0.8), np.where(sec, "sec", "humide"), np.where(sec, 5, 1)))
    assert b["brier"] == pytest.approx({"v1": 0.01, "v0": 0.34, "constante": 0.25})
    assert b["rang"]["v1"] == pytest.approx(1) and np.isnan(b["rang"]["v0"])
    assert b["concluant"] and b["optimiste"] == b["pessimiste"] == 0
    assert "V1 prédit mieux" in ob.texte(b)
    b = ob.bilan(_table(n - 1, 0.9, 0.2, "humide", 2))
    assert not b["concluant"] and b["optimiste"] == n - 1
    assert "NON CONCLUANT" in ob.texte(b) and "trop optimiste" in ob.texte(b)
    assert ob.bilan(ob.pd.DataFrame())["n"] == 0


def test_api(cfg, monde):  # noqa: F811
    grille.calculer(cfg)
    cl = TestClient(api.creer(cfg))
    lat, lon = grille.points(monde[0], 2154)
    o = {"lat": lat[40], "lon": lon[40], "heure": "2026-02-13T10:00", "face": "nord", "etat": "humide",
         "vent": "nul", "adherence": None, "note": "<b>mousse</b>"}
    assert cl.post("/api/observations", json=o).status_code == 200
    l = cl.get("/api/observations").json()
    assert len(l) == 1 and l[0]["note"] == "<b>mousse</b>"
    for faux in ({"lat": 43.6}, {"etat": "gras"}, {"heure": "2099-01-01T10:00"}):
        r = cl.post("/api/observations", json={**o, **faux})
        assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    assert cl.post("/api/observations", json=o, headers={"origin": "http://exemple.org"}).status_code == 403
    assert cl.delete(f"/api/observations/{l[0]['id']}").status_code == 200
    assert cl.delete(f"/api/observations/{l[0]['id']}").status_code == 404
