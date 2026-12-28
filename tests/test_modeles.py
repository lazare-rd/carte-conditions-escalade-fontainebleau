"""Autres modèles météo : regrillage, conversion, archive séparée, comparaison sur la fiche. Sans réseau."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bleau import api, comparaison, grille
from bleau.meteo import archive, modeles, openmeteo

from .test_forcages import _serie
from .test_grille import monde  # noqa: F401

RUN = pd.Timestamp("2026-02-10T00")
N = 6


def test_poids_exacts_sur_un_plan():
    g = np.random.default_rng(1)
    lat, lon = g.uniform(47.9, 48.9, 4000), g.uniform(2, 3.2, 4000)
    lats, lons = np.arange(48.2, 48.56, 0.025), np.arange(2.35, 2.91, 0.025)
    mailles, sommets, p = modeles.poids(lat, lon, lats, lons)
    assert (p > -1e-9).all() and np.allclose(p.sum(1), 1)
    v = (3 * lat - 2 * lon)[mailles]
    attendu = 3 * lats[:, None] - 2 * lons[None]
    np.testing.assert_allclose((v[sommets] * p).sum(1).reshape(attendu.shape), attendu, atol=1e-9)
    with pytest.raises(ValueError, match="domaine"):
        modeles.poids(lat[lat > 48.4], lon[lat > 48.4], lats, lons)
    with pytest.raises(ValueError, match="hors du domaine"):
        modeles.poids(lat + 5, lon, lats, lons)


def test_plages():
    assert modeles._plages(np.array([3, 4, 9, 900, 901])) == [slice(3, 10), slice(900, 902)]


def test_direction_du_vent():
    u, v = modeles._composantes(np.array([10.0, 10]), np.array([270.0, 0]))     # d'ouest, puis du nord
    np.testing.assert_allclose([u, v], [[10, 0], [0, -10]], atol=1e-9)


class Maillage(modeles.Maillage):
    """Trois mailles, dont la moyenne alimente chaque nœud ; les fichiers viennent d'un dictionnaire."""

    def __init__(self, cfg, fichiers):
        _, self.lats, _, self.lons = openmeteo._indices(cfg)
        n = len(self.lats) * len(self.lons)
        self.sommets, self.poids = np.tile([0, 1, 2], (n, 1)), np.full((n, 3), 1 / 3)
        self.alt, self.fichiers = np.full((len(self.lats), len(self.lons)), 100.0), fichiers

    def brut(self, _, chemin):
        nom = chemin.split("/")[-1][:-3]
        if nom not in self.fichiers:
            raise FileNotFoundError(chemin)
        n = N - 1 if nom in ("precipitation",) or "radiation" in nom else N
        return np.tile(np.asarray(self.fichiers[nom], float).reshape(-1, 1), (3 if np.ndim(self.fichiers[nom]) == 0 else 1, n))


COMMUNS = {"temperature_2m": 5, "relative_humidity_2m": 80, "precipitation": 0.4, "cloud_cover": 50}
ICON = COMMUNS | {"direct_radiation": 100, "diffuse_radiation": 50, "wind_u_component_10m": 3, "wind_v_component_10m": 0,
                  "wind_u_component_80m": 6, "wind_v_component_80m": -2, "wind_u_component_120m": 8, "wind_v_component_120m": -4}
# Trois mailles de part et d'autre du nord : une moyenne de directions donnerait un vent du sud.
DMI = COMMUNS | {"shortwave_radiation": 150, "wind_speed_10m": 3, "wind_direction_10m": 270,
                 "wind_speed_100m": 9, "wind_direction_100m": [350, 0, 10]}


def test_lire_icon(cfg):
    ds = modeles.lire_run(cfg, "icond2", RUN, Maillage(cfg, ICON), None)
    assert ds.attrs["modele"] == "icond2" and ds.attrs["strd_origine"] == "brutsaert"
    np.testing.assert_allclose(ds.u100, 7)
    np.testing.assert_allclose(ds.v100, -3)
    assert np.isnan(ds.ssrd[0]).all() and (ds.ssrd[1:] == 150).all()          # sans la correction propre à AROME
    np.testing.assert_allclose(ds.pluie[1:], 0.4, rtol=1e-6)


def test_lire_harmonie(cfg):
    ds = modeles.lire_run(cfg, "dmi", RUN, Maillage(cfg, DMI), None)
    np.testing.assert_allclose(ds.u10, 3, rtol=1e-6)
    np.testing.assert_allclose(ds.u100, 0, atol=1e-6)
    assert (ds.v100 < -8.8).all()


@pytest.mark.parametrize("absent", ["wind_u_component_120m", "precipitation", "cloud_cover"])
def test_run_incomplet(cfg, absent):
    with pytest.raises(modeles.Incomplet):
        modeles.lire_run(cfg, "icond2", RUN, Maillage(cfg, {k: v for k, v in ICON.items() if k != absent}), None)


def test_archives_separees_et_panne_isolee(cfg, monkeypatch):
    def ouvrir(c, modele, _):
        if modele == "dmi":
            raise OSError("réseau")
        return Maillage(c, ICON)

    monkeypatch.setattr(modeles, "_fs", lambda: None)
    monkeypatch.setattr(modeles, "Maillage", ouvrir)
    r = modeles.completer(cfg, 1, RUN + pd.Timedelta("5h"))
    assert r["icond2"] == 10 and "réseau" in r["dmi"]            # deux jours entamés, un run toutes les 3 h
    assert modeles.completer(cfg, 1, RUN + pd.Timedelta("5h"))["icond2"] == 0
    assert archive.lister(cfg) == [] and len(archive.lister(cfg, "icond2")) == 10
    assert float(archive.serie(cfg, modele="icond2").u100[0, 0, 0]) == 7


def _archiver(cfg, monkeypatch, **autres):
    """`monde` remplace l'archive par une seule série : on y ajoute celles des autres modèles."""
    series, d = {archive.AROME: archive.serie(cfg), **autres}, cfg["chemins"]["donnees"]
    d.mkdir(parents=True, exist_ok=True)
    for m in series:
        (d / f"{m}_20260212T06_openmeteo.nc").touch()

    def serie(c, debut=None, fin=None, modele=archive.AROME, mesures=True):
        if modele not in series:
            raise ValueError("Aucun run archivé")
        return series[modele]

    monkeypatch.setattr(archive, "lister", lambda c, m=archive.AROME: [d / f"{m}_20260212T06_openmeteo.nc"] if m in series else [])
    monkeypatch.setattr(archive, "serie", serie)


def test_comparaison(cfg, monde, monkeypatch, tmp_path):  # noqa: F811
    couches, s = monde
    cfg["grille"]["heures_passees"] = 6
    grille.calculer(cfg)
    m, _ = grille.dernier(cfg)
    heures = pd.DatetimeIndex(m["heures"])
    identique = s.isel(heure=slice(0, -10))                       # même météo, prévision plus courte
    _archiver(cfg, monkeypatch, icond2=identique)
    monkeypatch.setattr(comparaison, "PASSE_MIN", pd.Timedelta(0))
    lat, lon = grille.points(couches, 2154)
    cl, q = TestClient(api.creer(cfg)), {"lat": lat[40], "lon": lon[40]}
    p, r = cl.get("/api/point", params=q).json(), cl.get("/api/comparaison", params=q)
    assert r.status_code == 200
    arome, icon, dmi = r.json()["modeles"]
    assert arome == {"id": "arome0025", "nom": "AROME", "affiche": True, "motif": None}
    assert r.json()["heures"] == p["heures"] == [str(h)[:19].replace(" ", "T") for h in heures]
    n = sum(icon["couvert"])
    assert n == len(heures) - 10 and icon["run"] == "2026-02-12T06:00:00"
    assert icon["score"][:n] == p["par_face"]["score"][:n]         # même météo, même résultat
    assert icon["pluie"][:n] == p["meteo"]["pluie"][:n]
    assert icon["score"][n:] == [[None] * 5] * 10
    assert "Aucun run" in dmi["motif"] and "score" not in dmi
    monkeypatch.setattr(comparaison, "PASSE_MIN", pd.Timedelta("9D"))
    with pytest.raises(ValueError, match="moins de 72 h"):
        comparaison.preparer(s, heures)
    assert cl.get("/api/comparaison", params={"lat": 43.6, "lon": 1.44}).status_code == 422


def test_prevision_trop_ancienne():
    s = _serie(96)
    fin = pd.Timestamp(s.heure.values[-1])
    with pytest.raises(ValueError, match="trop ancienne"):
        comparaison.preparer(s, pd.date_range(fin + pd.Timedelta("1h"), periods=3, freq="h"))


def test_cartes_par_modele(cfg, monde, monkeypatch):  # noqa: F811
    couches, s = monde
    cfg["grille"]["heures_passees"] = 6
    pluvieux = s.copy(deep=True)
    pluvieux["pluie"][1:] = 1.0
    _archiver(cfg, monkeypatch, icond2=pluvieux)
    with pytest.raises(ValueError, match="Moins de 72 h"):
        grille.calculer(cfg, modele="icond2")
    monkeypatch.setattr(grille, "PASSE_MIN", pd.Timedelta(0))
    grille.calculer(cfg)
    grille.calculer(cfg, modele="icond2")
    assert grille.calcules(cfg, "pilote") == ["arome0025", "icond2"]
    with pytest.raises(ValueError, match="Aucun run"):
        grille.calculer(cfg, modele="dmi")

    lat, lon = grille.points(couches, 2154)
    cl, q = TestClient(api.creer(cfg)), {"lat": lat[40], "lon": lon[40]}
    a, i = cl.get("/api/etat").json(), cl.get("/api/etat", params={"modele": "icond2"}).json()
    assert [m["calcule"] for m in a["modeles"]] == [True, True, False] and (a["modele"], i["modele"]) == ("arome0025", "icond2")
    assert "Météo ICON-D2" in {c["groupe"] for c in i["couches"]}
    assert not any("maille AROME" in c["note"] or "Vent AROME" in c["note"] for c in i["couches"])
    k = len(i["heures"]) - 1
    val = lambda **p: cl.get("/api/valeur", params={"couche": "meteo_pluie", "vue": "unique", "k": k, **q, **p}).json()
    assert val()["valeur"] == 0 and val(modele="icond2")["valeur"] == 1
    assert val(modele="icond2")["score"] == 0
    cadre = {"ouest": 2.57, "sud": 48.44, "est": 2.60, "nord": 48.46, "l": 90, "h": 60}
    carte = lambda m: cl.get(f"/api/carte/meteo_pluie/unique/{k}.png", params={**cadre, "modele": m}).content
    assert carte("arome0025") != carte("icond2")
    # La fiche suit le modèle choisi, et la comparaison remet AROME parmi les autres.
    p = cl.get("/api/point", params={**q, "modele": "icond2"}).json()
    assert p["modele"]["nom"] == "ICON-D2" and p["meteo"]["pluie"][k] == 1
    monkeypatch.setattr(comparaison, "PASSE_MIN", pd.Timedelta(0))
    c = cl.get("/api/comparaison", params={**q, "modele": "icond2"}).json()["modeles"]
    assert [m["affiche"] for m in c] == [False, True, False] and c[0]["pluie"][k] == 0
    r = cl.get("/api/etat", params={"modele": "dmi"})
    assert r.status_code == 422 and "HARMONIE DMI" in r.json()["detail"]
    assert "inconnu" in cl.get("/api/etat", params={"modele": "../x"}).json()["detail"]
