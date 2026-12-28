import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from bleau import api, coordonnees, donnees, grille, rendu
from bleau.meteo import archive

from . import conftest as c
from .test_grille import monde  # noqa: F401


@pytest.mark.parametrize("texte", [
    "48.4461, 2.6372", "48.4461 2.6372", "48,4461 ; 2,6372", "48.4461N 2.6372E", "2.6372 E, 48.4461 N",
    "48°26'46\"N 2°38'14\"E", "48° 26′ 46″ N, 2° 38′ 14″ E", "2°38'14\"E 48°26'46\"N", "48°26.766'N 2°38.232'E"])
def test_coordonnees_valides(texte):
    assert coordonnees.lire(texte) == pytest.approx((48.4461, 2.6372), abs=1e-4)


def test_hemispheres():
    assert coordonnees.lire("10°0'0\"S 20°30'0\"O") == pytest.approx((-10, -20.5))


@pytest.mark.parametrize("texte", ["", "abc", "48.4461", "95, 2.6", "48.4, 200", "48°70'00\"N 2°38'14\"E",
                                   "48.4N 2.6N", "48.4461, 2.6372, 7", "48°26'46\"N"])
def test_coordonnees_invalides(texte):
    with pytest.raises(ValueError, match="Formats acceptés"):
        coordonnees.lire(texte)


CADRE = {"ouest": 2.57, "sud": 48.44, "est": 2.60, "nord": 48.46, "l": 90, "h": 60}


@pytest.fixture
def client(cfg, monde):  # noqa: F811
    grille.calculer(cfg)
    cl = TestClient(api.creer(cfg))
    cl.cfg = cfg
    return cl


def test_etat_et_cartes(client):
    e = client.get("/api/etat").json()
    assert len(e["coins"]) == 4 and e["heures"] and not e["calcul"]["en_cours"]
    assert {c["groupe"] for c in e["couches"]} == {"Modèle", "Météo AROME (GRIB)", "Arbres (IGN)", "Relief (IGN)"}
    for d in e["couches"]:
        couche = d["id"]
        for vue in (v["id"] for v in d["vues"]):
            r = client.get(f"/api/carte/{couche}/{vue}/3.png", params=CADRE)
            assert Image.open(io.BytesIO(r.content)).size == (90, 60)
    assert client.get("/api/carte/score_v1/dessus/9999.png", params=CADRE).status_code == 404
    assert client.get("/api/carte/autre/dessus/0.png", params=CADRE).status_code == 404
    for faux in ({"l": 10**5, "h": 10**5}, {"l": 0}, {"est": 2.0}, {"nord": 95}):
        assert client.get("/api/carte/vent/sud/0.png", params={**CADRE, **faux}).status_code == 422


def test_image_bien_placee():
    """Chaque pixel d'écran montre le pixel de la grille qui le contient ; le reste est transparent."""
    forme, emprise = (40, 60), (669000, 6815750, 670500, 6816750)
    cadre = (2.580, 48.440, 2.606, 48.455)
    actifs = np.arange(1200, 2400, dtype="int32")                   # moitié sud
    v = (np.arange(1200) % 200).astype("uint8")
    res = {"actifs": actifs, "score_v0": v[None]}
    meta = {"forme": list(forme), "emprise": emprise, "crs": 2154}
    im = np.array(Image.open(io.BytesIO(rendu.image(meta, res, "score_v0", "dessus", 0, cadre, 300, 260))))
    from pyproj import Transformer
    versm, l93 = Transformer.from_crs(4326, 3857, always_xy=True), Transformer.from_crs(3857, 2154, always_xy=True)
    (x0, x1), (y0, y1) = versm.transform([cadre[0], cadre[2]], [cadre[1], cadre[3]])
    vus = 0
    for i in range(3, 260, 16):
        for j in range(3, 300, 16):
            x, y = l93.transform(x0 + (j + 0.5) / 300 * (x1 - x0), y1 - (i + 0.5) / 260 * (y1 - y0))
            c, r = (x - emprise[0]) / 25, (emprise[3] - y) / 25
            if min(c % 1, 1 - c % 1, r % 1, 1 - r % 1) < 0.02:
                continue
            dedans = 0 <= c < 60 and 20 <= r < 40
            assert im[i, j, 3] == (255 if dedans else 0)
            if dedans:
                vus += 1
                attendu = rendu.RAMPES["score"][round(v[int(r) * 60 + int(c) - 1200] / 200 * 255)]
                assert np.abs(im[i, j, :3].astype(int) - attendu).max() <= 3
    assert vus > 30


def test_point_et_hors_zone(client, monde):  # noqa: F811
    lat, lon = grille.points(monde[0], 2154)
    d = client.get("/api/point", params={"lat": lat[40], "lon": lon[40]}).json()
    n = len(d["heures"])
    assert np.shape(d["par_face"]["score"]) == (n, 5) and len(d["vent"]["f_couvert"]) == n
    assert np.shape(d["fin_pluie"]) == np.shape(d["par_face"]["pluie_cumul"]) == (n, 5)
    assert all(h is None or h <= d["heures"][k] for k, l in enumerate(d["fin_pluie"]) for h in l)
    # Le vent d'une face est bien le produit des facteurs affichés.
    v, k = d["vent"], n // 2
    produit = v["arome"][k] * v["f_relief"][k] * v["f_couvert"][k] * v["f_pente"][k]
    assert v["local"][k] == pytest.approx(produit, abs=0.02)
    r = client.get("/api/coordonnees", params={"q": "43.6, 1.44"})
    assert r.status_code == 422 and "hors de la zone" in r.json()["detail"]
    assert "Formats" in client.get("/api/coordonnees", params={"q": "ici"}).json()["detail"]


def test_import_refuse(client, tmp_path):
    f = c.ecrire_run(tmp_path / "r.grib", sans=("tp",))
    r = client.post("/api/meteo/import", files={"fichier": f.open("rb")})
    assert r.status_code == 422 and "précipitations" in r.json()["detail"]
    r = client.post("/api/meteo/import", files={"fichier": b"x"}, headers={"origin": "http://exemple.org"})
    assert r.status_code == 403
    assert client.get("/api/etat", headers={"host": "exemple.org"}).status_code == 400


def test_echelle_absolue():
    r = {"score_min": np.full((1, 5, 4, 4), 100, "uint8"), "motifs": np.zeros((1, 5, 4, 4), "uint8")}
    v, _ = rendu.choisir_vue(r, "score_v1", "sud", 0)
    assert (v == 0.5).all()                      # une carte uniforme n'est pas étirée
    clarte = rendu.RAMPES["score"] @ [0.299, 0.587, 0.114]
    assert (np.diff(clarte) > -1).all()          # ordre lisible sans distinguer rouge et vert


def test_meilleure_et_moyenne_ignorent_le_dessus():
    s = np.array([200, 20, 40, 60, 80], "uint8").reshape(1, 5, 1, 1)
    m = np.array([0, 1, 1, 0, 0], "uint8").reshape(1, 5, 1, 1)
    r = {"score_min": s, "motifs": m, "vent": s}
    v, motif = rendu.choisir_vue(r, "score_v1", "meilleure", 0)
    assert v[0, 0] == 0.4 and motif[0, 0] == 0
    v, motif = rendu.choisir_vue(r, "score_v1", "moyenne", 0)
    assert v[0, 0] == 0.25 and motif[0, 0] == 1
    assert rendu.choisir_vue(r, "score_v1", "dessus", 0)[0][0, 0] == 1


def test_valeur_sous_le_curseur(client, monde):  # noqa: F811
    couches, s = monde
    lat, lon = grille.points(couches, 2154)
    e = client.get("/api/etat").json()
    k, h = 3, np.datetime64(e["heures"][3], "ns")

    def lire(couche, vue="unique", la=lat[40], lo=lon[40]):
        r = client.get("/api/valeur", params={"couche": couche, "vue": vue, "k": k, "lat": la, "lon": lo})
        assert r.status_code == 200
        return r.json()

    maille = s.sel(heure=h).sel(lat=lat[40], lon=lon[40], method="nearest")
    assert lire("meteo_t")["valeur"] == pytest.approx(float(maille.t2m), abs=1e-3)
    assert lire("meteo_vent")["valeur"] == pytest.approx(float(np.hypot(maille.u10, maille.v10)), abs=1e-3)
    assert lire("meteo_vent100")["valeur"] == pytest.approx(10)
    champ = donnees.champ_meteo(s, "meteo_vent100", h)
    assert (champ[1] == 10).all() and (champ[2] == 0).all()          # la flèche suit le vent à 100 m
    assert lire("relief_altitude")["valeur"] == pytest.approx(couches["altitude"].ravel()[40], abs=1e-3)
    assert lire("arbres_type")["texte"]
    _, r = grille.dernier(client.cfg)
    p = list(r["actifs"]).index(40)
    v = lire("score_v1", "sud")
    assert v["valeur"] == pytest.approx(r["score_min"][k][3, p] / 200, abs=1e-3)
    assert v["score"] == pytest.approx(r["score_min"][k][1:, p].max() / 200)
    loin = lire("relief_altitude", la=43.6, lo=1.44)
    assert loin["valeur"] is None and loin["score"] is None
    assert client.get("/api/valeur", params={"couche": "x", "vue": "sud", "k": 0, "lat": 48, "lon": 2}).status_code == 404


def test_mailles_meteo_brutes():
    """Chaque pixel prend la couleur de la maille la plus proche, le nord en haut ; NaN transparent."""
    lat, lon = np.array([48.40, 48.425, 48.45]), np.array([2.60, 2.625])
    v = np.array([[0.0, 1], [2, 3], [4, np.nan]])
    d = {"id": "meteo_t", "dec": 1, "couleurs": ["#000000", "#ffffff"], "min": 0, "max": 5}
    cadre = 2.5875, 48.3875, 2.6375, 48.4625
    im = np.array(Image.open(io.BytesIO(donnees.image_meteo((v, v, v), d, lat, lon, cadre, 40, 60))))
    assert [im[y, x, 0] for y, x in ((55, 5), (55, 35), (30, 5), (30, 35), (5, 5))] == [0, 51, 102, 153, 204]
    assert im[5, 35, 3] == 0


def test_secteurs_d_horizon():
    h = np.zeros((36, 1, 1))
    h[9] = 10                                                       # relief plein est seulement
    c = {"horizon": h, "couvert_amont": np.arange(8.0).reshape(8, 1, 1) / 10}
    assert donnees.champ_terrain(c, "relief_horizon", "dir_2") > 0
    assert donnees.champ_terrain(c, "relief_horizon", "dir_6") == 0
    assert donnees.champ_terrain(c, "arbres_amont", "dir_3") == pytest.approx(30)


def test_interface_perimee_refusee(tmp_path):
    import os
    web, source = tmp_path / "web" / "dist", tmp_path / "web" / "src" / "main.ts"
    with pytest.raises(ValueError, match="non construite"):
        api.verifier_interface(web)
    for f in (web / "index.html", source):
        f.parent.mkdir(parents=True)
        f.write_text("")
    os.utime(source, (1000, 1000))
    api.verifier_interface(web)
    os.utime(web / "index.html", (500, 500))
    with pytest.raises(ValueError, match="plus ancienne"):
        api.verifier_interface(web)


def test_page_jamais_gardee_en_cache(cfg, monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text("<p>page</p>")
    monkeypatch.setattr(api, "WEB", tmp_path)
    assert TestClient(api.creer(cfg)).get("/").headers["cache-control"] == "no-cache"


def test_page_d_une_autre_version(cfg, monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text('<script type="module" src="/assets/index-Neuf.js"></script>')
    monkeypatch.setattr(api, "WEB", tmp_path)
    cl, fetch = TestClient(api.creer(cfg)), {"sec-fetch-dest": "empty"}
    lire = lambda **e: cl.get("/api/observations", headers=e)
    for vieux in ({}, {"x-page": "index-Vieux.js"}):
        r = lire(**fetch, **vieux)
        assert r.status_code == 409 and "ancienne version" in r.json()["detail"]
    for bon in ({**fetch, "x-page": "index-Neuf.js"}, {**fetch, "x-page": "dev"}, {}):
        assert lire(**bon).status_code == 200
    # MapLibre demande les images par fetch, sans l'en-tête : elles ne doivent pas être refusées.
    assert cl.get("/api/carte/score_v1/sud/0.png", params=CADRE, headers=fetch).status_code != 409


def test_lieux(client, monde):  # noqa: F811
    lat, lon = grille.points(monde[0], 2154)
    ici, la = f"{lat[40]:.6f}, {lon[40]:.6f}", f"{lat[50]:.6f}, {lon[50]:.6f}"
    poster = lambda nom, c: client.post("/api/lieux", json={"nom": nom, "coordonnees": c})
    a = poster("  Bas   Cuvier ", ici).json()["id"]
    assert poster("éléphant", la).status_code == 200
    # Relu par une application relancée : l'enregistrement est durable.
    l = TestClient(api.creer(client.cfg)).get("/api/lieux").json()
    assert [x["nom"] for x in l] == ["Bas Cuvier", "éléphant"]
    assert (l[0]["lat"], l[0]["lon"]) == pytest.approx((lat[40], lon[40]), abs=1e-6)
    for nom, c, message in (("bas cuvier", la, "déjà"), (" ", la, "nom"), ("x" * 61, la, "long"),
                            ("A", "43.6, 1.44", "hors de la zone"), ("A", "ici", "Formats")):
        r = poster(nom, c)
        assert r.status_code == 422 and message in r.json()["detail"]
    assert client.put(f"/api/lieux/{a}", json={"nom": "bas cuvier", "coordonnees": la}).status_code == 200
    assert client.put(f"/api/lieux/{a}", json={"nom": "Éléphant".lower(), "coordonnees": la}).status_code == 422
    assert client.put("/api/lieux/999", json={"nom": "Z", "coordonnees": la}).status_code == 404
    assert client.delete(f"/api/lieux/{a}").status_code == 200 and client.delete(f"/api/lieux/{a}").status_code == 404
    assert [x["nom"] for x in client.get("/api/lieux").json()] == ["éléphant"]
    assert client.get("/api/observations").json() == []


def test_stations(client, cfg, monkeypatch):
    from bleau.meteo import mesures
    assert client.get("/api/stations").json()["stations"] == []
    (mesures.dossier(cfg) / "stations.csv").write_text(
        "station,nom,lat,lon,heure,pluie\n" + "".join(f"{s},,{la},{lo},2026-02-12T0{h}:00:00,1.0\n" for h in range(3)
                                                     for s, la, lo in (("77186002", 48.406, 2.678), ("91405002", 48.382, 2.432))))
    v = client.get("/api/etat").json()
    assert v["stations_a_jour"]
    r = client.put("/api/stations/77186002", json={"active": False}).json()
    assert [s["active"] for s in r["stations"]] == [False, True] and r["minimum"] == 3
    e = client.get("/api/etat").json()
    assert not e["stations_a_jour"] and e["version"] != v["version"]
    assert client.put("/api/stations/00000000", json={"active": False}).status_code == 404
    client.put("/api/stations/77186002", json={"active": True})
    assert client.get("/api/etat").json()["stations_a_jour"]


def test_recalcul_un_seul_a_la_fois(client, monkeypatch):
    lances = []

    class Processus:
        returncode = None

        def __init__(self, commande, **_):
            lances.append(commande[-1])

        def poll(self):
            return self.returncode
    monkeypatch.setattr(api.subprocess, "Popen", Processus)
    assert client.post("/api/calcul", params={"modele": "icond2"}).status_code == 202
    assert client.get("/api/etat").json()["calcul"]["en_cours"]
    assert client.post("/api/calcul").status_code == 409 and lances == ["icond2"]
    assert client.post("/api/calcul", params={"modele": "gfs"}).status_code == 422
