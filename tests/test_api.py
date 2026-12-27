import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from bleau import api, coordonnees, grille, rendu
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
    return TestClient(api.creer(cfg))


def test_etat_et_cartes(client):
    e = client.get("/api/etat").json()
    assert len(e["coins"]) == 4 and e["heures"] and not e["calcul"]["en_cours"]
    for couche in rendu.COUCHES:
        for vue in rendu.VUES:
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
    assert np.shape(d["par_face"]["score"]) == (n, 5) and len(d["vent"]["f_amont"]) == n
    # Le vent d'une face est bien le produit des facteurs affichés.
    v, k = d["vent"], n // 2
    produit = v["arome"][k] * v["f_reduction"] * v["f_local"][k] * v["f_amont"][k] * v["f_relief"][k]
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
