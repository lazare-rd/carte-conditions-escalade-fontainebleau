"""Pluie mesurée : lecture, fausses pluies, répartition, radar et remplacement dans la série."""
import gzip
import io

import netCDF4
import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from bleau.meteo import archive, mesures, openmeteo

H0 = pd.Timestamp("2026-12-20T00")
PROJ = ("+proj=stere +lat_0=90 +lon_0=0 +lat_ts=45 +ellps=WGS84 +x_0=619652.06 +y_0=5262818.50 +datum=WGS84 +units=m")
LIEUX = {"77186002": (48.406, 2.678), "91405002": (48.382, 2.432), "77333003": (48.27, 2.715)}


@pytest.fixture(autouse=True)
def sans_reseau(monkeypatch):
    monkeypatch.delenv("METEOFRANCE_API_KEY", raising=False)

    def interdit(*a, **k):
        raise AssertionError("aucun test n'utilise le réseau")
    monkeypatch.setattr(requests, "get", interdit)
    monkeypatch.setattr(requests, "head", interdit)


def _serie(cfg, n=6, pluie=1.0):
    _, lats, _, lons = openmeteo._indices(cfg)
    return xr.Dataset({"pluie": (("heure", "lat", "lon"), np.full((n, len(lats), len(lons)), pluie, "float32"))},
                      coords={"heure": pd.date_range(H0, periods=n, freq="h"), "lat": lats, "lon": lons})


def _stations(cfg, valeurs):
    """valeurs : {station: [mm à H0, H0 + 1 h, …]}, None = pas de mesure."""
    l = [(s, "", *LIEUX[s], H0 + pd.Timedelta(hours=k), v) for s, vs in valeurs.items() for k, v in enumerate(vs) if v is not None]
    pd.DataFrame(l, columns=mesures.COLONNES).to_csv(mesures.dossier(cfg) / "stations.csv", index=False)


def _public(lignes):
    t = "NUM_POSTE;NOM_USUEL;LAT;LON;ALTI;AAAAMMJJHH;RR1;QRR1\n" + "\n".join(lignes)
    return gzip.compress(t.encode())


def test_lecture_api():
    d = mesures.lire_api("lat;lon;geo_id_insee;validity_time;t;rr1\n"
                         "48.406;2.6785;77186002;2026-12-28T21:00:00Z;281.05;0.4\n"
                         "48.61;2.68;77306001;2026-12-28T21:00:00Z;281.05;-0.1\n"          # traces
                         "48.27;2.715;77333003;2026-12-28T21:00:00Z;281.05;\n")
    assert list(d.station) == ["77186002", "77306001"] and list(d.pluie) == [0.4, 0.0]
    assert d.heure.iloc[0] == pd.Timestamp("2026-12-28T21")


def test_lecture_fichier_public():
    b = _public(["77186002;FONTAINEBLEAU_SAPC;48.406;2.678;84;2026122000;1.2;1",
                 "77186002;FONTAINEBLEAU_SAPC;48.406;2.678;84;2026122001;9.9;2",               # douteuse
                 "77186002;FONTAINEBLEAU_SAPC;48.406;2.678;84;2026111900;5.0;1",               # trop ancienne
                 "77186002;FONTAINEBLEAU_SAPC;48.406;2.678;84;2026122002;;1"])
    d = mesures.lire_public(io.BytesIO(b), H0)
    assert list(d.pluie) == [1.2] and d.heure.iloc[0] == H0


def test_fausses_pluies():
    n = np.nan
    p = np.array([[0.2, 0, 0], [0, 0, 0], [0, 0, 0], [0.2, 0, 0], [0.2, 0, 0], [0, 0, 0], [0, 0, n],
                  [0.2, 0, n], [0, 0, 3.0], [0, 0, 0], [0, 0, 0], [0.4, 0, 0]])
    r = mesures.sans_fausses_pluies(p)
    assert r[0, 0] == 0, "basculement isolé"
    assert r[3, 0] == r[4, 0] == 0.2, "deux heures de suite : bruine"
    assert r[7, 0] == 0.2, "il pleut ailleurs dans l'heure qui suit"
    assert r[11, 0] == 0.4, "trop pour un seul basculement"
    assert np.isnan(r[6, 2]) and r[8, 2] == 3


def test_repartition():
    v, d = np.array([[4.0, 0.0], [np.nan, 1.0]]), np.array([[0.1, 50.0], [10.0, 10.0]])
    r = mesures.repartir(v, d, 3)
    assert r[0, 0] == pytest.approx(4, abs=1e-3) and r[0, 1] == pytest.approx(2)
    np.testing.assert_allclose(r[1], 1)                   # une station muette ne compte pas pour zéro


def test_stations_remplacent_la_prevision(cfg):
    # Heure 0 : sec partout ; 1 : 3 mm partout ; 2 : deux stations seulement ; ensuite : rien, c'est le futur.
    _stations(cfg, {"77186002": [0, 3, 3], "91405002": [0, 3, 3], "77333003": [0, 3, None]})
    ds = mesures.corriger(cfg, _serie(cfg))
    assert list(ds.pluie_source) == [1, 1, 0, 0, 0, 0]
    np.testing.assert_allclose(ds.pluie[0], 0)
    np.testing.assert_allclose(ds.pluie[1], 3, rtol=1e-6)
    np.testing.assert_allclose(ds.pluie[2:], 1)
    assert ds.pluie.dtype == "float32"


def test_heure_absente_du_modele_reste_absente(cfg):
    _stations(cfg, {s: [2, 2] for s in LIEUX})
    ds = _serie(cfg)
    ds["pluie"][0] = np.nan
    r = mesures.corriger(cfg, ds)
    assert r.pluie[0].isnull().all() and int(r.pluie_source[0]) == 0 and int(r.pluie_source[1]) == 1


def test_mesures_desactivees_ou_ecartees(cfg):
    _stations(cfg, {s: [2, 2] for s in LIEUX})
    cfg["mesures"]["actif"] = False
    ds = mesures.corriger(cfg, _serie(cfg))
    assert (ds.pluie == 1).all() and not ds.pluie_source.any()


def test_station_ecartee(cfg):
    _, lats, _, lons = openmeteo._indices(cfg)
    lieux = {**LIEUX, "77306001": (48.61, 2.68)}
    l = [(s, n, *lieux[s], H0 + pd.Timedelta(hours=k), v) for s, n, v in (("77186002", "FONTAINEBLEAU_SAPC", 8), ("91405002", "", 1),
         ("77333003", "", 1), ("77306001", "MELUN", 1)) for k in range(2)]
    pd.DataFrame(l, columns=mesures.COLONNES).to_csv(mesures.dossier(cfg) / "stations.csv", index=False)
    r = mesures.resumer_stations(cfg, lats, lons)
    assert r[0]["nom"] == "Fontainebleau" and r[0]["id"] == "77186002" and r[0]["pluie_48h"] == 16 and r[0]["part"] > 0.2
    assert [x["km"] for x in r] == sorted(x["km"] for x in r) and sum(x["part"] for x in r) == pytest.approx(1, abs=0.01)
    avec, avant = mesures.corriger(cfg, _serie(cfg)), mesures.empreinte_fichiers(cfg)
    assert float(avec.pluie[0].max()) > 5

    assert mesures.activer(cfg, "77186002", False) and not mesures.activer(cfg, "inconnue", False)
    r = mesures.resumer_stations(cfg, lats, lons)
    assert not r[0]["active"] and r[0]["part"] == 0 and sum(x["part"] for x in r) == pytest.approx(1, abs=0.01)
    sans = mesures.corriger(cfg, _serie(cfg))
    np.testing.assert_allclose(sans.pluie[0], 1, rtol=1e-6)                 # il ne reste que les trois autres
    assert sans.attrs["stations_ecartees"] == ["77186002"]
    assert mesures.empreinte_fichiers(cfg) != avant, "les séries gardées en mémoire doivent être relues"

    mesures.activer(cfg, "77306001", False)                                 # plus que deux : trop peu, retour à la prévision
    assert not mesures.corriger(cfg, _serie(cfg)).pluie_source.any()
    for s in ("77186002", "77306001"):
        mesures.activer(cfg, s, True)
    xr.testing.assert_equal(mesures.corriger(cfg, _serie(cfg)), avec)


def test_station_muette(cfg):
    _, lats, _, lons = openmeteo._indices(cfg)
    _stations(cfg, {"77186002": [0] * 60, "91405002": [0] * 60, "77333003": [3]})
    r = {x["id"]: x for x in mesures.resumer_stations(cfg, lats, lons)}
    assert r["77333003"]["muette"] and r["77333003"]["part"] == 0 and r["77333003"]["pluie_48h"] is None
    assert r["77333003"]["derniere"] == "2026-12-20T00:00:00" and not r["77186002"]["muette"]


def test_serie_et_pluie_mesuree(cfg):
    _, lats, _, lons = openmeteo._indices(cfg)
    f = lambda v: xr.DataArray(np.full((len(lats), len(lons)), float(v)), dims=("lat", "lon"), coords={"lat": lats, "lon": lons})
    champs = {n: {e: f(1) for e in range(5)} for n in ("t2m", "hr", "u10", "v10", "pluie", "ssrd", "nebulosite")}
    archive.ecrire(archive.construire_run(H0, champs, f(100), "openmeteo"), archive.chemin_run(cfg, H0, "openmeteo"))
    _stations(cfg, {s: [2, 2, 2] for s in LIEUX})
    s = archive.serie(cfg)
    assert list(s.pluie[1:, 0, 0]) == [2, 2, 1, 1] and np.isnan(s.pluie[0, 0, 0])
    assert (archive.serie(cfg, mesures=False).pluie[1:] == 1).all()


# --- Radar ---------------------------------------------------------------------

def _mosaique(valeurs, duree=5, quantite="ACRR"):
    """Image de 500 m dont le coin nord-ouest est au nord-ouest de la forêt."""
    from pyproj import Transformer
    f = netCDF4.Dataset("m", "w", memory=1 << 20)
    d = f.createGroup("dataset1/data1")
    d.createDimension("y", valeurs.shape[0]); d.createDimension("x", valeurs.shape[1])
    d.createVariable("data", "u2", ("y", "x"))[:] = valeurs
    d.createGroup("what").setncatts({"quantity": quantite, "gain": 0.01, "offset": 0.0, "nodata": 65535.0, "undetect": 65534.0})
    f["dataset1"].createGroup("what").setncatts({"startdate": "20261220", "enddate": "20261220", "starttime": "003500",
                                                 "endtime": f"00{35 + duree}00"})
    x, y = Transformer.from_crs(4326, PROJ, always_xy=True).transform(2.2, 48.75)
    lon, lat = Transformer.from_crs(PROJ, 4326, always_xy=True).transform(x, y)
    f.createGroup("where").setncatts({"projdef": PROJ, "UL_lon": lon, "UL_lat": lat, "xscale": 500.0, "yscale": 500.0})
    return bytes(f.close()), (x, y)


def test_radar_place_la_pluie_au_bon_endroit(cfg):
    from pyproj import Transformer
    v = np.full((160, 160), 65534)
    _, coin = _mosaique(v)
    x, y = Transformer.from_crs(4326, PROJ, always_xy=True).transform(2.65, 48.40)      # un nœud d'AROME
    i, j = int((coin[1] - y) // 500), int((x - coin[0]) // 500)
    v[i, j], v[0, 0] = 50, 65535
    fin, mm, proj, c, pas = mesures.lire_radar(_mosaique(v)[0])
    assert fin == pd.Timestamp("2026-12-20T00:40") and pas == 500
    assert mm[i, j] == pytest.approx(0.5) and mm[1, 1] == 0 and np.isnan(mm[0, 0])
    _, lats, _, lons = openmeteo._indices(cfg)
    m = mesures.vers_mailles(mm, proj, c, pas, lats, lons)
    a, b = np.unravel_index(np.nanargmax(m), m.shape)
    assert (lats[a], lons[b]) == (48.40, 2.65) and (m > 0).sum() == 1
    assert 0.5 / 30 < m[a, b] < 0.5 / 14                                                # environ 21 pixels par maille


@pytest.mark.parametrize("change", ({"duree": 10}, {"quantite": "DBZH"}))
def test_radar_inattendu_refuse(change):
    with pytest.raises(ValueError, match="inattendue"):
        mesures.lire_radar(_mosaique(np.zeros((4, 4)), **change)[0])


def _images(cfg, heure, n, mm=0.1):
    _, lats, _, lons = openmeteo._indices(cfg)
    for k in range(n):
        mesures.ajouter_radar(cfg, heure - pd.Timedelta(minutes=5 * k), np.full((len(lats), len(lons)), mm), lats, lons)


def test_heure_de_radar(cfg):
    h = pd.DatetimeIndex([H0 + pd.Timedelta(hours=k) for k in (1, 2, 3)])
    _images(cfg, h[0], 12)
    _images(cfg, h[1], 10)                                # deux images manquantes : complétées par la moyenne
    _images(cfg, h[2], 9)
    _, lats, _, lons = openmeteo._indices(cfg)
    r = mesures.pluie_radar(cfg, h, lats, lons)
    np.testing.assert_allclose(r[:2], 1.2, rtol=1e-6)
    assert np.isnan(r[2]).all()
    assert np.isnan(mesures.pluie_radar(cfg, h, lats, lons + 1)).all(), "autre zone : à ignorer"


def test_radar_corrige_par_les_stations(cfg):
    _, lats, _, lons = openmeteo._indices(cfg)
    h = [H0 + pd.Timedelta(hours=k) for k in range(4)]
    for x, mm in zip(h, (0, 0.1, 0.1, 0.1)):
        _images(cfg, x, 12, mm)
    _stations(cfg, {s: [v, 1.2, 0, None] for s, v in zip(LIEUX, (0.4, 0.4, 0.4))})
    r = mesures.corriger(cfg, _serie(cfg, 4))
    assert (r.pluie_source == mesures.RADAR).all()
    np.testing.assert_allclose(r.pluie[0], 0.4, rtol=1e-5)                  # bruine que le radar ne voit pas
    np.testing.assert_allclose(r.pluie[1], 1.2, rtol=1e-5)                  # d'accord : rien ne change
    np.testing.assert_allclose(r.pluie[2], 0, atol=1e-6)                    # le radar voyait une pluie qui n'est pas arrivée
    np.testing.assert_allclose(r.pluie[3], 1.2, rtol=1e-5)                  # stations pas encore publiées : radar seul

    mesures.activer(cfg, "77186002", False)                                 # moins de 3 stations : radar seul
    np.testing.assert_allclose(mesures.corriger(cfg, _serie(cfg, 4)).pluie[0], 0, atol=1e-6)


def test_averse_entre_les_stations_gardee(cfg):
    _, lats, _, lons = openmeteo._indices(cfg)
    glat, glon = (a.ravel() for a in np.meshgrid(lats, lons, indexing="ij"))
    ou = np.array(list(LIEUX.values()))
    d = mesures._distances(np.r_[ou[:, 0], 48.72], np.r_[ou[:, 1], 2.40], glat, glon)        # la dernière est hors de la zone
    radar = np.zeros((1, len(glat)))
    k = int(np.argmax(d[:, :3].min(1)))
    radar[0, k] = 5
    r = mesures.corriger_radar(radar, np.array([[0, 0, 0, 9.0]]), d, 3)
    np.testing.assert_allclose(r, radar)


def test_fichiers_lus_et_heure_en_cours(cfg):
    _images(cfg, H0 + pd.Timedelta("1h"), 1)
    _images(cfg, H0 + pd.Timedelta("2h"), 1)
    noms = [n for n, _ in mesures.empreinte_fichiers(cfg, H0 + pd.Timedelta("70min"))]
    assert noms == ["radar_20261220T01.npz"]


# --- Téléchargement --------------------------------------------------------------

class Reponse:
    def __init__(self, code=200, texte="", contenu=b"", entetes=None):
        self.status_code, self.text, self.content, self.headers = code, texte, contenu, entetes or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def _lignes_publiques(dep):
    s = {77: ("77186002", "77333003"), 91: ("91405002",)}[dep]
    return _public([f"{n};NOM;{LIEUX[n][0]};{LIEUX[n][1]};84;{H0 - pd.Timedelta(hours=k):%Y%m%d%H};1.0;1" for n in s for k in range(100)])


def test_sans_cle_fichiers_publics_une_seule_fois(cfg, monkeypatch):
    lus = []

    def get(url, **k):
        lus.append(url)
        return Reponse(contenu=_lignes_publiques(77 if "H_77" in url else 91))
    # Au 1er janvier, le fichier de la nouvelle année n'existe pas encore.
    monkeypatch.setattr(requests, "head", lambda url, **k: Reponse(404 if "2025-2026" in url else 200, entetes={"Last-Modified": "lundi"}))
    monkeypatch.setattr(requests, "get", get)
    t = H0 + pd.Timedelta("5h")
    assert mesures.completer_stations(cfg, 3, t) == 3 * 68                # 72 h jusqu'à maintenant, dont 5 sans mesure
    assert len(lus) == 2 and all("latest-2024-2025" in u for u in lus)
    assert mesures.completer_stations(cfg, 3, t) == 0 and len(lus) == 2


def test_avec_cle_direct_et_cle_refusee(cfg, monkeypatch):
    f = cfg["chemins"]["donnees"] / "cle_meteofrance.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("secret\n")
    vus = []

    def get(url, params=None, headers=None, **k):
        vus.append((params["id-departement"], headers["apikey"]))
        s = ("77186002", "77333003") if params["id-departement"] == 77 else ("91405002",)
        return Reponse(texte="lat;lon;geo_id_insee;validity_time;rr1\n" + "\n".join(
            f"{LIEUX[n][0]};{LIEUX[n][1]};{n};{H0 - pd.Timedelta(hours=k):%Y-%m-%dT%H:%M:%SZ};0.6" for n in s for k in range(100)))
    monkeypatch.setattr(requests, "get", get)
    t = H0 + pd.Timedelta("20min")
    assert mesures.completer_stations(cfg, 3, t) == 300
    assert vus == [(77, "secret"), (91, "secret")]
    assert mesures.completer_stations(cfg, 3, t) == 0 and len(vus) == 2, "l'heure est déjà là"

    # Clé refusée : c'est dit, et les fichiers publics prennent le relais.
    monkeypatch.setattr(requests, "head", lambda url, **k: Reponse(entetes={"Last-Modified": "lundi"}))
    monkeypatch.setattr(requests, "get", lambda url, **k: Reponse(401) if "public-api" in url
                        else Reponse(contenu=_lignes_publiques(77 if "H_77" in url else 91)))
    lu = []
    monkeypatch.setattr(mesures, "lire_public", lambda source, depuis: lu.append(depuis) or mesures.lire_stations(cfg))
    r = mesures.completer(cfg, 3)
    assert "expiré" in r and "0 valeur(s)" in r and "secret" not in r and len(lu) == 2


def test_api_suspendue_quelques_secondes(cfg, monkeypatch):
    monkeypatch.setenv("METEOFRANCE_API_KEY", "x")
    monkeypatch.setattr(mesures.time, "sleep", lambda s: None)
    codes = iter([500, 500, 200])
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reponse(next(codes)))
    assert mesures._appel(cfg, "DPRadar/v1").status_code == 200
