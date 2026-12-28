"""Pluie mesurée par les stations et le radar de Météo-France. Elle remplace la pluie prévue, dans le passé.

Deux sources pour les stations, réunies dans `mesures/stations.csv` :
- l'API « Paquet Observations » : en direct, quelques jours, avec une clé gratuite ;
- les fichiers publics : sans clé, tout l'historique, mais mis à jour une fois par jour.
Le radar (API, avec clé) donne la lame d'eau de 5 min la plus récente, sans archive : il faut le lire toutes
les 5 min. Il est ramené aux mailles d'AROME, un fichier par heure.
Heures en UTC ; la pluie porte sur l'heure qui SE TERMINE à `heure`, comme dans `archive`.
"""
from __future__ import annotations

import io
import json
import logging
import os
import time
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer

log = logging.getLogger("bleau")
API = "https://public-api.meteofrance.fr/public"
PUBLIC = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR"
PREVUE, STATIONS, RADAR = 0, 1, 2                # valeurs de `pluie_source`
COLONNES = ["station", "nom", "lat", "lon", "heure", "pluie"]
GARDE = pd.Timedelta("100D")                     # les runs passés ne sont disponibles que 3 mois
IMAGES_H = 12                                    # images radar par heure
MAILLE_KM = 2.5                                  # une station plus loin de toute maille est hors de la zone
AUGET = 0.2                                      # mm, plus petite pluie que comptent la plupart des stations


class CleRefusee(ValueError):
    pass


def dossier(cfg) -> Path:
    d = cfg["chemins"]["donnees"] / "meteo" / "mesures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cle(cfg) -> str | None:
    """Clé de l'API : variable METEOFRANCE_API_KEY, ou fichier donnees/cle_meteofrance.txt (ignoré par git)."""
    f = cfg["chemins"]["donnees"] / "cle_meteofrance.txt"
    return os.environ.get("METEOFRANCE_API_KEY", "").strip() or (f.read_text().strip() if f.exists() else "") or None


def _appel(cfg, chemin, essais=3, **params) -> requests.Response:
    """L'API répond parfois 500 « SUSPENDED » pendant quelques secondes : on insiste un peu."""
    for n in range(essais):
        r = requests.get(f"{API}/{chemin}", params=params, headers={"apikey": cle(cfg)}, timeout=60)
        if r.status_code in (401, 403):
            raise CleRefusee("Clé Météo-France refusée : elle a expiré, ou n'est pas abonnée à « "
                             f"{chemin.split('/')[0]} »")
        if r.status_code < 500 or n == essais - 1:
            break
        time.sleep(5 * 2**n)
    r.raise_for_status()
    return r


# --- Stations -----------------------------------------------------------------

def _table(station, nom, lat, lon, heure, pluie) -> pd.DataFrame:
    t = pd.DataFrame({"station": station.str.strip(), "nom": nom, "lat": lat.astype(float), "lon": lon.astype(float),
                      "heure": heure, "pluie": pd.to_numeric(pluie, errors="coerce")}, columns=COLONNES)
    t["pluie"] = t.pluie.clip(lower=0)           # -0,1 : traces
    return t.dropna(subset=["pluie"])


def lire_api(texte: str) -> pd.DataFrame:
    d = pd.read_csv(io.StringIO(texte), sep=";", dtype=str)
    heure = pd.to_datetime(d.validity_time, utc=True).dt.tz_localize(None)
    return _table(d.geo_id_insee, "", d.lat, d.lon, heure, d.rr1)


def lire_public(source, depuis) -> pd.DataFrame:
    """Fichier départemental compressé ; seules les heures à partir de `depuis` sont gardées."""
    morceaux = []
    for d in pd.read_csv(source, sep=";", compression="gzip", dtype=str, chunksize=100_000, skipinitialspace=True,
                         usecols=["NUM_POSTE", "NOM_USUEL", "LAT", "LON", "AAAAMMJJHH", "RR1", "QRR1"]):
        d = d[(d.AAAAMMJJHH >= f"{depuis:%Y%m%d%H}") & (d.QRR1.str.strip() != "2")]      # 2 : valeur douteuse
        morceaux.append(_table(d.NUM_POSTE, d.NOM_USUEL.str.strip(), d.LAT, d.LON,
                               pd.to_datetime(d.AAAAMMJJHH, format="%Y%m%d%H"), d.RR1))
    return pd.concat(morceaux, ignore_index=True)


def lire_stations(cfg) -> pd.DataFrame:
    f = dossier(cfg) / "stations.csv"
    if not f.exists():
        return pd.DataFrame(columns=COLONNES).astype({"heure": "datetime64[ns]", "pluie": float, "lat": float, "lon": float})
    return pd.read_csv(f, dtype={"station": str, "nom": str}, parse_dates=["heure"], keep_default_na=False,
                       na_values={"pluie": [""]})


def _remplacer(f: Path, ecrire):
    tmp = f.with_name(f".{os.getpid()}_{f.name}")
    ecrire(tmp)
    os.replace(tmp, f)


def _pres(cfg, df) -> pd.DataFrame:
    z = cfg["zone"]
    lat, lon = (z["lat_min"] + z["lat_max"]) / 2, (z["lon_min"] + z["lon_max"]) / 2
    return df[_distances(df.lat.values, df.lon.values, np.array([lat]), np.array([lon]))[0] <= cfg["mesures"]["rayon_km"]]


def _distances(lat, lon, lat_n, lon_n):
    """Distances en km, forme (nœuds, stations)."""
    k = np.cos(np.radians(np.mean(lat_n)))
    return 111.2 * np.hypot(lat_n[:, None] - lat, (lon_n[:, None] - lon) * k)


def _publics(cfg, jours, maintenant) -> list[pd.DataFrame]:
    """Fichiers publics changés depuis la dernière lecture, ou relus si l'on remonte plus loin."""
    f, r = dossier(cfg) / "publics.json", []
    vus = json.loads(f.read_text()) if f.exists() else {}
    depuis = maintenant - pd.Timedelta(days=jours)
    for dep in cfg["mesures"]["departements"]:
        for an in (maintenant.year, maintenant.year - 1):          # le nom change au début de l'année
            url = f"{PUBLIC}/H_{dep}_latest-{an - 1}-{an}.csv.gz"
            t = requests.head(url, timeout=30)
            if t.status_code != 404:
                break
        t.raise_for_status()
        date, ancien = t.headers.get("Last-Modified"), vus.get(str(dep), {})
        if date and ancien.get("date") == date and ancien["depuis"] <= depuis.isoformat():
            continue
        g = requests.get(url, timeout=120)
        g.raise_for_status()
        r.append(lire_public(io.BytesIO(g.content), depuis))
        vus[str(dep)] = {"date": date, "depuis": depuis.isoformat()}
        log.info("Stations du %s : fichier public lu", dep)
    if r:
        _remplacer(f, lambda p: p.write_text(json.dumps(vus)))
    return r


def _trou(cfg, df, jours, maintenant) -> bool:
    """Des heures d'il y a plus de deux jours ont-elles trop peu de stations ? Les fichiers publics les ont."""
    h = pd.date_range((maintenant - pd.Timedelta(days=jours)).ceil("h"), maintenant - pd.Timedelta("48h"), freq="h")
    return bool((_pres(cfg, df).groupby("heure").station.nunique().reindex(h, fill_value=0)
                 < cfg["mesures"]["stations_min"]).any())


def completer_stations(cfg, jours=None, maintenant=None, direct=True) -> int:
    """Ajoute les mesures manquantes. Retourne le nombre de valeurs nouvelles ou corrigées.

    direct=False : fichiers publics seulement, même avec une clé.
    """
    direct = direct and cle(cfg) is not None
    maintenant = maintenant or pd.Timestamp.now("UTC").tz_localize(None)
    jours = jours or cfg["amorcage"]["jours"]
    avant = lire_stations(cfg)
    lus = []
    if direct:
        if not len(avant) or avant.heure.max() < maintenant.floor("h"):
            lus = [lire_api(_appel(cfg, "DPPaquetObs/v2/paquet/horaire", **{"id-departement": d, "format": "csv"}).text)
                   for d in cfg["mesures"]["departements"]]
    if not direct or _trou(cfg, pd.concat([avant, *lus], ignore_index=True), jours, maintenant):
        lus += _publics(cfg, jours, maintenant)
    if not lus:
        return 0
    tout = _pres(cfg, pd.concat([avant, *lus], ignore_index=True))
    tout = tout[tout.heure >= maintenant - max(GARDE, pd.Timedelta(days=jours))]
    noms = dict(tout.loc[tout.nom != "", ["station", "nom"]].values)       # l'API ne les donne pas
    tout = tout.drop_duplicates(["station", "heure"], keep="last").sort_values(["heure", "station"])
    tout["nom"] = [noms.get(s, "") for s in tout.station]
    f, texte = dossier(cfg) / "stations.csv", tout.to_csv(index=False)
    if f.exists() and f.read_text() == texte:
        return 0
    _remplacer(f, lambda p: p.write_text(texte))
    m = tout.merge(avant, how="left", on=["station", "heure"], suffixes=("", "_avant"))
    return int((m.pluie != m.pluie_avant).sum())


def ecartees(cfg) -> list[str]:
    """Stations que l'utilisateur a désactivées : lues et affichées, mais ignorées par le calcul."""
    f = dossier(cfg) / "ecartees.json"
    return json.loads(f.read_text()) if f.exists() else []


def activer(cfg, station, active) -> bool:
    """Prend en compte ou écarte une station. False si elle est inconnue."""
    if station not in set(lire_stations(cfg).station):
        return False
    l = sorted({*ecartees(cfg)} - {station} | (set() if active else {station}))
    _remplacer(dossier(cfg) / "ecartees.json", lambda p: p.write_text(json.dumps(l)))
    return True


def resumer_stations(cfg, lats, lons) -> list[dict]:
    """Stations de la plus proche à la plus lointaine du centre de la zone, avec leur rôle dans le calcul.

    part : poids moyen de la station sur les mailles (lats, lons), 0 à 1, parmi celles qui comptent. muette : aucune
    mesure sur les 48 dernières heures connues.
    """
    df, non = _pres(cfg, lire_stations(cfg)), set(ecartees(cfg))
    if not len(df):
        return []
    recent = df[df.heure > df.heure.max() - pd.Timedelta("48h")]
    ou = df.drop_duplicates("station", keep="last").set_index("station")
    glat, glon = (a.ravel() for a in np.meshgrid(lats, lons, indexing="ij"))
    compte = np.array([s in set(recent.station) and s not in non for s in ou.index])
    w = compte / np.maximum(_distances(ou.lat.values, ou.lon.values, glat, glon), 1.0) ** cfg["mesures"]["puissance"]
    part = (w / np.maximum(w.sum(1, keepdims=True), 1e-12)).mean(0)
    km = _distances(ou.lat.values, ou.lon.values, np.array([np.mean(lats)]), np.array([np.mean(lons)]))[0]
    pluie = recent.groupby("station").pluie.sum()
    r = [{"id": s, "nom": (o.nom or s).replace("_SAPC", "").replace("_", " ").title(), "lat": o.lat, "lon": o.lon,
          "km": round(float(k)), "active": s not in non, "muette": s not in pluie.index, "derniere": o.heure.isoformat(),
          "pluie_48h": round(float(pluie[s]), 1) if s in pluie.index else None, "part": round(float(p), 3)}
         for (s, o), k, p in zip(ou.iterrows(), km, part)]
    return sorted(r, key=lambda x: x["km"])


def sans_fausses_pluies(p: np.ndarray) -> np.ndarray:
    """(heures, stations). Retire les basculements isolés de l'auget : rosée ou égouttage, pas de la pluie.

    Isolé : 0,2 mm au plus, rien à cette station l'heure d'avant ni d'après, rien ailleurs à une heure près.
    """
    pleut = np.nan_to_num(p) > 0
    voisines = np.zeros_like(pleut)
    voisines[1:] |= pleut[:-1]
    voisines[:-1] |= pleut[1:]
    autour = pleut | voisines
    ailleurs = autour.sum(1, keepdims=True) - autour > 0
    return np.where(pleut & (p <= AUGET + 1e-6) & ~voisines & ~ailleurs, 0.0, p)


def repartir(valeurs, distances, puissance):
    """Moyenne des stations pondérée par 1 / distance^puissance : (heures, stations) -> (heures, nœuds)."""
    w = 1 / np.maximum(distances, 1.0) ** puissance
    ok = np.isfinite(valeurs)
    return np.nan_to_num(valeurs) @ w.T / np.maximum(ok @ w.T, 1e-12)


# --- Radar --------------------------------------------------------------------

def vers_mailles(pluie, projection, coin, pas, lats, lons):
    """Moyenne des pixels du radar dans chaque maille centrée sur un nœud (lat, lon). NaN si trop de trous.

    coin : (x, y) du coin nord-ouest de l'image, dans sa projection ; pas en m ; ligne 0 au nord.
    """
    t = Transformer.from_crs(4326, projection, always_xy=True)
    d = (lats[1] - lats[0]) / 2, (lons[1] - lons[0]) / 2
    glat, glon = np.meshgrid(np.r_[lats - d[0], lats[-1] + d[0]], np.r_[lons - d[1], lons[-1] + d[1]])
    x, y = t.transform(glon.ravel(), glat.ravel())
    ny, nx = pluie.shape
    j0, j1 = max(0, int((min(x) - coin[0]) // pas)), min(nx, int((max(x) - coin[0]) // pas) + 1)
    i0, i1 = max(0, int((coin[1] - max(y)) // pas)), min(ny, int((coin[1] - min(y)) // pas) + 1)
    if i0 >= i1 or j0 >= j1:
        raise ValueError("La zone est hors de l'image radar")
    px, py = np.meshgrid(coin[0] + pas * (np.arange(j0, j1) + 0.5), coin[1] - pas * (np.arange(i0, i1) + 0.5))
    lon, lat = t.transform(px.ravel(), py.ravel(), direction="INVERSE")
    i, j = np.round((lat - lats[0]) / (2 * d[0])).astype(int), np.round((lon - lons[0]) / (2 * d[1])).astype(int)
    v, forme = pluie[i0:i1, j0:j1].ravel(), (len(lats), len(lons))
    dans = (i >= 0) & (i < forme[0]) & (j >= 0) & (j < forme[1])
    noeud, v = i[dans] * forme[1] + j[dans], v[dans]
    ok, n = np.isfinite(v), forme[0] * forme[1]
    total, bons = np.bincount(noeud, minlength=n), np.bincount(noeud[ok], minlength=n)
    somme = np.bincount(noeud[ok], v[ok], minlength=n)
    return np.where(bons * 2 > total, somme / np.maximum(bons, 1), np.nan).reshape(forme)


def lire_radar(contenu: bytes):
    """(fin des 5 min, pluie en mm, projection, coin nord-ouest, pas) d'une mosaïque ODIM HDF5."""
    with netCDF4.Dataset("radar", memory=contenu) as f:
        f.set_auto_maskandscale(False)
        g, o = f["dataset1/data1"], f["where"]
        w = g["what"]
        if w.quantity != "ACRR":
            raise ValueError(f"Image radar inattendue : {w.quantity} au lieu de ACRR")
        brut = g["data"][:]
        v = np.where(brut == w.nodata, np.nan, np.where(brut == w.undetect, 0.0, brut * w.gain + w.offset))
        t = f["dataset1/what"]
        fin, debut = (pd.Timestamp(f"{a}T{b[:4]}") for a, b in ((t.enddate, t.endtime), (t.startdate, t.starttime)))
        if fin - debut != pd.Timedelta("5min"):
            raise ValueError(f"Image radar inattendue : cumul de {fin - debut} au lieu de 5 min")
        coin = Transformer.from_crs(4326, o.projdef, always_xy=True).transform(o.UL_lon, o.UL_lat)
        return fin, v, o.projdef, coin, float(o.xscale)


def _fichier_radar(cfg, heure) -> Path:
    return dossier(cfg) / f"radar_{heure:%Y%m%dT%H}.npz"


def ajouter_radar(cfg, fin, mailles, lats, lons):
    """Range une image de 5 min dans le fichier de son heure."""
    heure = fin.ceil("h")
    f = _fichier_radar(cfg, heure)
    images = _lire_heure(f, lats, lons)
    if images is None:
        images = np.full((IMAGES_H, len(lats), len(lons)), np.nan, "float32")
    images[IMAGES_H - 1 - round((heure - fin) / pd.Timedelta("5min"))] = mailles
    # np.savez ajoute « .npz » aux noms qui ne l'ont pas : le fichier temporaire le porte déjà.
    _remplacer(f, lambda p: np.savez_compressed(p, pluie=images, lats=lats, lons=lons))


def _lire_heure(f, lats, lons):
    if not f.exists():
        return None
    with np.load(f) as z:
        if z["lats"].shape == lats.shape and z["lons"].shape == lons.shape and np.allclose(z["lats"], lats) \
                and np.allclose(z["lons"], lons):
            return z["pluie"]
    return None                                  # la zone a changé


def telecharger_radar(cfg) -> pd.Timestamp:
    """Archive l'image la plus récente. Retourne l'heure de fin de ses 5 min."""
    from .openmeteo import _indices
    _, lats, _, lons = _indices(cfg)
    r = _appel(cfg, "DPRadar/v1/mosaiques/METROPOLE/observations/LAME_D_EAU/produit", maille=500)
    fin, *image = lire_radar(r.content)
    ajouter_radar(cfg, fin, vers_mailles(*image, lats, lons), lats, lons)
    limite = f"radar_{fin - GARDE:%Y%m%dT%H}.npz"
    for f in dossier(cfg).glob("radar_*.npz"):
        if f.name < limite:
            f.unlink()
    return fin


def pluie_radar(cfg, heures, lats, lons):
    """(heures, lat, lon) en mm ; NaN pour les heures où il manque trop d'images."""
    r = np.full((len(heures), len(lats), len(lons)), np.nan)
    connus = {f.name for f in dossier(cfg).glob("radar_*.npz")}
    for k, h in enumerate(heures):
        f = _fichier_radar(cfg, h)
        images = _lire_heure(f, lats, lons) if f.name in connus else None
        if images is not None:
            n = np.isfinite(images).sum(0)
            if n.min() >= cfg["mesures"]["images_min"]:
                r[k] = np.nansum(images, 0) * IMAGES_H / n        # images manquantes : intensité moyenne
    return r


def corriger_radar(radar, valeurs, distances, puissance):
    """Le radar donne la forme de la pluie, les stations de la zone sa quantité : il rate la bruine, sous son faisceau.

    radar (heures, nœuds), valeurs (heures, stations). L'écart de chaque station à sa maille est réparti comme la pluie.
    """
    dedans = distances.min(0) <= MAILLE_KM
    ecarts = valeurs[:, dedans] - radar[:, distances[:, dedans].argmin(0)]
    return np.maximum(radar + repartir(ecarts, distances[:, dedans], puissance), 0)


# --- Correction de la série -----------------------------------------------------

def completer(cfg, jours=None) -> str:
    """Stations, puis radar si une clé est là. Une panne est signalée sans rien arrêter : la prévision suffit."""
    if not cfg["mesures"]["actif"]:
        return "Pluie mesurée : désactivée dans config.yaml"
    r = []
    try:
        try:
            n = completer_stations(cfg, jours)
        except CleRefusee as e:                      # les fichiers publics n'en ont pas besoin
            r.append(str(e))
            n = completer_stations(cfg, jours, direct=False)
        r.append(f"{n} valeur(s) de stations ajoutées")
    except (requests.RequestException, OSError, ValueError, KeyError, AttributeError) as e:
        r.append(f"stations non mises à jour ({e})")
    if cle(cfg):
        try:
            r.append(f"radar de {telecharger_radar(cfg):%H:%M} UTC archivé")
        except (requests.RequestException, OSError, ValueError, KeyError, AttributeError, IndexError) as e:
            r.append(f"radar non mis à jour ({e})")
    else:
        r.append("pas de clé Météo-France : ni direct, ni radar")
    return "Pluie mesurée : " + ", ".join(r)


def empreinte_fichiers(cfg, maintenant=None) -> tuple:
    """Change quand une heure mesurée s'ajoute. L'heure en cours, complétée toutes les 5 min, est ignorée."""
    if not cfg["mesures"]["actif"]:
        return ()
    maintenant = maintenant or pd.Timestamp.now("UTC")
    fini = f"radar_{maintenant:%Y%m%dT%H}.npz"
    return tuple(sorted((f.name, f.stat().st_mtime_ns) for f in dossier(cfg).iterdir()
                        if f.name in ("stations.csv", "ecartees.json") or f.name.startswith("radar_") and f.name <= fini))


def corriger(cfg, ds):
    """Remplace `pluie` par la mesure aux heures qui en ont une, et ajoute `pluie_source`.

    Une heure absente du modèle le reste : les autres variables y manquent aussi. L'attribut `stations_ecartees`
    garde le choix de l'utilisateur au moment de la lecture.
    """
    heures = pd.DatetimeIndex(ds.heure.values)
    source = np.zeros(len(heures), "int8")
    if cfg["mesures"]["actif"]:
        lats, lons, m = ds.lat.values, ds.lon.values, cfg["mesures"]
        radar = pluie_radar(cfg, heures, lats, lons)
        a_radar = np.isfinite(radar).all((1, 2))
        mesure = np.where(a_radar[:, None, None], radar, np.nan)
        source[a_radar] = RADAR
        non = ecartees(cfg)
        ds.attrs["stations_ecartees"] = non
        df = _pres(cfg, lire_stations(cfg))
        df = df[~df.station.isin(non)]
        df = df[(df.heure >= heures[0] - pd.Timedelta("1h")) & (df.heure <= heures[-1] + pd.Timedelta("1h"))]
        if len(df):
            t = df.pivot_table(index="heure", columns="station", values="pluie", aggfunc="last")
            t = t.reindex(pd.date_range(heures[0] - pd.Timedelta("1h"), heures[-1] + pd.Timedelta("1h"), freq="h"))
            v = sans_fausses_pluies(t.values)[1:-1]
            ou = df.drop_duplicates("station", keep="last").set_index("station").loc[t.columns]
            glat, glon = (a.ravel() for a in np.meshgrid(lats, lons, indexing="ij"))
            d = _distances(ou.lat.values, ou.lon.values, glat, glon)
            assez = np.isfinite(v).sum(1) >= m["stations_min"]
            deux, assez = assez & a_radar, assez & ~a_radar
            plat = mesure.reshape(len(heures), -1)            # vue : écrire ici remplit `mesure`
            plat[assez] = repartir(v[assez], d, m["puissance"])
            plat[deux] = corriger_radar(plat[deux], v[deux], d, m["puissance"])
            source[assez] = STATIONS
        source[~np.isfinite(ds.pluie.values).all((1, 2))] = PREVUE
        ds["pluie"] = (ds.pluie.dims, np.where((source > 0)[:, None, None], mesure, ds.pluie.values).astype("float32"),
                       ds.pluie.attrs)
    ds["pluie_source"] = ("heure", source)
    return ds
