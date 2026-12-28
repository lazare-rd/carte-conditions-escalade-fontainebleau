"""Couches statiques de terrain : altitude, horizon, ciel visible, couvert, type de forêt.

Sources IGN (Licence Ouverte 2.0), demandées au serveur à la résolution utile :
LiDAR HD MNT (5 m) et MNH (1 m) en WMS-Raster, BD Forêt V2 en WFS.
Les couches du vent (voir vent.py) sont calculées à la fin, sur toute la zone.
Le calcul avance tuile par tuile ; une tuile faite n'est pas refaite après une coupure.
Les rasters sources restent en mémoire et ne sont jamais conservés.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import Path

import numpy as np
import rasterio
import requests
from numba import njit, prange
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.ndimage import binary_dilation, distance_transform_edt

from . import vent

log = logging.getLogger("bleau")
OUVERT, FEUILLU, RESINEUX, MIXTE = 0, 1, 2, 3
TYPES = {OUVERT: "ouvert", FEUILLU: "feuillu", RESINEUX: "résineux", MIXTE: "mixte"}
DE_TUILE = ("altitude", "horizon", "svf", "couvert_local", "couvert_amont", "type")
COUCHES = (*DE_TUILE, *vent.COUCHES)


class ErreurTerrain(RuntimeError):
    pass


# --- Emprises -----------------------------------------------------------------

def emprise(cfg, zone: str) -> tuple[int, int, int, int]:
    t = cfg["terrain"]
    if zone == "pilote":
        e = tuple(t["pilote"])
        if any(v % t["resolution"] for v in e):
            raise ErreurTerrain("L'emprise pilote doit être multiple de la résolution")
        return e
    z = cfg["zone"]
    x, y = Transformer.from_crs(4326, t["crs"], always_xy=True).transform(
        [z["lon_min"], z["lon_max"], z["lon_min"], z["lon_max"]],
        [z["lat_min"], z["lat_min"], z["lat_max"], z["lat_max"]])
    k = t["tuile"]
    return tuple(int(v) for v in (np.floor(min(x) / k) * k, np.floor(min(y) / k) * k,
                                  np.ceil(max(x) / k) * k, np.ceil(max(y) / k) * k))


def tuiles(e, cote):
    x0, y0, x1, y1 = e
    return [(x, y, min(x + cote, x1), min(y + cote, y1))
            for y in range(y0, y1, cote) for x in range(x0, x1, cote)]


def estimer(cfg, zone) -> dict:
    t, e = cfg["terrain"], emprise(cfg, zone)
    m, r = t["portee_horizon"], t["rayon_amont"]
    bord = lambda tu: _avec_marge(tu, e, t["marge_vent"])
    mnt = (e[2] - e[0] + 2 * m) * (e[3] - e[1] + 2 * m) / t["resolution_mnt"] ** 2 * 4
    liste = tuiles(e, t["tuile"])
    mnh = sum((x1 - x0 + 2 * r) * (y1 - y0 + 2 * r) for x0, y0, x1, y1 in map(bord, liste))
    return {"tuiles": len(liste), "km2": (e[2] - e[0]) * (e[3] - e[1]) / 1e6,
            "mo": (mnt + mnh / t["resolution_mnh"] ** 2 * 4) / 1e6}


# --- Accès IGN ----------------------------------------------------------------

def _get(url, params, essais=4):
    for n in range(essais):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if n == essais - 1:
                raise ErreurTerrain(f"Service IGN indisponible : {e}") from e
            time.sleep(2 * 2**n)


def lire_raster(cfg, couche, e, res) -> np.ndarray:
    """Raster float32, ligne 0 au nord ; NaN hors données."""
    nx, ny = round((e[2] - e[0]) / res), round((e[3] - e[1]) / res)
    r = _get(cfg["terrain"]["wms"], {
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": couche,
        "STYLES": "normal", "CRS": f"EPSG:{cfg['terrain']['crs']}",
        "BBOX": ",".join(map(str, e)), "WIDTH": nx, "HEIGHT": ny, "FORMAT": "image/geotiff"})
    try:
        with MemoryFile(r.content) as f, f.open() as d:
            a = d.read(1).astype("float32")
    except rasterio.errors.RasterioError as err:
        raise ErreurTerrain(f"Réponse inattendue pour {couche} : {r.text[:300]}") from err
    if a.shape != (ny, nx):
        raise ErreurTerrain(f"{couche} : {a.shape} reçu, {(ny, nx)} demandé")
    a[a < -1000] = np.nan
    return a


def categorie(code_tfv: str) -> int:
    """Code TFV de la BD Forêt V2 -> type. FF0/FO0 : coupes et jeunes plants, sans couvert."""
    if code_tfv.startswith("FP"):
        return FEUILLU                            # peupleraie
    if code_tfv[:2] in ("FF", "FO") and len(code_tfv) > 2:
        return {"1": FEUILLU, "2": RESINEUX, "3": MIXTE}.get(code_tfv[2], OUVERT)
    return OUVERT                                 # landes, formations herbacées


def lire_type(cfg, e, res) -> np.ndarray:
    t, formes, page = cfg["terrain"], [], 1000
    while True:
        j = _get(t["wfs"], {
            "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature",
            "TYPENAMES": t["couche_foret"], "OUTPUTFORMAT": "application/json",
            "SRSNAME": f"EPSG:{t['crs']}", "COUNT": page, "STARTINDEX": len(formes),
            "SORTBY": "id", "BBOX": ",".join(map(str, e)) + f",EPSG:{t['crs']}"}).json()
        formes += [(f["geometry"], categorie(f["properties"]["code_tfv"])) for f in j["features"]]
        if len(j["features"]) < page:
            break
    forme = (round((e[3] - e[1]) / res), round((e[2] - e[0]) / res))
    if not formes:
        return np.zeros(forme, "uint8")
    return rasterize(formes, forme, transform=from_origin(e[0], e[3], res, res),
                     fill=OUVERT, dtype="uint8")


def dates_vol(cfg, e) -> dict:
    """{(début, fin): nombre de dalles LiDAR HD de l'emprise} ; vide si le service ne répond pas."""
    t, dates = cfg["terrain"], {}
    try:
        j = _get(t["wfs"], {
            "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": t["couche_vol"],
            "OUTPUTFORMAT": "application/json", "SRSNAME": f"EPSG:{t['crs']}", "COUNT": 5000,
            "PROPERTYNAME": "date_debut_acquisition,date_fin_acquisition",
            "BBOX": ",".join(map(str, e)) + f",EPSG:{t['crs']}"}).json()
        for f in j["features"]:
            d = tuple((f["properties"].get(f"date_{b}_acquisition") or "")[:10] for b in ("debut", "fin"))
            if all(d):
                dates[d] = dates.get(d, 0) + 1
    except (ErreurTerrain, ValueError, KeyError) as err:
        log.warning("Dates du vol LiDAR illisibles : %s", err)
    return dates


def signaler_vol(dates) -> str:
    """Message sur la saison du vol : sans feuilles, le couvert des feuillus peut être sous-estimé."""
    from .forcages import feuillage
    if not dates:
        return "Dates du vol LiDAR inconnues : couvert des feuillus peut-être sous-estimé (vol sans feuilles ?)"
    n = sum(dates.values())
    nus = sum(k for (a, b), k in dates.items() if min(feuillage(a), feuillage(b)) < 0.5)
    periode = f"du {min(a for a, _ in dates)} au {max(b for _, b in dates)}"
    if not nus:
        return f"Vol LiDAR {periode}, en feuilles"
    return (f"Vol LiDAR {periode}, sans feuilles pour {nus} dalles sur {n} : "
            "le couvert des feuillus, donc leur frein sur le vent, peut être sous-estimé")


# --- Calculs ------------------------------------------------------------------

@njit(parallel=True, cache=True)
def calcul_horizon(mnt, res, lig, col, z0, azimuts, depart, portee):
    """Angle d'horizon (degrés, >= 0) vers chaque azimut (0 = nord, sens horaire).

    lig, col : position des points dans le MNT, en pixels (0 = centre du premier).
    """
    n = len(lig)
    r = np.zeros((azimuts, n), np.float32)
    for p in prange(n):
        for a in range(azimuts):
            az = 2 * np.pi * a / azimuts
            dy, dx = -np.cos(az) / res, np.sin(az) / res
            tmax, d = 0.0, depart
            while d <= portee:
                y, x = lig[p] + dy * d, col[p] + dx * d
                i, j = int(np.floor(y)), int(np.floor(x))
                if i < 0 or j < 0 or i + 1 >= mnt.shape[0] or j + 1 >= mnt.shape[1]:
                    break
                fy, fx = y - i, x - j
                z = ((1 - fy) * ((1 - fx) * mnt[i, j] + fx * mnt[i, j + 1])
                     + fy * ((1 - fx) * mnt[i + 1, j] + fx * mnt[i + 1, j + 1]))
                t = (z - z0[p]) / d
                if t > tmax:
                    tmax = t
                d += max(res, 0.01 * d)
            r[a, p] = np.degrees(np.arctan(tmax))
    return r


def ciel_visible(horizon):
    """Facteur de vue du ciel d'une surface horizontale : 1 - moyenne de sin²(horizon)."""
    return 1 - np.mean(np.sin(np.radians(horizon)) ** 2, axis=0)


@njit(parallel=True, cache=True)
def calcul_couvert(arbre, valide, res, lig, col, r_local, r_amont):
    """Fractions couvertes : disque local, puis 8 secteurs (0 = N, 1 = NE, ... sens horaire).

    Chaque secteur est centré sur sa direction et couvre 45°.
    """
    n, k = len(lig), int(np.ceil(r_amont / res))
    local, amont = np.full(n, np.nan, np.float32), np.full((8, n), np.nan, np.float32)
    for p in prange(n):
        tot, cou = np.zeros(8), np.zeros(8)
        lt = lc = 0.0
        i0, j0 = int(np.floor(lig[p])), int(np.floor(col[p]))
        for i in range(max(0, i0 - k), min(arbre.shape[0], i0 + k + 2)):
            for j in range(max(0, j0 - k), min(arbre.shape[1], j0 + k + 2)):
                if not valide[i, j]:
                    continue
                nord, est = (lig[p] - i) * res, (j - col[p]) * res
                d2 = nord * nord + est * est
                if d2 > r_amont * r_amont:
                    continue
                c = 1.0 if arbre[i, j] else 0.0
                if d2 <= r_local * r_local:
                    lt += 1
                    lc += c
                s = int(np.floor(np.degrees(np.arctan2(est, nord)) / 45 + 0.5)) % 8
                tot[s] += 1
                cou[s] += c
        if lt > 0:
            local[p] = lc / lt
        for s in range(8):
            if tot[s] > 0:
                amont[s, p] = cou[s] / tot[s]
    return local, amont


@njit(parallel=True, cache=True)
def calcul_canopee(mnh, res, k0, ny, nx, cote, rayon, seuil):
    """Couvert autour de cellules de `cote` pixels : (h, fc, fc_pixel).

    h : 90e centile des hauteurs au-dessus du seuil dans le rayon (0 sans arbre) ; fc : fraction au-dessus
    du seuil dans le même rayon ; fc_pixel : dans la cellule seule. k0 : marge du MNH, en pixels. Les
    fractions sont comptées sur les pixels du MNH, avant toute agrégation ; NaN sans donnée.
    """
    h, fc = np.full((ny, nx), np.nan, np.float32), np.full((ny, nx), np.nan, np.float32)
    pix = np.full((ny, nx), np.nan, np.float32)
    k, fin = int(np.ceil(rayon / res)), 0.1                          # classes de 10 cm
    for i in prange(ny):
        histo = np.zeros(600, np.int64)
        for j in range(nx):
            histo[:] = 0
            ci, cj = k0 + (i + 0.5) * cote - 0.5, k0 + (j + 0.5) * cote - 0.5
            tot = arbres = tot_p = arbres_p = 0
            for a in range(max(0, int(ci) - k), min(mnh.shape[0], int(ci) + k + 2)):
                for b in range(max(0, int(cj) - k), min(mnh.shape[1], int(cj) + k + 2)):
                    v = mnh[a, b]
                    if np.isnan(v):
                        continue
                    arbre = v > seuil
                    if abs(a - ci) * 2 < cote and abs(b - cj) * 2 < cote:
                        tot_p += 1
                        arbres_p += arbre
                    if ((a - ci) ** 2 + (b - cj) ** 2) * res * res > rayon * rayon:
                        continue
                    tot += 1
                    if arbre:
                        arbres += 1
                        histo[min(int(v / fin), 599)] += 1
            if tot_p:
                pix[i, j] = arbres_p / tot_p
            if not tot:
                continue
            fc[i, j], h[i, j] = arbres / tot, 0
            if arbres:
                cumul, m = 0, -1
                while cumul < 0.9 * arbres:
                    m += 1
                    cumul += histo[m]
                h[i, j] = (m + 0.5) * fin
    return h, fc, pix


def _centres(e, res, e_src, res_src):
    """Centres des pixels de sortie de e, en pixels du raster source."""
    x = np.arange(e[0] + res / 2, e[2], res)
    y = np.arange(e[3] - res / 2, e[1], -res)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return (((e_src[3] - yy) / res_src - 0.5).ravel(), ((xx - e_src[0]) / res_src - 0.5).ravel(),
            yy.shape)


def _elargir(e, m):
    return e[0] - m, e[1] - m, e[2] + m, e[3] + m


def _avec_marge(tu, e, m):
    """La tuile, étendue de m du côté où elle touche le bord de l'emprise."""
    return (tu[0] - m * (tu[0] == e[0]), tu[1] - m * (tu[1] == e[1]),
            tu[2] + m * (tu[2] == e[2]), tu[3] + m * (tu[3] == e[3]))


def ecrire_tif(chemin, a, e, cfg, res, parametres):
    """GeoTIFF (bandes, ny, nx), écriture atomique."""
    tmp = chemin.with_suffix(".tmp.tif")
    with rasterio.open(tmp, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0],
                       dtype=a.dtype, crs=f"EPSG:{cfg['terrain']['crs']}", compress="deflate",
                       transform=from_origin(e[0], e[3], res, res)) as d:
        d.write(a)
        d.update_tags(source="IGN LiDAR HD et BD Forêt V2, Licence Ouverte 2.0", parametres=parametres)
    os.replace(tmp, chemin)


# --- Chaîne -------------------------------------------------------------------

def _enregistrer(chemin, **t):
    tmp = chemin.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **t)
    os.replace(tmp, chemin)


def _charger_mnt(cfg, e, travail) -> np.ndarray:
    """MNT de la zone et de sa marge, par blocs de 5 km repris en cas de coupure."""
    t = cfg["terrain"]
    res, large = t["resolution_mnt"], _elargir(e, t["portee_horizon"])
    mnt = np.full((round((large[3] - large[1]) / res), round((large[2] - large[0]) / res)),
                  np.nan, "float32")
    secours = 0

    def bloc(b):
        f = travail / f"mnt_{b[0]}_{b[1]}.npz"
        if not f.exists():
            _enregistrer(f, a=lire_raster(cfg, t["couche_mnt"], b, res))
        a = np.load(f)["a"]
        trou = np.isnan(a)
        if trou.any():
            # Au bord d'un trou, le serveur mélange altitude et valeur « absente » (-692 m vu).
            trou = binary_dilation(trou, np.ones((3, 3)), iterations=5)
            f = travail / f"alti_{b[0]}_{b[1]}.npz"
            if not f.exists():
                _enregistrer(f, a=lire_raster(cfg, t["couche_mnt_secours"], b, res))
            a = np.where(trou, np.load(f)["a"], a)
        return b, a, trou.sum()

    with ThreadPoolExecutor(3) as ex:
        for b, a, n in ex.map(bloc, tuiles(large, 5000)):
            secours += n
            i, j = round((large[3] - b[3]) / res), round((b[0] - large[0]) / res)
            mnt[i:i + a.shape[0], j:j + a.shape[1]] = a
    trou = np.isnan(mnt)
    if trou.any() and not trou.all():
        # Raccords de dalles : une ligne ou deux de pixels de 5 m, reprises du voisin.
        d, (i, j) = distance_transform_edt(trou, return_indices=True)
        mnt = np.where(d <= 2, mnt[i, j], mnt)
    manque = np.isnan(mnt).mean()
    if manque:
        raise ErreurTerrain(f"Altitude absente sur {manque:.1%} de la zone et de sa marge")
    if secours:
        log.warning("LiDAR HD absent sur %.1f %% de la zone et de sa marge : altitude prise dans RGE ALTI",
                    100 * secours / mnt.size)
    return mnt


def construire(cfg, zone="pilote") -> Path:
    t, e = cfg["terrain"], emprise(cfg, zone)
    res, dossier = t["resolution"], cfg["chemins"]["donnees"] / "terrain" / zone
    cle = hashlib.sha1(json.dumps([t, e], sort_keys=True).encode()).hexdigest()[:12]
    travail = dossier / f"travail_{cle}"
    travail.mkdir(parents=True, exist_ok=True)
    mnt = _charger_mnt(cfg, e, travail)
    e_mnt = _elargir(e, t["portee_horizon"])
    liste = tuiles(e, t["tuile"])
    fait, res_v, marge_v = 0, t["resolution_vent"], t["marge_vent"]

    def sources(tu):
        f = travail / f"tuile_{tu[0]}_{tu[1]}.npz"
        if f.exists():
            return tu, f, None, None
        large = _avec_marge(tu, e, marge_v)
        return (tu, f, lire_raster(cfg, t["couche_mnh"], _elargir(large, t["rayon_amont"]), t["resolution_mnh"]),
                lire_type(cfg, large, res))

    def recues(ex):
        """Tuiles reçues, avec 8 demandes en vol au plus : le serveur est lent, la mémoire reste bornée."""
        reste, en_vol = iter(liste), set()
        while True:
            en_vol |= {ex.submit(sources, tu) for tu in islice(reste, 8 - len(en_vol))}
            if not en_vol:
                return
            finies, en_vol = wait(en_vol, return_when=FIRST_COMPLETED)
            yield from (f.result() for f in finies)

    with ThreadPoolExecutor(8) as ex:
        for tu, f, mnh, typ in recues(ex):
            fait += 1
            if mnh is None:
                continue
            lig, col, forme = _centres(tu, res, e_mnt, t["resolution_mnt"])
            # Altitude : moyenne du MNT dans le pixel.
            q = round(res / t["resolution_mnt"])
            i, j = round((e_mnt[3] - tu[3]) / t["resolution_mnt"]), round((tu[0] - e_mnt[0]) / t["resolution_mnt"])
            alt = mnt[i:i + forme[0] * q, j:j + forme[1] * q].reshape(forme[0], q, forme[1], q).mean((1, 3))
            hor = calcul_horizon(mnt, float(t["resolution_mnt"]), lig, col,
                                 alt.ravel().astype("float64") + t["hauteur_oeil"], t["azimuts"],
                                 float(t["depart_horizon"]), float(t["portee_horizon"]))
            large = _avec_marge(tu, e, marge_v)
            e_mnh = _elargir(large, t["rayon_amont"])
            lig, col, _ = _centres(tu, res, e_mnh, t["resolution_mnh"])
            local, amont = calcul_couvert(np.nan_to_num(mnh) > t["seuil_arbre"], ~np.isnan(mnh),
                                          float(t["resolution_mnh"]), lig, col,
                                          float(t["rayon_local"]), float(t["rayon_amont"]))
            h, fc, pix = calcul_canopee(
                mnh, float(t["resolution_mnh"]), round(t["rayon_amont"] / t["resolution_mnh"]),
                round((large[3] - large[1]) / res_v), round((large[2] - large[0]) / res_v),
                round(res_v / t["resolution_mnh"]), float(t["rayon_canopee"]), t["seuil_arbre"])
            i, j = round((large[3] - tu[3]) / res), round((tu[0] - large[0]) / res)
            _enregistrer(f, v_h=h, v_fc=fc, v_fc_pixel=pix, v_type=typ, altitude=alt, horizon=hor.reshape(-1, *forme),
                         svf=ciel_visible(hor).reshape(forme), couvert_local=local.reshape(forme),
                         couvert_amont=amont.reshape(8, *forme),
                         type=typ[i:i + forme[0], j:j + forme[1]])
            log.info("Tuile %d/%d (%s)", fait, len(liste), f.stem)

    ny, nx = round((e[3] - e[1]) / res), round((e[2] - e[0]) / res)
    for nom in DE_TUILE:
        tout = None
        for tu in liste:
            a = np.atleast_3d(np.load(travail / f"tuile_{tu[0]}_{tu[1]}.npz")[nom])
            if nom not in ("horizon", "couvert_amont"):
                a = a.reshape(1, *a.shape[:2])
            if tout is None:
                tout = np.zeros((a.shape[0], ny, nx), a.dtype)
            i, j = round((e[3] - tu[3]) / res), round((tu[0] - e[0]) / res)
            tout[:, i:i + a.shape[1], j:j + a.shape[2]] = a
        # Hauteur d'arbres non publiée : le couvert reste absent (NaN) et le pixel ne sera pas calculé.
        manque = 0 if nom == "type" else np.isnan(tout).mean()
        if manque == 1 or (manque and not nom.startswith("couvert")):
            raise ErreurTerrain(f"{nom} : valeurs absentes sur {manque:.1%} de la zone")
        if manque:
            log.warning("%s absent sur %.1f %% de la zone : rien n'y sera calculé", nom, 100 * manque)
        ecrire_tif(dossier / f"{nom}.tif", tout, e, cfg, res, cle)

    _sources_vent(cfg, e, dossier, travail, mnt, liste)
    vent.construire(cfg, zone)
    message = signaler_vol(dates_vol(cfg, e))
    log.warning(message)
    (dossier / "vol_lidar.txt").write_text(message + "\n", encoding="utf-8")
    shutil.rmtree(travail)
    return dossier


def _sources_vent(cfg, e, dossier, travail, mnt, liste):
    """Assemble à 10 m ce dont le vent a besoin, avec une marge, et le garde pour pouvoir changer les réglages."""
    t = cfg["terrain"]
    r, m = t["resolution_vent"], t["marge_vent"]
    large = _elargir(e, m)
    forme = round((large[3] - large[1]) / r), round((large[2] - large[0]) / r)
    src = {n: np.full(forme, np.nan, "float32") for n in ("h", "fc", "fc_pixel")}
    src["type"] = np.zeros(forme, "uint8")
    for tu in liste:
        g = _avec_marge(tu, e, m)
        i, j = round((large[3] - g[3]) / r), round((g[0] - large[0]) / r)
        with np.load(travail / f"tuile_{tu[0]}_{tu[1]}.npz") as d:
            for n in ("h", "fc", "fc_pixel"):
                a = d[f"v_{n}"].round(3)
                src[n][i:i + a.shape[0], j:j + a.shape[1]] = a
            # Type : pixel de 25 m qui contient le centre de chaque cellule.
            l, c = (((np.arange(k) + 0.5) * r // t["resolution"]).astype(int) for k in a.shape)
            src["type"][i:i + a.shape[0], j:j + a.shape[1]] = d["v_type"][l[:, None], c]
    q = round(r / t["resolution_mnt"])
    z = mnt.reshape(mnt.shape[0] // q, q, mnt.shape[1] // q, q).mean((1, 3)).round(2)
    _enregistrer(dossier / vent.SOURCES, z=z, res=r, marge_z=t["portee_horizon"], marge_couvert=m,
                 emprise=np.array(e), **src)


def couvert_connu(couches) -> np.ndarray:
    """Vrai là où la hauteur des arbres est publiée autour du pixel."""
    return ~(np.isnan(couches["couvert_local"]) | np.isnan(couches["couvert_amont"]).any(0))


def charger(cfg, zone="pilote") -> dict:
    dossier = cfg["chemins"]["donnees"] / "terrain" / zone

    def lire(nom):
        f = dossier / f"{nom}.tif"
        if not f.exists():
            raise ErreurTerrain(f"Couche absente : {f}. Lancez `python -m bleau.cli terrain`")
        with rasterio.open(f) as d:
            a = d.read()
            if nom in vent.COUCHES:
                if d.tags().get("parametres") != vent.cle(cfg):
                    raise ErreurTerrain("Réglages du vent modifiés : lancez `python -m bleau.cli vent`")
                a = a.astype("float16")                              # 6 x 24 bandes : moitié moins de mémoire
            return a if a.shape[0] > 1 else a[0], d.transform, tuple(d.bounds)

    with ThreadPoolExecutor(4) as e:                                 # la décompression ne bloque pas les autres fils
        lues = list(e.map(lire, COUCHES))
    return {**{n: l[0] for n, l in zip(COUCHES, lues)}, "transform": lues[-1][1], "emprise": lues[-1][2]}
