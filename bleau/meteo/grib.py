"""Lecture d'un run AROME en GRIB1/GRIB2 et conversion au format d'archive.

Les messages sont lus un par un avec eccodes : on évite ainsi la dispersion en
plusieurs datasets, et l'on dispose de stepType/stepRange pour chaque champ.
"""
from __future__ import annotations

from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd
import xarray as xr

from .. import config
from ..physique import ZERO_K, es_kpa
from .archive import construire_run


class ErreurMeteo(ValueError):
    """Fichier météo inutilisable ; le message est destiné à l'utilisateur."""


CUMULS = {"pluie", "ssrd", "strd"}
LIBELLES = {
    "t2m": "température à 2 m", "hr": "humidité relative à 2 m",
    "u10": "vent zonal à 10 m", "v10": "vent méridien à 10 m",
    "u100": "vent zonal à 100 m", "v100": "vent méridien à 100 m",
    "pluie": "précipitations", "ssrd": "rayonnement solaire descendant",
    "alt": "altitude du modèle", "strd": "infrarouge descendant",
}
ESSENTIELLES = ("t2m", "hr", "u10", "v10", "pluie", "ssrd", "alt")

# (discipline, catégorie, numéro) GRIB2 -> variable
CODES_G2 = {
    (0, 0, 0): "t", (0, 0, 6): "td", (0, 1, 1): "r", (0, 2, 2): "u", (0, 2, 3): "v",
    (0, 1, 8): "pluie", (0, 1, 52): "pluie", (0, 4, 7): "ssrd", (0, 5, 3): "strd",
    (0, 3, 4): "geopotentiel", (0, 3, 5): "alt", (0, 3, 6): "alt", (0, 6, 1): "nebulosite",
}
NOMS = {
    "2t": "t2m", "2r": "hr", "2d": "td2m", "10u": "u10", "10v": "v10", "100u": "u100", "100v": "v100", "tp": "pluie",
    "ssrd": "ssrd", "strd": "strd", "orog": "alt", "tcc": "nebulosite",
}


def _cle(h, nom, defaut=None):
    try:
        return ec.codes_get(h, nom)
    except ec.CodesInternalError:
        return defaut


def _identifier(h) -> str | None:
    """Nom interne du champ, ou None s'il ne nous sert pas."""
    court = _cle(h, "shortName", "")
    niveau, type_niv = _cle(h, "level", -1), _cle(h, "typeOfLevel", "")
    # Le paquet SP2 contient des Tmin/Tmax à 2 m, nommés comme la température.
    instantane = _cle(h, "stepType", "instant") == "instant"
    nom = NOMS.get(court)
    if nom is None and _cle(h, "edition") == 2:
        code = tuple(_cle(h, k) for k in ("discipline", "parameterCategory", "parameterNumber"))
        nom = CODES_G2.get(code)
        if nom in ("t", "r", "td"):
            nom = {"t": "t2m", "r": "hr", "td": "td2m"}[nom] if niveau == 2 else None
        elif nom in ("u", "v"):
            nom = f"{nom}{niveau}" if niveau in (10, 100) and type_niv == "heightAboveGround" else None
        elif nom in ("alt", "geopotentiel") and type_niv != "surface":
            nom = None
    elif nom is None and court == "z" and type_niv == "surface":
        nom = "geopotentiel"
    if nom in ("t2m", "hr", "td2m", "u10", "v10", "u100", "v100") and not instantane:
        return None
    return nom


def _unite(h) -> str:
    """Unité eccodes ; à défaut, celle que fixe la table OMM (AROME : nébulosité « unknown »)."""
    unite = ec.codes_get(h, "units")
    if unite == "unknown" and _cle(h, "edition") == 2:
        code = tuple(_cle(h, k) for k in ("discipline", "parameterCategory", "parameterNumber"))
        return {(0, 1, 8): "kg m**-2", (0, 1, 52): "kg m**-2 s**-1",
                (0, 6, 1): "%"}.get(code, unite)
    return unite


def _heures(h) -> tuple[int, int]:
    """Début et fin de l'intervalle, en heures depuis le run."""
    ec.codes_set(h, "stepUnits", 1)
    plage = str(ec.codes_get(h, "stepRange"))
    debut, _, fin = plage.partition("-")
    return (int(debut), int(fin)) if fin else (int(debut), int(debut))


def _grille(h, emprise, cache):
    cle = ec.codes_get(h, "md5GridSection")
    if cle in cache:
        return cache[cle]
    if ec.codes_get(h, "gridType") != "regular_ll":
        raise ErreurMeteo(f"Grille « {ec.codes_get(h, 'gridType')} » non gérée : "
                          "une grille latitude/longitude régulière est attendue")
    lat = ec.codes_get_array(h, "latitudes")
    lon = ec.codes_get_array(h, "longitudes")
    lon = np.where(lon > 180, lon - 360, lon)
    lat_min, lat_max, lon_min, lon_max = emprise
    pas = max(ec.codes_get(h, "iDirectionIncrementInDegrees"),
              ec.codes_get(h, "jDirectionIncrementInDegrees"))
    tol = 1e-4
    if (lat.min() > lat_min + tol or lat.max() < lat_max - tol
            or lon.min() > lon_min + tol or lon.max() < lon_max - tol):
        raise ErreurMeteo(
            f"Zone non couverte : le fichier va de {lat.min():.2f} à {lat.max():.2f} °N et de "
            f"{lon.min():.2f} à {lon.max():.2f} °E ; il faut {lat_min:.2f}–{lat_max:.2f} °N, "
            f"{lon_min:.2f}–{lon_max:.2f} °E")
    # On garde toutes les mailles nécessaires pour encadrer l'emprise.
    idx = np.flatnonzero((lat > lat_min - pas + tol) & (lat < lat_max + pas - tol)
                         & (lon > lon_min - pas + tol) & (lon < lon_max + pas - tol))
    idx = idx[np.lexsort((lon[idx].round(5), lat[idx].round(5)))]
    lats, lons = np.unique(lat[idx].round(5)), np.unique(lon[idx].round(5))
    if len(idx) != len(lats) * len(lons):
        raise ErreurMeteo("Grille irrégulière sur la zone demandée")
    cache[cle] = (idx, lats, lons)
    return cache[cle]


def _convertir(nom, val, unite, duree_h):
    """Unités de travail ; duree_h > 0 pour un champ moyenné ou cumulé."""
    if nom in ("t2m", "td2m"):
        if unite != "K":
            raise ErreurMeteo(f"Unité inattendue pour {nom} : {unite}")
        return val - ZERO_K
    if nom == "geopotentiel":
        return val / 9.80665
    if nom == "nebulosite":
        if unite not in ("%", "(0 - 1)"):
            raise ErreurMeteo(f"Unité inattendue pour la nébulosité : {unite}")
        return np.clip(val / 100 if unite == "%" else val, 0, 1)
    if nom == "pluie":
        if unite in ("m", "m of water equivalent"):
            return val * 1000
        if unite in ("kg m**-2", "mm"):
            return val
        if unite in ("kg m**-2 s**-1",):
            return val * 3600 * duree_h
        raise ErreurMeteo(f"Unité inattendue pour les précipitations : {unite}")
    if nom in ("ssrd", "strd"):
        if unite == "J m**-2":
            return val
        if unite == "W m**-2":
            return val * 3600 * duree_h
        raise ErreurMeteo(f"Unité inattendue pour {LIBELLES[nom]} : {unite}")
    return val


def extraire(chemin: Path, emprise) -> tuple[pd.Timestamp, dict]:
    """Champs utiles d'un fichier : {(nom, début, fin): DataArray(lat, lon)}."""
    champs, runs, cache = {}, set(), {}
    with open(chemin, "rb") as f:
        while True:
            try:
                h = ec.codes_grib_new_from_file(f)
            except ec.CodesInternalError as e:
                raise ErreurMeteo(f"{Path(chemin).name} : fichier GRIB illisible ou tronqué ({e})") from e
            if h is None:
                break
            try:
                nom = _identifier(h)
                if nom is None:
                    continue
                debut, fin = _heures(h)
                type_pas = _cle(h, "stepType", "instant")
                if nom in CUMULS:
                    if fin == 0:
                        continue        # cumul nul par définition à l'échéance 0
                    if type_pas not in ("accum", "avg"):
                        raise ErreurMeteo(f"{LIBELLES[nom]} : stepType « {type_pas} » non géré")
                idx, lats, lons = _grille(h, emprise, cache)
                ec.codes_set(h, "missingValue", 9.999e20)
                val = ec.codes_get_values(h)[idx].reshape(len(lats), len(lons))
                if np.any(val > 9e20):
                    raise ErreurMeteo(f"{LIBELLES.get(nom, nom)} : valeurs manquantes sur la zone "
                                      f"à l'échéance {fin} h")
                val = _convertir(nom, val.astype("float64"), _unite(h), fin - debut)
                if nom == "geopotentiel":
                    nom = "alt"
                d, t = ec.codes_get(h, "dataDate"), ec.codes_get(h, "dataTime")
                runs.add(pd.Timestamp(f"{d:08d}T{t:04d}"))
                champs[(nom, debut, fin)] = xr.DataArray(
                    val, dims=("lat", "lon"), coords={"lat": lats, "lon": lons})
            finally:
                ec.codes_release(h)
    if not champs:
        raise ErreurMeteo(f"{Path(chemin).name} : aucun champ utile (ou fichier non GRIB)")
    if len(runs) > 1:
        raise ErreurMeteo("Le fichier mélange plusieurs runs : " + ", ".join(map(str, sorted(runs))))
    return runs.pop(), champs


def decumuler(nom: str, intervalles: dict, bruit: float) -> dict:
    """Ramène {(début, fin): cumul} à {fin: valeur sur l'heure précédente}.

    Accepte les deux conventions (cumul depuis le run, ou cumul horaire), même mêlées.
    """
    horaires = {}
    for (debut, fin), val in intervalles.items():
        if fin - debut == 1:
            horaires[fin] = val
    for (debut, fin), val in intervalles.items():
        if fin in horaires:
            continue
        precedent = intervalles.get((debut, fin - 1))
        if precedent is None:
            raise ErreurMeteo(f"{LIBELLES[nom]} : cumul {debut}-{fin} h impossible à ramener à une "
                              f"heure, le cumul {debut}-{fin - 1} h manque")
        horaires[fin] = val - precedent
    for fin, val in horaires.items():
        if float(val.min()) < -bruit:
            raise ErreurMeteo(f"{LIBELLES[nom]} : cumul décroissant à l'échéance {fin} h "
                              f"({float(val.min()):.3g}) ; la convention de cumul est incohérente")
        horaires[fin] = val.clip(min=0)
    return horaires


def vers_run(run: pd.Timestamp, champs: dict, cfg: dict, source: str,
             alt: xr.DataArray | None = None) -> xr.Dataset:
    """Assemble les champs d'un run ; erreur explicite si une variable manque."""
    par_nom: dict[str, dict] = {}
    for (nom, debut, fin), val in champs.items():
        par_nom.setdefault(nom, {})[(debut, fin)] = val
    if "hr" not in par_nom and "td2m" in par_nom and "t2m" in par_nom:
        par_nom["hr"] = {k: 100 * es_kpa(td) / es_kpa(par_nom["t2m"][k])
                         for k, td in par_nom["td2m"].items() if k in par_nom["t2m"]}
    if "alt" not in par_nom and alt is not None:
        par_nom["alt"] = {(0, 0): alt}
    manque = [LIBELLES[n] for n in ESSENTIELLES if n not in par_nom]
    if manque:
        raise ErreurMeteo("Variable(s) essentielle(s) absente(s) : " + ", ".join(manque))
    m = cfg["meteo"]
    champs_h = {}
    for nom, blocs in par_nom.items():
        if nom in ("alt", "td2m"):
            continue
        if nom in CUMULS:
            bruit = m["bruit_cumul_mm"] if nom == "pluie" else m["bruit_cumul_j_m2"]
            champs_h[nom] = decumuler(nom, blocs, bruit)
            if nom != "pluie":
                champs_h[nom] = {k: v / 3600 for k, v in champs_h[nom].items()}
        else:
            champs_h[nom] = {fin: v for (_, fin), v in blocs.items()}
    try:
        return construire_run(run, champs_h, next(iter(par_nom["alt"].values())), source)
    except ValueError as e:
        raise ErreurMeteo(str(e)) from e


def importer(chemin: Path, cfg: dict, alt: xr.DataArray | None = None) -> xr.Dataset:
    """Import manuel d'un fichier GRIB unique contenant un run."""
    chemin = Path(chemin)
    limite = cfg["meteo"]["import_taille_max_mo"]
    if chemin.stat().st_size > limite * 1e6:
        raise ErreurMeteo(f"Fichier trop volumineux ({chemin.stat().st_size / 1e6:.0f} Mo, "
                          f"maximum {limite} Mo)")
    run, champs = extraire(chemin, config.emprise_meteo(cfg))
    return vers_run(run, champs, cfg, "import", alt)
