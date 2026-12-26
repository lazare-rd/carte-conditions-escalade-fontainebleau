"""Amorçage : runs AROME passés, copiés par Open-Meteo sur AWS (CC BY 4.0).

Chaque run est conservé séparément environ 3 mois : l'historique obtenu suit donc
la même règle « échéance la plus courte » que les runs Météo-France. L'infrarouge
n'y figure pas ; il est estimé (Brutsaert + nébulosité) et signalé.
Données : pluie et rayonnement portent sur l'heure précédente, sans échéance 0.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import fsspec
import numpy as np
import pandas as pd
import xarray as xr
from omfiles import OmFileReader

from .. import config
from . import archive

log = logging.getLogger("bleau")
VARIABLES = {
    "t2m": "temperature_2m", "hr": "relative_humidity_2m", "u10": "wind_u_component_10m",
    "v10": "wind_v_component_10m", "pluie": "precipitation", "ssrd": "shortwave_radiation",
    "nebulosite": "cloud_cover",
}
# L'archive convertit J/m² en W/m² par 3600/10^7 au lieu de 1/3600, et laisse ses
# lecteurs corriger (shortwaveRadiationArchiveCorrectionFactor dans leur code source).
# Vérifié contre le GRIB d'origine du même run : rapport constant de 1,30.
CORRECTION_SSRD = 1e7 / 3600**2


def _indices(cfg):
    a = cfg["amorcage"]
    lat_min, lat_max, lon_min, lon_max = config.emprise_meteo(cfg)

    def tranche(mini, maxi, origine):
        i0 = int(np.floor((mini - origine) / a["grille_pas"] + 1e-6))
        i1 = int(np.ceil((maxi - origine) / a["grille_pas"] - 1e-6))
        return slice(i0, i1 + 1), np.round(origine + a["grille_pas"] * np.arange(i0, i1 + 1), 5)

    return *tranche(lat_min, lat_max, a["grille_lat0"]), *tranche(lon_min, lon_max, a["grille_lon0"])


def _fs():
    return fsspec.filesystem("s3", anon=True)


def _lire(fs, chemin, sl):
    r = OmFileReader.from_fsspec(fs, chemin)
    return r.read_array((*sl, slice(None)) if len(r.shape) == 3 else sl)


def altitude(cfg, fs) -> xr.DataArray:
    sy, lats, sx, lons = _indices(cfg)
    a = cfg["amorcage"]
    v = _lire(fs, f"{a['bucket']}/data/{a['modele']}/static/HSURF.om", (sy, sx))
    return xr.DataArray(v, dims=("lat", "lon"), coords={"lat": lats, "lon": lons})


def lire_run(cfg, run, alt, fs) -> xr.Dataset | str:
    """Le run prêt à archiver, ou la raison de son absence. N'écrit rien : voir `amorcer`."""
    run = pd.Timestamp(run)
    if archive.chemin_run(cfg, run, "openmeteo").exists() or archive.chemin_run(cfg, run, "meteofrance").exists():
        return "present"
    a = cfg["amorcage"]
    base = f"{a['bucket']}/data_run/{a['modele']}/{run:%Y/%m/%d/%H%M}Z"
    if not fs.exists(f"{base}/meta.json"):
        return "absent"
    sy, lats, sx, lons = _indices(cfg)
    champs = {}
    for nom, om in VARIABLES.items():
        try:
            v = _lire(fs, f"{base}/{om}.om", (sy, sx))
        except FileNotFoundError:
            return "incomplet"
        if nom == "nebulosite":
            v = v / 100
        elif nom == "ssrd":
            v = v * CORRECTION_SSRD
        premiere = 0 if nom in archive.INSTANTANES else 1
        # Échéances entièrement vides en fin de run : run écourté, pas une valeur.
        champs[nom] = {premiere + k: xr.DataArray(v[..., k], dims=("lat", "lon"),
                                                  coords={"lat": lats, "lon": lons})
                       for k in range(v.shape[2]) if not np.isnan(v[..., k]).any()}
    try:
        return archive.construire_run(run, champs, alt, "openmeteo")
    except (ValueError, KeyError, IndexError) as e:
        log.warning("Run %s écarté : %s", run, e)
        return "incomplet"


def amorcer(cfg, jours=None, maintenant=None) -> dict[str, int]:
    jours = jours or cfg["amorcage"]["jours"]
    maintenant = maintenant or pd.Timestamp.now("UTC").tz_localize(None)
    runs = pd.date_range((maintenant - pd.Timedelta(days=jours)).floor("3h"), maintenant, freq="3h")
    fs = _fs()
    alt = altitude(cfg, fs)
    etats = []
    # Lecture réseau en parallèle, écriture dans ce seul fil : HDF5 affiche sinon, selon sa
    # version, de longs messages d'erreur sans objet pour chaque nouveau fil.
    with ThreadPoolExecutor(24) as ex:
        for run, r in zip(runs, ex.map(lambda r: lire_run(cfg, r, alt, fs), runs)):
            if isinstance(r, xr.Dataset):
                archive.ecrire(r, archive.chemin_run(cfg, run, "openmeteo"))
                r = "archive"
            etats.append(r)
    for r, e in zip(runs, etats):
        if e in ("absent", "incomplet"):
            log.info("Run %s : %s", r, e)
    return {e: etats.count(e) for e in sorted(set(etats))}
