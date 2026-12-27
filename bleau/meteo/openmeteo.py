"""Amorçage : runs AROME passés, copiés par Open-Meteo sur AWS (CC BY 4.0).

Chaque run est conservé séparément environ 3 mois : l'historique obtenu suit donc
la même règle « échéance la plus courte » que les runs Météo-France. L'infrarouge
n'y figure pas ; il est estimé (Brutsaert + nébulosité) et signalé.
Le vent à 100 m de tous les runs, Météo-France compris, vient aussi d'ici : voir `completer_vent100`.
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
VENT100 = {"u100": "wind_u_component_100m", "v100": "wind_v_component_100m"}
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


def _base(cfg, run) -> str:
    a = cfg["amorcage"]
    return f"{a['bucket']}/data_run/{a['modele']}/{pd.Timestamp(run):%Y/%m/%d/%H%M}Z"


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
    base = _base(cfg, run)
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


def _lire_vent100(cfg, ds, fs) -> dict | None:
    """{u100, v100} aux échéances du run `ds` ; None si Open-Meteo ne les a pas (encore) publiés."""
    sy, lats, sx, lons = _indices(cfg)
    if ds.u10.shape[1:] != (len(lats), len(lons)) or not (
            np.allclose(ds.lat, lats) and np.allclose(ds.lon, lons)):
        return None                                  # run importé sur une autre grille
    ech, r = ds.echeance.values, {}
    for nom, om in VENT100.items():
        try:
            v = _lire(fs, f"{_base(cfg, ds.attrs['run'])}/{om}.om", (sy, sx))
        except FileNotFoundError:
            return None
        r[nom] = np.full(ds.u10.shape, np.nan, "float32")
        la = ech < v.shape[2]
        r[nom][la] = np.moveaxis(v, 2, 0)[ech[la]]
    return r if np.isfinite(r["u100"]).any() else None


def completer_vent100(cfg, jours=None, maintenant=None) -> int:
    """Ajoute le vent à 100 m aux runs archivés qui ne l'ont pas. Retourne le nombre de runs complétés.

    Météo-France ne le publie que dans le paquet HP1, de 800 Mo par tranche de 6 h ; Open-Meteo
    copie le même champ en deux petits fichiers. Un run absent est repris au passage suivant.
    Une panne d'Open-Meteo est signalée sans arrêter l'archivage ; c'est `calculer` qui s'arrête si le vent manque.
    """
    maintenant = maintenant or pd.Timestamp.now("UTC").tz_localize(None)
    limite = maintenant - pd.Timedelta(days=jours or cfg["amorcage"]["jours"])
    a_faire = []
    for p in archive.lister(cfg):
        if pd.Timestamp(p.stem.split("_")[1]) >= limite.floor("3h"):
            ds = archive.lire(p)
            if ds.u100.isnull().all():
                a_faire.append((p, ds))
    if not a_faire:
        return 0

    fs, faits = _fs(), 0

    def lire(ds):
        try:
            return _lire_vent100(cfg, ds, fs)
        except Exception as e:                       # réseau : les types d'erreur varient selon la couche
            log.warning("Vent à 100 m du run %s illisible : %s", ds.attrs["run"], e)
            return None

    with ThreadPoolExecutor(24) as ex:
        for (p, ds), v in zip(a_faire, ex.map(lambda x: lire(x[1]), a_faire)):
            if v is None:
                log.info("Run %s : vent à 100 m pas disponible", ds.attrs["run"])
                continue
            for n, x in v.items():
                ds[n] = (("heure", "lat", "lon"), x, {"units": archive.UNITES[n]})
            archive.ecrire(ds, p)
            faits += 1
    return faits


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
