"""Téléchargement des runs AROME de Météo-France (données ouvertes).

Idempotent : un run déjà archivé n'est jamais repris. Chaque GRIB est découpé puis
supprimé après lecture. Un run complet pèse environ 1 Go ; seul le plus récent sert de
prévision. Des runs antérieurs on ne prend que la première tranche (échéances 0 à 6 h),
puisque l'historique retient l'échéance la plus courte.
"""
from __future__ import annotations

import logging
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .. import config
from . import archive, grib

log = logging.getLogger("bleau")


def _url(cfg, run, paquet, groupe):
    m = cfg["meteo"]
    return m["url_base"] + "/" + m["url_fichier"].format(
        run=f"{run:%Y-%m-%dT%H}", paquet=paquet, groupe=groupe)


def _existe(url) -> bool:
    r = requests.head(url, timeout=30, allow_redirects=True)
    if r.status_code == 200:
        return True
    if r.status_code in (403, 404):
        return False
    r.raise_for_status()
    return False


def _recuperer(url, dest: Path, essais=3):
    for n in range(essais):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                attendu = int(r.headers.get("Content-Length", 0))
                with open(dest, "wb") as f:
                    for bloc in r.iter_content(1 << 20):
                        f.write(bloc)
            if attendu and dest.stat().st_size != attendu:
                raise OSError(f"{dest.stat().st_size} octets reçus sur {attendu}")
            return
        except (requests.RequestException, OSError) as e:
            if n == essais - 1:
                raise
            log.warning("Échec %d/%d pour %s : %s", n + 1, essais, url, e)
            time.sleep(5 * 2**n)


def altitude(cfg, run, travail: Path):
    """Altitude du modèle : constante, donc lue une seule fois (SP2, échéance 0)."""
    import xarray as xr
    fichier = cfg["chemins"]["donnees"] / "meteo" / "altitude_modele.nc"
    emprise = config.emprise_meteo(cfg)
    if fichier.exists():
        with xr.open_dataarray(fichier) as a:
            if a.attrs.get("emprise") == str(emprise):
                return a.load()
    tmp = travail / "sp2.grib2"
    try:
        _recuperer(_url(cfg, run, "SP2", cfg["meteo"]["groupes"][0]), tmp)
        _, champs = grib.extraire(tmp, emprise)
    finally:
        tmp.unlink(missing_ok=True)
    trouve = [v for (n, _, _), v in champs.items() if n == "alt"]
    if not trouve:
        raise grib.ErreurMeteo("Altitude du modèle absente du paquet SP2")
    alt = trouve[0].rename("alt")
    alt.attrs["emprise"] = str(emprise)
    fichier.parent.mkdir(parents=True, exist_ok=True)
    alt.to_netcdf(fichier)
    return alt


def telecharger_run(cfg, run, complet=True) -> Path | None:
    """Archive un run. None s'il n'est pas (entièrement) publié."""
    run = pd.Timestamp(run)
    dest = archive.chemin_run(cfg, run, "meteofrance")
    groupes = cfg["meteo"]["groupes"] if complet else cfg["meteo"]["groupes"][:1]
    if dest.exists() and (not complet or archive.lire(dest).attrs["complet"]):
        log.info("Run %s déjà archivé", run)
        return dest
    fichiers = [(p, g) for p in ("SP1", "SP3") for g in groupes]
    # Le dernier fichier publié est testé d'abord : la plupart des refus coûtent une requête.
    if not all(_existe(_url(cfg, run, p, g)) for p, g in reversed(fichiers)):
        log.info("Run %s absent ou publication incomplète", run)
        return None
    with tempfile.TemporaryDirectory(prefix="bleau_") as d:
        travail = Path(d)
        alt = altitude(cfg, run, travail)

        def traiter(pg):
            tmp = travail / f"{pg[0]}_{pg[1]}.grib2"
            try:
                _recuperer(_url(cfg, run, *pg), tmp)
                run_lu, champs = grib.extraire(tmp, config.emprise_meteo(cfg))
            finally:
                tmp.unlink(missing_ok=True)
            if run_lu != run:
                raise grib.ErreurMeteo(f"{pg[0]} {pg[1]} : run {run_lu} au lieu de {run}")
            return champs

        champs = {}
        with ThreadPoolExecutor(3) as ex:         # au plus 3 GRIB (~200 Mo) sur le disque
            for c in ex.map(traiter, fichiers):
                champs |= c
    ds = grib.vers_run(run, champs, cfg, "meteofrance", alt)
    ds.attrs["complet"] = int(complet)
    log.info("Run %s archivé (%d échéances)", run, len(ds.heure))
    return archive.ecrire(ds, dest)


def telecharger_recents(cfg, maintenant=None, jours=None) -> list[Path]:
    """Dernier run publié en entier, puis première tranche des runs précédents."""
    m = cfg["meteo"]
    pas = pd.Timedelta(hours=m["pas_runs_h"])
    maintenant = maintenant or pd.Timestamp.now("UTC").tz_localize(None)
    n = int(jours * 24 / m["pas_runs_h"]) + 1 if jours else m["runs_a_tester"]
    faits = []
    for k in range(n):
        p = telecharger_run(cfg, maintenant.floor(pas) - k * pas, complet=not faits)
        if p:
            faits.append(p)
    return faits
