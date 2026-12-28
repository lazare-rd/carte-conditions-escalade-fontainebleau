"""Autres modèles que AROME (section `comparaison` de config.yaml), lus dans l'archive d'Open-Meteo.

Ils servent seulement à comparer, sur la fiche d'un point. Chacun a sa propre série dans l'archive des runs.
Leurs mailles (triangles d'ICON, grille conique du DMI) sont ramenées une fois pour toutes à la grille
d'AROME, par interpolation linéaire entre les trois mailles voisines. Le reste du calcul est donc le même.

Vérifié sur 76 runs de l'automne 2026 : le rayonnement est déjà en W/m² (pas de CORRECTION_SSRD, propre à
la copie d'AROME), et la direction du vent du DMI est donnée par rapport au nord vrai, pas à sa grille.
"""
from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import xarray as xr
from omfiles import OmFileReader
from pyproj import CRS, Transformer
from scipy.spatial import Delaunay

from . import archive, openmeteo

log = logging.getLogger("bleau")
MARGE = 0.1              # degrés gardés autour de la grille cible, pour l'entourer de mailles
FILS = 48                # lectures en parallèle : beaucoup de petites requêtes, surtout de l'attente
TROU_MAX = 200           # mailles inutiles lues plutôt que d'ouvrir une lecture de plus


def _fs():
    # Sans ce réglage, 10 connexions seulement pour tous les fils.
    return fsspec.filesystem("s3", anon=True, config_kwargs={"max_pool_connections": FILS})


class Incomplet(Exception):
    """Run pas (entièrement) publié."""


def _plages(indices) -> list[slice]:
    """Tranches qui couvrent des indices triés, en sautant les longs trous."""
    c = np.flatnonzero(np.diff(indices) > TROU_MAX)
    return [slice(int(a), int(b) + 1) for a, b in
            zip(indices[np.r_[0, c + 1]], indices[np.r_[c, len(indices) - 1]])]


def _mailles(cfg, m, fs):
    """(latitudes, longitudes, forme) de toutes les mailles du modèle, à plat."""
    base = f"{cfg['amorcage']['bucket']}/data/{m['dossier']}/static"
    if "projection" not in m:                        # grille d'ICON : coordonnées publiées
        with tempfile.TemporaryDirectory(prefix="bleau_") as d:
            f = Path(d) / "coordonnees.om"
            f.write_bytes(fs.cat_file(f"{base}/coordinates.om"))
            r = OmFileReader(str(f))
            axes = {e.name: np.asarray(e[...], float).ravel()
                    for e in (r.get_child_by_index(k) for k in range(r.num_children)) if e.name in ("lat", "lon")}
        return axes["lat"], axes["lon"], (1, len(axes["lat"]))
    forme = tuple(OmFileReader.from_fsspec(fs, f"{base}/HSURF.om").shape)
    p = CRS.from_proj4(m["projection"])
    x, y = np.meshgrid(m["x0"] + m["pas"] * np.arange(forme[1]), m["y0"] + m["pas"] * np.arange(forme[0]))
    # Sphère du modèle : ses latitudes sont prises telles quelles, comme le fait Open-Meteo.
    lon, lat = Transformer.from_crs(p, p.geodetic_crs, always_xy=True).transform(x.ravel(), y.ravel())
    return lat, lon, forme


def poids(lat, lon, lats, lons):
    """(mailles, sommets, poids) : valeur en chaque nœud = somme de trois mailles pondérées.

    `mailles` : indices à plat, triés, à lire ; `sommets` (nœuds, 3) renvoie à leur position dans cette liste.
    """
    k = np.cos(np.radians(lats.mean()))
    pres = np.flatnonzero((lat > lats[0] - MARGE) & (lat < lats[-1] + MARGE)
                          & (lon > lons[0] - MARGE / k) & (lon < lons[-1] + MARGE / k))
    if len(pres) < 3:
        raise ValueError("La zone est hors du domaine de ce modèle")
    d = Delaunay(np.c_[lon[pres] * k, lat[pres]])
    gx, gy = np.meshgrid(lons * k, lats)
    noeuds = np.c_[gx.ravel(), gy.ravel()]
    t = d.find_simplex(noeuds)
    if (t < 0).any():
        raise ValueError("La zone dépasse le domaine de ce modèle")
    b = np.einsum("nij,nj->ni", d.transform[t, :2], noeuds - d.transform[t, 2])
    utiles, sommets = np.unique(pres[d.simplices[t]], return_inverse=True)
    return utiles, sommets.reshape(-1, 3), np.c_[b, 1 - b.sum(1)]


class Maillage:
    """Lecture d'un modèle sur la grille d'AROME. Les poids sont gardés sur le disque."""

    def __init__(self, cfg, modele, fs):
        m = cfg["comparaison"][modele]
        _, self.lats, _, self.lons = openmeteo._indices(cfg)
        cle = hashlib.sha1(json.dumps([m, self.lats.tolist(), self.lons.tolist()], sort_keys=True).encode()).hexdigest()
        f = cfg["chemins"]["donnees"] / "meteo" / f"maillage_{modele}.npz"
        if f.exists():
            with np.load(f) as z:
                if str(z["cle"]) == cle:
                    self.forme = tuple(int(n) for n in z["forme"])
                    self.mailles, self.sommets, self.poids, self.alt = (z[n] for n in ("mailles", "sommets", "poids", "alt"))
                    return
        lat, lon, self.forme = _mailles(cfg, m, fs)
        self.mailles, self.sommets, self.poids = poids(lat, lon, self.lats, self.lons)
        self.alt = self.lire(fs, f"{cfg['amorcage']['bucket']}/data/{m['dossier']}/static/HSURF.om")
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, cle=cle, forme=self.forme, mailles=self.mailles, sommets=self.sommets, poids=self.poids, alt=self.alt)

    def brut(self, fs, chemin):
        """(mailles utiles[, échéances])."""
        r = OmFileReader.from_fsspec(fs, chemin)
        if tuple(r.shape[:2]) != self.forme:
            raise ValueError(f"La grille du modèle a changé ({r.shape[:2]} au lieu de {self.forme}) : "
                             "supprimez donnees/meteo/maillage_*.npz")
        temps = (slice(None),) * (len(r.shape) - 2)
        i, j = np.unravel_index(self.mailles, self.forme)
        if self.forme[0] > 1:
            a = r.read_array((slice(int(i.min()), int(i.max()) + 1), slice(int(j.min()), int(j.max()) + 1), *temps))
            return a[i - i.min(), j - j.min()]
        blocs = [(s, r.read_array((slice(0, 1), s, *temps))[0]) for s in _plages(j)]
        return np.concatenate([a[j[(j >= s.start) & (j < s.stop)] - s.start] for s, a in blocs])

    def interpoler(self, v):
        """(mailles utiles[, échéances]) -> (lat, lon[, échéances])."""
        r = np.einsum("ns,ns...->n...", self.poids, np.asarray(v, float)[self.sommets])
        return r.reshape(len(self.lats), len(self.lons), *r.shape[1:])

    def lire(self, fs, chemin):
        return self.interpoler(self.brut(fs, chemin))

    def grille(self, v):
        return xr.DataArray(v, dims=("lat", "lon"), coords={"lat": self.lats, "lon": self.lons})


def _composantes(vitesse, direction):
    """Vent (u, v) d'après la direction d'où il vient, en degrés."""
    a = np.radians(direction)
    return -vitesse * np.sin(a), -vitesse * np.cos(a)


def _champs_icon(lire, vent):
    """ICON : rayonnement en deux parts ; vent publié à 80 et 120 m, moyenné pour estimer 100 m."""
    moitie = lambda c: (vent(f"wind_{c}_component_80m") + vent(f"wind_{c}_component_120m")) / 2
    return {"u10": lire("wind_u_component_10m"), "v10": lire("wind_v_component_10m"),
            "u100": moitie("u"), "v100": moitie("v"),
            "ssrd": lire("direct_radiation") + lire("diffuse_radiation")}


def _champs_harmonie(lire, _):
    r = {"ssrd": lire("shortwave_radiation")}
    for z in (10, 100):
        r[f"u{z}"], r[f"v{z}"] = _composantes(lire(f"wind_speed_{z}m"), lire(f"wind_direction_{z}m"))
    return r


FAMILLES = {"icon": _champs_icon, "harmonie": _champs_harmonie}
COMMUNS = {"t2m": "temperature_2m", "hr": "relative_humidity_2m", "pluie": "precipitation",
           "nebulosite": "cloud_cover"}


def lire_run(cfg, modele, run, maillage, fs) -> xr.Dataset:
    """Le run prêt à archiver. Lève Incomplet s'il manque quelque chose, vent à 100 m compris."""
    m, bucket = cfg["comparaison"][modele], cfg["amorcage"]["bucket"]

    def lecteur(dossier):
        base = f"{bucket}/data_run/{dossier}/{pd.Timestamp(run):%Y/%m/%d/%H%M}Z"

        def lire(nom):
            try:
                return maillage.brut(fs, f"{base}/{nom}.om")
            except FileNotFoundError:
                raise Incomplet(nom) from None
        return lire

    lire = lecteur(m["dossier"])
    # Le vent est converti en composantes avant l'interpolation : une direction ne se moyenne pas.
    var = {n: lire(om) for n, om in COMMUNS.items()}
    var |= FAMILLES[m["famille"]](lire, lecteur(m.get("dossier_vent", m["dossier"])))
    var["nebulosite"] = var["nebulosite"] / 100
    n, champs = var["t2m"].shape[1], {}
    for nom, v in var.items():
        # Les moyennes et cumuls n'ont pas d'échéance 0 : une valeur de moins.
        premiere = n - v.shape[1]
        if premiere not in ((1,) if nom in ("pluie", "ssrd") else (0, 1) if nom == "nebulosite" else (0,)):
            raise Incomplet(f"{nom} : {v.shape[1]} échéances pour {n} attendues")
        v = maillage.interpoler(v)
        champs[nom] = {premiere + k: maillage.grille(v[..., k]) for k in range(v.shape[2])
                       if not np.isnan(v[..., k]).any()}
    if any(len(champs[c]) < len(champs["t2m"]) for c in archive.VENT100):
        raise Incomplet("vent à 100 m")
    try:
        ds = archive.construire_run(run, champs, maillage.grille(maillage.alt), "openmeteo")
    except (ValueError, KeyError, IndexError) as e:
        raise Incomplet(str(e)) from None
    ds.attrs["modele"] = modele
    return ds


def _completer(cfg, modele, runs, fs) -> int:
    a_lire = [r for r in runs if not archive.chemin_run(cfg, r, "openmeteo", modele).exists()]
    if not a_lire:
        return 0
    maillage = Maillage(cfg, modele, fs)

    def lire(run):
        try:
            return lire_run(cfg, modele, run, maillage, fs)
        except Incomplet as e:
            log.info("%s, run %s pas disponible : %s", modele, run, e)
        except Exception as e:                       # réseau : les types d'erreur varient selon la couche
            log.warning("%s, run %s illisible : %s", modele, run, e)

    faits = 0
    # Lecture en parallèle, écriture dans ce seul fil : voir openmeteo.amorcer.
    with ThreadPoolExecutor(FILS) as ex:
        for run, ds in zip(a_lire, ex.map(lire, a_lire)):
            if ds is not None:
                archive.ecrire(ds, archive.chemin_run(cfg, run, "openmeteo", modele))
                faits += 1
    return faits


def completer(cfg, jours=None, maintenant=None) -> dict[str, int | str]:
    """Archive les runs manquants des `jours` derniers jours. {modèle: nombre de runs ajoutés, ou erreur}.

    Une panne ne touche que le modèle concerné : AROME et la carte n'en dépendent pas.
    """
    maintenant = maintenant or pd.Timestamp.now("UTC").tz_localize(None)
    jours, r = jours or cfg["amorcage"]["jours"], {}
    for modele, m in cfg["comparaison"].items():
        runs = pd.date_range((maintenant - pd.Timedelta(days=jours)).floor("D"), maintenant, freq=f"{m['pas_runs_h']}h")
        try:
            r[modele] = _completer(cfg, modele, runs, _fs())
        except Exception as e:
            log.warning("%s non mis à jour : %s", m["nom"], e)
            r[modele] = f"erreur : {e}"
    return r
