"""Archive des runs (un NetCDF par run) et série horaire continue.

Convention : tout est en UTC. t2m, hr, u10, v10, u100, v100 sont instantanés à `heure`.
pluie (mm), ssrd et strd (W/m²) portent sur l'heure qui SE TERMINE à `heure` ;
ils sont donc absents (NaN) à l'échéance 0.
u100 et v100 arrivent parfois après le reste : NaN en attendant, sans bloquer l'archivage. Le calcul,
lui, s'arrête s'ils manquent.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ..physique import es_kpa, strd_brutsaert
from . import mesures as _mesures

UNITES = {"t2m": "°C", "hr": "%", "u10": "m/s", "v10": "m/s", "pluie": "mm",
          "ssrd": "W/m²", "strd": "W/m²", "alt": "m", "u100": "m/s", "v100": "m/s"}
INSTANTANES = ("t2m", "hr", "u10", "v10")
MOYENS = ("pluie", "ssrd", "strd")
VENT100 = ("u100", "v100")                       # instantanés, référence du vent local
VENT100_ABSENT = ("Vent AROME à 100 m absent : le vent local ne peut pas être calculé. Relancez "
                  "`python -m bleau.cli telecharger` (Open-Meteo le publie parfois un peu après le reste)")
# À échéance égale, le GRIB d'origine passe avant la copie Open-Meteo.
PRIORITE = {"meteofrance": 0, "import": 1, "openmeteo": 2}
DUREE_MAX = pd.Timedelta("5D")                   # aucune prévision archivée n'est plus longue
AROME = "arome0025"                              # modèle par défaut ; les autres : `comparaison` dans config.yaml


def modeles(cfg) -> dict[str, str]:
    """{identifiant: nom affiché} de tous les modèles, AROME en premier."""
    return {AROME: "AROME", **{i: m["nom"] for i, m in cfg["comparaison"].items()}}


def verifier_modele(cfg, modele):
    if modele not in modeles(cfg):
        raise ValueError(f"Modèle inconnu : {modele}. Choix : {', '.join(modeles(cfg))}")


def construire_run(run, champs: dict, alt: xr.DataArray, source: str) -> xr.Dataset:
    """champs : {nom: {échéance: DataArray(lat, lon)}}, unités de UNITES (nébulosité 0-1)."""
    ech = sorted(champs["t2m"])
    if ech != list(range(ech[0], ech[-1] + 1)):
        absentes = sorted(set(range(ech[0], ech[-1] + 1)) - set(ech))
        raise ValueError(f"Échéances manquantes pour la température : {absentes}")
    attendu = {n: ech for n in INSTANTANES}
    attendu |= {n: [e for e in ech if e > ech[0]] for n in ("pluie", "ssrd")}
    for nom, liste in attendu.items():
        trous = [e for e in liste if e not in champs[nom]]
        if trous:
            raise ValueError(f"Échéances manquantes pour {nom} : {trous}")

    lat, lon = alt.lat.values, alt.lon.values
    vide = np.full((len(lat), len(lon)), np.nan)

    def pile(nom):
        blocs = []
        for e in ech:
            v = champs.get(nom, {}).get(e)
            if v is not None and v.shape != vide.shape:
                raise ValueError(f"{nom} : grille différente de celle de l'altitude")
            blocs.append(vide if v is None else np.asarray(v))
        return np.stack(blocs)

    var = {n: pile(n) for n in (*INSTANTANES, *VENT100, "pluie", "ssrd")}
    var["hr"] = np.clip(var["hr"], 0, 100)
    moyennes = [e for e in ech if e > ech[0]]
    if all(e in champs.get("strd", {}) for e in moyennes):
        var["strd"], origine = pile("strd"), "modele"
    elif all(e in champs.get("nebulosite", {}) for e in moyennes):
        ea = es_kpa(var["t2m"]) * var["hr"] / 100
        flux = strd_brutsaert(var["t2m"], ea, pile("nebulosite"))
        # Moyenne horaire : T et e aux deux bornes, nébulosité de fin d'intervalle.
        debut = strd_brutsaert(var["t2m"][:-1], ea[:-1], pile("nebulosite")[1:])
        var["strd"] = np.concatenate([vide[None], (debut + flux[1:]) / 2])
        origine = "brutsaert"
    else:
        raise ValueError("Infrarouge descendant absent, et nébulosité absente pour l'estimer")

    ds = xr.Dataset(
        {n: (("heure", "lat", "lon"), v.astype("float32")) for n, v in var.items()},
        coords={"heure": pd.Timestamp(run) + pd.to_timedelta(ech, unit="h"), "lat": lat, "lon": lon},
        attrs={"run": pd.Timestamp(run).isoformat(), "source": source, "strd_origine": origine,
               "fuseau": "UTC"})
    ds["alt"] = (("lat", "lon"), np.asarray(alt, dtype="float32"))
    ds["echeance"] = ("heure", np.array(ech, dtype="int16"))
    for n, u in UNITES.items():
        ds[n].attrs["units"] = u
    return ds


def dossier_runs(cfg) -> Path:
    d = cfg["chemins"]["donnees"] / "meteo" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def chemin_run(cfg, run, source, modele=AROME) -> Path:
    return dossier_runs(cfg) / f"{modele}_{pd.Timestamp(run):%Y%m%dT%H}_{source}.nc"


def ecrire(ds: xr.Dataset, chemin: Path) -> Path:
    """Écriture atomique : un arrêt brutal ne laisse pas d'archive tronquée."""
    tmp = chemin.with_suffix(f".{os.getpid()}.tmp")
    ds.to_netcdf(tmp, encoding={n: {"zlib": True, "complevel": 4} for n in (*UNITES,)} |
                 {"heure": {"units": "hours since 2000-01-01", "dtype": "int64"}})
    os.replace(tmp, chemin)
    return chemin


def lire(chemin: Path) -> xr.Dataset:
    with xr.open_dataset(chemin) as f:
        ds = f.load()
    for n in VENT100:                        # run archivé avant l'ajout de ces variables
        if n not in ds:
            ds[n] = xr.full_like(ds.u10, np.nan)
    return ds


def lister(cfg, modele=AROME) -> list[Path]:
    """Runs d'un modèle, du plus ancien au plus récent ; à run égal, la meilleure source en dernier."""
    def cle(p):
        _, run, source = p.stem.split("_")
        return run, -PRIORITE.get(source, 9)
    return sorted(dossier_runs(cfg).glob(f"{modele}_*.nc"), key=cle)


def serie(cfg, debut=None, fin=None, modele=AROME, mesures=True) -> xr.Dataset:
    """Série horaire : pour chaque heure et chaque variable, échéance la plus courte.

    Le choix se fait variable par variable, car pluie et rayonnement n'existent pas
    à l'échéance 0 : on prend alors le run précédent. Les heures sans donnée restent
    NaN et sont listées dans l'attribut `heures_manquantes` ; rien n'est interpolé.
    mesures : la pluie déjà mesurée remplace la pluie prévue, voir mesures.corriger.
    """
    fichiers = lister(cfg, modele)
    if debut is not None:                    # l'archive grossit sans fin : inutile d'ouvrir les runs finis depuis longtemps
        limite = f"{pd.Timestamp(debut) - DUREE_MAX:%Y%m%dT%H}"
        fichiers = [p for p in fichiers[:-1] if p.stem.split("_")[1] >= limite] + fichiers[-1:]
    runs = [lire(p) for p in fichiers]
    if not runs:
        raise ValueError("Aucun run archivé : lancez d'abord `amorcer` ou `telecharger`")
    ref = runs[-1]
    runs = [r for r in runs if (debut is None or r.heure[-1] >= np.datetime64(debut))
            and (fin is None or r.heure[0] <= np.datetime64(fin))]
    if not runs:
        raise ValueError("Aucun run archivé ne couvre la période demandée")
    for r in runs:
        if r.t2m.shape[1:] != ref.t2m.shape[1:] or not (
                np.allclose(r.lat, ref.lat) and np.allclose(r.lon, ref.lon)):
            raise ValueError(f"Le run {r.attrs['run']} n'a pas la même grille que les autres : "
                             "la zone a changé, videz l'archive")
    runs.sort(key=lambda r: PRIORITE.get(r.attrs["source"], 9))      # tri stable
    d = pd.Timestamp(debut) if debut is not None else min(pd.Timestamp(r.heure.values[0]) for r in runs)
    f = pd.Timestamp(fin) if fin is not None else max(pd.Timestamp(r.heure.values[-1]) for r in runs)
    heures = pd.date_range(d, f, freq="h")
    forme = (len(heures), *ref.t2m.shape[1:])
    var = {n: np.full(forme, np.nan, "float32") for n in (*INSTANTANES, *MOYENS, *VENT100)}
    ech = {g: np.full(len(heures), 999, "int16") for g in ("instantanes", "moyens", "vent100")}
    brut = np.zeros(len(heures), bool)
    for r in runs:
        pos = heures.get_indexer(pd.DatetimeIndex(r.heure.values))
        for groupe, noms, mini in (("instantanes", INSTANTANES, 0), ("moyens", MOYENS, 1),
                                   ("vent100", VENT100, 0)):
            premiere = int(r.echeance[0])
            e = r.echeance.values
            ok = (pos >= 0) & (e >= (mini and premiere + 1))
            if groupe == "vent100":          # un run sans ces champs laisse la place aux autres
                ok &= np.all([np.isfinite(r[n].values).all((1, 2)) for n in noms], axis=0)
            ok[ok] = e[ok] < ech[groupe][pos[ok]]
            for n in noms:
                var[n][pos[ok]] = r[n].values[ok]
            ech[groupe][pos[ok]] = e[ok]
            if groupe == "moyens":
                brut[pos[ok]] = r.attrs["strd_origine"] == "brutsaert"
    ds = xr.Dataset({n: (("heure", "lat", "lon"), v) for n, v in var.items()},
                    coords={"heure": heures, "lat": ref.lat.values, "lon": ref.lon.values})
    ds["alt"] = ref.alt
    ds["echeance"] = ("heure", ech["instantanes"])
    ds["echeance_moyens"] = ("heure", ech["moyens"])
    ds["strd_estime"] = ("heure", brut)
    trous = heures[(ech["instantanes"] == 999) | (ech["moyens"] == 999)]
    ds.attrs["heures_manquantes"] = [t.isoformat() for t in trous]
    for n, u in UNITES.items():
        ds[n].attrs["units"] = u
    return _mesures.corriger(cfg, ds) if mesures else ds
