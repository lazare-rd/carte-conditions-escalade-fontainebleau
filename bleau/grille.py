"""Simulation de toute une zone : cartes horaires et reprise à partir des états journaliers.

Résultats dans donnees/resultats/<zone>/<run>/ (AROME) ou <zone>/<modèle>/<run>/ : tableaux .npy (heure, face, pixel actif) et meta.json.
`actifs.npy` donne la position de chaque pixel actif dans la grille à plat (ligne par ligne).
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from . import forcages as fo
from . import noyau, rocher, simulation, terrain
from .meteo import archive
from .meteo.interpolation import Bilineaire

log = logging.getLogger("bleau")
ECHELLE_SCORE, ECHELLE_VENT = 200, 20            # uint8 : score * 200, vent * 20 (m/s)
SCORE = 3                                        # à augmenter si la formule du score change
VERSION = 5                                      # à augmenter si le modèle change


PASSE_MIN = pd.Timedelta("72h")                  # météo exigée avant l'affichage : sinon l'état de départ pèse trop
PASSE = pd.Timedelta("16D")                      # météo lue avant l'affichage, au plus : au-delà, elle n'a plus d'effet


def dossier(cfg, zone, modele=archive.AROME):
    base = cfg["chemins"]["donnees"] / "resultats" / zone
    return base if modele == archive.AROME else base / modele


def points(couches, crs):
    """Latitude et longitude du centre de chaque pixel, à plat (ligne par ligne)."""
    ny, nx = couches["altitude"].shape
    t = couches["transform"]
    x, y = np.meshgrid(t.c + t.a * (np.arange(nx) + 0.5), t.f + t.e * (np.arange(ny) + 0.5))
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x.ravel(), y.ravel())
    return lat, lon


def actifs(couches, cfg) -> np.ndarray:
    """Indices à plat des pixels calculés : forêt et ses abords. Le reste n'a pas d'intérêt ici."""
    m = round(cfg["grille"]["marge_foret"] / cfg["terrain"]["resolution"])
    foret = np.asarray(couches["type"]) != terrain.OUVERT
    proche = distance_transform_edt(~foret) <= m if foret.any() else np.ones_like(foret)
    return np.flatnonzero(proche & terrain.couvert_connu(couches)).astype("int32")


def verifier_vent100(serie, jours):
    """Arrête le calcul si le vent à 100 m manque dans les derniers `jours`. Avant, l'historique est raccourci."""
    absent = np.isnan(serie.u100.values).any((1, 2)) | np.isnan(serie.v100.values).any((1, 2))
    h = pd.DatetimeIndex(serie.heure.values)
    recent = h[absent & (h >= h[-1] - pd.Timedelta(days=jours))]
    if len(recent):
        raise ValueError(f"{archive.VENT100_ABSENT}. Heures sans vent à 100 m : {len(recent)}, "
                         f"de {recent[0]:%d/%m %H:%M} à {recent[-1]:%d/%m %H:%M} UTC")


def segment_continu(serie, vent100=True):
    """Partie de la série qui suit la dernière heure incomplète, première heure comprise.

    La première heure sert d'état initial : seuls T, HR et vent y sont nécessaires.
    vent100=False : pour afficher la météo, sans exiger ce que seul le calcul demande.
    """
    inst = np.isnan(serie.t2m.values).any((1, 2))
    if vent100:
        inst |= np.isnan(serie.u100.values).any((1, 2)) | np.isnan(serie.v100.values).any((1, 2))
    moy = np.isnan(serie.pluie.values).any((1, 2))
    debut = 0
    if inst.any():
        debut = np.flatnonzero(inst)[-1] + 1
    trous = np.flatnonzero(moy[debut + 1:])
    if len(trous):
        debut += trous[-1] + 1
    if len(serie.heure) - debut < 2:
        raise ValueError("Série météo trop courte après la dernière heure manquante")
    return serie.isel(heure=slice(debut, None))


def _empreinte(*objets) -> str:
    h = hashlib.sha1()
    for o in objets:
        h.update(np.ascontiguousarray(o) if isinstance(o, np.ndarray) else json.dumps(o, sort_keys=True).encode())
    return h.hexdigest()[:16]


def _empreintes_jours(serie) -> dict:
    """{minuit de fin de journée: empreinte de la météo des 24 h précédentes}, jours complets."""
    r, t = {}, pd.DatetimeIndex(serie.heure.values)
    for m in t[t.hour == 0]:
        if m - pd.Timedelta("24h") < t[0]:
            continue
        s = serie.sel(heure=slice(m - pd.Timedelta("24h"), m))
        # Les moyennes de la première heure appartiennent à la veille.
        r[m.isoformat()] = _empreinte(*[s[n].values for n in (*archive.INSTANTANES, *archive.VENT100)],
                                      *[s[n].values[1:] for n in archive.MOYENS])
    return r


def _reprise(dossier, cle, jours, limite):
    """État sauvegardé le plus récent encore valable : mêmes paramètres, même météo passée."""
    for d in sorted(dossier.glob("etat_*"), reverse=True):
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        communs = [j for j in meta["jours"] if j in jours]
        if (meta["cle"] == cle and pd.Timestamp(meta["heure"]) <= limite and meta["heure"] in jours
                and all(meta["jours"][j] == jours[j] for j in communs)):
            return meta, d
    return None, None


class Zone(NamedTuple):
    """Ce que tous les modèles météo partagent : à préparer une seule fois."""
    actifs: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    lieu: noyau.Lieu
    empreinte: str
    forme: tuple
    emprise: tuple


def preparer(cfg, zone) -> Zone:
    couches = terrain.charger(cfg, zone)
    idx = actifs(couches, cfg)
    lat, lon = (a[idx] for a in points(couches, cfg["terrain"]["crs"]))
    return Zone(idx, lat, lon, noyau.lieu(couches, idx),
                _empreinte(idx, *[np.asarray(couches[c]) for c in terrain.COUCHES]),
                couches["altitude"].shape, couches["emprise"])


def calculer(cfg, zone="pilote", reprendre=True, modele=archive.AROME, prete: Zone | None = None) -> dict:
    """Calcule les cartes du dernier run archivé d'un modèle. Retourne les métadonnées du résultat.

    prete : résultat de `preparer`, pour ne pas relire le terrain à chaque modèle.
    """
    t0, g = time.time(), cfg["grille"]
    runs = archive.lister(cfg, modele)
    if not runs:
        raise ValueError("Aucun run archivé : lancez d'abord `amorcer` ou `telecharger`")
    run = max(pd.Timestamp(archive.lire(p).attrs["run"]) for p in runs[-3:])
    passe = pd.Timedelta(hours=g["heures_passees"])
    serie = archive.serie(cfg, debut=run - passe - PASSE, modele=modele)
    if modele == archive.AROME:                    # les autres ne sont archivés qu'avec leur vent à 100 m
        verifier_vent100(serie, cfg["amorcage"]["jours"])
    serie = segment_continu(serie)
    heures = pd.DatetimeIndex(serie.heure.values)
    if modele != archive.AROME and heures[0] > run - passe - PASSE_MIN:
        raise ValueError("Moins de 72 h de météo archivée avant la période affichée : lancez `amorcer`")
    z = prete or preparer(cfg, zone)
    n = len(z.actifs)
    base = dossier(cfg, zone, modele)
    base.mkdir(parents=True, exist_ok=True)

    cle = _empreinte([VERSION, *(cfg[k] for k in ("soleil", "foret", "vent", "pluie", "rocher"))],
                     z.empreinte)
    jours = _empreintes_jours(serie)
    affichage = max(heures[0], run - passe)
    # L'état repris doit précéder la première heure affichée.
    meta, d_etat = _reprise(base, cle, jours, affichage) if reprendre else (None, None)
    depart = pd.Timestamp(meta["heure"]) if meta else heures[0]
    k0 = heures.get_loc(depart)
    sortie = heures[heures >= affichage]
    ks = heures.get_loc(sortie[0])
    # Une journée n'est définitive que si le run qui la clôt est archivé.
    a_sauver = [heures.get_loc(pd.Timestamp(j)) for j in jours if depart < pd.Timestamp(j) <= run]
    a_sauver = a_sauver[-g["etats_gardes"]:]

    tmp = base / "en_cours"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    np.save(tmp / "actifs.npy", z.actifs)
    forme = (len(sortie), 5, n)
    res = {c: open_memmap(tmp / f"{c}.npy", "w+", "uint8", forme) for c in ("score_min", "score_max", "motifs", "vent")}
    res["score_v0"] = open_memmap(tmp / "score_v0.npy", "w+", "uint8", (len(sortie), n))
    etats = _simuler(cfg, serie, heures, z, k0, ks, d_etat, a_sauver, res)

    for a in res.values():
        a.flush()
    infos = {"zone": zone, "modele": modele, "formule_score": SCORE, "run": run.isoformat(), "heures": [h.isoformat() for h in sortie],
             "faces": list(fo.FACES), "emprise": z.emprise, "crs": cfg["terrain"]["crs"],
             "resolution": cfg["terrain"]["resolution"], "forme": list(z.forme), "debut_simulation": heures[0].isoformat(),
             "repris_de": meta["heure"] if meta else None,
             "stations_ecartees": serie.attrs.get("stations_ecartees", []), "strd_estime_h": int(serie.strd_estime.sum()), "calcule_le": int(time.time()),
             "duree_s": round(time.time() - t0, 1),
             "echelles": {"score": ECHELLE_SCORE, "vent": ECHELLE_VENT}}
    (tmp / "meta.json").write_text(json.dumps(infos))
    passes = meta["jours"] if meta else {}
    for j, k in enumerate(a_sauver):
        h = heures[k].isoformat()
        d = tmp / f"etat_{heures[k]:%Y%m%dT%H}"
        d.mkdir()
        np.save(d / "roche.npy", etats[0][j])
        np.save(d / "surface.npy", np.stack([etats[1][j], etats[2][j]]))         # réservoir, film V0
        (d / "meta.json").write_text(json.dumps(
            {"cle": cle, "heure": h, "jours": {j: v for j, v in {**passes, **jours}.items() if j <= h}}))
        shutil.rmtree(base / d.name, ignore_errors=True)
        d.rename(base / d.name)
    final = base / f"run_{run:%Y%m%dT%H}"
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    for motif, garde in (("etat_*", g["etats_gardes"]), ("run_*", g["resultats_gardes"])):
        for vieux in sorted(base.glob(motif))[:-garde]:
            shutil.rmtree(vieux)
    return infos


def _simuler(cfg, serie, heures, z, k0, ks, d_etat, a_sauver, res):
    """Remplit les cartes `res` à partir de l'heure ks. Retourne les états aux heures `a_sauver` : roche, réservoir, film V0."""
    n, bloc = len(z.actifs), cfg["grille"]["bloc_points"]
    f32 = lambda t: type(t)(*map(np.float32, t))
    p, s, r = f32(rocher.parametres(cfg)), f32(rocher.parametres_score(cfg)), noyau.reglages(cfg)
    n_pas = round(3600 / cfg["rocher"]["pas_s"])
    bil = Bilineaire(serie.lat.values, serie.lon.values, z.lat, z.lon)
    maille, poids = bil.i * len(serie.lon) + bil.j, np.stack(bil.p).astype("float32")
    if d_etat is not None:
        roche = np.load(d_etat / "roche.npy")
        reservoir, film = np.load(d_etat / "surface.npy")
    else:
        t = bil(serie.t2m.values[k0]) + cfg["meteo"]["gradient_t"] * (z.lieu.altitude - bil(serie.alt.values))
        roche = np.stack([simulation.etat_initial(d, t, rocher.parametres(cfg)) for d in simulation.DEPARTS]).astype("float32")
        reservoir, film = np.zeros(n, "float32"), np.full(n, 0.1, "float32")
    m = len(a_sauver)
    etats = np.empty((m, *roche.shape), "float32"), np.empty((m, n), "float32"), np.empty((m, n), "float32")
    rang = np.full(len(heures), -1)
    rang[a_sauver] = range(m)
    champs, alt = noyau.meteo(serie), serie.alt.values.ravel().astype("float32")
    sorties = noyau.Sorties(**{c: np.asarray(a) for c, a in res.items()})
    saison = noyau.saisons(heures, cfg)
    for b0 in range(0, n, bloc):
        fin = min(b0 + bloc, n)
        # Une seule position du soleil par bloc.
        hs = noyau.astres(heures, z.lat[b0:fin].mean(), z.lon[b0:fin].mean(), saison, len(z.lieu.horizon), cfg)
        noyau._zone(b0, fin, champs, alt, len(serie.lon), maille, poids, z.lieu, hs, k0, ks, (roche, reservoir, film),
                    etats, rang, sorties, n_pas, r, p, s)
        log.info("Points %d/%d", fin, n)
    return etats


def calcules(cfg, zone) -> list[str]:
    """Modèles qui ont des cartes lisibles par cette version."""
    r = []
    for modele in archive.modeles(cfg):
        d = sorted(dossier(cfg, zone, modele).glob("run_*/meta.json"))
        if d and json.loads(d[-1].read_text()).get("formule_score") == SCORE:
            r.append(modele)
    return r


def dernier(cfg, zone="pilote", modele=archive.AROME):
    """(métadonnées, {nom: tableau en lecture}) du calcul le plus récent."""
    base = dossier(cfg, zone, modele)
    d = sorted(base.glob("run_*"))
    if not d:
        raise ValueError(f"Aucune carte {archive.modeles(cfg)[modele]} calculée pour la zone {zone} : lancez `python -m bleau.cli calculer`")
    meta = json.loads((d[-1] / "meta.json").read_text())
    if meta.get("formule_score") != SCORE:
        raise ValueError("Cartes calculées par une version précédente : relancez `python -m bleau.cli calculer`")
    return meta, {
        f.stem: np.load(f, mmap_mode="r") for f in d[-1].glob("*.npy")}
