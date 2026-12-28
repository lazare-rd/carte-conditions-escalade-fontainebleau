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

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from . import forcages as fo
from . import rocher, simulation, terrain
from .meteo import archive
from .meteo.interpolation import Bilineaire, forcages as interpoler

log = logging.getLogger("bleau")
ECHELLE_SCORE, ECHELLE_VENT = 200, 20            # uint8 : score * 200, vent * 20 (m/s)
SCORE = 3                                        # à augmenter si la formule du score change
VERSION = 5                                      # à augmenter si le modèle change


PASSE_MIN = pd.Timedelta("72h")                  # météo exigée avant l'affichage : sinon l'état de départ pèse trop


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
        h.update(o.tobytes() if isinstance(o, np.ndarray) else json.dumps(o, sort_keys=True).encode())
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


def calculer(cfg, zone="pilote", reprendre=True, modele=archive.AROME) -> dict:
    """Calcule les cartes du dernier run archivé d'un modèle. Retourne les métadonnées du résultat."""
    t0, g = time.time(), cfg["grille"]
    couches = terrain.charger(cfg, zone)
    runs = archive.lister(cfg, modele)
    if not runs:
        raise ValueError("Aucun run archivé : lancez d'abord `amorcer` ou `telecharger`")
    run = max(pd.Timestamp(archive.lire(p).attrs["run"]) for p in runs[-3:])
    serie = archive.serie(cfg, modele=modele)
    if modele == archive.AROME:                    # les autres ne sont archivés qu'avec leur vent à 100 m
        verifier_vent100(serie, cfg["amorcage"]["jours"])
    serie = segment_continu(serie)
    heures = pd.DatetimeIndex(serie.heure.values)
    if modele != archive.AROME and heures[0] > run - pd.Timedelta(hours=g["heures_passees"]) - PASSE_MIN:
        raise ValueError("Moins de 72 h de météo archivée avant la période affichée : lancez `amorcer`")
    p, s = rocher.parametres(cfg), rocher.parametres_score(cfg)
    n_pas = round(3600 / cfg["rocher"]["pas_s"])
    ny, nx = couches["altitude"].shape
    idx = actifs(couches, cfg)
    n = len(idx)
    lat, lon = (a[idx] for a in points(couches, cfg["terrain"]["crs"]))
    base = dossier(cfg, zone, modele)
    base.mkdir(parents=True, exist_ok=True)

    cle = _empreinte([VERSION, *(cfg[k] for k in ("soleil", "foret", "vent", "pluie", "rocher"))],
                     idx, *[np.asarray(couches[c]) for c in terrain.COUCHES])
    jours = _empreintes_jours(serie)
    affichage = max(heures[0], run - pd.Timedelta(hours=g["heures_passees"]))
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
    np.save(tmp / "actifs.npy", idx)
    forme = (len(sortie), 5, n)
    res = {c: open_memmap(tmp / f"{c}.npy", "w+", "uint8", forme) for c in ("score_min", "score_max", "motifs", "vent")}
    res["score_v0"] = open_memmap(tmp / "score_v0.npy", "w+", "uint8", (len(sortie), n))
    etats = {}
    for k in a_sauver:
        d = tmp / f"etat_{heures[k]:%Y%m%dT%H}"
        d.mkdir()
        etats[k] = (open_memmap(d / "roche.npy", "w+", "float32", (2, 3, 5, n)),
                    open_memmap(d / "surface.npy", "w+", "float32", (2, n)))        # réservoir, film V0

    for b0 in range(0, n, g["bloc_points"]):
        b = slice(b0, min(b0 + g["bloc_points"], n))
        _bloc(cfg, serie, heures, couches, lat[b], lon[b], b, idx[b], k0, ks, d_etat, res, etats, p, s, n_pas)
        log.info("Points %d/%d", b.stop, n)

    for a in res.values():
        a.flush()
    infos = {"zone": zone, "modele": modele, "formule_score": SCORE, "run": run.isoformat(), "heures": [h.isoformat() for h in sortie],
             "faces": list(fo.FACES), "emprise": couches["emprise"], "crs": cfg["terrain"]["crs"],
             "resolution": cfg["terrain"]["resolution"], "forme": [ny, nx], "debut_simulation": heures[0].isoformat(),
             "repris_de": meta["heure"] if meta else None,
             "stations_ecartees": serie.attrs.get("stations_ecartees", []), "strd_estime_h": int(serie.strd_estime.sum()), "calcule_le": int(time.time()),
             "duree_s": round(time.time() - t0, 1),
             "echelles": {"score": ECHELLE_SCORE, "vent": ECHELLE_VENT}}
    (tmp / "meta.json").write_text(json.dumps(infos))
    passes = meta["jours"] if meta else {}
    for k, tableaux in etats.items():
        for a in tableaux:
            a.flush()
        h = heures[k].isoformat()
        d = tmp / f"etat_{heures[k]:%Y%m%dT%H}"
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


def _bloc(cfg, serie, heures, couches, lat, lon, b, idx, k0, ks, d_etat, res, etats, p, s, n_pas):
    lieu = {n: couches[n].reshape(-1, couches["altitude"].size)[:, idx] for n in terrain.COUCHES}
    lieu = {n: (v if couches[n].ndim == 3 else v[0]) for n, v in lieu.items()}
    bil = Bilineaire(serie.lat.values, serie.lon.values, lat, lon)
    centre = float(lat.mean()), float(lon.mean())      # une seule position du soleil par bloc
    gradient, seuil = cfg["meteo"]["gradient_t"], cfg["score"]["seuil_incertain"]
    n = len(lat)
    if d_etat is not None:
        roche = np.load(d_etat / "roche.npy", mmap_mode="r")[..., b].astype("float64")
        reservoir, film0 = np.load(d_etat / "surface.npy", mmap_mode="r")[:, b].astype("float64")
    else:
        t = interpoler(serie.isel(heure=slice(k0, k0 + 1)), bil, lieu["altitude"], gradient)["t"][0]
        roche = np.stack([simulation.etat_initial(d, t, p) for d in simulation.DEPARTS])
        reservoir, film0 = np.zeros(n), np.full(n, 0.1)
    smin, smax, motifs = (np.empty((5, n), "uint8") for _ in range(3))

    def ecrire(k, ea, v0, u):
        if k < ks:
            return
        rocher.noter(roche, ea * 1000, s, seuil, smin, smax, motifs)
        for nom, a in (("score_min", smin), ("score_max", smax), ("motifs", motifs),
                       ("vent", np.clip(np.round(u * ECHELLE_VENT), 0, 255))):
            res[nom][k - ks][:, b] = a
        res["score_v0"][k - ks][b] = np.round(v0 * ECHELLE_SCORE)

    k = k0
    while k < len(heures) - 1:
        fin = min(k + 24, len(heures) - 1)
        met = {a: v.astype("float64") for a, v in interpoler(
            serie.isel(heure=slice(k, fin + 1)), bil, lieu["altitude"], gradient).items()}
        h = heures[k:fin + 1]
        air = met                                      # AROME, pour le score V0
        met = fo.air_foret(air, h, lieu, cfg)
        v0, film = simulation.score_v0(air["t"], air["ea"], np.hypot(air["u10"], air["v10"]),
                                       air["pluie"], film0)
        for j in range(1, len(h)):
            f, reservoir = simulation.forcer(j, met, h, lieu, *centre, reservoir, cfg)
            if k + j == k0 + 1:                        # première heure : vent de l'heure suivante
                ecrire(k0, met["ea"][0], v0[0], f["u_loc"])
            for d in range(2):
                rocher.avancer_heure(roche[d], f["sw"], f["lw"], met["t"][j - 1], met["t"][j],
                                     met["ea"][j - 1] * 1000, met["ea"][j] * 1000, f["u_loc"], f["pluie"],
                                     n_pas, p)
            ecrire(k + j, met["ea"][j], v0[j], f["u_loc"])
            if k + j in etats:
                etats[k + j][0][..., b] = roche
                etats[k + j][1][:, b] = reservoir, film[j]
        film0 = film[-1]
        k = fin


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
