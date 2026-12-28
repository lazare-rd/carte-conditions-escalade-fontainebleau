"""Enchaînement horaire forçages -> rocher -> score, pour un point ou une grille."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from . import forcages as fo
from . import rocher, terrain
from .meteo.archive import VENT100, VENT100_ABSENT
from .meteo.interpolation import Bilineaire, forcages as interpoler
from .physique import es_kpa

DEPARTS = ("sec", "sature")


def lieu_au_point(couches, x, y) -> dict:
    """Couches de terrain du pixel qui contient (x, y) en Lambert-93, forme (…, 1)."""
    x0, y0, x1, y1 = couches["emprise"]
    if not (x0 <= x < x1 and y0 < y <= y1):
        raise ValueError("Point hors de la zone calculée")
    res = couches["transform"].a
    i, j = int((y1 - y) // res), int((x - x0) // res)
    if not terrain.couvert_connu({n: couches[n][..., i:i + 1, j:j + 1] for n in ("couvert_local", "couvert_amont")}).all():
        raise ValueError("La hauteur des arbres n'est pas publiée ici (LiDAR HD de l'IGN, à l'est de "
                         "la longitude 2,81) : le modèle ne peut rien calculer")
    return {n: couches[n][..., i, j][..., None].astype("float64") if n != "type"
            else np.array([couches[n][i, j]]) for n in terrain.COUCHES}


def etat_initial(depart, t_air, p, faces=5):
    """(3, faces, points) : roche à la température de l'air, sèche ou couverte d'eau."""
    e = np.zeros((3, faces, len(t_air)))
    e[0], e[1] = t_air, t_air
    if depart == "sature":
        e[2] = p.Wmax
    return e


def forcer(k, met, heures, lieu, lat, lon, reservoir, cfg):
    """Forçages de l'heure qui se termine à heures[k]."""
    m = lambda n: (met[n][k - 1] + met[n][k]) / 2            # moyenne des deux bornes
    h = heures[k]
    haut, azi = fo.soleil(h, lat, lon)
    ssrd, strd, t = met["ssrd"][k], met["strd"][k], m("t")
    r = fo.rayonnement(ssrd, haut, azi, h, lieu, cfg)
    v = fo.vent(m("u100"), m("v100"), lieu, h, cfg)
    evap = fo.penman(t, m("ea"), np.hypot(m("u10"), m("v10")), ssrd, strd)   # formule établie pour 10 m
    sol, reservoir = fo.sous_couvert(met["pluie"][k], reservoir, evap, lieu, h, cfg)
    return {**v, **{n: r[n] for n in ("sw", "direct_normal", "tau_direct", "tau_diffus", "soleil_visible")},
            "lw": fo.infrarouge(strd, t, lieu), "pluie_sol": sol, "pluie": fo.pluie_faces(sol, fo.derive(met["pluie"][k], lieu, h, cfg), v, cfg),
            "hauteur": haut, "azimut": azi}, reservoir


def score_v0(t, ea_kpa, vent10, pluie, W=0.1):
    """Référence sans terrain. Séries (heures, points) ; W est le film à l'heure 0.

    Retourne (score, film), de même forme.
    """
    s, films = np.empty(t.shape), np.empty(t.shape)
    W = np.broadcast_to(np.asarray(W, float), t.shape[1:])
    for k in range(len(t)):
        if k:
            E = 2.6 * (1 + 0.54 * 0.748 * vent10[k]) * (es_kpa(t[k]) - ea_kpa[k]) / 24
            W = np.clip(W + pluie[k] - E, 0, 0.1)
        s[k] = np.clip(1 - W / 0.05, 0, 1)
        films[k] = W
    return s, films


def _temps_restant(sec, dt_h):
    """Durée (h) jusqu'au premier instant sec, NaN si ce n'est jamais le cas. sec (temps, faces)."""
    r, attente = np.full(sec.shape, np.nan), np.full(sec.shape[1], np.nan)
    for k in range(len(sec) - 1, -1, -1):
        attente = np.where(sec[k], 0.0, attente + dt_h)
        r[k] = attente
    return r


def pluie_recue(ds, cfg, duree=48, seuil=0.01) -> dict:
    """D'où vient l'eau de chaque face, sur les `duree` heures qui finissent à chaque heure de ds.

    Tableaux (heures, faces) : cumul (mm), poussee (part de ce cumul amenée par le vent, 0 à 1), origine
    (provenance du vent local, pondérée par la pluie poussée) et fin (indice de l'heure où 90 % du cumul
    est tombé : une trace tardive ne compte pas). NaN, ou -1 pour fin, quand le cumul est sous le seuil.
    """
    pluie = np.nan_to_num(ds.pluie_face.values)
    ruis = np.array([1.0] + [cfg["pluie"]["ruissellement"]] * 4)
    poussee = np.maximum(0, pluie - ruis * np.nan_to_num(ds.pluie_sol.values)[:, None])
    a = np.radians(np.nan_to_num(ds.origine_locale.values))[:, None]
    somme = lambda v: pd.DataFrame(v).rolling(duree, min_periods=1).sum().values
    cumul, vent = somme(pluie), somme(poussee)
    origine = np.degrees(np.arctan2(somme(poussee * np.sin(a)), somme(poussee * np.cos(a)))) % 360
    assez, fin = cumul >= seuil, np.full(cumul.shape, -1)
    for k in range(len(pluie)):
        d = max(0, k + 1 - duree)
        fin[k] = d + (np.cumsum(pluie[d:k + 1], 0) >= 0.9 * cumul[k] - 1e-9).argmax(0)
    return {"cumul": cumul, "poussee": np.where(assez, vent / np.where(assez, cumul, 1), np.nan),
            "origine": np.where(assez & (vent >= seuil), origine, np.nan),
            "fin": np.where(assez, fin, -1)}


def simuler_point(cfg, serie: xr.Dataset, couches, lat, lon, n_pas=None, **change) -> xr.Dataset:
    """Simulation complète d'un point, deux départs, sorties horaires par face.

    La série doit être continue ; sa première heure sert d'état initial.
    """
    x, y = Transformer.from_crs(4326, cfg["terrain"]["crs"], always_xy=True).transform(lon, lat)
    lieu = lieu_au_point(couches, x, y)
    bil = Bilineaire(serie.lat.values, serie.lon.values, np.array([lat]), np.array([lon]))
    met = {n: v.astype("float64") for n, v in interpoler(
        serie, bil, lieu["altitude"], cfg["meteo"]["gradient_t"]).items()}
    heures = pd.DatetimeIndex(serie.heure.values)
    for n, v in met.items():
        debut = 1 if n in ("pluie", "ssrd", "strd") else 0
        if np.isnan(v[debut:]).any():
            raise ValueError(VENT100_ABSENT if n in VENT100 else
                             f"Série météo incomplète ({n}) : {serie.attrs.get('heures_manquantes')}")
    air, met = met, fo.air_foret(met, heures, lieu, cfg)        # `air` : AROME, pour V0 et l'affichage
    p, s = rocher.parametres(cfg, **change), rocher.parametres_score(cfg)
    n_pas = n_pas or round(3600 / cfg["rocher"]["pas_s"])
    seuil, nh = cfg["score"]["seuil_sec"], len(heures)
    etats = np.empty((2, nh, 3, 5))
    comp = np.empty((2, nh, 5, 2))
    sec = np.empty((2, (nh - 1) * n_pas + 1, 5), bool)
    par_heure = []

    def lire(d, e, j, ea_pa):
        c = np.array([rocher.composantes(e[0, f, 0], e[2, f, 0], ea_pa, s) for f in range(5)])
        sec[d, j] = [rocher.est_sec(*v, s, seuil) for v in c]
        return c

    courant = [etat_initial(d, met["t"][0], p) for d in DEPARTS]
    for d in range(2):
        etats[d, 0], comp[d, 0] = courant[d][:, :, 0], lire(d, courant[d], 0, met["ea"][0, 0] * 1000)
    reservoir = np.zeros(1)
    for k in range(1, nh):
        f, reservoir = forcer(k, met, heures, lieu, lat, lon, reservoir, cfg)
        par_heure.append(f)
        # Un pas à la fois, pour dater le séchage à la résolution du modèle.
        for j in range(n_pas):
            b = [{n: met[n][k - 1] + (j + a) / n_pas * (met[n][k] - met[n][k - 1]) for n in ("t", "ea")}
                 for a in (0, 1)]
            for d in range(2):
                e = courant[d]
                for i in range(5):
                    e[:, i, 0] = rocher.pas(
                        *e[:, i, 0], f["sw"][i, 0], f["lw"][i, 0], (b[0]["t"][0] + b[1]["t"][0]) / 2,
                        (b[0]["ea"][0] + b[1]["ea"][0]) * 500, f["u_loc"][i, 0], f["pluie"][i, 0],
                        3600 / n_pas, p)[:3]
                c = lire(d, e, (k - 1) * n_pas + j + 1, b[1]["ea"][0] * 1000)
        for d in range(2):
            etats[d, k] = courant[d][:, :, 0]
            comp[d, k] = lire(d, courant[d], k * n_pas, met["ea"][k, 0] * 1000)

    ds = xr.Dataset(coords={"depart": list(DEPARTS), "heure": heures, "face": list(fo.FACES)})
    dims = ("depart", "heure", "face")
    for i, n in enumerate(("Ts", "Td", "W")):
        ds[n] = (dims, etats[:, :, i])
    for i, n in enumerate(("sec_film", "sec_cond")):
        ds[n] = (dims, comp[..., i])
    ds["score"] = ds.sec_film * ds.sec_cond
    ds["score_min"], ds["score_max"] = ds.score.min("depart"), ds.score.max("depart")
    ds["incertain"] = ds.score_max - ds.score_min > cfg["score"]["seuil_incertain"]
    ds["verglas"] = (ds.Ts < 0) & (ds.W > 0)
    # Départ le plus pessimiste ; NaN = pas sec avant la fin de la prévision.
    reste = np.stack([_temps_restant(sec[d], 1 / n_pas)[::n_pas] for d in range(2)])
    ds["temps_sechage"] = (dims[1:], np.where(np.isnan(reste).any(0), np.nan, np.nan_to_num(reste).max(0)))
    vide = lambda a: np.concatenate([np.full((1, *a.shape[1:]), np.nan), a])
    for n in ("sw", "lw", "u_loc", "pluie", "f_face"):
        ds[f"{n}_face"] = (dims[1:], vide(np.stack([f[n][:, 0] for f in par_heure])))
    for n in ("u_site", "vitesse", "origine", "origine_locale", "f_relief", "f_couvert", "f_pente", "pluie_sol", "direct_normal",
              "tau_direct", "tau_diffus", "soleil_visible"):
        ds[n] = ("heure", vide(np.array([float(f[n][0]) for f in par_heure])))
    for n, v in met.items():
        ds[f"air_{n}" if n != "f_foret" else n] = ("heure", v[:, 0])
    for n in ("t", "ea"):
        ds[f"arome_{n}"] = ("heure", air[n][:, 0])
    v10 = np.hypot(met["u10"], met["v10"])
    v0, film = score_v0(air["t"], air["ea"], v10, air["pluie"])
    ds["score_v0"], ds["film_v0"] = ("heure", v0[:, 0]), ("heure", film[:, 0])
    return ds
