"""Soleil, infrarouge, vent et pluie reçus par chaque face, pour un ensemble de points.

Tous les tableaux locaux ont la forme (points,) et les résultats (faces, points).
Azimuts en degrés, 0 = nord, sens horaire. La direction du vent est celle d'où il VIENT.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

from . import terrain
from .physique import SIGMA, ZERO_K, es_kpa

FACES = ("dessus", "nord", "est", "sud", "ouest")
AZIMUT_FACE = np.array([np.nan, 0.0, 90.0, 180.0, 270.0])


def ecart_angle(a, b):
    """Écart absolu entre deux azimuts, de 0 à 180°."""
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def feuillage(date) -> float:
    """Part de feuilles des feuillus : 0 en hiver, 1 en été, linéaire en avril et novembre."""
    d = pd.Timestamp(date)
    x = (d.day - 1 + d.hour / 24) / 30
    return {4: x, 11: 1 - x}.get(d.month, 1.0 if 5 <= d.month <= 10 else 0.0)


def _par_type(types, resineux, feuillu):
    """Valeur selon le type ; mixte = moyenne ; ouvert = comme mixte."""
    v = np.full(np.shape(types), (resineux + feuillu) / 2)
    v[types == terrain.RESINEUX] = resineux
    v[types == terrain.FEUILLU] = feuillu
    return v


def _pai(types, date, cfg):
    p = cfg["soleil"]
    hiver = p["pai_feuillu_hiver"]
    return _par_type(types, p["pai_resineux"], hiver + feuillage(date) * (p["pai_feuillu_ete"] - hiver))


def facteur_foret(lieu, date, cfg):
    """F, de 0 (découvert) à 1 : couvert à 100 m x part de lumière retenue par le feuillage."""
    couvert = (lieu["couvert_local"] + lieu["couvert_amont"].mean(0)) / 2
    return couvert * (1 - np.exp(-cfg["soleil"]["extinction"] * _pai(lieu["type"], date, cfg)))


def air_foret(met, heures, lieu, cfg) -> dict:
    """Météo sous les arbres : air plus frais au soleil, et moins sec. Ajoute `f_foret`.

    Seuls t et ea (kPa) changent. L'air ne perd jamais de vapeur et ne dépasse pas la saturation.
    """
    p = cfg["foret"]
    f = np.stack([facteur_foret(lieu, h, cfg) for h in heures])
    soleil = np.clip(np.nan_to_num(met["ssrd"]) / p["plein_soleil"], 0, 1)
    t = met["t"] - p["refroidissement"] * f * soleil
    deficit = np.maximum(0, es_kpa(met["t"]) - met["ea"]) * (1 - p["humidification"] * f)
    sature = es_kpa(t)
    ea = np.minimum(np.maximum(met["ea"], sature - deficit), sature)
    return {**met, "t": t, "ea": ea, "f_foret": f}


def interpoler_direction(couche, azimut):
    """couche (n_directions, points), azimut (points,) : interpolation linéaire circulaire."""
    n = couche.shape[0]
    x = (np.asarray(azimut) % 360) * n / 360
    i = np.floor(x).astype(int) % n
    p, k = x - np.floor(x), np.arange(couche.shape[1])
    return (1 - p) * couche[i, k] + p * couche[(i + 1) % n, k]


# --- Soleil et infrarouge -----------------------------------------------------

def soleil(heure_fin, lat, lon):
    """(hauteur, azimut) en degrés au milieu de l'heure qui se termine à heure_fin (UTC) ; tableaux si plusieurs heures."""
    t = pd.DatetimeIndex(np.atleast_1d(heure_fin)) - pd.Timedelta("30min")
    s = pvlib.solarposition.get_solarposition(t.tz_localize("UTC"), lat, lon)
    h, a = s["elevation"].values, s["azimuth"].values
    return (h, a) if np.ndim(heure_fin) else (float(h[0]), float(a[0]))


def hors_atmosphere(heures):
    """Rayonnement solaire normal au-dessus de l'atmosphère (W/m²), celui que `separer` utilise."""
    return pvlib.irradiance.get_extra_radiation(np.asarray(pd.DatetimeIndex(heures).day_of_year))


def separer(ssrd, hauteur, date, zenith_max):
    """(direct normal, diffus horizontal). Erbs ; tout en diffus quand le soleil est très bas."""
    r = pvlib.irradiance.erbs(np.asarray(ssrd, float), 90 - hauteur, pd.Timestamp(date).day_of_year,
                              max_zenith=zenith_max)
    dni = np.nan_to_num(r["dni"])
    return dni, np.asarray(ssrd) - dni * max(0.0, np.sin(np.radians(hauteur)))


def rayonnement(ssrd, hauteur, azimut, date, lieu, cfg) -> dict:
    s = cfg["soleil"]
    dni, dif = separer(ssrd, hauteur, date, s["zenith_max"])
    c, svf = lieu["couvert_local"], lieu["svf"]
    pai = _pai(lieu["type"], date, cfg)
    sin_h = np.sin(np.radians(hauteur))
    visible = hauteur > np.maximum(0, interpoler_direction(lieu["horizon"], np.full(len(c), azimut)))
    tau_dir = np.where(visible, 1 - c * (1 - np.exp(-s["extinction"] * pai / max(sin_h, 1e-3))), 0.0)
    tau_dif = 1 - c * (1 - np.exp(-s["extinction"] * pai / s["sin_diffus"]))
    direct, diffus = dni * tau_dir, dif * tau_dif * svf
    sol = direct * max(sin_h, 0) + diffus
    sw = np.empty((5, len(c)))
    sw[0] = sol
    for k in range(1, 5):
        cosi = max(0.0, np.cos(np.radians(hauteur)) * np.cos(np.radians(azimut - AZIMUT_FACE[k])))
        sw[k] = direct * cosi + 0.5 * diffus + 0.5 * s["albedo_sol"] * sol
    return {"sw": sw, "direct_normal": direct, "tau_direct": tau_dir, "tau_diffus": tau_dif,
            "soleil_visible": visible}


def infrarouge(strd, t_air, lieu):
    v = np.array([1.0, 0.5, 0.5, 0.5, 0.5])[:, None] * lieu["svf"] * (1 - lieu["couvert_local"])
    return v * strd + (1 - v) * SIGMA * (t_air + ZERO_K) ** 4


# --- Vent ---------------------------------------------------------------------

def couvert_vent(lieu, origine, date):
    """Vent à 1,5 m / vent à 100 m selon les arbres ; entre hiver et été, moyenne géométrique."""
    f = feuillage(date)
    hiver, ete = (interpoler_direction(lieu[n], origine) for n in ("couvert_hiver", "couvert_ete"))
    return hiver ** (1 - f) * ete ** f


def facteur_pente(lieu, origine, date, base):
    """Gain (1 ou plus) dû au vent que la pente pousse entre les arbres ; base : relief x couvert."""
    f = feuillage(date)
    hiver, ete = (interpoler_direction(lieu[n], origine) for n in ("pente_hiver", "pente_ete"))
    return np.sqrt(1 + ((1 - f) * hiver ** 2 + f * ete ** 2) / base ** 2)


def vent(u100, v100, lieu, date, cfg) -> dict:
    """Vent au niveau de chaque face, avec chaque facteur. Voir vent.py pour le relief, le couvert et la pente."""
    p = cfg["vent"]
    vitesse = np.hypot(u100, v100)
    origine = np.degrees(np.arctan2(-np.asarray(u100), -np.asarray(v100))) % 360
    f_relief = interpoler_direction(lieu["f_relief"], origine)
    f_couvert = couvert_vent(lieu, origine, date)
    locale = (origine + interpoler_direction(lieu["deviation"], origine)) % 360
    f_pente = facteur_pente(lieu, origine, date, f_relief * f_couvert)
    site = vitesse * f_relief * f_couvert * f_pente
    angle = ecart_angle(locale[None], AZIMUT_FACE[1:, None])
    f_face = np.empty((5, len(vitesse)))
    f_face[0] = p["face_dessus"]
    f_face[1:] = np.interp(angle, [0, 90, 180], [p["face_au_vent"], p["face_cote"], p["face_sous_vent"]])
    return {"u_loc": np.maximum(p["u_min"], site * f_face), "u_site": site, "origine": origine,
            "origine_locale": locale, "vitesse": vitesse, "f_relief": f_relief, "f_couvert": f_couvert,
            "f_pente": f_pente, "f_face": f_face}


# --- Pluie --------------------------------------------------------------------

def penman(t_air, ea_kpa, vent10, ssrd, strd):
    """Évaporation potentielle d'une surface mouillée (mm/h), Penman, albédo 0,2."""
    es = es_kpa(t_air)
    pente = 4098 * es / (t_air + 237.3) ** 2                                  # kPa/K
    gamma = 0.066
    net = 0.8 * ssrd + strd - SIGMA * (t_air + ZERO_K) ** 4                    # W/m²
    aero = 2.6 * (1 + 0.54 * 0.748 * vent10) * (es - ea_kpa) / 24              # mm/h
    return np.maximum(0, (pente * net * 3600 / 2.45e6 + gamma * aero) / (pente + gamma))


def sous_couvert(pluie, reservoir, evaporation, lieu, date, cfg):
    """(pluie au sol, réservoir) sur une heure ; seul le trop-plein du feuillage traverse."""
    p = cfg["pluie"]
    nu, f = p["interception_sans_feuilles"], feuillage(date)
    cap = lieu["couvert_local"] * _par_type(lieu["type"], p["interception"],
                                            nu + f * (p["interception"] - nu))
    total = reservoir + pluie
    trop = np.maximum(0, total - cap)
    return trop, np.maximum(0, total - trop - evaporation)


def derive(pluie, lieu, date, cfg):
    """Dérive des gouttes (s/m) : vitesse horizontale de l'eau / (vent x pluie au sol).

    Entre les arbres et à travers le feuillage, la taille des gouttes suit la pluie qui tombe au-dessus.
    Sous le couvert, une part s'égoutte en gouttes plus grosses, que le vent pousse moins.
    """
    p, f = cfg["pluie"], feuillage(date)
    nu = p["egouttage_sans_feuilles"]
    part = lieu["couvert_local"] * _par_type(lieu["type"], p["egouttage_resineux"],
                                             nu + f * (p["egouttage_feuilles"] - nu))
    libre = p["battante"] * np.maximum(pluie, 0.01) ** (p["battante_exposant"] - 1)
    return (1 - part) * libre + part * p["derive_egouttage"]


def pluie_faces(pluie_sol, derive_gouttes, v, cfg):
    p = cfg["pluie"]
    r = np.empty((5, len(pluie_sol)))
    r[0] = pluie_sol
    face_au_vent = np.maximum(0, np.cos(np.radians(v["origine_locale"][None] - AZIMUT_FACE[1:, None])))
    r[1:] = (p["capture"] * derive_gouttes * v["u_site"] * face_au_vent + p["ruissellement"]) * pluie_sol
    return r
