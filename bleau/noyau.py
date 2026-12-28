"""Calcul rapide des cartes : les équations de forcages.py, simulation.py et rocher.py en un seul noyau numba.

Mêmes formules et mêmes réglages que ces modules, qui restent la référence et servent à la fiche d'un point.
**Toute équation changée là-bas doit l'être ici** : tests/test_noyau.py compare les deux.

D'où vient la vitesse :
- chaque cœur prend un paquet de P points et déroule toutes les heures, sans sortir du cache ;
- chaque boucle sur les points est vectorisée par LLVM, en float32. D'où des sélections au lieu de `if`, et des
  fonctions `_exp`, `_atan` et `_sincos` écrites en polynômes ;
- quand les deux départs se sont rejoints, un seul est calculé.

Toutes les colonnes de travail d'un paquet sont dans un seul tableau `B`, à des positions connues à la
compilation : LLVM sait ainsi qu'elles ne se chevauchent pas. `B[X + i]` est la grandeur X du point i. Une
position variable passe par `_colonne`, sinon la boucle n'est pas vectorisée (indices négatifs de Python).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from numba import njit, prange

from . import forcages as fo
from . import rocher
from .physique import SIGMA, ZERO_K, es_kpa

P = 256                                          # points par paquet : tient dans le cache L1/L2
F = np.float32                                   # une constante en float64 ferait passer tout le calcul en double
OPT = dict(cache=True, error_model="numpy", fastmath={"nnan", "ninf", "nsz", "arcp", "contract"})
# Écart entre départs sec et saturé sous lequel ils sont confondus (°C, mm) : au plus 0,5 unité de score (1/200).
FUSION_T, FUSION_W = 1e-3, 1e-4

CHAMPS = ("t2m", "ea", "u100", "v100", "u10", "v10", "ssrd", "strd", "pluie")
_NOMS = ("T1 E1 U1 V1 X1 Y1 SSRD STRD PLUIE "                   # météo de l'heure, dans l'ordre de CHAMPS
         "T0 E0 U0 V0 X0 Y0 "                                    # heure précédente (T et E : air sous les arbres)
         "P00 P01 P10 P11 DALT COUV SVF VUE CMOY TYPE "          # poids, terrain
         "FFORET TAUDIF CAPA PART TAUDIR "                       # selon le type d'arbre
         "TM VIT ORI FRAC REL DEV CHIV CETE PHIV PETE SITE LOC COSL SINL DIRECT DIFFUS SOL CORPS "
         "RESERV FILM SCORE0 TROP LIBRE DERIVE "
         "TS TD W RAD H G EAU ROSEE AMIN CMIN BAS HAUT GEL VENT "
         "UF PF").split()                                        # UF et PF : une colonne par face, 5 chacune
_POS = {n: i * P for i, n in enumerate(_NOMS[:-1])}
_POS["PF"] = _POS["UF"] + 5 * P
_POS["ETAT"] = _POS["PF"] + 5 * P                                # (départ, variable, face)
_POS["TA"] = _POS["ETAT"] + 30 * P                               # air à chaque pas : température, puis vapeur
globals().update(_POS)
RV = rocher.RV


class Reglages(NamedTuple):
    gradient: float
    refroidissement: float
    plein_soleil: float
    humidification: float
    albedo_sol: float
    u_min: float
    au_vent: float
    cote: float
    sous_vent: float
    dessus: float
    battante: float
    exposant: float
    egouttage: float
    capture: float
    ruissellement: float
    seuil_incertain: float


class Lieu(NamedTuple):
    """Terrain des pixels actifs, float32, forme (points,) ou (directions, points)."""
    altitude: np.ndarray
    couvert: np.ndarray
    couvert_moyen: np.ndarray
    svf: np.ndarray
    type: np.ndarray
    horizon: np.ndarray
    relief: np.ndarray
    deviation: np.ndarray
    hiver: np.ndarray
    ete: np.ndarray
    pente_hiver: np.ndarray
    pente_ete: np.ndarray


class Heures(NamedTuple):
    """Grandeurs communes à tous les points d'un bloc, une ligne par heure."""
    feuillage: np.ndarray
    par_type: np.ndarray                         # (heures, 5, 4 types) : FFORET, TAUDIF, CAPA, PART, TAUDIR
    soleil: np.ndarray                           # hauteur, sin positif, cos des 4 faces, direct possible, cos zénith, I0h
    rang: np.ndarray                             # deux directions d'horizon qui encadrent le soleil
    frac: np.ndarray


class Sorties(NamedTuple):
    score_min: np.ndarray
    score_max: np.ndarray
    motifs: np.ndarray
    vent: np.ndarray
    score_v0: np.ndarray


# --- Préparation (numpy) ------------------------------------------------------

def reglages(cfg) -> Reglages:
    f, v, p = cfg["foret"], cfg["vent"], cfg["pluie"]
    return Reglages(*(F(x) for x in (
        cfg["meteo"]["gradient_t"], f["refroidissement"], f["plein_soleil"], f["humidification"],
        cfg["soleil"]["albedo_sol"], v["u_min"], v["face_au_vent"], v["face_cote"], v["face_sous_vent"], v["face_dessus"],
        p["battante"], p["battante_exposant"] - 1, p["derive_egouttage"], p["capture"], p["ruissellement"],
        cfg["score"]["seuil_incertain"])))


def lieu(couches, idx) -> Lieu:
    """Couches de terrain des seuls pixels actifs."""
    def lire(nom):
        a = couches[nom]
        return np.take(a.reshape(-1, couches["altitude"].size), idx, axis=1).astype("float32")
    local = lire("couvert_local")[0]
    return Lieu(lire("altitude")[0], local, (local + lire("couvert_amont").mean(0)) / 2, lire("svf")[0], lire("type")[0],
                *(lire(n) for n in ("horizon", "f_relief", "deviation", "couvert_hiver", "couvert_ete", "pente_hiver",
                                    "pente_ete")))


def saisons(heures, cfg):
    """(feuillage, tableaux par type d'arbre) de chaque heure ; TAUDIR dépend du soleil, voir `astres`."""
    s, p, types = cfg["soleil"], cfg["pluie"], np.arange(4)
    feuilles = np.array([fo.feuillage(h) for h in heures])
    r, connus = np.empty((len(heures), 5, 4)), {}
    for k, (h, f) in enumerate(zip(heures, feuilles)):
        if f not in connus:
            pai = fo._pai(types, h, cfg)
            sans, goutte = p["interception_sans_feuilles"], p["egouttage_sans_feuilles"]
            connus[f] = np.stack([
                1 - np.exp(-s["extinction"] * pai),
                1 - np.exp(-s["extinction"] * pai / s["sin_diffus"]),
                fo._par_type(types, p["interception"], sans + f * (p["interception"] - sans)),
                fo._par_type(types, p["egouttage_resineux"], goutte + f * (p["egouttage_feuilles"] - goutte)),
                s["extinction"] * pai])
        r[k] = connus[f]
    return feuilles.astype("float32"), r


def astres(heures, lat, lon, saison, n_horizon, cfg) -> Heures:
    """Soleil au milieu de chaque heure, pour un point qui représente tout le bloc."""
    feuilles, par_type = saison[0], saison[1].copy()
    haut, azi = fo.soleil(heures, lat, lon)
    h, sin_h = np.radians(haut), np.sin(np.radians(haut))
    par_type[:, 4] = 1 - np.exp(-par_type[:, 4] / np.maximum(sin_h, 1e-3)[:, None])
    faces = [np.maximum(0, np.cos(h) * np.cos(np.radians(azi - a))) for a in fo.AZIMUT_FACE[1:]]
    zenith = 90 - haut
    cos_z = np.cos(np.radians(zenith))
    direct = zenith <= cfg["soleil"]["zenith_max"]
    i0h = fo.hors_atmosphere(heures) * np.maximum(cos_z, 0.065)
    x = azi % 360 * n_horizon / 360
    i = np.floor(x).astype("int64")
    return Heures(feuilles, par_type.astype("float32"),
                  np.stack([haut, np.maximum(sin_h, 0), *faces, direct, cos_z, i0h], 1).astype("float32"),
                  np.stack([i % n_horizon, (i + 1) % n_horizon], 1), (x - i).astype("float32"))


def meteo(serie) -> np.ndarray:
    """Champs du modèle météo (CHAMPS, heures, mailles) en float32. Les NaN de la première heure ne servent pas."""
    v = {n: serie[n].values for n in serie.data_vars}
    v["ea"] = es_kpa(v["t2m"].astype("float64")) * v["hr"] / 100
    return np.nan_to_num(np.stack([v[n].reshape(len(serie.heure), -1) for n in CHAMPS]).astype("float32"))


# --- Fonctions vectorisables --------------------------------------------------

@njit(inline="always")
def _exp(y):
    """exp(y) pour |y| < 6 : série de Taylor de y/16, puis quatre carrés."""
    z = y * F(0.0625)
    r = F(1) + z * (F(1) + z * (F(1 / 2) + z * (F(1 / 6) + z * (F(1 / 24) + z * (F(1 / 120) + z * F(1 / 720))))))
    r *= r
    r *= r
    r *= r
    return r * r


@njit(inline="always")
def _es(t):
    """Vapeur saturante (kPa), comme physique.es_kpa."""
    return F(0.6108) * _exp(F(17.27) * t / (t + F(237.3)))


@njit(inline="always")
def _max(a, b):
    return a if a > b else b


@njit(inline="always")
def _min(a, b):
    return a if a < b else b


@njit(inline="always")
def _azimut(x, y):
    """atan2(x, y) en degrés, de 0 à 360 : azimut d'un vecteur (est, nord). Polynôme de Cephes."""
    ax, ay = abs(x), abs(y)
    haut, bas = _max(ax, ay), _min(ax, ay)
    q = bas / _max(haut, F(1e-20))
    grand = q > F(0.41421356)
    z = (q - F(1)) / (q + F(1)) if grand else q
    s = z * z
    a = (((F(8.05374449538e-2) * s - F(1.38776856032e-1)) * s + F(1.99777106478e-1)) * s - F(3.33329491539e-1)) * s * z + z
    a = (a + F(0.78539816) if grand else a) * F(57.29577951)
    a = F(90) - a if ax > ay else a
    a = F(180) - a if y < F(0) else a
    a = F(360) - a if x < F(0) else a
    return a - F(360) if a >= F(360) else a


@njit(inline="always")
def _sincos(d):
    """(sin, cos) d'un angle en degrés, de -90 à 90."""
    x = d * F(0.01745329252)
    s = x * x
    return (x * (F(1) + s * (F(-1 / 6) + s * (F(1 / 120) + s * (F(-1 / 5040) + s * F(1 / 362880))))),
            F(1) + s * (F(-1 / 2) + s * (F(1 / 24) + s * (F(-1 / 720) + s * (F(1 / 40320) - s * F(1 / 3628800))))))


# --- Noyau --------------------------------------------------------------------

@njit(inline="always")
def _colonne(B, c, m):
    return B[c:c + m]


@njit(**OPT)
def _compter(x, seuil):
    """Nombre de valeurs dont la taille dépasse le seuil."""
    n = 0
    for i in range(len(x)):
        n += abs(x[i]) > seuil
    return n


@njit(**OPT)
def _interpoler(B, m, champ, colonnes, debut, fin, maille, n_mailles, n_lon):
    """Bilinéaire des colonnes demandées. Les points d'une même maille se suivent : une boucle par maille."""
    for v in range(colonnes[0], colonnes[1]):
        for r in range(n_mailles):
            j = maille[r]
            a00, a01, a10, a11 = champ[v, j], champ[v, j + 1], champ[v, j + n_lon], champ[v, j + n_lon + 1]
            d, n = debut[r], fin[r] - debut[r]
            x, p00, p01 = _colonne(B, v * P + d, n), _colonne(B, P00 + d, n), _colonne(B, P01 + d, n)
            p10, p11 = _colonne(B, P10 + d, n), _colonne(B, P11 + d, n)
            for i in range(n):
                x[i] = a00 * p00[i] + a01 * p01[i] + a10 * p10[i] + a11 * p11[i]


@njit(**OPT)
def _air(B, m, r):
    """Air sous les arbres et score V0 de l'heure ; T1 et E1 passent de l'air du modèle à l'air local."""
    for i in range(m):
        t = B[T1 + i] + B[DALT + i]
        sature = _es(t)
        ea = _min(B[E1 + i], sature)
        vent10 = np.sqrt(B[X1 + i] * B[X1 + i] + B[Y1 + i] * B[Y1 + i])
        evap = F(2.6 / 24) * (F(1) + F(0.54 * 0.748) * vent10) * (sature - ea)
        B[CORPS + i] = B[PLUIE + i] - evap                       # bilan du film V0, appliqué par l'appelant
        soleil = _min(_max(B[SSRD + i] / r.plein_soleil, F(0)), F(1))
        t = t - r.refroidissement * B[FFORET + i] * soleil
        deficit = (sature - ea) * (F(1) - r.humidification * B[FFORET + i])
        sature = _es(t)
        B[T1 + i] = t
        B[E1 + i] = _min(_max(ea, sature - deficit), sature)


@njit(**OPT)
def _melanger(B, sortie, couche, a, b, debut, fin, b0):
    """Interpolation entre les directions a et b d'une couche, poids FRAC."""
    x, y = couche[a, b0 + debut:b0 + fin], couche[b, b0 + debut:b0 + fin]
    n = len(x)
    s, w = _colonne(B, sortie + debut, n), _colonne(B, FRAC + debut, n)
    for i in range(n):
        s[i] = (F(1) - w[i]) * x[i] + w[i] * y[i]


@njit(**OPT)
def _vent(B, m, b0, l, feuilles, r):
    """Vent sur chaque face (UF) et vent du site, comme forcages.vent."""
    n_dir = l.relief.shape[0]
    pas = F(n_dir / 360)
    for i in range(m):
        u, v = (B[U0 + i] + B[U1 + i]) * F(0.5), (B[V0 + i] + B[V1 + i]) * F(0.5)
        B[VIT + i] = np.sqrt(u * u + v * v)
        o = _azimut(-u, -v)
        B[ORI + i] = o
        B[FRAC + i] = o * pas
    i = 0
    while i < m:                                                 # points voisins, même vent : mêmes deux cartes
        d, debut = int(B[FRAC + i]), i
        while i < m and int(B[FRAC + i]) == d:
            B[FRAC + i] -= F(d)
            i += 1
        a, b = d % n_dir, (d + 1) % n_dir
        _melanger(B, REL, l.relief, a, b, debut, i, b0)
        _melanger(B, DEV, l.deviation, a, b, debut, i, b0)
        if feuilles < F(1):
            _melanger(B, CHIV, l.hiver, a, b, debut, i, b0)
            _melanger(B, PHIV, l.pente_hiver, a, b, debut, i, b0)
        if feuilles > F(0):
            _melanger(B, CETE, l.ete, a, b, debut, i, b0)
            _melanger(B, PETE, l.pente_ete, a, b, debut, i, b0)
    # relief x couvert, puis le vent poussé par la pente : somme des carrés, comme forcages.facteur_pente.
    if feuilles <= F(0):
        for i in range(m):
            x = B[REL + i] * B[CHIV + i]
            B[SITE + i] = B[VIT + i] * np.sqrt(x * x + B[PHIV + i] * B[PHIV + i])
    elif feuilles >= F(1):
        for i in range(m):
            x = B[REL + i] * B[CETE + i]
            B[SITE + i] = B[VIT + i] * np.sqrt(x * x + B[PETE + i] * B[PETE + i])
    else:
        for i in range(m):
            B[SITE + i] = B[REL + i] * np.exp(
                (F(1) - feuilles) * np.log(_max(B[CHIV + i], F(1e-9))) + feuilles * np.log(_max(B[CETE + i], F(1e-9))))
        for i in range(m):
            u2 = (F(1) - feuilles) * B[PHIV + i] * B[PHIV + i] + feuilles * B[PETE + i] * B[PETE + i]
            B[SITE + i] = B[VIT + i] * np.sqrt(B[SITE + i] * B[SITE + i] + u2)
    for i in range(m):
        # Direction locale = origine + déviation ; sinus et cosinus par rotation du vecteur vent.
        inv = F(1) / _max(B[VIT + i], F(1e-12))
        so, co = -(B[U0 + i] + B[U1 + i]) * F(0.5) * inv, -(B[V0 + i] + B[V1 + i]) * F(0.5) * inv
        sd, cd = _sincos(B[DEV + i])
        B[SINL + i], B[COSL + i] = so * cd + co * sd, co * cd - so * sd
        x = B[ORI + i] + B[DEV + i]
        x = x + F(360) if x < F(0) else x
        B[LOC + i] = x - F(360) if x >= F(360) else x
        B[UF + i] = _max(r.u_min, B[SITE + i] * r.dessus)
    for f in range(1, 5):
        uf, azimut = _colonne(B, UF + f * P, m), F(90 * (f - 1))
        for i in range(m):
            e = abs(B[LOC + i] - azimut)
            e = F(360) - e if e > F(180) else e
            x = e * F(1 / 90)
            facteur = r.au_vent + (r.cote - r.au_vent) * x if x <= F(1) else r.cote + (r.sous_vent - r.cote) * (x - F(1))
            uf[i] = _max(r.u_min, B[SITE + i] * facteur)


@njit(**OPT)
def _soleil(B, m, b0, l, s, rang, frac, par_type):
    """Rayonnement : DIRECT (normal, sous les arbres), DIFFUS (horizontal) et SOL. Retourne False la nuit."""
    if _compter(_colonne(B, SSRD, m), F(0)) == 0:
        return False
    if s[6] > F(0):
        cos_z, i0h, haut, h0, h1 = s[7], s[8], s[0], l.horizon[rang[0], b0:b0 + m], l.horizon[rang[1], b0:b0 + m]
        for i in range(m):                                       # Erbs, voir pvlib.irradiance.erbs
            ghi = B[SSRD + i]
            kt = _min(_max(ghi / i0h, F(0)), F(1))
            df = F(0.9511) + kt * (F(-0.1604) + kt * (F(4.388) + kt * (F(-16.638) + kt * F(12.336))))
            df = F(1) - F(0.09) * kt if kt <= F(0.22) else df
            df = F(0.165) if kt > F(0.8) else df
            B[DIRECT + i] = _max(F(0), ghi - df * ghi) / cos_z
        _selon_type(B, m, TAUDIR, par_type[4])
        for i in range(m):
            dni = B[DIRECT + i]
            horizon = _max(F(0), (F(1) - frac) * h0[i] + frac * h1[i])
            tau = F(1) - B[COUV + i] * B[TAUDIR + i]
            B[DIFFUS + i] = B[SSRD + i] - dni * s[1]
            B[DIRECT + i] = dni * tau if haut > horizon else F(0)
    else:
        for i in range(m):
            B[DIRECT + i], B[DIFFUS + i] = F(0), B[SSRD + i]
    for i in range(m):
        d = B[DIFFUS + i] * (F(1) - B[COUV + i] * B[TAUDIF + i]) * B[SVF + i]
        B[DIFFUS + i] = d
        B[SOL + i] = B[DIRECT + i] * s[1] + d
    return True


@njit(**OPT)
def _selon_type(B, m, sortie, table):
    a, b, c, d = table[0], table[1], table[2], table[3]
    y = _colonne(B, sortie, m)
    for i in range(m):
        t = B[TYPE + i]
        x = a if t < F(0.5) else b
        x = c if t > F(1.5) else x
        y[i] = d if t > F(2.5) else x


@njit(**OPT)
def _pluie(B, m, r):
    """Pluie sur chaque face (PF, mm/h) après le feuillage. Retourne False s'il n'en tombe pas au sol."""
    if _compter(_colonne(B, PLUIE, m), F(0)) + _compter(_colonne(B, RESERV, m), F(0)) == 0:
        return False
    for i in range(m):
        t = B[TM + i]
        es, ea, tk = _es(t), (B[E0 + i] + B[E1 + i]) * F(0.5), t + F(ZERO_K)
        x, y = (B[X0 + i] + B[X1 + i]) * F(0.5), (B[Y0 + i] + B[Y1 + i]) * F(0.5)
        pente = F(4098) * es / ((t + F(237.3)) * (t + F(237.3)))
        net = F(0.8) * B[SSRD + i] + B[STRD + i] - F(SIGMA) * tk * tk * tk * tk
        aero = F(2.6 / 24) * (F(1) + F(0.54 * 0.748) * np.sqrt(x * x + y * y)) * (es - ea)
        evap = _max(F(0), (pente * net * F(3600 / 2.45e6) + F(0.066) * aero) / (pente + F(0.066)))
        total = B[RESERV + i] + B[PLUIE + i]
        trop = _max(F(0), total - B[COUV + i] * B[CAPA + i])
        B[TROP + i] = trop
        B[RESERV + i] = _max(F(0), total - trop - evap)
    if _compter(_colonne(B, TROP, m), F(0)) == 0:
        return False
    for i in range(m):
        B[LIBRE + i] = np.exp(r.exposant * np.log(_max(B[PLUIE + i], F(0.01))))
    for i in range(m):
        part = B[COUV + i] * B[PART + i]
        derive = (F(1) - part) * r.battante * B[LIBRE + i] + part * r.egouttage
        poussee, n, e = r.capture * derive * B[SITE + i], B[COSL + i], B[SINL + i]
        trop = B[TROP + i]
        B[PF + i] = trop
        B[PF + P + i] = (poussee * _max(F(0), n) + r.ruissellement) * trop
        B[PF + 2 * P + i] = (poussee * _max(F(0), e) + r.ruissellement) * trop
        B[PF + 3 * P + i] = (poussee * _max(F(0), -n) + r.ruissellement) * trop
        B[PF + 4 * P + i] = (poussee * _max(F(0), -e) + r.ruissellement) * trop
    return True


@njit(**OPT)
def _copier(B, m, vers, de):
    x, y = _colonne(B, vers, m), _colonne(B, de, m)
    for i in range(m):
        x[i] = y[i]


@njit(**OPT)
def _face(B, m, f, n_dep, n_pas, jour, pleut, cosi, r, p):
    """Une heure de rocher.pas pour une face, tous départs."""
    dt = F(3600) / F(n_pas)
    un_alb = F(1) - p.albedo
    a1, a2 = p.C1 / dt, p.C2 / dt
    c2 = a2 + p.K
    kk, ka2, inv_c2, inv_dt = p.K * p.K, p.K * a2, F(1) / c2, F(1) / dt
    vue = F(1) if f == 0 else F(0.5)
    u, pl = _colonne(B, UF + f * P, m), _colonne(B, PF + f * P, m)
    for i in range(m):
        v = vue * B[VUE + i]
        B[RAD + i] = p.eps * (v * B[STRD + i] + (F(1) - v) * B[CORPS + i])
        h = p.h0 + p.h1 * u[i]
        B[H + i], B[G + i] = h, h / p.rho_cp
    if jour and f == 0:
        for i in range(m):
            B[RAD + i] += un_alb * B[SOL + i]
    elif jour:
        for i in range(m):
            B[RAD + i] += un_alb * (B[DIRECT + i] * cosi + F(0.5) * B[DIFFUS + i] + F(0.5) * r.albedo_sol * B[SOL + i])
    if pleut:
        for i in range(m):
            B[EAU + i] = pl[i] * dt * F(1 / 3600)
    else:
        for i in range(m):
            B[EAU + i] = F(0)
    for d in range(n_dep):
        e = ETAT + (15 * d + f) * P
        _copier(B, m, TS, e)
        _copier(B, m, TD, e + 5 * P)
        _copier(B, m, W, e + 10 * P)
        for k in range(n_pas):
            ta, ra = _colonne(B, TA + k * P, m), _colonne(B, TA + (n_pas + k) * P, m)
            for i in range(m):
                ts, td, tk = B[TS + i], B[TD + i], B[TS + i] + F(ZERO_K)
                w = B[W + i] + B[EAU + i]
                rho = F(1000 / RV) * _es(ts) / tk
                evap = _min(B[G + i] * (rho - ra[i]) * dt, w)        # jamais plus que l'eau disponible
                B[W + i] = _min(w - evap, p.Wmax)
                q = p.eps * F(SIGMA) * tk * tk * tk
                lin = F(4) * q
                b1 = (a1 * ts + B[RAD + i] - q * tk + lin * ts + B[H + i] * ta[i] - p.L * evap * inv_dt)
                c1 = a1 + lin + B[H + i] + p.K
                ts = (b1 * c2 + ka2 * td) / (c1 * c2 - kk)
                B[TS + i] = ts
                B[TD + i] = (a2 * td + p.K * ts) * inv_c2
        _copier(B, m, e, TS)
        _copier(B, m, e + 5 * P, TD)
        _copier(B, m, e + 10 * P, W)


@njit(**OPT)
def _octets(B, m, de, echelle, sortie):
    x = _colonne(B, de, m)
    for i in range(m):
        sortie[i] = np.uint8(_min(x[i] * echelle + F(0.5), F(255)))


@njit(**OPT)
def _noter(B, m, b0, j, n_dep, ea, s, r, out):
    """Scores et motifs, comme rocher.noter ; ea : colonne de la vapeur de l'air (kPa)."""
    for i in range(m):                                           # point de rosée
        x = np.log(_max(B[ea + i], F(1e-3)) * F(1 / 0.6108))
        B[ROSEE + i] = F(237.3) * x / (F(17.27) - x)
    inv_film, inv_marge = F(1) / s.film_mm, F(1) / s.marge_rosee
    for f in range(5):
        for i in range(m):
            B[AMIN + i], B[CMIN + i], B[BAS + i], B[HAUT + i], B[GEL + i] = F(1), F(1), F(1), F(0), F(0)
        for d in range(n_dep):
            ts, w = ETAT + (15 * d + f) * P, ETAT + (15 * d + 10 + f) * P
            _copier(B, m, TS, ts)
            _copier(B, m, W, w)
            for i in range(m):
                a = _min(F(1), _max(F(0), F(1) - B[W + i] * inv_film))
                c = _min(F(1), _max(F(0), (B[TS + i] - B[ROSEE + i]) * inv_marge))
                B[AMIN + i], B[CMIN + i] = _min(B[AMIN + i], a), _min(B[CMIN + i], c)
                B[BAS + i], B[HAUT + i] = _min(B[BAS + i], a * c), _max(B[HAUT + i], a * c)
                gel = F(rocher.VERGLAS) if B[TS + i] < F(0) else F(0)
                B[GEL + i] = _max(B[GEL + i], gel if B[W + i] > F(0) else F(0))
        for i in range(m):
            B[GEL + i] = (B[GEL + i] + (F(rocher.MOUILLE) if B[AMIN + i] < F(0.5) else F(0))
                          + (F(rocher.CONDENSATION) if B[CMIN + i] * s.marge_rosee < s.rosee_motif else F(0))
                          + (F(rocher.INCERTAIN) if B[HAUT + i] - B[BAS + i] > r.seuil_incertain else F(0)))
        _octets(B, m, BAS, F(200), out.score_min[j, f, b0:b0 + m])
        _octets(B, m, HAUT, F(200), out.score_max[j, f, b0:b0 + m])
        _octets(B, m, GEL, F(1), out.motifs[j, f, b0:b0 + m])
        _octets(B, m, UF + f * P, F(20), out.vent[j, f, b0:b0 + m])
    _octets(B, m, SCORE0, F(200), out.score_v0[j, b0:b0 + m])


@njit(**OPT)
def _score_v0(B, m):
    for i in range(m):
        B[SCORE0 + i] = _min(F(1), _max(F(0), F(1) - B[FILM + i] * F(1 / 0.05)))


@njit(**OPT)
def _rejoints(B, m):
    """Les deux départs sont-ils confondus partout dans le paquet ?"""
    ecarts = 0
    for c in range(15):
        a, b, seuil = _colonne(B, ETAT + c * P, m), _colonne(B, ETAT + (15 + c) * P, m), F(FUSION_T) if c < 10 else F(FUSION_W)
        for i in range(m):
            ecarts += abs(a[i] - b[i]) > seuil
    return ecarts == 0


@njit(**OPT)
def _etat(B, m, b0, roche, reservoir, film, n_dep, lire):
    """Échange l'état du paquet avec les tableaux de la zone. n_dep = 1 : le même état pour les deux départs."""
    for d in range(2):
        for v in range(3):
            for f in range(5):
                t, c = roche[d, v, f, b0:b0 + m], ETAT + (15 * (d if n_dep == 2 or lire else 0) + 5 * v + f) * P
                if lire:
                    _colonne(B, c, m)[:] = t
                else:
                    t[:] = _colonne(B, c, m)
    for i in range(m):
        if lire:
            B[RESERV + i], B[FILM + i] = reservoir[b0 + i], film[b0 + i]
        else:
            reservoir[b0 + i], film[b0 + i] = B[RESERV + i], B[FILM + i]


@njit(**OPT)
def _paquet(b0, m, champs, alt, n_lon, maille, poids, l, hs, k0, ks, depart, etats, rang_etat, out, n_pas, r, p, s):
    B = np.zeros(TA + 2 * n_pas * P, np.float32)
    mailles, debut, fin, n_mailles = np.empty(P, np.int64), np.empty(P, np.int64), np.empty(P, np.int64), 0
    for i in range(m):
        if i == 0 or maille[b0 + i] != mailles[n_mailles - 1]:
            mailles[n_mailles], debut[n_mailles] = maille[b0 + i], i
            n_mailles += 1
        fin[n_mailles - 1] = i + 1
    for i in range(m):
        j, k = maille[b0 + i], b0 + i
        B[P00 + i], B[P01 + i], B[P10 + i], B[P11 + i] = poids[0, k], poids[1, k], poids[2, k], poids[3, k]
        sol = (alt[j] * B[P00 + i] + alt[j + 1] * B[P01 + i] + alt[j + n_lon] * B[P10 + i]
               + alt[j + n_lon + 1] * B[P11 + i])
        B[DALT + i] = r.gradient * (l.altitude[k] - sol)
        B[COUV + i], B[SVF + i], B[CMOY + i], B[TYPE + i] = l.couvert[k], l.svf[k], l.couvert_moyen[k], l.type[k]
        B[VUE + i] = l.svf[k] * (F(1) - l.couvert[k])
    _etat(B, m, b0, depart[0], depart[1], depart[2], 2, True)
    n_dep, feuilles = 2, F(-1)
    for k in range(k0, champs.shape[1]):
        if hs.feuillage[k] != feuilles:                          # constant de décembre à mars et de mai à octobre
            feuilles = hs.feuillage[k]
            for j, c in enumerate((FFORET, TAUDIF, CAPA, PART)):
                _selon_type(B, m, c, hs.par_type[k, j])
            for i in range(m):
                B[FFORET + i] *= B[CMOY + i]
        if k > k0:
            for j in range(6):
                _copier(B, m, T0 + j * P, T1 + j * P)
        _interpoler(B, m, champs[:, k], (0, 9), debut, fin, mailles, n_mailles, n_lon)
        _air(B, m, r)
        if k == k0:
            _score_v0(B, m)                                      # le film de départ ; écrit avec l'heure suivante
            continue

        for i in range(m):
            B[TM + i] = (B[T0 + i] + B[T1 + i]) * F(0.5)
            B[FILM + i] = _min(_max(B[FILM + i] + B[CORPS + i], F(0)), F(0.1))
        _vent(B, m, b0, l, feuilles, r)
        jour = _soleil(B, m, b0, l, hs.soleil[k], hs.rang[k], hs.frac[k], hs.par_type[k])
        pleut = _pluie(B, m, r)
        if k == k0 + 1 and k0 >= ks:                             # première heure : vent de l'heure suivante
            _noter(B, m, b0, k0 - ks, n_dep, E0, s, r, out)
        for i in range(m):
            tk = B[TM + i] + F(ZERO_K)
            B[CORPS + i] = F(SIGMA) * tk * tk * tk * tk
        for j in range(n_pas):
            x, ta, ra = F((j + 0.5) / n_pas), _colonne(B, TA + j * P, m), _colonne(B, TA + (n_pas + j) * P, m)
            for i in range(m):
                t = B[T0 + i] + x * (B[T1 + i] - B[T0 + i])
                ta[i] = t
                ra[i] = F(1000 / RV) * (B[E0 + i] + x * (B[E1 + i] - B[E0 + i])) / (t + F(ZERO_K))
        if n_dep == 2 and (k - k0) % 24 == 1 and _rejoints(B, m):
            n_dep = 1                                            # on garde le départ saturé, le plus pessimiste
            for c in range(15):
                _copier(B, m, ETAT + c * P, ETAT + (15 + c) * P)
        for f in range(5):
            _face(B, m, f, n_dep, n_pas, jour, pleut, hs.soleil[k, 1 + f], r, p)
        if k >= ks:
            _score_v0(B, m)
            _noter(B, m, b0, k - ks, n_dep, E1, s, r, out)
        if rang_etat[k] >= 0:
            j = rang_etat[k]
            _etat(B, m, b0, etats[0][j], etats[1][j], etats[2][j], n_dep, False)


@njit(parallel=True, cache=True)
def _zone(b, fin, champs, alt, n_lon, maille, poids, l, hs, k0, ks, depart, etats, rang_etat, out, n_pas, r, p, s):
    for q in prange((fin - b + P - 1) // P):
        b0 = b + q * P
        _paquet(b0, min(P, fin - b0), champs, alt, n_lon, maille, poids, l, hs, k0, ks, depart, etats, rang_etat, out, n_pas, r, p, s)
