"""Modèle d'eau et de température d'une face de rocher (compilé par numba).

États par face : Ts (surface, °C), Td (profondeur, °C), W (film, mm), M (eau interne, mm).
1 mm d'eau = 1 kg/m².
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from .physique import SIGMA, ZERO_K

RV = 461.5


class Rocher(NamedTuple):
    Wmax: float
    Mmax: float
    k_inf: float
    D: float
    profondeur: float
    albedo: float
    eps: float
    C1: float
    C2: float
    K: float
    L: float
    h0: float
    h1: float
    rho_cp: float


class Score(NamedTuple):
    film_mm: float
    front_m: float
    marge_rosee: float
    rosee_sec: float
    rosee_motif: float
    t_froid_nul: float
    t_froid_plein: float
    t_chaud_plein: float
    t_chaud_nul: float
    vapeur_t_peau: float
    vapeur_seuil: float
    vapeur_plage: float


def _depuis(classe, bloc, **change):
    return classe(**{k: float(change.get(k, bloc[k])) for k in classe._fields})


def parametres(cfg, **change) -> Rocher:
    return _depuis(Rocher, cfg["rocher"], **change)


def parametres_score(cfg) -> Score:
    return _depuis(Score, cfg["score"])


@njit(cache=True)
def es_pa(t):
    return 610.8 * np.exp(17.27 * t / (t + 237.3))


@njit(cache=True)
def pas(Ts, Td, W, M, sw, lw, t_air, ea_pa, u, pluie, dt, p):
    """Avance d'un pas dt (s). pluie en mm/h, flux en W/m², ea en Pa.

    Retourne Ts, Td, W, M, E (kg/m²/s, négatif = condensation), ruissellement (mm).
    """
    entree = pluie * dt / 3600
    W += entree
    inf = min(W, p.k_inf * dt / 3600, p.Mmax - M)
    W -= inf
    M += inf

    h = p.h0 + p.h1 * u
    g = h / p.rho_cp
    dr = es_pa(Ts) / (RV * (Ts + ZERO_K)) - ea_pa / (RV * (t_air + ZERO_K))
    if W > 0 or dr < 0:
        E = g * dr
    else:
        E = dr / (1 / g + p.profondeur * (1 - M / p.Mmax) / p.D)
    E = min(E, (W + M) / dt)                    # jamais plus que l'eau disponible
    x = E * dt
    if x <= W:
        W -= x                                  # x < 0 : la condensation alimente le film
    else:
        M = max(0.0, M - (x - W))
        W = 0.0
    ruis = max(0.0, W - p.Wmax)
    W = min(W, p.Wmax)

    # Ts et Td implicites ; infrarouge linéarisé autour de Ts.
    tk = Ts + ZERO_K
    lin = 4 * p.eps * SIGMA * tk**3
    a1, a2 = p.C1 / dt, p.C2 / dt
    b1 = a1 * Ts + (1 - p.albedo) * sw + p.eps * (lw - SIGMA * tk**4) + lin * Ts + h * t_air - p.L * E
    c1, c2 = a1 + lin + h + p.K, a2 + p.K
    ts = (b1 * c2 + p.K * a2 * Td) / (c1 * c2 - p.K * p.K)
    td = (a2 * Td + p.K * ts) / c2
    return ts, td, W, M, E, ruis


@njit(cache=True)
def composantes(Ts, W, M, ea_pa, p, s):
    """sec_film, sec_interne, sec_cond, f_T, f_e."""
    borne = lambda x: min(1.0, max(0.0, x))
    d = p.profondeur * (1 - M / p.Mmax)
    x = np.log(max(ea_pa, 1.0) / 610.8)
    rosee = 237.3 * x / (17.27 - x)
    f_t = min(borne((Ts - s.t_froid_nul) / (s.t_froid_plein - s.t_froid_nul)),
              borne((s.t_chaud_nul - Ts) / (s.t_chaud_nul - s.t_chaud_plein)))
    f_e = borne(((es_pa(s.vapeur_t_peau) - ea_pa) / 1000 - s.vapeur_seuil) / s.vapeur_plage)
    return borne(1 - W / s.film_mm), borne(d / s.front_m), borne((Ts - rosee) / s.marge_rosee), f_t, f_e


@njit(cache=True)
def est_sec(a, b, c, s, seuil):
    """Face sèche ; c est la composante sec_cond, ramenée à un écart au point de rosée."""
    return min(a, b) > seuil and c * s.marge_rosee > s.rosee_sec


@njit(cache=True)
def score_v1(Ts, W, M, ea_pa, p, s):
    a, b, c, f_t, f_e = composantes(Ts, W, M, ea_pa, p, s)
    return a * b * c * np.sqrt(f_t * f_e)


@njit(cache=True)
def duree_sechage(t_air, hr, sw, u, dt, p, s, seuil, lw_facteur=0.925, max_h=96.0):
    """Durée (h) pour sécher sous forçage constant, départ saturé et à la température de l'air."""
    ea = es_pa(t_air) * hr / 100
    lw = lw_facteur * SIGMA * (t_air + ZERO_K) ** 4
    Ts, Td, W, M = t_air, t_air, p.Wmax, p.Mmax
    for n in range(int(max_h * 3600 / dt)):
        Ts, Td, W, M, _, _ = pas(Ts, Td, W, M, sw, lw, t_air, ea, u, 0.0, dt, p)
        a, b, c, _, _ = composantes(Ts, W, M, ea, p, s)
        if est_sec(a, b, c, s, seuil):
            return (n + 1) * dt / 3600
    return np.nan


@njit(parallel=True, cache=True)
def avancer_heure(etat, sw, lw, ta0, ta1, ea0, ea1, u, pluie, n_pas, p):
    """Avance d'une heure, sur place. etat (4, faces, points) ; forçages (faces, points).

    Température et vapeur de l'air varient linéairement de l'heure précédente (0) à la
    suivante (1) ; les flux, le vent et la pluie sont des moyennes sur l'heure.
    """
    dt = 3600.0 / n_pas
    for i in prange(etat.shape[2]):
        for f in range(etat.shape[1]):
            Ts, Td, W, M = etat[0, f, i], etat[1, f, i], etat[2, f, i], etat[3, f, i]
            for k in range(n_pas):
                x = (k + 0.5) / n_pas
                Ts, Td, W, M, _, _ = pas(
                    Ts, Td, W, M, sw[f, i], lw[f, i], ta0[i] + x * (ta1[i] - ta0[i]),
                    ea0[i] + x * (ea1[i] - ea0[i]), u[f, i], pluie[f, i], dt, p)
            etat[0, f, i], etat[1, f, i], etat[2, f, i], etat[3, f, i] = Ts, Td, W, M


MOUILLE, CONDENSATION, INCERTAIN, VERGLAS = 1, 2, 4, 8


@njit(parallel=True, cache=True)
def noter(etat, ea_pa, p, s, seuil_incertain, smin, smax, drapeaux):
    """Scores et motifs d'une heure. etat (départs, 4, faces, points), ea (points,).

    smin, smax : score en 1/200 (uint8). Les motifs suivent le départ le plus pessimiste.
    """
    for i in prange(etat.shape[3]):
        for f in range(etat.shape[2]):
            bas, haut, d = 1.0, 0.0, 0
            for k in range(etat.shape[0]):
                Ts, W, M = etat[k, 0, f, i], etat[k, 2, f, i], etat[k, 3, f, i]
                a, b, c, f_t, f_e = composantes(Ts, W, M, ea_pa[i], p, s)
                v = a * b * c * np.sqrt(f_t * f_e)
                bas, haut = min(bas, v), max(haut, v)
                if a * b < 0.5:
                    d |= MOUILLE
                if c * s.marge_rosee < s.rosee_motif:
                    d |= CONDENSATION
                if Ts < 0 and W > 0:
                    d |= VERGLAS
            if haut - bas > seuil_incertain:
                d |= INCERTAIN
            smin[f, i], smax[f, i], drapeaux[f, i] = round(bas * 200), round(haut * 200), d
