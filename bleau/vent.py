"""Facteurs du vent local, par direction : relief (accélération, abri, déviation), couvert (arbres, lisières), pente.

Le vent sur un bloc = vent AROME à 100 m x racine((relief x couvert)² + pente²) x face.
`pente` est le vent que la pression de la colline pousse entre les arbres, sur la pente au vent.
Tout est calculé une fois, à 10 m, à partir de `sources_vent.npz` (écrit par terrain.construire),
puis moyenné sur la grille de sortie. Les réglages se changent donc sans retélécharger le terrain.

Directions en degrés, 0 = nord, sens horaire : celle d'où VIENT le vent.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math

import numpy as np
from numba import njit, prange
from scipy import fft
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

log = logging.getLogger("bleau")
COUCHES = ("f_relief", "deviation", "couvert_hiver", "couvert_ete", "pente_hiver", "pente_ete")
SOURCES = "sources_vent.npz"


def cle(cfg) -> str:
    """Empreinte des réglages dont dépendent les couches ; les autres s'appliquent à la volée."""
    v = cfg["vent"]
    return hashlib.sha1(json.dumps([v["directions"], v["relief"], v["couvert"]],
                                   sort_keys=True).encode()).hexdigest()[:12]


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# --- Relief -------------------------------------------------------------------

def _prolonger(z, marge):
    """Altitude sans sa tendance (plan), prolongée par symétrie et amenée doucement à zéro."""
    ny, nx = z.shape
    y, x = np.linspace(-1, 1, ny), np.linspace(-1, 1, nx)
    # Moindres carrés sur une grille régulière centrée : les trois termes sont orthogonaux.
    plan = (z.mean() + x[None] * (z.mean(0) @ x) / (x @ x) + y[:, None] * (z.mean(1) @ y) / (y @ y))
    m = min(marge, ny - 1, nx - 1)
    p = np.pad(z - plan, m, mode="reflect")
    r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
    for axe in (0, 1):
        t = np.ones(p.shape[axe])
        t[:m], t[-m:] = r, r[::-1]
        p *= t[:, None] if axe == 0 else t[None]
    return p, m


def perturbation(z, res, amplitude, marge_m=1000.0, attenuation=0.0):
    """Théorie linéaire des collines basses : fonction azimut -> (s, t).

    s : gain relatif dans le sens du vent ; t : composante vers la gauche du vent. Les deux viennent du
    même champ, A FFT⁻¹[FFT(z) (k·u) k / |k|], projeté sur le vent et sur sa normale.
    attenuation (m) : hauteur de calcul ; les petites formes, d'échelle inférieure, s'effacent en exp(-hauteur |k|).
    """
    p, m = _prolonger(np.asarray(z, "float64"), round(marge_m / res))
    forme = [fft.next_fast_len(n, real=True) for n in p.shape]
    ky = -2 * np.pi * fft.fftfreq(forme[0], res)[:, None]            # lignes vers le sud, y vers le nord
    kx = 2 * np.pi * fft.rfftfreq(forme[1], res)[None]
    k = np.hypot(kx, ky)
    k[0, 0] = 1
    zc = fft.rfft2(p, forme, workers=-1) * (amplitude / k * np.exp(-attenuation * k))
    zc[0, 0] = 0
    coupe = slice(m, m + z.shape[0]), slice(m, m + z.shape[1])
    xx, xy, yy = (fft.irfft2(zc * f, forme, workers=-1)[coupe].astype("float32")
                  for f in (kx * kx, kx * ky, ky * ky))

    def champ(azimut):
        ux, uy = _sens(azimut)
        return (ux * ux * xx + 2 * ux * uy * xy + uy * uy * yy,
                ux * uy * (yy - xx) + (ux * ux - uy * uy) * xy)
    return champ


def _sens(azimut):
    """Vecteur unitaire (est, nord) vers où va un vent qui vient de `azimut`."""
    a = np.radians(azimut)
    return -float(np.sin(a)), -float(np.cos(a))


@njit(parallel=True, cache=True)
def _sx(z, foret, res, i0, j0, fi, fj, ny, nx, azimut, dmin, dmax):
    """(angle max vers le vent en degrés, couvert moyen jusqu'à la crête) sur une fenêtre de z.

    (i0, j0) : premier point de la fenêtre dans z ; (fi, fj) : le même point dans `foret`.
    """
    sx, couv = np.zeros((ny, nx), np.float32), np.zeros((ny, nx), np.float32)
    a = np.radians(azimut)
    pas = int(np.floor((dmax - dmin) / res + 1e-6)) + 1
    di, dj = np.zeros(pas), np.zeros(pas)
    for k in range(pas):
        d = (dmin + k * res) / res
        di[k], dj[k] = -np.cos(a) * d, np.sin(a) * d
    for i in prange(ny):
        for j in range(nx):
            ici, tmax, somme, au_max = z[i0 + i, j0 + j], -1e9, 0.0, 0.0
            for k in range(pas):
                y, x = i0 + i + di[k], j0 + j + dj[k]
                l, c = int(np.floor(y)), int(np.floor(x))
                if l < 0 or c < 0 or l + 1 >= z.shape[0] or c + 1 >= z.shape[1]:
                    break
                fy, fx = y - l, x - c
                h = ((1 - fy) * ((1 - fx) * z[l, c] + fx * z[l, c + 1])
                     + fy * ((1 - fx) * z[l + 1, c] + fx * z[l + 1, c + 1]))
                m = min(max(int(np.floor(fi + i + di[k] + 0.5)), 0), foret.shape[0] - 1)
                n = min(max(int(np.floor(fj + j + dj[k] + 0.5)), 0), foret.shape[1] - 1)
                somme += foret[m, n]
                t = (h - ici) / (dmin + k * res)
                if t > tmax:
                    tmax, au_max = t, somme / (k + 1)
            if tmax > -1e9:
                sx[i, j], couv[i, j] = np.degrees(np.arctan(tmax)), au_max
    return sx, couv


def facteur_relief(s, t, sx, couvert, p):
    """(facteur, déviation en degrés d'azimut, part d'abri de 0 à 1) à partir du champ linéaire et de l'abri."""
    lin = np.clip(1 + s, p["lin_min"], p["lin_max"])
    debut = p["debut_ouvert"] + couvert * (p["debut_foret"] - p["debut_ouvert"])
    plein = p["plein_ouvert"] + couvert * (p["plein_foret"] - p["plein_ouvert"])
    w = smoothstep(sx, debut, plein)
    # Vers la gauche = azimut qui diminue. Sous un décrochage, la théorie ne dit rien de la direction.
    dev = -np.degrees(np.arctan2(t, lin)) * (1 - w)
    return (1 - w) * lin + w * p["abri"], np.clip(dev, -p["deviation_max"], p["deviation_max"]), w


# --- Couvert ------------------------------------------------------------------

def canopy_ratio(z, h, pai, cd=0.2, peak=0.7, s_up=0.15, s_lo=0.25, trunk=0.05, z0g=0.0025, k=0.4):
    """u(z)/u(h) sous couvert (Massman et al. 2017)."""
    x = np.linspace(0, 1, 2001)
    f = np.exp(-((x - peak) / np.where(x >= peak, s_up, s_lo)) ** 2)
    cum = lambda y: np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))])
    f = (1 - trunk) * f / cum(f)[-1] + trunk
    c = cum(f)
    c /= c[-1]
    zeta = cd * pai
    us = 0.38 - (0.38 + k / np.log(z0g)) * np.exp(-15 * zeta)
    n = zeta / (2 * us ** 2)
    wall = np.log(z / h / z0g) / np.log(1 / z0g)
    return wall * np.cosh(n * np.interp(z / h, x, c)) / np.cosh(n)


def rapport_ouvert(p) -> float:
    return math.log(p["hauteur"] / p["z0_sol"]) / math.log(p["reference"] / p["z0_sol"])


def rapport_foret(h, pai, p):
    """Vent à 1,5 m / vent à 100 m sous un couvert homogène : du sommet des arbres à 100 m, puis dessous."""
    d, z0 = 0.7 * h, 0.1 * h
    return canopy_ratio(p["hauteur"], h, pai, cd=p["cd"]) * math.log((h - d) / z0) / math.log((p["reference"] - d) / z0)


def table_foret(p):
    hs, pais = np.arange(p["hauteur_min"], 61.0), np.arange(0, p["pai_max"] + 0.05, 0.1)
    return hs, pais, np.array([[rapport_foret(h, q, p) for q in pais] for h in hs])


def pai_ete(fc, p):
    return np.minimum(-np.log(np.maximum(1 - fc, 1e-9)) / p["extinction"], p["pai_max"])


def part_hiver(types, p):
    """Part du PAI d'été qui reste sans feuilles ; mixte = moyenne ; ouvert = comme mixte."""
    from . import terrain
    r = np.full(np.shape(types), (1 + p["hiver_feuillu"]) / 2, "float32")
    r[types == terrain.RESINEUX] = 1
    r[types == terrain.FEUILLU] = p["hiver_feuillu"]
    return r


def equilibre(h, fc, pai, table, p):
    """R_eq : rapport du vent loin de toute lisière."""
    hs, pais, t = table
    pos = [np.clip((h - hs[0]) / (hs[1] - hs[0]), 0, len(hs) - 1), pai / (pais[1] - pais[0])]
    foret = map_coordinates(t, pos, order=1, mode="nearest", output="float32")
    w = np.where(h < p["hauteur_min"], 0, smoothstep(fc, p["fc_debut"], p["fc_plein"]))
    return np.maximum((1 - w) * rapport_ouvert(p) + w * foret, p["plancher"]).astype("float32"), w


@njit(parallel=True, cache=True)
def _lisieres(req, lam, h, ux, uy, dx, i0, j0, ny, nx):
    """Relaxation de req dans le sens du vent (ux est, uy nord). lam > 0 : forêt ; 0 : terrain ouvert.

    La grille est tournée dans l'axe du vent, filtrée ligne par ligne, puis tournée en sens inverse sur
    la fenêtre (i0, j0, ny, nx). Chaque ligne commence au bord avec req.
    """
    H, L = req.shape
    n = int(np.ceil(np.hypot(H, L))) + 4
    c, cy, cx = n / 2, (H - 1) / 2, (L - 1) / 2
    rot = np.full((n, n), np.nan, np.float32)
    for l in prange(n):
        r, amont, dedans = 0.0, 0.0, False
        for i in range(n):
            x = cx + (i - c) * ux - (l - c) * uy
            y = cy - (i - c) * uy - (l - c) * ux
            if x < 0 or y < 0 or x > L - 1 or y > H - 1:
                continue
            # Cellule la plus proche pour les trois champs : un mélange de part et d'autre d'une lisière
            # donnerait un rapport de forêt à une cellule ouverte.
            a, b = int(y + 0.5), int(x + 0.5)
            q = req[a, b]
            foret = lam[a, b] > 0
            if foret:
                amont = h[a, b]
            longueur = lam[a, b] if foret else 4 * amont
            if not dedans or longueur <= 0:
                r = q
            else:
                r = q + (r - q) * np.exp(-dx / longueur)
            dedans = True
            rot[l, i] = r
    res = np.empty((ny, nx), np.float32)
    for i in prange(ny):
        for j in range(nx):
            ex, no = j0 + j - cx, cy - (i0 + i)
            x, y = ex * ux + no * uy + c, no * ux - ex * uy + c
            a, b = int(y), int(x)
            fy, fx = y - a, x - b
            # Au bord exact de la grille, un des quatre voisins peut manquer.
            s = p = 0.0
            for da in range(2):
                for db in range(2):
                    v = rot[a + da, b + db]
                    if not np.isnan(v):
                        q = (fy if da else 1 - fy) * (fx if db else 1 - fx)
                        s += q * v
                        p += q
            res[i, j] = s / p if p > 1e-6 else req[i0 + i, j0 + j]
    return res


# --- Pente sous les arbres ----------------------------------------------------

def pousse(s, lc, foret, res, sens, fenetre):
    """(Vent poussé entre les arbres / vent à 100 m)², avant tout plafond.

    La colline crée une pression -V² s, avec s le gain théorique sans amplification. Sous les arbres, son
    gradient est équilibré par le frein du feuillage et l'inertie (Finnigan et Belcher 2004, Poggi et al. 2008) :
    d(u²)/dx + 2 u² / Lc = 2 ds/dx, soit une relaxation de u² vers Lc ds/dx sur la longueur Lc / 2.
    Négatif (pente sous le vent) : ramené à zéro, comme le terrain ouvert, où ce frein n'existe pas.
    """
    ux, uy = sens
    vers_sud, vers_est = np.gradient(s, res)
    cible = np.where(foret, lc * (ux * vers_est - uy * vers_sud), 0).astype("float32")
    lam = np.where(foret, lc / 2, 0).astype("float32")
    return np.maximum(_lisieres(cible, lam, np.zeros_like(lam), ux, uy, res, *fenetre), 0)


# --- Chaîne -------------------------------------------------------------------

def _vers_sortie(a, res, sortie):
    """Moyenne exacte par surface d'une grille de pas `res` vers une grille de pas `sortie`."""
    g = math.gcd(round(res), round(sortie))
    p, q = round(res) // g, round(sortie) // g
    a = np.repeat(np.repeat(a, p, 0), p, 1)
    return a.reshape(a.shape[0] // q, q, a.shape[1] // q, q).mean((1, 3), dtype="float64").astype("float32")


def facteurs(src, cfg, sortie):
    """{couche: (directions, ny, nx)} sur l'emprise, à la résolution `sortie`.

    src : res, z (sol nu, marge_z), h, fc, fc_pixel, type (marge_couvert), marges en mètres.
    """
    p, c = cfg["vent"]["relief"], cfg["vent"]["couvert"]
    n_dir, res = cfg["vent"]["directions"], float(src["res"])
    mz, mc = round(float(src["marge_z"]) / res), round(float(src["marge_couvert"]) / res)
    z = gaussian_filter(np.asarray(src["z"], "float32"), p["lissage"] / res, mode="nearest")
    ny, nx = z.shape[0] - 2 * mz, z.shape[1] - 2 * mz
    fen = slice(mz, mz + ny), slice(mz, mz + nx)

    # Hauteur d'arbres non publiée : valeur connue la plus proche (ces pixels ne sont pas calculés ensuite).
    h, fc, pix, typ = (np.asarray(src[n]) for n in ("h", "fc", "fc_pixel", "type"))
    trou = np.isnan(fc) | np.isnan(pix)
    if trou.all():
        raise ValueError("Hauteur des arbres absente sur toute la zone")
    if trou.any():
        i, j = distance_transform_edt(trou, return_distances=False, return_indices=True)
        h, fc, pix = h[i, j], fc[i, j], pix[i, j]
    table, ete = table_foret(c), pai_ete(fc, c)
    saisons = {}
    for nom, pai in (("couvert_ete", ete), ("couvert_hiver", ete * part_hiver(typ, c))):
        req, w = equilibre(h, fc, pai, table, c)
        lc = np.clip(h / (c["cd"] * np.maximum(pai, 1e-3)), c["lc_min"], c["lc_max"])
        saisons[nom] = req, np.where(w >= 0.5, 2 * lc, 0).astype("float32"), lc, w >= 0.5
    h = h.astype("float32")

    champ, garde = perturbation(z, res, p["amplitude"]), {}
    pression = perturbation(z, res, p["pression"], attenuation=p["attenuation_pression"])
    large = slice(mz - mc, mz + ny + mc), slice(mz - mc, mz + nx + mc)          # même étendue que le couvert
    ouvert = rapport_ouvert(c)
    demi = p["secteur"] / 2
    r = {n: np.empty((n_dir, round(ny * res / sortie), round(nx * res / sortie)), "float32") for n in COUCHES}

    def abri(az):
        az = round(az % 360, 3)
        if az not in garde:
            if len(garde) >= 6:
                garde.pop(next(iter(garde)))
            garde[az] = _sx(z, pix.astype("float32"), res, mz, mz, mc, mc, ny, nx, az, p["sx_min"], p["sx_max"])
        return garde[az]

    for d in range(n_dir):
        az = 360 * d / n_dir
        rayons = [abri(az + k * demi) for k in (-2, -1, 0, 1, 2)]
        sx, couv = (sum(x[k] for x in rayons) / 5 for k in (0, 1))
        s, t = (a[fen] for a in champ(az))
        f, dev, w = facteur_relief(s, t, sx, couv, p)
        plafond, sp = ouvert * np.clip(1 + s, p["lin_min"], p["lin_max"]), pression(az)[0][large]
        r["f_relief"][d], r["deviation"][d] = _vers_sortie(f, res, sortie), _vers_sortie(dev, res, sortie)
        for nom, (req, lam, lc, foret) in saisons.items():
            couvert = _lisieres(req, lam, h, *_sens(az), res, mc, mc, ny, nx)
            r[nom][d] = _vers_sortie(couvert, res, sortie)
            # Avec cette part, le vent sous les arbres ne dépasse pas celui du terrain ouvert au même endroit.
            u2 = np.minimum(pousse(sp, lc, foret, res, _sens(az), (mc, mc, ny, nx)),
                            np.maximum(plafond ** 2 - (f * couvert) ** 2, 0))
            r[nom.replace("couvert", "pente")][d] = _vers_sortie((1 - w) * np.sqrt(u2), res, sortie)
        log.info("Vent : direction %d/%d", d + 1, n_dir)
    return r


def construire(cfg, zone):
    """Recalcule les couches de vent à partir des sources déjà téléchargées."""
    from . import terrain
    dossier = cfg["chemins"]["donnees"] / "terrain" / zone
    f = dossier / SOURCES
    if not f.exists():
        raise terrain.ErreurTerrain(f"Sources du vent absentes : {f}. Lancez `python -m bleau.cli terrain`")
    with np.load(f) as src:
        src = {n: src[n] for n in src.files}
    sortie = cfg["terrain"]["resolution"]
    for nom, a in facteurs(src, cfg, sortie).items():
        terrain.ecrire_tif(dossier / f"{nom}.tif", a, tuple(src["emprise"]), cfg, sortie, cle(cfg))
    return dossier
