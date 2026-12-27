"""Images PNG des cartes : couleur sur échelle absolue, motifs lisibles sans la couleur."""
from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image
from pyproj import Transformer

from . import rocher
from .forcages import FACES
from .grille import ECHELLE_SCORE, ECHELLE_VENT

# Du rouge sombre au vert clair : la clarté croît avec le score, donc l'ordre reste
# lisible pour un daltonien et en niveaux de gris.
SCORE = ["#7a0019", "#b8312f", "#de7a35", "#e3b23c", "#b4d65a", "#8df29b"]
VENT = ["#eef5fd", "#7fb3ee", "#257de0", "#0b3a75"]
VENT_MAX = 2.5       # m/s, fin d'échelle
COTES = slice(1, None)      # « meilleure » et « moyenne » ignorent le dessus : on grimpe sur les côtés
VUES = (*FACES, "meilleure", "moyenne")
COUCHES = ("score_v1", "score_v0", "vent")
_NOMS = {"meilleure": "Meilleure face (hors dessus)", "moyenne": "Moyenne des 4 côtés"}
_VUES = [{"id": v, "nom": _NOMS.get(v, v.capitalize())} for v in ("meilleure", "moyenne", *FACES)]
_SCORE = {"groupe": "Modèle", "unite": "", "dec": 2, "couleurs": SCORE, "min": 0, "max": 1}
CATALOGUE = [
    {**_SCORE, "id": "score_v1", "nom": "Score du bloc (V1)", "vues": _VUES,
     "note": "Un pixel décrit un bloc qui se trouverait là, pas un bloc réel. La couleur est celle du cas le plus pessimiste."},
    {**_SCORE, "id": "score_v0", "nom": "Score simple, sans terrain (V0)", "vues": [{"id": "unique", "nom": "–"}], "note": ""},
    {"id": "vent", "groupe": "Modèle", "nom": "Vent au niveau du bloc", "unite": "m/s", "dec": 1, "couleurs": VENT,
     "min": 0, "max": VENT_MAX, "sature_max": True, "vues": _VUES, "note": "Vent calculé sur la face, après les arbres et le relief."},
]


def _rampe(couleurs, n=256):
    c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in couleurs], float)
    x = np.linspace(0, len(c) - 1, n)
    return np.stack([np.interp(x, np.arange(len(c)), c[:, k]) for k in range(3)], 1).astype("uint8")


RAMPES = {"score": _rampe(SCORE), "vent": _rampe(VENT)}


def choisir_vue(res, couche, vue, k):
    """(valeurs 0-1 par pixel actif, motifs ou None) pour l'heure d'indice k."""
    if couche == "score_v0":
        return res["score_v0"][k] / ECHELLE_SCORE, None
    if couche == "vent":
        v = res["vent"][k] / ECHELLE_VENT / VENT_MAX
        v = v[COTES].max(0) if vue == "meilleure" else v[COTES].mean(0) if vue == "moyenne" else v[FACES.index(vue)]
        return np.clip(v, 0, 1), None
    s, m = res["score_min"][k] / ECHELLE_SCORE, res["motifs"][k]
    if vue in ("meilleure", "moyenne"):
        s, m = s[COTES], np.asarray(m)[COTES]
    if vue == "moyenne":
        motif = np.zeros(m.shape[1:], "uint8")
        for bit in (rocher.MOUILLE, rocher.CONDENSATION, rocher.INCERTAIN, rocher.VERGLAS):
            motif |= np.where(((m & bit) > 0).sum(0) >= 2, bit, 0).astype("uint8")      # la moitié des côtés
        return s.mean(0), motif
    if vue == "meilleure":
        f = s.argmax(0)[None]
        return np.take_along_axis(s, f, 0)[0], np.take_along_axis(m, f, 0)[0]
    f = FACES.index(vue)
    return s[f], m[f]


MAX_PIXELS = 12_000_000


@lru_cache(8)
def positions(emprise, crs, forme, vue, l, h):
    """Indice à plat du pixel de la grille sous chaque pixel d'écran, -1 en dehors.

    vue = (ouest, sud, est, nord) en degrés ; l'image est en projection Mercator, comme le fond.
    """
    versm = Transformer.from_crs(4326, 3857, always_xy=True)
    (x0, x1), (y0, y1) = versm.transform([vue[0], vue[2]], [vue[1], vue[3]])
    # Projection exacte sur une grille lâche, puis bilinéaire : erreur très inférieure au mètre.
    n = 33
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y1, y0, n))
    lx, ly = Transformer.from_crs(3857, crs, always_xy=True).transform(gx, gy)
    u, v = (np.arange(l) + 0.5) / l * (n - 1), (np.arange(h) + 0.5) / h * (n - 1)
    i, j = np.minimum(v.astype(int), n - 2), np.minimum(u.astype(int), n - 2)
    fv, fu = (v - i)[:, None], (u - j)[None]

    def interpoler(a):
        haut = a[i][:, j] * (1 - fu) + a[i][:, j + 1] * fu
        bas = a[i + 1][:, j] * (1 - fu) + a[i + 1][:, j + 1] * fu
        return haut * (1 - fv) + bas * fv

    res = (emprise[2] - emprise[0]) / forme[1]
    col = np.floor((interpoler(lx) - emprise[0]) / res).astype("int32")
    lig = np.floor((emprise[3] - interpoler(ly)) / res).astype("int32")
    dedans = (col >= 0) & (col < forme[1]) & (lig >= 0) & (lig < forme[0])
    return np.where(dedans, lig * forme[1] + col, -1)


def image(meta, res, couche, vue, k, cadre, l, h, densite=1.0) -> bytes:
    """PNG de la partie visible, transparent là où rien n'est calculé.

    densite : pixels de l'image par pixel d'écran CSS, pour garder des motifs lisibles.
    """
    val, motifs = choisir_vue(res, couche, vue, k)
    ny, nx = meta["forme"]
    pos = positions(tuple(meta["emprise"]), meta["crs"], (ny, nx), cadre, l, h)
    # Dernière case : hors zone ou non calculé (indice -1).
    couleur = np.zeros((ny * nx + 1, 4), "uint8")
    idx = np.asarray(res["actifs"])
    couleur[idx, :3] = RAMPES["vent" if couche == "vent" else "score"][np.round(val * 255).astype(int)]
    couleur[idx, 3] = 255
    rgb = couleur[pos]
    if motifs is not None:
        plein = np.zeros(ny * nx + 1, "uint8")
        plein[idx] = motifs
        g = plein[pos]
        y, x = np.ogrid[:h, :l]
        cote = max(4, round(7 * densite))
        trait, point = max(1, round(densite)), max(2, round(2.4 * densite))
        # Mouillé : hachures blanches ; condensation : points blancs ; incertain : tirets verticaux noir et blanc.
        blanc, noir = (255, 255, 255, 255), (0, 0, 0, 255)
        rgb[((g & rocher.MOUILLE) > 0) & ((x + y) % cote < trait)] = blanc
        rgb[((g & rocher.CONDENSATION) > 0) & (x % cote < point) & (y % cote < point)] = blanc
        tiret = ((g & rocher.INCERTAIN) > 0) & (y % cote < 0.7 * cote)
        rgb[tiret & (x % (2 * cote) < trait)] = noir
        rgb[tiret & (x % (2 * cote) >= trait) & (x % (2 * cote) < 2 * trait)] = blanc
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, "PNG", compress_level=1)
    return f.getvalue()
