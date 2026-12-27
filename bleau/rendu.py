"""Images PNG des cartes : couleur sur échelle absolue, motifs lisibles sans la couleur."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import rocher
from .forcages import FACES
from .grille import ECHELLE_SCORE, ECHELLE_VENT

# Du rouge sombre au vert clair : la clarté croît avec le score, donc l'ordre reste
# lisible pour un daltonien et en niveaux de gris.
SCORE = ["#7a0019", "#b8312f", "#de7a35", "#e3b23c", "#b4d65a", "#8df29b"]
VENT = ["#eef5fd", "#7fb3ee", "#257de0", "#0b3a75"]
VENT_MAX = 2.5       # m/s, fin d'échelle : vent sur la face qui sèche un bloc en 2 h au soleil
COTES = slice(1, None)      # « meilleure » et « moyenne » ignorent le dessus : on grimpe sur les côtés
VUES = (*FACES, "meilleure", "moyenne")
COUCHES = ("score_v1", "score_v0", "vent")


def _rampe(couleurs, n=256):
    c = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in couleurs], float)
    x = np.linspace(0, len(c) - 1, n)
    return np.stack([np.interp(x, np.arange(len(c)), c[:, k]) for k in range(3)], 1).astype("uint8")


RAMPES = {"score": _rampe(SCORE), "vent": _rampe(VENT)}


def choisir_vue(res, couche, vue, k):
    """(valeurs 0-1 (ny, nx), motifs ou None) pour l'heure d'indice k."""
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


def _agrandissement(forme):
    return int(np.clip(4096 // max(forme), 3, 8))


def image(res, couche, vue, k) -> bytes:
    val, motifs = choisir_vue(res, couche, vue, k)
    z = _agrandissement(val.shape)
    rgb = RAMPES["vent" if couche == "vent" else "score"][np.round(val * 255).astype(int)]
    rgb = rgb.repeat(z, 0).repeat(z, 1)
    if motifs is not None:
        y, x = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
        g = motifs.repeat(z, 0).repeat(z, 1)
        cote = 2 * z
        # Mouillé : hachures blanches ; condensation : points blancs ; incertain : tirets verticaux noir et blanc.
        rgb[((g & rocher.MOUILLE) > 0) & ((x + y) % cote < max(1, z // 4))] = 255
        rgb[((g & rocher.CONDENSATION) > 0) & ((x + z) % cote < z // 2 + 1) & (y % cote < z // 2 + 1)] = 255
        tiret, e = ((g & rocher.INCERTAIN) > 0) & (y % cote < z + z // 2), max(1, z // 3)
        rgb[tiret & (x % (2 * cote) < e)] = 0
        rgb[tiret & (x % (2 * cote) >= e) & (x % (2 * cote) < 2 * e)] = 255
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, "PNG", compress_level=2)
    return f.getvalue()
