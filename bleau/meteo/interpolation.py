"""Passage de la grille AROME aux points de la grille fine."""
from __future__ import annotations

import numpy as np

from ..physique import es_kpa


class Bilineaire:
    """Poids bilinéaires pour des points (lat, lon) quelconques dans la grille."""

    def __init__(self, lat_grille, lon_grille, lat, lon):
        self.forme = np.shape(lat)
        lat, lon = np.ravel(lat), np.ravel(lon)
        if (lat.min() < lat_grille[0] or lat.max() > lat_grille[-1]
                or lon.min() < lon_grille[0] or lon.max() > lon_grille[-1]):
            raise ValueError("Point hors de la grille météo")
        self.i = np.clip(np.searchsorted(lat_grille, lat, "right") - 1, 0, len(lat_grille) - 2)
        self.j = np.clip(np.searchsorted(lon_grille, lon, "right") - 1, 0, len(lon_grille) - 2)
        y = (lat - lat_grille[self.i]) / (lat_grille[self.i + 1] - lat_grille[self.i])
        x = (lon - lon_grille[self.j]) / (lon_grille[self.j + 1] - lon_grille[self.j])
        self.p = ((1 - y) * (1 - x), (1 - y) * x, y * (1 - x), y * x)

    def __call__(self, champ):
        """champ (..., lat, lon) -> (..., *forme des points)."""
        champ, i, j = np.asarray(champ), self.i, self.j
        r = (champ[..., i, j] * self.p[0] + champ[..., i, j + 1] * self.p[1]
             + champ[..., i + 1, j] * self.p[2] + champ[..., i + 1, j + 1] * self.p[3])
        return r.reshape(*champ.shape[:-2], *self.forme)


def forcages(ds, bil: Bilineaire, altitude_fine, gradient=-0.0065) -> dict:
    """Interpole un Dataset d'archive et corrige T de l'altitude.

    La pression de vapeur est conservée, puis plafonnée à la saturation.
    u100 et v100 peuvent être NaN (voir archive.FACULTATIFS).
    """
    t = bil(ds.t2m.values) + gradient * (altitude_fine - bil(ds.alt.values))
    ea = bil(es_kpa(ds.t2m.values) * ds.hr.values / 100)
    return {"t": t, "ea": np.minimum(ea, es_kpa(t)),
            **{n: bil(ds[n].values) for n in ("u10", "v10", "u100", "v100", "pluie", "ssrd", "strd")}}
