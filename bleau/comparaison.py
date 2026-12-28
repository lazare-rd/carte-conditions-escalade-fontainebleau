"""Le même point calculé avec chaque autre modèle météo, pour juger si la prévision est sûre.

Chaque modèle est simulé en entier, avec son propre passé : moyenner les prévisions ferait d'un « sec ou
trempé » un « un peu humide » que personne ne prévoit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import grille, simulation
from .meteo import archive

PASSE = pd.Timedelta("16D")                      # au plus, avant la première heure affichée
PASSE_MIN = pd.Timedelta("72h")                  # au moins : sinon l'état de départ pèse trop


def serie(cfg, modele, heures):
    """(série continue du modèle, dernier run). ValueError, avec un motif lisible, si elle ne suffit pas."""
    runs = archive.lister(cfg, modele)
    if not runs:
        raise ValueError("aucun run archivé, lancez `telecharger`")
    s = archive.serie(cfg, debut=heures[0] - PASSE, modele=modele)
    # Un vent absent coupe la série : le passé serait trop court ou la fin manquerait, ce que l'on vérifie ici.
    s = grille.segment_continu(s)
    if pd.Timestamp(s.heure.values[0]) > heures[0] - PASSE_MIN:
        raise ValueError("moins de 72 h de météo archivée avant la période affichée, lancez `amorcer`")
    if pd.Timestamp(s.heure.values[-1]) <= heures[0]:
        raise ValueError("prévision trop ancienne, lancez `telecharger`")
    return s, runs[-1].stem.split("_")[1]


def simuler(cfg, s, couches, lat, lon, heures) -> dict:
    """Tableaux (heures affichées, faces), NaN après la fin de la prévision du modèle."""
    d = simulation.simuler_point(cfg, s, couches, lat, lon)
    cumul = simulation.pluie_recue(d, cfg)["cumul"]
    pos = pd.DatetimeIndex(d.heure.values).get_indexer(heures)

    def aux_heures(v):
        v = np.asarray(v, float)
        r = np.full((len(heures), *v.shape[1:]), np.nan)
        r[pos >= 0] = v[pos[pos >= 0]]
        return r

    return {"score": aux_heures(d.score_min), "sechage": aux_heures(d.temps_sechage),
            "pluie_cumul": aux_heures(cumul), "pluie": aux_heures(d.air_pluie), "couvert": pos >= 0}
