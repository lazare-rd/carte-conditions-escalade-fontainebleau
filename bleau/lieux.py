"""Lieux enregistrés par l'utilisateur : un nom et des coordonnées, dans le même fichier SQLite que les observations."""
from __future__ import annotations

import sqlite3
from contextlib import closing

from .observations import _connexion

NOM_MAX = 60


def _ouvrir(cfg):
    c = _connexion(cfg)
    c.execute("""CREATE TABLE IF NOT EXISTS lieux (
        id INTEGER PRIMARY KEY AUTOINCREMENT, nom TEXT NOT NULL UNIQUE COLLATE NOCASE,
        lat REAL NOT NULL, lon REAL NOT NULL, cree_le TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    return c


def lister(cfg) -> list[dict]:
    with closing(_ouvrir(cfg)) as c:
        l = [dict(zip(("id", "nom", "lat", "lon"), x)) for x in c.execute("SELECT id, nom, lat, lon FROM lieux")]
    return sorted(l, key=lambda x: x["nom"].casefold())


def enregistrer(cfg, nom, lat, lon, id_=None) -> int | None:
    """Ajoute un lieu, ou modifie le lieu `id_` (None s'il n'existe pas). Le point doit déjà être vérifié."""
    nom = " ".join(nom.split())
    if not nom:
        raise ValueError("Donnez un nom à ce lieu")
    if len(nom) > NOM_MAX:
        raise ValueError(f"Nom trop long ({NOM_MAX} caractères au plus)")
    valeurs = nom, round(float(lat), 6), round(float(lon), 6)
    try:
        with closing(_ouvrir(cfg)) as c, c:
            if id_ is None:
                return c.execute("INSERT INTO lieux (nom, lat, lon) VALUES (?,?,?)", valeurs).lastrowid
            return id_ if c.execute("UPDATE lieux SET nom = ?, lat = ?, lon = ? WHERE id = ?", (*valeurs, id_)).rowcount else None
    except sqlite3.IntegrityError:
        raise ValueError(f"Un lieu s'appelle déjà « {nom} »") from None


def supprimer(cfg, id_) -> bool:
    with closing(_ouvrir(cfg)) as c, c:
        return c.execute("DELETE FROM lieux WHERE id = ?", (id_,)).rowcount > 0
