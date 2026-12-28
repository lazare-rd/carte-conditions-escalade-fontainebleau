"""Blocs de Boolder (github.com/boolder-org/boolder-data, CC BY 4.0), à partir de 6c.

`blocs.json` est livré avec le code ; la commande `blocs` le refait depuis la base SQLite publiée.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import requests

FICHIER = Path(__file__).with_name("blocs.json")
URL = "https://raw.githubusercontent.com/boolder-org/boolder-data/main/boolder.db"
COTATION_MIN = "6c"          # l'ordre alphabétique est celui des cotations : 6c < 6c+ < 7a < … < 9c+
CHAMPS = ("id", "nom", "cotation", "lat", "lon", "secteur", "type", "assis", "bleau", "popularite", "photo", "trace")


def extraire(base) -> dict:
    """Base Boolder -> {"champs", "blocs"} : une liste de valeurs par bloc, pour un fichier compact."""
    with closing(sqlite3.connect(f"file:{base}?mode=ro", uri=True)) as c:
        photos = {}          # première photo de chaque bloc, avec le tracé du passage en fractions de l'image
        for bloc, photo, trace in c.execute("SELECT problem_id, topo_id, coordinates FROM lines ORDER BY id"):
            photos.setdefault(bloc, (photo, [[round(p["x"], 3), round(p["y"], 3)] for p in json.loads(trace or "null") or []]))
        blocs = [[id_, nom, cot, round(lat, 6), round(lon, 6), secteur, type_, assis, int(bleau) if bleau else None,
                  pop or 0, *photos.get(id_, (None, []))]
                 for id_, nom, cot, lat, lon, secteur, type_, assis, bleau, pop in c.execute(
                     """SELECT p.id, p.name, p.grade, p.latitude, p.longitude, a.name, p.steepness, p.sit_start,
                        p.bleau_info_id, p.popularity FROM problems p JOIN areas a ON a.id = p.area_id
                        WHERE p.grade >= ? AND p.name <> '' ORDER BY p.id""", (COTATION_MIN,))]
    if not blocs:
        raise ValueError("Aucun bloc dans la base de Boolder : son format a sans doute changé")
    return {"champs": CHAMPS, "blocs": blocs}


def ecrire(d: dict, fichier: Path | None = None):
    """Un bloc par ligne : les mises à jour restent lisibles dans git."""
    lignes = ",\n".join(json.dumps(b, ensure_ascii=False, separators=(",", ":")) for b in d["blocs"])
    (fichier or FICHIER).write_text(f'{{"champs":{json.dumps(d["champs"])},"blocs":[\n{lignes}\n]}}\n', encoding="utf-8")


def mettre_a_jour() -> int:
    """Télécharge la base (4 Mo) et refait `blocs.json`, laissé intact en cas d'échec."""
    try:
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
    except requests.RequestException as e:
        raise ValueError(f"Base de Boolder injoignable : {e}") from None
    with tempfile.TemporaryDirectory(prefix="bleau_") as t:
        base = Path(t) / "boolder.db"
        base.write_bytes(r.content)
        try:
            d = extraire(base)
        except sqlite3.Error as e:
            raise ValueError(f"Base de Boolder illisible : {e}") from None
    ecrire(d)
    return len(d["blocs"])
