"""Blocs de Boolder (github.com/boolder-org/boolder-data, CC BY 4.0), à partir de 6c, et tous ses secteurs.

`blocs.json` est livré avec le code ; la commande `blocs` le refait depuis la base SQLite et les contours publiés.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import requests

FICHIER = Path(__file__).with_name("blocs.json")
URL = "https://raw.githubusercontent.com/boolder-org/boolder-data/main/"
BASE, CONTOURS = "boolder.db", "geojson/areas.geojson"
COTATION_MIN = "6c"          # l'ordre alphabétique est celui des cotations : 6c < 6c+ < 7a < … < 9c+
CHAMPS = ("id", "nom", "cotation", "lat", "lon", "secteur", "type", "assis", "bleau", "popularite", "photo", "trace")


def _secteurs(c, geojson: dict) -> list[dict]:
    """Un contour et la position du nom par secteur. Le nom d'un secteur est unique : les blocs y renvoient."""
    formes = {(f["geometry"]["type"], int(f["properties"]["areaId"])): f["geometry"]["coordinates"] for f in geojson["features"]}
    rond = lambda p: [round(x, 5) for x in p[:2]]
    return [{"nom": nom, "priorite": priorite, "centre": rond(formes["Point", id_]),
             "contour": [rond(p) for p in formes["Polygon", id_][0]],
             "description": (description or "").replace("\r\n", "\n").strip(), "avertissement": (avertissement or "").strip()}
            for id_, nom, priorite, description, avertissement in c.execute(
                "SELECT id, name, priority, description_fr, warning_fr FROM areas ORDER BY id")]


def extraire(base, geojson: dict) -> dict:
    """Base Boolder -> {"champs", "secteurs", "blocs"} : une liste de valeurs par bloc, pour un fichier compact."""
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
        secteurs = _secteurs(c, geojson)
    if not blocs or not secteurs:
        raise ValueError("Aucun bloc ou secteur chez Boolder : le format a sans doute changé")
    return {"champs": CHAMPS, "secteurs": secteurs, "blocs": blocs}


def ecrire(d: dict, fichier: Path | None = None):
    """Un bloc ou un secteur par ligne : les mises à jour restent lisibles dans git."""
    lignes = lambda l: ",\n".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in l)
    (fichier or FICHIER).write_text(f'{{"champs":{json.dumps(d["champs"])},"secteurs":[\n{lignes(d["secteurs"])}\n],'
                                    f'"blocs":[\n{lignes(d["blocs"])}\n]}}\n', encoding="utf-8")


def mettre_a_jour() -> int:
    """Télécharge la base et les contours (5 Mo) et refait `blocs.json`, laissé intact en cas d'échec."""
    try:
        recus = [requests.get(URL + f, timeout=60) for f in (BASE, CONTOURS)]
        for r in recus:
            r.raise_for_status()
    except requests.RequestException as e:
        raise ValueError(f"Données de Boolder injoignables : {e}") from None
    with tempfile.TemporaryDirectory(prefix="bleau_") as t:
        base = Path(t) / "boolder.db"
        base.write_bytes(recus[0].content)
        try:
            d = extraire(base, json.loads(recus[1].content))
        except (sqlite3.Error, ValueError, KeyError) as e:
            raise ValueError(f"Données de Boolder illisibles : {e!r}") from None
    ecrire(d)
    return len(d["blocs"])
