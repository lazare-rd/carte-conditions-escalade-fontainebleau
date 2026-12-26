"""Lecture de coordonnées GPS saisies à la main (décimal ou degrés-minutes-secondes)."""
from __future__ import annotations

import re

_NOMBRE = r"[+-]?\d+(?:[.,]\d+)?"
_DECIMAL = re.compile(rf"^\s*({_NOMBRE})\s*°?\s*([NSEWO])?\s*[,;\s]\s*({_NOMBRE})\s*°?\s*([NSEWO])?\s*$", re.I)
_DMS = re.compile(r"(\d+)\s*°\s*(?:(\d+(?:[.,]\d+)?)\s*['′’]\s*)?(?:(\d+(?:[.,]\d+)?)\s*(?:\"|″|”|''|′′|’’)\s*)?([NSEWO])", re.I)
AIDE = "Formats acceptés : « 48.4461, 2.6372 » ou « 48°26'46\"N 2°38'14\"E »."


def _nombre(t):
    return float((t or "0").replace(",", "."))


def _assembler(valeurs):
    """[(valeur, hémisphère ou None)] -> (lat, lon), quel que soit l'ordre si N/S/E/O est donné."""
    (a, ha), (b, hb) = valeurs
    ha, hb = (ha or "").upper(), (hb or "").upper()
    if ha in "EWO" and ha and hb in "NS":
        (a, ha), (b, hb) = (b, hb), (a, ha)
    if (ha and ha not in "NS") or (hb and hb not in "EWO"):
        raise ValueError("Il faut une latitude (N/S) et une longitude (E/O). " + AIDE)
    lat, lon = -a if ha == "S" else a, -b if hb and hb in "WO" else b
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Coordonnées impossibles : latitude {lat:g}, longitude {lon:g}. " + AIDE)
    return lat, lon


def lire(texte: str) -> tuple[float, float]:
    texte = (texte or "").strip()
    dms = _DMS.findall(texte)
    if len(dms) == 2 and not _DMS.sub("", texte).strip(" ,;"):
        valeurs = []
        for d, m, s, h in dms:
            m, s = _nombre(m), _nombre(s)
            if m >= 60 or s >= 60:
                raise ValueError("Minutes et secondes doivent être inférieures à 60. " + AIDE)
            valeurs.append((int(d) + m / 60 + s / 3600, h))
        return _assembler(valeurs)
    m = _DECIMAL.match(texte)
    if m:
        return _assembler([(_nombre(m[1]), m[2]), (_nombre(m[3]), m[4])])
    raise ValueError("Coordonnées illisibles. " + AIDE)
