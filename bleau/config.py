"""Lecture de config.yaml (chemin remplaçable par la variable BLEAU_CONFIG)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent


def charger(chemin: str | Path | None = None) -> dict:
    chemin = Path(chemin or os.environ.get("BLEAU_CONFIG", RACINE / "config.yaml")).resolve()
    cfg = yaml.safe_load(chemin.read_text(encoding="utf-8"))
    donnees = Path(cfg["chemins"]["donnees"])
    cfg["chemins"]["donnees"] = donnees if donnees.is_absolute() else chemin.parent / donnees
    cfg["comparaison"] = cfg.get("comparaison") or {}
    z = cfg["zone"]
    if not (z["lat_min"] < z["lat_max"] and z["lon_min"] < z["lon_max"]):
        raise ValueError("Zone invalide dans la configuration : min doit être inférieur à max")
    return cfg


def emprise_meteo(cfg: dict) -> tuple[float, float, float, float]:
    """(lat_min, lat_max, lon_min, lon_max) avec la marge d'interpolation."""
    z, m = cfg["zone"], cfg["meteo"]["marge_deg"]
    return z["lat_min"] - m, z["lat_max"] + m, z["lon_min"] - m, z["lon_max"] + m
