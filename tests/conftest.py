"""Fabrique de GRIB synthétiques : aucun test n'utilise le réseau."""
import eccodes as ec
import numpy as np
import pytest

from bleau import config

LATS = np.arange(48.10, 48.6501, 0.025).round(3)
LONS = np.arange(2.25, 3.0001, 0.025).round(3)
G2 = {"2t": (0, 0, 0, 103, 2), "2r": (0, 1, 1, 103, 2), "10u": (0, 2, 2, 103, 10),
      "10v": (0, 2, 3, 103, 10), "100u": (0, 2, 2, 103, 100), "100v": (0, 2, 3, 103, 100), "tp": (0, 1, 8, 1, 0), "ssrd": (0, 4, 7, 1, 0),
      "strd": (0, 5, 3, 1, 0), "tcc": (0, 6, 1, 1, 0), "alt": (0, 3, 5, 1, 0)}
G1 = {"2t": 167, "2r": None, "2d": 168, "10u": 165, "10v": 166, "tp": 228, "ssrd": 169,
      "strd": 175, "alt": 129}


def message(f, nom, debut, fin, val, edition=2, lats=LATS, lons=LONS, type_stat=1):
    h = ec.codes_grib_new_from_samples(f"regular_ll_sfc_grib{edition}")
    try:
        for k, v in {"Ni": len(lons), "Nj": len(lats),
                     "latitudeOfFirstGridPointInDegrees": lats[-1],
                     "latitudeOfLastGridPointInDegrees": lats[0],
                     "longitudeOfFirstGridPointInDegrees": lons[0],
                     "longitudeOfLastGridPointInDegrees": lons[-1],
                     "iDirectionIncrementInDegrees": 0.025, "jDirectionIncrementInDegrees": 0.025,
                     "dataDate": 20260115, "dataTime": 600}.items():
            ec.codes_set(h, k, float(v) if "Degrees" in k else int(v))
        cumul = nom in ("tp", "ssrd", "strd")
        if edition == 2:
            d, c, n, surf, niv = G2[nom]
            if cumul or type_stat != 1:
                ec.codes_set(h, "productDefinitionTemplateNumber", 8)
                ec.codes_set(h, "typeOfStatisticalProcessing", type_stat)
            for k, v in (("discipline", d), ("parameterCategory", c), ("parameterNumber", n),
                         ("typeOfFirstFixedSurface", surf)):
                ec.codes_set(h, k, v)
            if surf == 103:
                ec.codes_set(h, "scaleFactorOfFirstFixedSurface", 0)
                ec.codes_set(h, "scaledValueOfFirstFixedSurface", niv)
        else:
            ec.codes_set(h, "table2Version", 128)
            ec.codes_set(h, "indicatorOfParameter", G1[nom])
            if cumul:
                ec.codes_set(h, "timeRangeIndicator", 4)
        ec.codes_set(h, "stepRange", f"{debut}-{fin}" if debut != fin else str(fin))
        ec.codes_set(h, "bitsPerValue", 24)
        champ = np.broadcast_to(np.asarray(val, float), (len(lats), len(lons)))
        ec.codes_set_values(h, champ[::-1].ravel().copy())       # du nord au sud
        ec.codes_write(h, f)
    finally:
        ec.codes_release(h)


PLUIE = [0.0, 1.2, 0.3, 0.0]                 # mm pendant les heures 1 à 4
SOLEIL = [0.0, 100.0, 250.0, 180.0]          # W/m² moyens
INFRA = [300.0, 310.0, 305.0, 290.0]


def ecrire_run(chemin, depuis_run=True, sans=(), edition=2, lats=LATS, lons=LONS,
               nebulosite=None):
    unite_pluie = 1.0 if edition == 2 else 1e-3      # GRIB1 (table 128) : mètres
    with open(chemin, "wb") as f:
        def msg(nom, a, b, v):
            if nom not in sans:
                message(f, nom, a, b, v, edition, lats, lons)
        msg("alt", 0, 0, 100.0 * (1 if edition == 2 else 9.80665))
        for e in range(5):
            msg("2t", e, e, 278.15 + e + (lats[:, None] - 48))
            if edition == 2:
                msg("2r", e, e, 80.0)
            else:
                msg("2d", e, e, 275.0)
            msg("10u", e, e, 3.0)
            msg("10v", e, e, -1.0)
            if e:
                a = 0 if depuis_run else e - 1
                msg("tp", a, e, sum(PLUIE[a:e]) * unite_pluie)
                msg("ssrd", a, e, sum(SOLEIL[a:e]) * 3600)
                msg("strd", a, e, sum(INFRA[a:e]) * 3600)
                if nebulosite is not None:
                    msg("tcc", e, e, nebulosite)
    return chemin


@pytest.fixture
def cfg(tmp_path):
    c = config.charger()
    c["chemins"]["donnees"] = tmp_path / "donnees"
    return c
