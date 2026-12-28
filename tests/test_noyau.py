"""Le noyau rapide contre les fonctions de référence : forcages.py, simulation.py et rocher.py."""
import json

import numpy as np
import pandas as pd
import pytest

from bleau import forcages as fo, grille, noyau, rocher, simulation, terrain
from bleau.meteo import archive
from bleau.meteo.interpolation import Bilineaire, forcages as interpoler

from .test_forcages import _serie
from .test_grille import _lire, monde  # noqa: F401
from .test_meteo import _run


@noyau.njit
def _essayer(t, x, y, d):
    r = np.empty((5, len(t)), np.float32)
    for i in range(len(t)):
        r[0, i], r[1, i], r[2, i] = noyau._exp(t[i] / 20), noyau._es(t[i]), noyau._azimut(x[i], y[i])
        r[3, i], r[4, i] = noyau._sincos(d[i])
    return r


def test_fonctions_approchees():
    n = 20001
    t, a, d = np.linspace(-40, 80, n), np.linspace(0, 359.99, n), np.linspace(-90, 90, n)
    x, y = 7 * np.sin(np.radians(a)), 7 * np.cos(np.radians(a))
    r = _essayer(*(v.astype("float32") for v in (t, x, y, d)))
    np.testing.assert_allclose(r[0], np.exp(t / 20), rtol=3e-6)
    np.testing.assert_allclose(r[1], fo.es_kpa(t), rtol=5e-6)
    assert fo.ecart_angle(r[2], a).max() < 1e-4 and r[2].min() >= 0 and r[2].max() < 360
    np.testing.assert_allclose(r[3:], [np.sin(np.radians(d)), np.cos(np.radians(d))], atol=5e-6)


def _reference(cfg, serie, couches):
    """Toute la zone avec les fonctions de référence, en float64 : scores (heures, ...) et états (heures, départs, 3, faces, points)."""
    idx = np.arange(couches["altitude"].size)
    lat, lon = grille.points(couches, 2154)
    lieu = {n: np.asarray(couches[n]).reshape(-1, len(idx)) for n in terrain.COUCHES}
    lieu = {n: v if couches[n].ndim == 3 else v[0] for n, v in lieu.items()}
    heures, p, s = pd.DatetimeIndex(serie.heure.values), rocher.parametres(cfg), rocher.parametres_score(cfg)
    air = {n: v.astype("float64") for n, v in interpoler(
        serie, Bilineaire(serie.lat.values, serie.lon.values, lat, lon), lieu["altitude"], cfg["meteo"]["gradient_t"]).items()}
    met = fo.air_foret(air, heures, lieu, cfg)
    v0, film = simulation.score_v0(air["t"], air["ea"], np.hypot(air["u10"], air["v10"]), air["pluie"])
    roche, reservoir = np.stack([simulation.etat_initial(d, air["t"][0], p) for d in simulation.DEPARTS]), np.zeros(len(idx))
    n, etats, vents, eaux = len(heures), [roche.copy()], [], [reservoir]
    notes = np.empty((3, n, 5, len(idx)), "uint8")
    for k in range(n):
        if k:
            f, reservoir = simulation.forcer(k, met, heures, lieu, lat.mean(), lon.mean(), reservoir, cfg)
            for d in range(2):
                rocher.avancer_heure(roche[d], f["sw"], f["lw"], met["t"][k - 1], met["t"][k], met["ea"][k - 1] * 1000,
                                     met["ea"][k] * 1000, f["u_loc"], f["pluie"], round(3600 / cfg["rocher"]["pas_s"]), p)
            etats.append(roche.copy()), vents.append(f["u_loc"]), eaux.append(reservoir)
        rocher.noter(roche, met["ea"][k] * 1000, s, cfg["score"]["seuil_incertain"], *notes[:, k])
    return {"score_min": notes[0], "score_max": notes[1], "motifs": notes[2], "score_v0": v0 * 200,
            "vent": np.stack([vents[0], *vents]) * 20}, np.stack(etats), np.stack(eaux), film


def _meteo_variee(debut, t):
    """12 jours : météo différente dans chaque coin, averses, vent tournant, nuits claires, jours sombres."""
    n, g = 12 * 24, np.random.default_rng(5)
    s = _serie(n).assign_coords(heure=pd.date_range(debut, periods=n, freq="h"))
    h, coin = np.arange(n)[:, None, None], np.array([[0, 1.0], [2, 3]])[None]
    s["t2m"][:] = t + coin + 5 * np.sin((h - 9) / 24 * 2 * np.pi) + np.cumsum(g.normal(0, 0.3, n))[:, None, None]
    s["hr"][:] = np.clip(80 + 3 * coin - 18 * np.sin((h - 9) / 24 * 2 * np.pi) + g.normal(0, 5, (n, 2, 2)), 25, 100)
    a, v = h / 11 + coin / 5, 5 + 4 * np.sin(h / 17)
    s["u100"][:], s["v100"][:], s["u10"][:], s["v10"][:] = v * np.sin(a), v * np.cos(a), v / 2 * np.sin(a), v / 2 * np.cos(a)
    s["pluie"][:] = np.where(g.random(n) < 0.12, g.exponential(1.5, n), 0)[:, None, None] * (coin + 1) / 2
    s["ssrd"][:] = s["ssrd"].values * g.uniform(0.1, 2.0, (n // 24, 1, 1)).repeat(24, 0) * (1 + coin / 10)
    s["strd"][:] = 210 + 4 * t + 40 * np.sin(h / 31) + 5 * coin
    s["pluie"][0] = s["ssrd"][0] = s["strd"][0] = np.nan                                   # absents à l'échéance 0
    s["alt"][:] = [[90, 100], [110, 120]]
    return s.assign(strd_estime=("heure", np.zeros(n, bool)))


@pytest.mark.parametrize("debut, t", [("2026-01-10", -1), ("2026-04-10", 9), ("2026-07-10", 21), ("2026-11-10", 7)])
def test_noyau_identique_a_la_reference(cfg, monde, monkeypatch, debut, t):  # noqa: F811
    couches, _ = monde
    s = _meteo_variee(debut, t)
    run = pd.Timestamp(s.heure.values[-1]) - pd.Timedelta("2D")
    monkeypatch.setattr(archive, "serie", lambda *_, **k: s)
    monkeypatch.setattr(archive, "lire", lambda _: type("R", (), {"attrs": {"run": run.isoformat()}}))
    cfg["grille"]["heures_passees"], cfg["grille"]["etats_gardes"] = 24 * 12, 12         # tout est affiché
    grille.calculer(cfg)
    m, r = _lire(cfg)
    ref, etats, eaux, film = _reference(cfg, s, couches)
    assert len(m["heures"]) == len(s.heure)
    for n in ("score_min", "score_max", "score_v0", "vent"):
        attendu = np.minimum(ref[n], 255)
        assert np.abs(r[n].reshape(attendu.shape) - attendu.astype(float)).max() <= 1.01, n
    differents = r["motifs"].reshape(ref["motifs"].shape) != ref["motifs"]
    assert differents.mean() < 2e-3                                                        # pile sur un seuil
    assert all((ref["motifs"] & bit).any() for bit in (rocher.MOUILLE, rocher.CONDENSATION))
    assert t > 0 or (ref["motifs"] & rocher.VERGLAS).any()

    heures, unis = pd.DatetimeIndex(s.heure.values), []
    for d in sorted(grille.dossier(cfg, "pilote").glob("etat_*")):
        k = heures.get_loc(pd.Timestamp(json.loads((d / "meta.json").read_text())["heure"]))
        roche, (reservoir, film_v0) = np.load(d / "roche.npy"), np.load(d / "surface.npy")
        np.testing.assert_allclose(roche[:, :2], etats[k][:, :2], atol=5e-3)                # °C
        np.testing.assert_allclose(roche[:, 2], etats[k][:, 2], atol=2e-4)                  # mm
        np.testing.assert_allclose(reservoir, eaux[k], atol=1e-4)
        np.testing.assert_allclose(film_v0, film[k], atol=1e-5)
        unis.append((roche[0] == roche[1]).all())
    assert not unis[0] and unis[-1], "les deux départs se rejoignent, puis un seul est calculé"


def test_soleil_de_plusieurs_heures():
    h = pd.date_range("2026-06-30 20:00", periods=30, freq="h")
    np.testing.assert_allclose(np.transpose(fo.soleil(h, 48.4, 2.6)), [fo.soleil(x, 48.4, 2.6) for x in h])


def test_serie_sans_ouvrir_les_vieux_runs(cfg, monkeypatch):
    for jour in ("2025-11-01", "2025-12-30", "2026-01-01"):
        for h in ("00", "03"):
            ds = _run(f"{jour}T{h}", 10 + int(h))
            archive.ecrire(ds, archive.chemin_run(cfg, ds.attrs["run"], "openmeteo"))
    tout, lire, lus = archive.serie(cfg), archive.lire, []
    monkeypatch.setattr(archive, "lire", lambda p: lus.append(p) or lire(p))
    debut = pd.Timestamp("2025-12-31T12:00")
    s = archive.serie(cfg, debut=debut)
    assert len(lus) == 4 and s.heure.values[0] == debut.to_datetime64()
    attendu = tout.sel(heure=slice(debut, None))
    for n in (*archive.INSTANTANES, *archive.MOYENS, *archive.VENT100, "echeance", "strd_estime"):
        np.testing.assert_array_equal(s[n], attendu[n], n)
