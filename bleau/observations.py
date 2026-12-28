"""Observations de terrain (SQLite) et comparaison avec les scores V0 et V1."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from . import grille, simulation, terrain
from .forcages import FACES
from .meteo import archive

ETATS = ("sec", "humide", "mouille")
VENTS = ("nul", "faible", "fort")
MINIMUM = 30                 # observations en deçà desquelles rien n'est concluant
HISTORIQUE_H = 72            # météo continue exigée avant l'observation
HISTORIQUE_MAX = pd.Timedelta("16D")
PARIS = "Europe/Paris"
COLONNES = ("id", "heure", "lat", "lon", "face", "etat", "vent", "adherence", "note")


def _connexion(cfg):
    f = cfg["chemins"]["donnees"] / "observations.sqlite"
    f.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(f)
    c.execute("""CREATE TABLE IF NOT EXISTS observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT, heure TEXT NOT NULL, lat REAL NOT NULL, lon REAL NOT NULL,
        face TEXT NOT NULL, etat TEXT NOT NULL, vent TEXT NOT NULL, adherence INTEGER,
        note TEXT NOT NULL DEFAULT '', cree_le TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    return c


def heure_utc(locale: str) -> pd.Timestamp:
    """Heure de Paris saisie dans le formulaire -> UTC, sans fuseau."""
    try:
        t = pd.Timestamp(locale)
        if pd.isna(t):
            raise ValueError
        t = t.tz_localize(PARIS, ambiguous=False, nonexistent="shift_forward") if t.tz is None else t
        return t.tz_convert("UTC").tz_localize(None)
    except (ValueError, TypeError, AttributeError) as e:
        raise ValueError("Date et heure illisibles") from e


def ajouter(cfg, lat, lon, heure, face, etat, vent, adherence=None, note="", maintenant=None) -> int:
    """heure en heure de Paris. Le point doit déjà avoir été vérifié (dans la zone)."""
    h = heure_utc(heure)
    maintenant = maintenant or pd.Timestamp.now("UTC").tz_localize(None)
    if h > maintenant + pd.Timedelta("10min"):
        raise ValueError("Une observation ne peut pas être dans le futur")
    for valeur, permis, nom in ((face, FACES, "face"), (etat, ETATS, "état"), (vent, VENTS, "vent")):
        if valeur not in permis:
            raise ValueError(f"Valeur inconnue pour {nom} : {valeur}")
    if adherence is not None and adherence not in range(1, 6):
        raise ValueError("L'adhérence va de 1 à 5")
    if len(note) > 1000:
        raise ValueError("Note trop longue (1000 caractères au plus)")
    with closing(_connexion(cfg)) as c, c:
        return c.execute("INSERT INTO observations (heure, lat, lon, face, etat, vent, adherence, note) "
                         "VALUES (?,?,?,?,?,?,?,?)", (h.isoformat(timespec="seconds"), float(lat), float(lon),
                                                      face, etat, vent, adherence, note.strip())).lastrowid


def lister(cfg) -> list[dict]:
    with closing(_connexion(cfg)) as c:
        return [dict(zip(COLONNES, l)) for l in c.execute(
            f"SELECT {', '.join(COLONNES)} FROM observations ORDER BY heure DESC, id DESC")]


def supprimer(cfg, id_) -> bool:
    with closing(_connexion(cfg)) as c, c:
        return c.execute("DELETE FROM observations WHERE id = ?", (id_,)).rowcount > 0


# --- Comparaison avec le modèle -------------------------------------------------

def _simuler(cfg, serie, couches, lat, lon, heure):
    s = serie.sel(heure=slice(heure - HISTORIQUE_MAX, heure))
    if not len(s.heure) or pd.Timestamp(s.heure.values[-1]) != heure:
        raise ValueError("pas de météo archivée à cette heure")
    try:
        s = grille.segment_continu(s)
    except ValueError:
        raise ValueError("météo incomplète") from None
    if len(s.heure) <= HISTORIQUE_H:
        raise ValueError(f"moins de {HISTORIQUE_H} h de météo continue avant")
    return simulation.simuler_point(cfg, s, couches, lat, lon).isel(heure=-1)


def _pire(d, face):
    """(la face, la même au départ le plus pessimiste)."""
    f = d.sel(face=face)
    return f, f.isel(depart=int(np.argmin(f.score.values)))


def comparer(cfg, zone="pilote") -> pd.DataFrame:
    """Une ligne par observation, avec ce que le modèle ACTUEL donne au même endroit.

    `sec_v1` et `sec_v0` sont les parts « sèches » (0 à 1) ; le score V1 en est le produit exact :
    ce sont elles que l'on compare à sec / non sec. Départ le plus pessimiste, comme la carte.
    """
    obs = lister(cfg)
    if not obs:
        return pd.DataFrame(columns=[*COLONNES, "motif"])
    serie, couches = archive.serie(cfg), terrain.charger(cfg, zone)
    prevue = archive.serie(cfg, mesures=False)         # la même, avec la seule pluie prévue
    film0 = cfg["score"]["film_mm"]
    faits, lignes = {}, []
    for o in obs:
        cle = o["lat"], o["lon"], pd.Timestamp(o["heure"]).round("h")
        if cle not in faits:
            try:
                d = _simuler(cfg, serie, couches, *cle)
                h = cle[2]
                mesuree = bool(serie.pluie_source.sel(heure=slice(h - pd.Timedelta(hours=HISTORIQUE_H), h)).any())
                faits[cle] = d, _simuler(cfg, prevue, couches, *cle) if mesuree else None
            except ValueError as e:
                faits[cle] = str(e)
        d = faits[cle]
        if isinstance(d, str):
            lignes.append({**o, "motif": d})
            continue
        d, sans = d
        f, p = _pire(d, o["face"])
        q = p if sans is None else _pire(sans, o["face"])[1]
        lignes.append({
            **o, "motif": "", "score_v1": float(p.score), "score_v0": float(d.score_v0),
            "sec_v1": float(p.sec_film * p.sec_cond),
            "mesuree": sans is not None, "sec_prevue": float(q.sec_film * q.sec_cond),
            "sec_v0": float(np.clip(1 - d.film_v0 / film0, 0, 1)),
            **{n: float(p[n]) for n in ("sec_film", "sec_cond", "Ts", "W")},
            "vent_modele": float(f.u_loc_face), "vent_arome": float(d.vitesse), "f_foret": float(d.f_foret)})
    return pd.DataFrame(lignes)


def _rang(a, b) -> float:
    """Corrélation de rang de Spearman, NaN si l'une des deux séries est constante."""
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a.rank(), b.rank())[0, 1])


def bilan(df: pd.DataFrame) -> dict:
    b = {"total": len(df), "ecartees": {}, "n": 0}
    if not len(df):
        return b
    b["ecartees"] = df.motif[df.motif != ""].value_counts().to_dict()
    df = df[df.motif == ""]
    b["n"] = n = len(df)
    if not n:
        return b
    sec = (df.etat == "sec").astype(float)
    b["jours"] = pd.to_datetime(df.heure).dt.tz_localize("UTC").dt.tz_convert(PARIS).dt.date.nunique()
    b["part_sec"] = float(sec.mean())
    b["brier"] = {v: float(((df[f"sec_{v}"] - sec) ** 2).mean()) for v in ("v1", "v0")}
    b["brier"]["constante"] = float(((sec.mean() - sec) ** 2).mean())
    m = df.get("mesuree", pd.Series(False, df.index)).astype(bool)
    if m.any():                                        # l'effet de la pluie mesurée, là où il y en a
        b["mesure"] = {"n": int(m.sum()), **{n: float(((df[c] - sec)[m] ** 2).mean())
                                             for n, c in (("avec", "sec_v1"), ("sans", "sec_prevue"))}}
    a = df[df.adherence.notna()]
    b["n_adherence"] = len(a)
    b["rang"] = {v: _rang(a[f"score_{v}"], a.adherence) for v in ("v1", "v0")}
    trop, pas_assez = (df.sec_v1 > 0.5) & (sec == 0), (df.sec_v1 <= 0.5) & (sec == 1)
    b["optimiste"], b["pessimiste"] = int(trop.sum()), int(pas_assez.sum())
    b["desaccords"] = df[trop | pas_assez].assign(sens=np.where(trop, "trop optimiste", "trop pessimiste")[
        trop | pas_assez]).to_dict("records")
    b["vent"] = {v: (int((df.vent == v).sum()), float(df.vent_modele[df.vent == v].median()))
                 for v in VENTS if (df.vent == v).any()}
    b["concluant"] = n >= MINIMUM
    return b


CAUSES = {"sec_film": "film d'eau", "sec_cond": "point de rosée"}


def texte(b: dict) -> str:
    x = lambda v, d=2: "–" if v != v else f"{v:.{d}f}".replace(".", ",")
    l = [f"{b['total']} observation(s), dont {b['n']} comparable(s) au modèle"]
    l += [f"  écartées : {k} ({v})" for k, v in b["ecartees"].items()]
    if b["ecartees"]:
        l.append("  Pour récupérer la météo passée (3 mois au plus) : `amorcer --jours N`")
    if not b["n"]:
        return "\n".join(l)
    l += [f"  sur {b['jours']} jour(s) différent(s), {round(100 * b['part_sec'])} % notées « sec »", "",
          "Sec ou non sec (score de Brier : 0 parfait, plus bas = mieux)",
          f"  V1 {x(b['brier']['v1'])}   V0 {x(b['brier']['v0'])}   sans modèle {x(b['brier']['constante'])}",
          *([f"  V1 avec la pluie mesurée {x(b['mesure']['avec'])}, avec la seule pluie prévue {x(b['mesure']['sans'])}"
             f"   ({b['mesure']['n']} note(s))"] if "mesure" in b else []),
          f"Adhérence (corrélation de rang : 1 parfait, 0 aucun lien), {b['n_adherence']} note(s)",
          f"  V1 {x(b['rang']['v1'])}   V0 {x(b['rang']['v0'])}", "",
          f"V1 trop optimiste : {b['optimiste']}   trop pessimiste : {b['pessimiste']}"]
    for d in b["desaccords"][:15]:
        h = pd.Timestamp(d["heure"], tz="UTC").tz_convert(PARIS)
        cause = min(CAUSES, key=lambda c: d[c])
        detail = f", surtout {CAUSES[cause]}" if d["sens"] == "trop pessimiste" else ""
        l.append(f"  n° {d['id']}  {h:%d/%m/%Y %H:%M}  {d['lat']:.4f}, {d['lon']:.4f}  {d['face']} : noté "
                 f"{d['etat'].replace('mouille', 'mouillé')}, modèle {x(d['sec_v1'])} ({d['sens']}{detail})")
    l += ["", "Vent calculé sur la face (médiane) selon le vent ressenti"]
    l += [f"  {v:<7}{x(m, 1)} m/s ({k})" for v, (k, m) in b["vent"].items()]
    l.append("")
    if not b["concluant"]:
        l.append(f"NON CONCLUANT : {b['n']} observations comparables, il en faut au moins {MINIMUM}.")
    elif b["brier"]["v1"] < b["brier"]["v0"]:
        l.append("V1 prédit mieux sec / non sec que V0 sur ces observations.")
    else:
        l.append("V1 ne prédit pas mieux que V0 : sa complexité n'est pas justifiée par ces observations.")
    if b["jours"] < 10:
        l.append(f"Prudence : {b['jours']} jour(s) seulement. Des notes du même jour se ressemblent.")
    return "\n".join(l)
