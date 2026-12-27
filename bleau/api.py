"""API locale. À lancer avec `python -m bleau.cli servir` (127.0.0.1 uniquement)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pyproj import Transformer
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import config, coordonnees, grille, observations, rendu, simulation, terrain
from .forcages import FACES
from .meteo import archive, grib
from .physique import es_kpa, point_de_rosee

WEB = config.RACINE / "web" / "dist"


class Observation(BaseModel):
    lat: float
    lon: float
    heure: str               # heure de Paris
    face: str
    etat: str
    vent: str
    adherence: int | None = None
    note: str = ""


def _liste(a, chiffres=3):
    """Tableau -> listes JSON, NaN -> null."""
    a = np.asarray(a, float)
    return np.where(np.isnan(a), None, np.round(a, chiffres)).tolist()


def _fin(journal, n=500) -> str:
    journal.seek(0)
    return journal.read().decode(errors="replace")[-n:]


def creer(cfg=None, zone="pilote") -> FastAPI:
    cfg = cfg or config.charger()
    app = FastAPI(title="Conditions à Fontainebleau", docs_url=None, redoc_url=None)
    # Refuse les requêtes d'autres sites (DNS rebinding, formulaires tiers).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    calcul = {"processus": None, "erreur": None}
    verrou = threading.Lock()

    @app.middleware("http")
    async def meme_origine(req: Request, suite):
        origine = req.headers.get("origin")
        if req.method != "GET" and origine and origine.split("//")[-1] != req.headers.get("host"):
            return JSONResponse({"detail": "Origine refusée"}, 403)
        return await suite(req)

    @app.exception_handler(ValueError)
    @app.exception_handler(terrain.ErreurTerrain)
    async def erreur(_, e):
        return JSONResponse({"detail": str(e)}, 422)

    @lru_cache(1)
    def couches():
        return terrain.charger(cfg, zone)

    @lru_cache(2)
    def _serie(_cle):
        return grille.segment_continu(archive.serie(cfg))

    def serie():
        return _serie(tuple((p.name, p.stat().st_mtime_ns) for p in archive.lister(cfg)))

    @lru_cache(2)
    def _resultat(_chemin, _date):
        return grille.dernier(cfg, zone)

    def resultat():
        d = sorted((cfg["chemins"]["donnees"] / "resultats" / zone).glob("run_*/meta.json"))
        return _resultat(str(d[-1]), d[-1].stat().st_mtime_ns) if d else grille.dernier(cfg, zone)

    def etat_calcul():
        p = calcul["processus"]
        if p is not None and p.poll() is not None:
            calcul["erreur"] = _fin(calcul["journal"]) if p.returncode else None
            calcul["processus"] = p = None
        return {"en_cours": p is not None, "erreur": calcul["erreur"]}

    @app.get("/api/etat")
    def etat():
        m, _ = resultat()
        x0, y0, x1, y1 = m["emprise"]
        lon, lat = Transformer.from_crs(m["crs"], 4326, always_xy=True).transform(
            [x0, x1, x1, x0], [y1, y1, y0, y0])
        return {**m, "version": f"{m['run']}-{m['calcule_le']}",
                "coins": [[a, b] for a, b in zip(lon, lat)], "vues": rendu.VUES,
                "legende": {"score": rendu.SCORE, "vent": rendu.VENT, "vent_max": rendu.VENT_MAX},
                "calcul": etat_calcul()}

    @app.get("/api/carte/{couche}/{vue}/{k}.png")
    def carte(couche: str, vue: str, k: int, ouest: float, sud: float, est: float, nord: float,
              l: int, h: int, densite: float = 1.0):
        m, r = resultat()
        if couche not in rendu.COUCHES or vue not in rendu.VUES or not 0 <= k < len(m["heures"]):
            raise HTTPException(404, "Carte inconnue")
        if not (-180 <= ouest < est <= 180 and -85 <= sud < nord <= 85 and l > 0 and h > 0
                and l * h <= rendu.MAX_PIXELS and 0.5 <= densite <= 4):
            raise HTTPException(422, "Cadre de carte invalide")
        return Response(rendu.image(m, r, couche, vue, k, (ouest, sud, est, nord), l, h, densite), media_type="image/png",
                        headers={"Cache-Control": "private, max-age=86400"})

    def localiser(lat, lon):
        x, y = Transformer.from_crs(4326, cfg["terrain"]["crs"], always_xy=True).transform(lon, lat)
        x0, y0, x1, y1 = couches()["emprise"]
        if not (x0 <= x < x1 and y0 < y <= y1):
            raise ValueError(f"Le point {lat:.4f}, {lon:.4f} est hors de la zone calculée "
                             f"(zone {zone}). Choisissez un point dans le cadre de la carte.")

    @app.get("/api/coordonnees")
    def lire_coordonnees(q: str):
        lat, lon = coordonnees.lire(q)
        localiser(lat, lon)
        return {"lat": lat, "lon": lon}

    @app.get("/api/point")
    def point(lat: float, lon: float):
        localiser(lat, lon)
        m, _ = resultat()
        d = simulation.simuler_point(cfg, serie(), couches(), lat, lon)
        d = d.sel(heure=[h for h in np.array(m["heures"], "datetime64[ns]") if h in d.heure.values])
        # Composantes et états : départ le plus pessimiste, comme la couleur de la carte.
        pire = d.score.argmin("depart")
        p = d.isel(depart=pire)
        x, y = Transformer.from_crs(4326, cfg["terrain"]["crs"], always_xy=True).transform(lon, lat)
        lieu = simulation.lieu_au_point(couches(), x, y)
        faces = {n: _liste(p[v]) for n, v in {
            "Ts": "Ts", "W": "W", "M": "M", "sec_film": "sec_film", "sec_interne": "sec_interne",
            "sec_cond": "sec_cond", "f_T": "f_T", "f_e": "f_e", "soleil": "sw_face", "vent": "u_loc_face",
            "f_face": "f_face_face", "pluie": "pluie_face", "score": "score_min", "score_max": "score_max",
            "sechage": "temps_sechage"}.items()}
        return {
            "lat": lat, "lon": lon, "faces": list(FACES),
            "heures": [str(h)[:19] for h in d.heure.values],
            "par_face": faces, "incertain": d.incertain.values.tolist(),
            "verglas": p.verglas.values.tolist(),
            "meteo": {"t_arome": _liste(d.arome_t), "hr_arome": _liste(100 * d.arome_ea / es_kpa(d.arome_t)),
                      "f_foret": _liste(d.f_foret), "t": _liste(d.air_t), "hr": _liste(100 * d.air_ea / es_kpa(d.air_t)),
                      "rosee": _liste(point_de_rosee(d.air_ea.values)), "pluie": _liste(d.air_pluie),
                      "pluie_sol": _liste(d.pluie_sol), "ssrd": _liste(d.air_ssrd), "strd": _liste(d.air_strd)},
            "vent": {"arome": _liste(d.vitesse), "origine": _liste(d.origine, 0), "local": _liste(d.u_site),
                     "f_reduction": cfg["vent"]["reduction"], "f_local": _liste(d.f_local),
                     "f_amont": _liste(d.f_amont), "f_relief": _liste(d.f_relief)},
            "soleil": {"visible": [None if np.isnan(v) else bool(v) for v in d.soleil_visible.values],
                       "tau_direct": _liste(d.tau_direct), "tau_diffus": _liste(d.tau_diffus)},
            "score_v0": _liste(d.score_v0),
            "terrain": {"altitude": round(float(lieu["altitude"][0])), "svf": round(float(lieu["svf"][0]), 3),
                        "couvert_local": round(float(lieu["couvert_local"][0]), 2),
                        "type": terrain.TYPES[int(lieu["type"][0])]},
            "seuil_sec": cfg["score"]["seuil_sec"],
            **{n: cfg["score"][n] for n in ("marge_rosee", "rosee_sec", "rosee_motif")},
        }

    @app.get("/api/observations")
    def lire_observations():
        return observations.lister(cfg)

    @app.post("/api/observations")
    def ajouter_observation(o: Observation):
        localiser(o.lat, o.lon)
        return {"id": observations.ajouter(cfg, **o.model_dump())}

    @app.delete("/api/observations/{id_}")
    def supprimer_observation(id_: int):
        if not observations.supprimer(cfg, id_):
            raise HTTPException(404, "Observation introuvable")
        return {"supprimee": id_}

    @app.post("/api/meteo/import")
    def importer(fichier: UploadFile):
        limite = int(cfg["meteo"]["import_taille_max_mo"] * 1e6)
        with tempfile.TemporaryDirectory(prefix="bleau_") as t:
            f, recu = Path(t) / "import.grib", 0
            with open(f, "wb") as s:
                while bloc := fichier.file.read(1 << 20):
                    recu += len(bloc)
                    if recu > limite:
                        raise HTTPException(413, f"Fichier trop volumineux (maximum {limite // 10**6} Mo)")
                    s.write(bloc)
            runs = archive.lister(cfg)
            ds = grib.importer(f, cfg, archive.lire(runs[-1]).alt if runs else None)
        archive.ecrire(ds, archive.chemin_run(cfg, ds.attrs["run"], "import"))
        with verrou:
            if not etat_calcul()["en_cours"]:
                calcul["erreur"], calcul["journal"] = None, tempfile.TemporaryFile()
                calcul["processus"] = subprocess.Popen(
                    [sys.executable, "-m", "bleau.cli", "calculer", "--zone", zone], cwd=config.RACINE,
                    stdout=subprocess.DEVNULL, stderr=calcul["journal"])
        return {"run": ds.attrs["run"], "echeances": len(ds.heure), "strd": ds.attrs["strd_origine"]}

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True))
    return app
