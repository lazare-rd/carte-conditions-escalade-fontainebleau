"""API locale. À lancer avec `python -m bleau.cli servir` (127.0.0.1 uniquement)."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pyproj import Transformer
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import blocs, comparaison, config, coordonnees, donnees, grille, lieux, observations, rendu, simulation, terrain
from .forcages import FACES
from .meteo import archive, grib, mesures, openmeteo
from .physique import es_kpa, point_de_rosee

WEB = config.RACINE / "web" / "dist"
ORIGINES = {mesures.PREVUE: "prévue", mesures.STATIONS: "mesurée par les stations", mesures.RADAR: "mesurée par le radar et les stations"}


class Lieu(BaseModel):
    nom: str
    coordonnees: str         # formats de coordonnees.lire


def verifier_interface(web=None):
    """Refuse une interface absente, ou construite avant la dernière modification de ses sources.

    Une page d'une autre version lit des champs que l'API n'envoie plus, et échoue sans explication.
    """
    web = web or WEB
    page, commande = web / "index.html", "cd web && npm install && npm run build"
    if not page.exists():
        raise ValueError(f"Interface non construite : {commande}")
    sources = [web.parent / "index.html", web.parent / "package-lock.json", *(web.parent / "src").glob("*")]
    if max((f.stat().st_mtime for f in sources if f.exists()), default=0) > page.stat().st_mtime:
        raise ValueError(f"Interface plus ancienne que le code : {commande}")


class Station(BaseModel):
    active: bool


class Observation(BaseModel):
    lat: float
    lon: float
    heure: str               # heure de Paris
    face: str
    etat: str
    vent: str
    adherence: int | None = None
    note: str = ""


def page_perimee(entetes, web=None) -> bool:
    """La requête vient-elle d'une page construite dans une autre version (cache du navigateur, onglet resté ouvert) ?

    Seuls les appels faits par le script d'une page sont contrôlés, pas ceux de curl. Les images de la carte
    sont exclues par l'appelant : MapLibre les demande lui aussi par `fetch`, sans notre en-tête.
    """
    page = (web or WEB) / "index.html"
    if entetes.get("sec-fetch-dest") != "empty" or entetes.get("x-page") == "dev" or not page.exists():
        return False
    script = re.search(r'src="[^"]*/([^"/]+\.js)"', page.read_text(encoding="utf-8"))
    return script is not None and entetes.get("x-page") != script[1]


def _liste(a, chiffres=3):
    """Tableau -> listes JSON, NaN -> null."""
    a = np.asarray(a, float)
    return np.where(np.isnan(a), None, np.round(a, chiffres)).tolist()


def _fin(journal, n=500) -> str:
    journal.seek(0)
    return journal.read().decode(errors="replace")[-n:]


def _pluie_mesuree(serie, heures) -> list[dict]:
    """Par heure affichée : heures mesurées sur les 48 dernières, dont par le radar."""
    s = pd.Series(serie.pluie_source.values, index=pd.DatetimeIndex(serie.heure.values))
    n = {c: (s >= v).rolling(48, min_periods=1).sum() for c, v in (("mesurees", mesures.STATIONS), ("radar", mesures.RADAR))}
    return [{c: int(x[h]) for c, x in n.items()} for h in pd.DatetimeIndex(heures)]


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
        if req.url.path.startswith("/api/") and not req.url.path.startswith("/api/carte/") and page_perimee(req.headers):
            return JSONResponse({"detail": "Cette page est d'une ancienne version : rechargez-la avec Ctrl+Maj+R "
                                           "(Cmd+Maj+R sur Mac)."}, 409)
        r = await suite(req)
        if r.headers.get("content-type", "").startswith("text/html"):
            r.headers["Cache-Control"] = "no-cache"      # sinon le navigateur peut garder la page d'avant une mise à jour
        return r

    @app.exception_handler(ValueError)
    @app.exception_handler(terrain.ErreurTerrain)
    async def erreur(_, e):
        return JSONResponse({"detail": str(e)}, 422)

    @lru_cache(1)
    def couches():
        return terrain.charger(cfg, zone)

    modeles, n_modeles = archive.modeles(cfg), len(archive.modeles(cfg))

    @lru_cache(2 * n_modeles)
    def _serie(modele, _cle):
        return grille.segment_continu(archive.serie(cfg, modele=modele), vent100=False)

    def serie(modele):
        return _serie(modele, _cle_serie(modele))

    def _cle_serie(modele):
        return (*((p.name, p.stat().st_mtime_ns) for p in archive.lister(cfg, modele)), *mesures.empreinte_fichiers(cfg))

    @lru_cache(2 * n_modeles)
    def _catalogue(modele, _cle, heures):
        nom = None if modele == archive.AROME else modeles[modele]
        return {c["id"]: c for c in (*rendu.CATALOGUE, *donnees.catalogue(serie(modele), heures, couches(), nom))}

    def catalogue(modele):
        return _catalogue(modele, _cle_serie(modele), tuple(resultat(modele)[0]["heures"]))

    @lru_cache(4)
    def champ_terrain(couche, vue):
        return donnees.champ_terrain(couches(), couche, vue)

    def decrire(couche, vue, k, modele):
        """Description d'une couche, après contrôle de la demande."""
        d = catalogue(modele).get(couche)
        if d is None or vue not in [v["id"] for v in d["vues"]] or not 0 <= k < len(resultat(modele)[0]["heures"]):
            raise HTTPException(404, "Carte inconnue")
        return d

    @lru_cache(2 * n_modeles)
    def _resultat(modele, _chemin, _date):
        return grille.dernier(cfg, zone, modele)

    def resultat(modele):
        archive.verifier_modele(cfg, modele)
        d = sorted(grille.dossier(cfg, zone, modele).glob("run_*/meta.json"))
        return _resultat(modele, str(d[-1]), d[-1].stat().st_mtime_ns) if d else grille.dernier(cfg, zone, modele)

    def etat_calcul():
        p = calcul["processus"]
        if p is not None and p.poll() is not None:
            calcul["erreur"] = _fin(calcul["journal"]) if p.returncode else None
            calcul["processus"] = p = None
        return {"en_cours": p is not None, "erreur": calcul["erreur"]}

    def lancer(modele):
        """Recalcule les cartes d'un modèle en arrière-plan ; /api/etat en donne l'avancement."""
        with verrou:
            if etat_calcul()["en_cours"]:
                return False
            calcul["erreur"], calcul["journal"] = None, tempfile.TemporaryFile()
            calcul["processus"] = subprocess.Popen(
                [sys.executable, "-m", "bleau.cli", "calculer", "--zone", zone, "--modele", modele], cwd=config.RACINE,
                stdout=subprocess.DEVNULL, stderr=calcul["journal"])
            return True

    @app.get("/api/etat")
    def etat(modele: str = archive.AROME):
        m, _ = resultat(modele)
        prets = grille.calcules(cfg, zone)
        x0, y0, x1, y1 = m["emprise"]
        lon, lat = Transformer.from_crs(m["crs"], 4326, always_xy=True).transform(
            [x0, x1, x1, x0], [y1, y1, y0, y0])
        donnees_lues = hashlib.sha1(repr(_cle_serie(modele)).encode()).hexdigest()[:12]
        return {**m, "modele": modele, "version": f"{m['run']}-{m['calcule_le']}-{donnees_lues}",
                "modeles": [{"id": i, "nom": n, "calcule": i in prets} for i, n in modeles.items()],
                "coins": [[a, b] for a, b in zip(lon, lat)], "couches": list(catalogue(modele).values()),
                "stations_a_jour": not cfg["mesures"]["actif"] or m.get("stations_ecartees", []) == mesures.ecartees(cfg),
                "calcul": etat_calcul()}

    @app.post("/api/calcul", status_code=202)
    def recalculer(modele: str = archive.AROME):
        archive.verifier_modele(cfg, modele)
        if not lancer(modele):
            raise HTTPException(409, "Un calcul est déjà en cours")
        return {"modele": modele}

    @app.get("/api/stations")
    def lire_stations():
        _, lats, _, lons = openmeteo._indices(cfg)
        passe = pd.date_range(end=pd.Timestamp.now("UTC").tz_localize(None).floor("h"), periods=48, freq="h")
        radar = np.isfinite(mesures.pluie_radar(cfg, passe, lats, lons)).all((1, 2))
        return {"actif": cfg["mesures"]["actif"], "minimum": cfg["mesures"]["stations_min"], "radar_48h": int(radar.sum()),
                "stations": mesures.resumer_stations(cfg, lats, lons)}

    @app.put("/api/stations/{id_}")
    def choisir_station(id_: str, s: Station):
        if not mesures.activer(cfg, id_, s.active):
            raise HTTPException(404, "Station inconnue")
        return lire_stations()

    @app.get("/api/carte/{couche}/{vue}/{k}.png")
    def carte(couche: str, vue: str, k: int, ouest: float, sud: float, est: float, nord: float,
              l: int, h: int, densite: float = 1.0, modele: str = archive.AROME):
        m, r = resultat(modele)
        desc = decrire(couche, vue, k, modele)
        if not (-180 <= ouest < est <= 180 and -85 <= sud < nord <= 85 and l > 0 and h > 0
                and l * h <= rendu.MAX_PIXELS and 0.5 <= densite <= 4):
            raise HTTPException(422, "Cadre de carte invalide")
        cadre = ouest, sud, est, nord
        if couche in donnees.CHAMPS_METEO:
            s = serie(modele)
            png = donnees.image_meteo(donnees.champ_meteo(s, couche, m["heures"][k]), desc, s.lat.values, s.lon.values,
                                      cadre, l, h, densite)
        elif couche in donnees.CHAMPS_TERRAIN:
            t = couches()
            png = donnees.image_terrain(champ_terrain(couche, vue), desc, rendu.positions(
                tuple(t["emprise"]), cfg["terrain"]["crs"], t["altitude"].shape, cadre, l, h))
        else:
            png = rendu.image(m, r, couche, vue, k, cadre, l, h, densite)
        return Response(png, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=86400"})

    def localiser(lat, lon):
        x, y = Transformer.from_crs(4326, cfg["terrain"]["crs"], always_xy=True).transform(lon, lat)
        x0, y0, x1, y1 = couches()["emprise"]
        if not (x0 <= x < x1 and y0 < y <= y1):
            raise ValueError(f"Le point {lat:.4f}, {lon:.4f} est hors de la zone calculée "
                             f"(zone {zone}). Choisissez un point dans le cadre de la carte.")

    @app.get("/api/valeur")
    def valeur(couche: str, vue: str, k: int, lat: float, lon: float, modele: str = archive.AROME):
        """Valeur de la couche affichée et score du bloc sous le curseur ; null si rien n'est connu."""
        (m, r), desc = resultat(modele), decrire(couche, vue, k, modele)
        x, y = Transformer.from_crs(4326, m["crs"], always_xy=True).transform(lon, lat)
        x0, _, _, y1 = m["emprise"]
        (ny, nx), i, j = m["forme"], (y1 - y) // m["resolution"], (x - x0) // m["resolution"]
        dedans = 0 <= i < ny and 0 <= j < nx                       # faux aussi pour un point infini
        actifs, p, ici = r["actifs"], 0, None
        if dedans:
            plat = int(i) * nx + int(j)
            p = int(np.searchsorted(actifs, plat))
            if p < len(actifs) and actifs[p] == plat:
                ici = {n: np.asarray(v[k:k + 1, ..., p:p + 1]) for n, v in r.items() if n != "actifs"}

        def lire(c, v):
            if ici is None:
                return None
            return float(rendu.choisir_vue(ici, c, v, 0)[0][0]) * (rendu.VENT_MAX if c == "vent" else 1)

        v, texte = None, ""
        if couche in donnees.CHAMPS_METEO:
            s = serie(modele)
            champ = donnees.champ_meteo(s, couche, m["heures"][k])
            if champ is not None:
                v = donnees.valeur_meteo(champ[0], s.lat.values, s.lon.values, lat, lon)
                if couche == "meteo_strd" and bool(s.strd_estime.sel(heure=np.datetime64(m["heures"][k], "ns"))):
                    texte = "estimé, non fourni par le modèle"
                elif couche == "meteo_pluie":
                    texte = ORIGINES[int(s.pluie_source.sel(heure=np.datetime64(m["heures"][k], "ns")))]
        elif couche in donnees.CHAMPS_TERRAIN:
            if dedans:
                v = float(champ_terrain(couche, vue)[int(i), int(j)])
                if couche == "arbres_type":
                    texte = desc["categories"][int(v)]["nom"]
        else:
            v = lire(couche, vue)
        return {"valeur": None if v is None or np.isnan(v) else round(v, 3), "texte": texte,
                "score": lire("score_v1", "meilleure")}

    @app.get("/api/coordonnees")
    def lire_coordonnees(q: str):
        lat, lon = coordonnees.lire(q)
        localiser(lat, lon)
        return {"lat": lat, "lon": lon}

    @app.get("/api/point")
    def point(lat: float, lon: float, modele: str = archive.AROME):
        localiser(lat, lon)
        m, _ = resultat(modele)
        s = serie(modele)
        if modele == archive.AROME:
            grille.verifier_vent100(s, cfg["amorcage"]["jours"])
        d = simulation.simuler_point(cfg, grille.segment_continu(s), couches(), lat, lon)
        eau, toutes = simulation.pluie_recue(d, cfg), d.heure.values       # avant de couper l'historique
        vues = np.isin(toutes, np.array(m["heures"], "datetime64[ns]"))
        d = d.isel(heure=vues)
        # Composantes et états : départ le plus pessimiste, comme la couleur de la carte.
        pire = d.score.argmin("depart")
        p = d.isel(depart=pire)
        x, y = Transformer.from_crs(4326, cfg["terrain"]["crs"], always_xy=True).transform(lon, lat)
        lieu = simulation.lieu_au_point(couches(), x, y)
        faces = {n: _liste(p[v]) for n, v in {
            "Ts": "Ts", "W": "W", "sec_film": "sec_film",
            "sec_cond": "sec_cond", "soleil": "sw_face", "vent": "u_loc_face",
            "f_face": "f_face_face", "pluie": "pluie_face", "score": "score_min", "score_max": "score_max",
            "sechage": "temps_sechage"}.items()}
        faces |= {f"pluie_{n}": _liste(eau[n][vues], c) for n, c in (("cumul", 3), ("poussee", 2), ("origine", 0))}
        return {
            "modele": {"id": modele, "nom": modeles[modele]}, "lat": lat, "lon": lon, "faces": list(FACES),
            "heures": [str(h)[:19] for h in d.heure.values],
            "par_face": faces,
            "pluie_mesuree": _pluie_mesuree(s, d.heure.values),
            "fin_pluie": [[str(toutes[i])[:19] if i >= 0 else None for i in l] for l in eau["fin"][vues]], "incertain": d.incertain.values.tolist(),
            "verglas": p.verglas.values.tolist(),
            "meteo": {"t_arome": _liste(d.arome_t), "hr_arome": _liste(100 * d.arome_ea / es_kpa(d.arome_t)),
                      "f_foret": _liste(d.f_foret), "t": _liste(d.air_t), "hr": _liste(100 * d.air_ea / es_kpa(d.air_t)),
                      "rosee": _liste(point_de_rosee(d.air_ea.values)), "pluie": _liste(d.air_pluie),
                      "pluie_sol": _liste(d.pluie_sol), "ssrd": _liste(d.air_ssrd), "strd": _liste(d.air_strd)},
            "vent": {"arome": _liste(d.vitesse), "origine": _liste(d.origine, 0), "local": _liste(d.u_site),
                     "origine_locale": _liste(d.origine_locale, 0),
                     "f_relief": _liste(d.f_relief), "f_couvert": _liste(d.f_couvert), "f_pente": _liste(d.f_pente)},
            "soleil": {"visible": [None if np.isnan(v) else bool(v) for v in d.soleil_visible.values],
                       "tau_direct": _liste(d.tau_direct), "tau_diffus": _liste(d.tau_diffus)},
            "score_v0": _liste(d.score_v0),
            "terrain": {"altitude": round(float(lieu["altitude"][0])), "svf": round(float(lieu["svf"][0]), 3),
                        "couvert_local": round(float(lieu["couvert_local"][0]), 2),
                        "type": terrain.TYPES[int(lieu["type"][0])]},
            "seuil_sec": cfg["score"]["seuil_sec"],
            **{n: cfg["score"][n] for n in ("marge_rosee", "rosee_sec", "rosee_motif")},
        }

    @app.get("/api/comparaison")
    def comparer(lat: float, lon: float, modele: str = archive.AROME):
        """Le point avec chaque autre modèle, aux heures de la carte. Séparé de /api/point, qui reste rapide.

        Le modèle affiché garde sa place dans la liste, sans valeurs : /api/point les donne déjà.
        """
        localiser(lat, lon)
        heures, r = resultat(modele)[0]["heures"], []
        for id_, nom in modeles.items():
            d = {"id": id_, "nom": nom, "affiche": id_ == modele, "motif": None}
            if id_ == modele:
                r.append(d)
                continue
            try:
                s = comparaison.preparer(serie(id_), pd.DatetimeIndex(heures))
                run = archive.lister(cfg, id_)[-1].stem.split("_")[1]
                v = comparaison.simuler(cfg, s, couches(), lat, lon, pd.DatetimeIndex(heures))
                d |= {"run": pd.Timestamp(run).isoformat(), "couvert": v.pop("couvert").tolist(),
                      **{n: _liste(a) for n, a in v.items()}}
            except ValueError as e:                  # un modèle absent n'empêche pas de lire les autres
                d["motif"] = str(e)
            r.append(d)
        return {"heures": [h[:19] for h in heures], "modeles": r}

    @app.get("/api/blocs")
    def lire_blocs():
        return FileResponse(blocs.FICHIER, headers={"Cache-Control": "no-cache"})     # sinon la page garderait les anciens

    @app.get("/api/lieux")
    def lire_lieux():
        return lieux.lister(cfg)

    def enregistrer_lieu(l: Lieu, id_=None):
        lat, lon = coordonnees.lire(l.coordonnees)
        localiser(lat, lon)
        id_ = lieux.enregistrer(cfg, l.nom, lat, lon, id_)
        if id_ is None:
            raise HTTPException(404, "Lieu introuvable")
        return {"id": id_, "lat": round(lat, 6), "lon": round(lon, 6)}

    @app.post("/api/lieux")
    def ajouter_lieu(l: Lieu):
        return enregistrer_lieu(l)

    @app.put("/api/lieux/{id_}")
    def modifier_lieu(id_: int, l: Lieu):
        return enregistrer_lieu(l, id_)

    @app.delete("/api/lieux/{id_}")
    def supprimer_lieu(id_: int):
        if not lieux.supprimer(cfg, id_):
            raise HTTPException(404, "Lieu introuvable")
        return {"supprime": id_}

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
        lancer(archive.AROME)
        return {"run": ds.attrs["run"], "echeances": len(ds.heure), "strd": ds.attrs["strd_origine"]}

    def precharger():
        """Lit météo et terrain, gardés ensuite en mémoire : le premier changement de modèle est alors rapide."""
        catalogue(archive.AROME)
        for modele in modeles:
            try:
                serie(modele)
            except ValueError:                       # pas encore archivé : dit sur la fiche
                pass

    app.state.precharger = precharger

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True))
    return app
