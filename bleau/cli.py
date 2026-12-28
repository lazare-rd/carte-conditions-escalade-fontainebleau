"""Commandes : python -m bleau.cli <commande>"""
from __future__ import annotations

import argparse
import fcntl
import logging
import socket
import sys
import threading

import numpy as np

from . import config
from .meteo import archive


def _verrou(cfg, nom="telechargement"):
    """Une seule instance à la fois (deux crons qui se chevauchent)."""
    d = cfg["chemins"]["donnees"]
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f".verrou_{nom}", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Déjà en cours : {nom}")
    return f


def _autres_modeles(cfg, jours):
    from .meteo.modeles import completer
    for modele, n in completer(cfg, jours).items():
        print(f"{cfg['comparaison'][modele]['nom']} : {n if isinstance(n, str) else f'{n} run(s) ajoutés'}")


def _mesurer(cfg, jours=None):
    from .meteo.mesures import completer
    try:
        with _verrou(cfg, "mesures"):
            print(completer(cfg, jours))
    except SystemExit as e:                          # `mesurer` tourne aussi toutes les 5 min, à part
        print(e)


def _tableau(ds, titre):
    print(titre)
    print(f"  {'variable':<8}{'unité':<8}{'min':>9}{'moyenne':>10}{'max':>9}   valeurs absentes")
    for n, u in archive.UNITES.items():
        v = ds[n].values
        if np.isnan(v).all():
            print(f"  {n:<8}{u:<8}{'–':>9}{'–':>10}{'–':>9}   {v.size}/{v.size}")
            continue
        print(f"  {n:<8}{u:<8}{np.nanmin(v):>9.2f}{np.nanmean(v):>10.2f}{np.nanmax(v):>9.2f}"
              f"   {int(np.isnan(v).sum())}/{v.size}")
    vent = np.hypot(ds.u10, ds.v10)
    print(f"  {'vent':<8}{'m/s':<8}{float(vent.min()):>9.2f}{float(vent.mean()):>10.2f}{float(vent.max()):>9.2f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="bleau")
    p.add_argument("--config")
    s = p.add_subparsers(dest="cmd", required=True)
    t = s.add_parser("telecharger", help="archive les derniers runs AROME de Météo-France (cron)")
    t.add_argument("--jours", type=int, help="remonte plus loin (amorçage, environ 110 Mo par run)")
    a = s.add_parser("amorcer", help="récupère l'historique depuis l'archive publique Open-Meteo")
    a.add_argument("--jours", type=int)
    s.add_parser("mesurer", help="ajoute la pluie mesurée : stations, et radar avec une clé Météo-France (cron, 5 min)")
    i = s.add_parser("importer", help="importe un GRIB1/GRIB2")
    i.add_argument("fichier")
    r = s.add_parser("resume", help="variables, unités, min/max d'un run ou de l'historique")
    r.add_argument("--run", help="fichier .nc ; par défaut le dernier run archivé")
    r.add_argument("--modele", default=archive.AROME, help="arome0025 (défaut), icond2 ou dmi")
    g = s.add_parser("terrain", help="calcule les couches de terrain (une seule fois)")
    g.add_argument("--zone", choices=("pilote", "complete"), help="par défaut : `emprise` de config.yaml")
    g.add_argument("--estimer", action="store_true", help="affiche seulement le volume à télécharger")
    g.add_argument("--confirmer", action="store_true", help="obligatoire pour la zone complète")
    k = s.add_parser("calculer", help="cartes horaires du dernier run archivé de chaque modèle")
    k.add_argument("--zone", choices=("pilote", "complete"), help="par défaut : `emprise` de config.yaml")
    k.add_argument("--modele", help="un seul modèle : arome0025, icond2 ou dmi ; par défaut, tous")
    k.add_argument("--tout", action="store_true", help="ignore les états sauvegardés")
    s.add_parser("blocs", help="met à jour les blocs (6c et plus) et les secteurs de Boolder")
    s.add_parser("servir", help="lance l'application sur http://127.0.0.1")
    s.add_parser("evaluer", help="compare les scores V0 et V1 aux observations de terrain")
    s.add_parser("vent", help="recalcule le vent local après un changement de réglage, avec une image")
    s.add_parser("sechage", help="durées de séchage selon le vent, et sensibilité aux paramètres")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = config.charger(a.config)
    zone = getattr(a, "zone", None) or cfg["emprise"]
    try:
        if a.cmd == "telecharger":
            from .meteo.openmeteo import completer_vent100
            from .meteo.telechargement import telecharger_recents
            with _verrou(cfg):
                faits = telecharger_recents(cfg, jours=a.jours)
                n = completer_vent100(cfg, a.jours)
                _autres_modeles(cfg, a.jours)
            _mesurer(cfg, a.jours)
            print(f"{len(faits)} run(s) récents dans l'archive, vent à 100 m ajouté à {n} run(s)")
            return 0 if faits else 1
        if a.cmd == "amorcer":
            from .meteo.openmeteo import amorcer, completer_vent100
            with _verrou(cfg):
                print(amorcer(cfg, a.jours))
                print(f"Vent à 100 m ajouté à {completer_vent100(cfg, a.jours)} run(s)")
                _autres_modeles(cfg, a.jours)
            _mesurer(cfg, a.jours)
        elif a.cmd == "mesurer":
            _mesurer(cfg)
        elif a.cmd == "importer":
            from .meteo.grib import importer
            runs = archive.lister(cfg)
            ds = importer(a.fichier, cfg, archive.lire(runs[-1]).alt if runs else None)
            print(archive.ecrire(ds, archive.chemin_run(cfg, ds.attrs["run"], "import")))
        elif a.cmd == "terrain":
            from . import terrain
            v = terrain.estimer(cfg, zone)
            print(f"Zone {zone} : {v['km2']:.0f} km², {v['tuiles']} tuiles, {v['mo']:.0f} Mo à télécharger")
            if zone == "complete" and not (a.confirmer or a.estimer):
                raise ValueError("ajoutez --confirmer pour lancer la zone complète")
            if not a.estimer:
                print(terrain.construire(cfg, zone))
                from .apercu import images
                print(*images(cfg, zone), sep="\n")
        elif a.cmd == "blocs":
            from .blocs import mettre_a_jour
            print(f"{mettre_a_jour()} blocs à partir de 6c")
        elif a.cmd == "calculer":
            from . import grille
            if a.modele:
                archive.verifier_modele(cfg, a.modele)
            code = 0
            with _verrou(cfg, "calcul"):
                prete = grille.preparer(cfg, zone)
                for modele, nom in archive.modeles(cfg).items():
                    if a.modele not in (None, modele):
                        continue
                    try:
                        m = grille.calculer(cfg, zone, not a.tout, modele, prete)
                    except (ValueError, OSError) as e:       # un modèle en panne n'empêche pas les autres
                        print(f"Erreur, {nom} : {e}", file=sys.stderr)
                        code = 2
                        continue
                    print(f"{nom}, run {m['run']}Z : {len(m['heures'])} cartes horaires en {m['duree_s']} s "
                          f"(reprise : {m['repris_de'] or 'non'})", flush=True)
            return code
        elif a.cmd == "servir":
            import uvicorn

            from .api import creer, verifier_interface
            verifier_interface()
            with socket.socket() as c:
                if c.connect_ex(("127.0.0.1", cfg["serveur"]["port"])) == 0:
                    raise ValueError(f"le port {cfg['serveur']['port']} est déjà pris, sans doute par une ancienne application "
                                     "restée ouverte : arrêtez-la (Ctrl+C dans son terminal), ou changez `serveur: port`")
            print(f"Application : http://127.0.0.1:{cfg['serveur']['port']}")
            app = creer(cfg, zone)

            def precharger():
                try:
                    app.state.precharger()
                except Exception as e:               # la page affichera la même erreur
                    print(f"Données non prêtes : {e}", file=sys.stderr)

            threading.Thread(target=precharger, daemon=True).start()
            uvicorn.run(app, host="127.0.0.1", port=cfg["serveur"]["port"], log_level="warning")
        elif a.cmd == "evaluer":
            from . import observations
            df = observations.comparer(cfg, zone)
            print(observations.texte(observations.bilan(df)))
            if len(df):
                f = cfg["chemins"]["donnees"] / "evaluation.csv"
                df.to_csv(f, index=False)
                print(f"Détail : {f}")
        elif a.cmd == "vent":
            from . import vent
            from .apercu import carte_vent
            vent.construire(cfg, zone)
            print(carte_vent(cfg, zone)[0])
        elif a.cmd == "sechage":
            from . import apercu
            f = cfg["chemins"]["donnees"] / "sechage.png"
            r = apercu.figure_sechage(cfg, f)
            print("Durée de séchage (h), référence : air à 8 °C et 75 %, Wmax du config.yaml. Vent sur la face (m/s) :")
            print(" " * 32 + "".join(f"{u:>7g}" for u in apercu.VENTS))
            for (nom, v, e), d in r.items():
                print(f"{nom:<5}{v:<9g}{e:<18}" + "".join(f"{x:>7.1f}" for x in d))
            print(f)
        elif a.cmd == "resume":
            archive.verifier_modele(cfg, a.modele)
            runs = archive.lister(cfg, a.modele)
            if not a.run and not runs:
                raise ValueError("Aucun run archivé")
            ds = archive.lire(a.run or runs[-1])
            _tableau(ds, f"Run {ds.attrs['run']}Z — source {ds.attrs['source']}, "
                         f"infrarouge : {ds.attrs['strd_origine']}, {len(ds.heure)} échéances")
            h = archive.serie(cfg, modele=a.modele)
            _tableau(h, f"\nHistorique {h.heure.values[0]!s:.16} → {h.heure.values[-1]!s:.16} UTC "
                        f"({len(h.heure)} h, {len(runs)} runs)")
            m = h.attrs["heures_manquantes"]
            n = [int((h.pluie_source == k).sum()) for k in (2, 1)]
            print(f"  pluie mesurée : {n[0]} h par le radar, {n[1]} h par les stations")
            print(f"  heures incomplètes : {len(m)} {m[:12]}")
    except (ValueError, OSError, RuntimeError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
