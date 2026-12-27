"""Images de contrôle des couches de terrain, avec des repères connus (IGN, BD TOPO)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

from . import terrain as t

# Lambert-93 (BD TOPO V3), puis côté de l'étiquette : g/d (gauche, droite), h/b (haut, bas)
REPERES = {
    "Bas Cuvier": (673312, 6816382, "gh"), "Cuvier Rempart": (673996, 6816200, "gb"),
    "Barbizon": (670767, 6816179, "dh"), "Apremont": (673009, 6815059, "dh"),
    "Apremont Bizons": (671953, 6815084, "gh"), "Les Sablons": (669933, 6812148, "gb"),
    "Isatis": (670395, 6812291, "dh"), "La Cuisinière": (671693, 6812298, "dh"),
    "Ermitage de Franchard": (672768, 6812176, "gb"), "Gorges du Houx": (673809, 6811851, "gb"),
}
BLEU = LinearSegmentedColormap.from_list("bleu", ["#eef5fd", "#7fb3ee", "#257de0", "#0b3a75"])
ENCRE, GRIS = "#191919", "#666666"
TEINTES = {t.OUVERT: "#e4e4e4", t.FEUILLU: "#00b894", t.RESINEUX: "#257de0", t.MIXTE: "#f47230"}


def _photo(cfg, e):
    r = t._get(cfg["terrain"]["wms"], {
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "STYLES": "normal",
        "LAYERS": "HR.ORTHOIMAGERY.ORTHOPHOTOS", "CRS": "EPSG:2154", "FORMAT": "image/jpeg",
        "BBOX": ",".join(map(str, e)), "WIDTH": 1600, "HEIGHT": 1600})
    return plt.imread(io.BytesIO(r.content), format="jpeg")


def _planche(e, panneaux, chemin):
    etendue = (e[0] / 1000, e[2] / 1000, e[1] / 1000, e[3] / 1000)
    lignes = len(panneaux) // 2
    fig, axes = plt.subplots(lignes, 2, figsize=(15, 6.7 * lignes + 0.4), layout="constrained")
    for ax, (titre, img, opt) in zip(axes.flat, panneaux):
        unite, legende = opt.pop("unite", None), opt.pop("legende", None)
        im = ax.imshow(img, extent=etendue, interpolation="nearest", **opt)
        for nom, (x, y, cote) in REPERES.items():
            gauche, bas = cote[0] == "g", cote[1] == "b"
            ax.plot(x / 1000, y / 1000, "o", ms=7, mfc=ENCRE, mec="white", mew=1.6)
            ax.annotate(nom, (x / 1000, y / 1000), (-8 if gauche else 8, -14 if bas else 7), textcoords="offset points",
                        ha="right" if gauche else "left", fontsize=10, color=ENCRE,
                        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})
        ax.set_xlim(etendue[:2])
        ax.set_ylim(etendue[2:])
        ax.set_title(titre, loc="left", fontsize=13, color=ENCRE)
        ax.tick_params(labelsize=9, colors=GRIS)
        ax.ticklabel_format(useOffset=False, style="plain")
        for s in ax.spines.values():
            s.set_visible(False)
        if unite:
            fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01).set_label(unite, color=GRIS)
        if legende:
            ax.legend(handles=legende, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False)
    fig.supxlabel("Lambert-93 (km). Sources : IGN, LiDAR HD, BD Forêt V2, BD TOPO, BD ORTHO — Licence Ouverte 2.0",
                  fontsize=10, color=GRIS)
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return chemin


def images(cfg, zone="pilote"):
    c, dossier = t.charger(cfg, zone), cfg["chemins"]["donnees"] / "terrain" / zone
    e = tuple(int(v) for v in c["emprise"])
    bandes = {"cmap": BLEU, "vmin": 0, "vmax": 1, "unite": "fraction couverte (0 à 1)"}
    presents = [Patch(fc=TEINTES[k], label=f"{n} ({(c['type'] == k).mean():.0%})") for k, n in t.TYPES.items()]
    a = _planche(e, [
        ("Photo aérienne (repère, hors modèle)", _photo(cfg, e), {}),
        ("Altitude", c["altitude"], {"cmap": BLEU, "unite": "m"}),
        ("Couvert local : arbres > 3 m dans un rayon de 20 m", c["couvert_local"], dict(bandes)),
        ("Type de forêt (BD Forêt V2)", c["type"],
         {"cmap": ListedColormap(list(TEINTES.values())), "vmin": -0.5, "vmax": 3.5, "legende": presents}),
    ], dossier / "controle_1_sol_foret.png")
    pas = c["horizon"].shape[0] // 36
    sud = c["horizon"][[k * pas for k in range(12, 25)]].mean(0)
    b = _planche(e, [
        ("Horizon du relief vers le sud (moyenne azimuts 120° à 240°)", sud,
         {"cmap": BLEU, "vmin": 0, "vmax": 15, "unite": "degrés (saturé à 15)"}),
        ("Part de ciel masquée par le relief", 1 - c["svf"],
         {"cmap": BLEU, "vmin": 0, "vmax": np.percentile(1 - c["svf"], 99.5), "unite": "1 - svf"}),
        ("Couvert amont par vent d'ouest (100 m côté ouest)", c["couvert_amont"][6], dict(bandes)),
        ("Couvert amont par vent de nord-est (100 m côté nord-est)", c["couvert_amont"][1], dict(bandes)),
    ], dossier / "controle_2_horizon_vent.png")
    return [a, b]


def carte_vent(cfg, zone="pilote", force=8.0, date=None):
    """Vent au niveau du bloc (dessus) pour un vent à 100 m uniforme, d'ouest puis de nord-est."""
    from . import forcages as fo
    c, dossier = t.charger(cfg, zone), cfg["chemins"]["donnees"] / "terrain" / zone
    forme, n = c["altitude"].shape, c["altitude"].size
    lieu = {k: c[k].reshape(-1, n) if c[k].ndim == 3 else c[k].ravel() for k in t.COUCHES}
    date = date or pd.Timestamp.now()
    panneaux, r = [], {}
    for nom, az in (("ouest", 270), ("nord-est", 45)):
        a = np.radians(az)
        v = fo.vent(np.full(n, -force * np.sin(a)), np.full(n, -force * np.cos(a)), lieu, date, cfg)
        r[nom] = v["u_loc"][0].reshape(forme)
        panneaux.append((f"Vent de {nom}" if nom != "ouest" else "Vent d'ouest", r[nom], {
            "cmap": BLEU, "vmin": 0, "vmax": 0.4 * force,           # au-delà : plaine, sans intérêt ici
            "unite": f"m/s au niveau du bloc, pour {force:g} m/s à 100 m (saturé à {0.4 * force:g})"}))
    return _planche(tuple(int(x) for x in c["emprise"]), panneaux, dossier / "carte_vent.png"), r


# --- Séchage ------------------------------------------------------------------

VENTS = (0.2, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0)
EXPOSITIONS = {"soleil (450 W/m²)": 450.0, "ombre (30 W/m²)": 30.0}
REFERENCE = {"hr": 75.0, "t": 8.0}
SENSIBILITE = {"hr": (50.0, 75.0, 90.0), "Wmax": (0.1, 0.2, 0.5), "t": (2.0, 8.0, 20.0)}
UNITE = {"hr": "%", "Wmax": "mm", "t": "°C"}
TITRE = {"hr": "Humidité de l'air", "Wmax": "Eau à évaporer", "t": "Température de l'air"}


def sechage(cfg):
    """{(paramètre, valeur, exposition): durées en h pour VENTS}, pas de 1 min."""
    from . import rocher
    s, r = rocher.parametres_score(cfg), {}
    for nom, valeurs in SENSIBILITE.items():
        for v in valeurs:
            air = {**REFERENCE, **({nom: v} if nom in REFERENCE else {})}
            p = rocher.parametres(cfg, **({} if nom in REFERENCE else {nom: v}))
            for e, sw in EXPOSITIONS.items():
                r[nom, v, e] = [rocher.duree_sechage(air["t"], air["hr"], sw, u, 60.0, p, s, cfg["score"]["seuil_sec"])
                                for u in VENTS]
    return r


def figure_sechage(cfg, chemin):
    r = sechage(cfg)
    teintes = ("#f47230", "#257de0", "#00b894")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained", sharex=True, sharey="row")
    for lig, e in zip(axes, EXPOSITIONS):
        for ax, (nom, valeurs) in zip(lig, SENSIBILITE.items()):
            for v, c in zip(valeurs, teintes):
                ref = v == {**REFERENCE, **cfg["rocher"]}[nom]
                ax.plot(VENTS, r[nom, v, e], "-o", color=c, lw=2, ms=6, mec="white", mew=1,
                        label=f"{v:g} {UNITE[nom]}" + (" (référence)" if ref else ""))
            ax.set_title(f"{TITRE[nom]}, {e}", loc="left", fontsize=12, color=ENCRE)
            ax.grid(axis="y", color="#e4e4e4", lw=0.8)
            ax.tick_params(colors=GRIS, labelsize=9)
            for k, sp in ax.spines.items():
                sp.set_visible(k == "bottom")
            ax.legend(frameon=False, fontsize=10)
        lig[0].set_ylim(0, 1.05 * np.nanmax([np.nanmax(d) for (_, _, x), d in r.items() if x == e]))
        lig[0].set_ylabel("durée de séchage (h)", color=GRIS)
    fig.supxlabel("vent au niveau de la face (m/s). Référence : air à 8 °C et 75 %, 0,2 mm d'eau", color=GRIS)
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return r
