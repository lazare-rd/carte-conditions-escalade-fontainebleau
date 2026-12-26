"""Images de contrôle des couches de terrain, avec des repères connus (IGN, BD TOPO)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    fig, axes = plt.subplots(2, 2, figsize=(15, 13.4), layout="constrained")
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
