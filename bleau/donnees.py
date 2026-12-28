"""Données d'entrée du modèle, affichables sur la carte : météo AROME, arbres, relief.

Les valeurs sont celles que lit le modèle. La météo garde ses mailles d'origine (0,025°, environ
2,5 km), sans interpolation ni correction d'altitude ou de forêt.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

from . import terrain

DIRECTIONS = ("nord", "nord-est", "est", "sud-est", "sud", "sud-ouest", "ouest", "nord-ouest")
SECTEURS = [{"id": "dir_moyenne", "nom": "Toutes (moyenne)"},
            *({"id": f"dir_{k}", "nom": n.capitalize()} for k, n in enumerate(DIRECTIONS))]
SEULE = [{"id": "unique", "nom": "–"}]

# Une teinte par famille, du clair au foncé.
BLEU = ["#dcebfb", "#7fb3ee", "#257de0", "#0b3a75"]
ORANGE = ["#fde5cf", "#f5ab6c", "#d9661f", "#7c2f06"]
VERT = ["#e2f2e0", "#93cd90", "#3b9447", "#0d4a22"]
BRUN = ["#f3e9da", "#d3b184", "#9c6b3a", "#4c2c10"]
TYPES = {terrain.OUVERT: "#e2e2e2", terrain.FEUILLU: "#00b894", terrain.RESINEUX: "#227ce3", terrain.MIXTE: "#f5712c"}

METEO, ARBRES, RELIEF = "Météo AROME (GRIB)", "Arbres (IGN)", "Relief (IGN)"
_MAILLE = "Valeur d'origine de chaque maille AROME (environ 2,5 km), avant toute correction."
# pas : arrondi des bornes de l'échelle ; zero : l'échelle part de 0.
CHAMPS_METEO = {
    "meteo_t": dict(nom="Température à 2 m", unite="°C", dec=1, couleurs=ORANGE, pas=1, zero=False, note=_MAILLE),
    "meteo_hr": dict(nom="Humidité relative à 2 m", unite="%", dec=0, couleurs=BLEU, pas=5, zero=False, note=_MAILLE),
    "meteo_vent": dict(nom="Vent à 10 m", unite="m/s", dec=1, couleurs=BLEU, pas=1, zero=True,
                       note=_MAILLE + " La flèche montre où va le vent."),
    "meteo_vent100": dict(nom="Vent à 100 m", unite="m/s", dec=1, couleurs=BLEU, pas=1, zero=True,
                          note="Vent AROME à 100 m au-dessus du sol, valeur d'origine de chaque maille (environ "
                               "2,5 km), copiée par Open-Meteo. La flèche montre où va le vent. "
                               "C'est lui que le modèle ramène au niveau du bloc."),
    "meteo_pluie": dict(nom="Pluie", unite="mm", dec=1, couleurs=BLEU, pas=1, zero=True,
                        note="Cumul de l'heure qui se termine, par maille d'environ 2,5 km. Heures passées : pluie mesurée, si "
                             "elle est connue. Sinon : pluie prévue."),
    "meteo_ssrd": dict(nom="Rayonnement solaire", unite="W/m²", dec=0, couleurs=ORANGE, pas=50, zero=True,
                       note=_MAILLE + " Moyenne de l'heure qui se termine."),
    "meteo_strd": dict(nom="Infrarouge du ciel", unite="W/m²", dec=0, couleurs=ORANGE, pas=10, zero=False,
                       note=_MAILLE + " Moyenne de l'heure qui se termine."),
}
VENTS = {"meteo_vent": ("u10", "v10"), "meteo_vent100": ("u100", "v100")}
_COUVERT_VENT = ("Vent à 1,5 m du sol, en part du vent à 100 m, quand il vient de la direction choisie. "
                 "48 % en terrain ouvert. Hauteur et densité des arbres, lisières comprises.")
CHAMPS_TERRAIN = {
    "arbres_type": dict(groupe=ARBRES, nom="Type de forêt", unite="", dec=0,
                        note="BD Forêt V2, au pas de 25 m. « Ouvert » : ni forêt ni bois."),
    "arbres_local": dict(groupe=ARBRES, nom="Couvert proche (20 m)", unite="%", dec=0, couleurs=VERT, min=0, max=100,
                         note="Part de la surface sous des arbres de plus de 3 m, dans un rayon de 20 m (LiDAR HD)."),
    "arbres_amont": dict(groupe=ARBRES, nom="Couvert à 100 m, par direction", unite="%", dec=0, couleurs=VERT,
                         min=0, max=100, vues=SECTEURS,
                         note="Même mesure à 100 m, dans la direction choisie. Sert à l'air sous les arbres."),
    "arbres_vent_ete": dict(groupe=ARBRES, nom="Vent restant sous les arbres, été", unite="%", dec=0, couleurs=VERT[::-1],
                            min=0, max=50, vues=SECTEURS, note=_COUVERT_VENT + " Feuillus en feuilles."),
    "arbres_vent_hiver": dict(groupe=ARBRES, nom="Vent restant sous les arbres, hiver", unite="%", dec=0,
                              couleurs=VERT[::-1], min=0, max=50, vues=SECTEURS,
                              note=_COUVERT_VENT + " Feuillus sans feuilles."),
    "relief_altitude": dict(groupe=RELIEF, nom="Altitude", unite="m", dec=0, couleurs=BRUN,
                            note="Moyenne du terrain (LiDAR HD ou RGE ALTI) sur 25 m."),
    "relief_horizon": dict(groupe=RELIEF, nom="Hauteur de l'horizon, par direction", unite="°", dec=1, couleurs=BRUN,
                           min=0, max=15, sature_max=True, vues=SECTEURS,
                           note="Angle sous lequel le relief cache le ciel et le soleil bas, moyen sur 45°. Sans les arbres."),
    "relief_vent": dict(groupe=RELIEF, nom="Effet du relief sur le vent", unite="×", dec=2, couleurs=BLEU,
                        min=0.2, max=1.6, vues=SECTEURS,
                        note="Quand le vent vient de la direction choisie. Plus de 1 : accéléré (crête). "
                             "Moins de 1 : freiné ou abrité."),
    "relief_ciel": dict(groupe=RELIEF, nom="Ciel visible", unite="%", dec=0, couleurs=BRUN[::-1], min=90, max=100,
                        sature_min=True, note="Part du ciel non cachée par le relief. Sans les arbres."),
}


def _meteo(ds, couche):
    if couche in VENTS:
        return np.hypot(*(ds[n].values for n in VENTS[couche]))
    return ds[{"meteo_t": "t2m"}.get(couche, couche[6:])].values


def catalogue(serie, heures, couches, modele=None) -> list[dict]:
    """Description des couches pour l'interface. modele : nom d'un autre modèle qu'AROME. Une échelle vaut pour toutes les heures affichées."""
    def note(id_, n):
        if modele is None:
            return n
        if id_ == "meteo_vent100":
            return (f"Vent {modele} à 100 m au-dessus du sol, ramené aux mailles d'AROME (environ 2,5 km). La flèche montre "
                    "où va le vent. C'est lui que le modèle ramène au niveau du bloc.")
        return n.replace(_MAILLE, f"Valeur {modele} ramenée aux mailles d'AROME (environ 2,5 km), avant toute autre correction.")

    r = []
    s = serie.sel(heure=serie.heure.isin(np.array(heures, "datetime64[ns]")))
    for id_, c in CHAMPS_METEO.items():
        v = _meteo(s, id_)
        v = v[np.isfinite(v)]
        lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 0.0)
        bas = 0.0 if c["zero"] else np.floor(lo / c["pas"]) * c["pas"]
        haut = max(np.ceil(hi / c["pas"]) * c["pas"], bas + c["pas"])
        r.append({"id": id_, "groupe": f"Météo {modele}" if modele else METEO, "vues": SEULE,
                  "min": bas, "max": haut, "note": note(id_, c["note"]),
                  **{k: c[k] for k in ("nom", "unite", "dec", "couleurs")}})
    for id_, c in CHAMPS_TERRAIN.items():
        d = {"id": id_, "vues": SEULE, **c}
        if id_ == "relief_altitude":
            d |= {"min": float(np.floor(couches["altitude"].min() / 10) * 10),
                  "max": float(np.ceil(couches["altitude"].max() / 10) * 10)}
        if id_ == "arbres_type":
            d["categories"] = [{"nom": terrain.TYPES[k].capitalize(), "couleur": v} for k, v in TYPES.items()]
        r.append(d)
    return r


def champ_terrain(couches, couche, vue) -> np.ndarray:
    """(ny, nx) dans l'unité affichée ; NaN là où la donnée n'est pas publiée."""
    if couche == "arbres_type":
        return couches["type"]
    if couche == "arbres_local":
        return 100 * couches["couvert_local"]
    if couche == "relief_altitude":
        return couches["altitude"]
    if couche == "relief_ciel":
        return 100 * couches["svf"]
    a = couches[{"arbres_amont": "couvert_amont", "relief_horizon": "horizon", "relief_vent": "f_relief",
                 "arbres_vent_ete": "couvert_ete", "arbres_vent_hiver": "couvert_hiver"}[couche]]
    if vue != "dir_moyenne":
        n, d = len(a), int(vue[4:]) * 45
        ecart = np.abs((np.arange(n) * 360 / n - d + 180) % 360 - 180)
        a = a[ecart < (1 if n == 8 else 22.5)]
    return a.mean(0, dtype="float32") * (100 if couche.startswith("arbres") else 1)


def champ_meteo(serie, couche, heure):
    """(valeurs (lat, lon), u, v du vent affiché) d'une heure, ou None si l'heure n'est pas archivée."""
    h = np.datetime64(pd.Timestamp(heure), "ns")
    if h not in serie.heure.values:
        return None
    ds = serie.sel(heure=h)
    return _meteo(ds, couche), *(ds[n].values for n in VENTS.get(couche, VENTS["meteo_vent"]))


def couleurs(valeurs, desc) -> np.ndarray:
    """(n + 1, 4) : couleur de chaque valeur à plat ; la dernière ligne et les NaN sont transparents."""
    v = np.asarray(valeurs, "float64").ravel()
    r = np.zeros((v.size + 1, 4), "uint8")
    ok = np.isfinite(v)
    hexa = [c["couleur"] for c in desc["categories"]] if "categories" in desc else desc["couleurs"]
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexa], float)
    if "categories" in desc:
        r[:-1][ok, :3] = rgb[v[ok].astype(int)]
    else:
        x = np.clip((v[ok] - desc["min"]) / (desc["max"] - desc["min"]), 0, 1) * (len(rgb) - 1)
        r[:-1][ok, :3] = np.stack([np.interp(x, np.arange(len(rgb)), rgb[:, k]) for k in range(3)], 1)
    r[:-1][ok, 3] = 255
    return r


def _png(rgb) -> bytes:
    f = io.BytesIO()
    (rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)).save(f, "PNG", compress_level=1)
    return f.getvalue()


def image_terrain(valeurs, desc, positions) -> bytes:
    return _png(couleurs(valeurs, desc)[positions])


def _indice(axe, x):
    """Indice de la maille qui contient x, -1 en dehors. axe : centres croissants, pas régulier."""
    i = np.floor((np.asarray(x) - axe[0]) / (axe[1] - axe[0]) + 0.5).astype(int)
    return np.where((i >= 0) & (i < len(axe)), i, -1)


def valeur_meteo(champ, lat_grille, lon_grille, lat, lon) -> float:
    i, j = int(_indice(lat_grille, lat)), int(_indice(lon_grille, lon))
    return float(champ[i, j]) if i >= 0 and j >= 0 else float("nan")


def image_meteo(champ, desc, lat, lon, cadre, l, h, densite=1.0) -> bytes:
    """Mailles AROME brutes, avec leur valeur, et une flèche pour le vent."""
    ouest, sud, est, nord = cadre
    versm = Transformer.from_crs(4326, 3857, always_xy=True)
    (x0, x1), (y0, y1) = versm.transform([ouest, est], [sud, nord])
    # Lignes et colonnes de Mercator suivent latitudes et longitudes.
    lats = versm.transform(np.zeros(h), y1 - (np.arange(h) + 0.5) / h * (y1 - y0), direction="INVERSE")[1]
    lons = ouest + (np.arange(l) + 0.5) / l * (est - ouest)
    i, j = _indice(lat, lats)[:, None], _indice(lon, lons)[None]
    if champ is None:
        return _png(np.zeros((h, l, 4), "uint8"))
    v, ux, vy = champ
    im = Image.fromarray(couleurs(v, desc)[np.where((i >= 0) & (j >= 0), i * len(lon) + j, -1)])
    gx, gy = versm.transform(*np.meshgrid(lon, lat))
    px, py = (gx - x0) / (x1 - x0) * l, (y1 - gy) / (y1 - y0) * h
    maille = abs(px[0, 1] - px[0, 0])
    if maille < 38 * densite:                                       # trop petit pour être lu
        return _png(im)
    d, police = ImageDraw.Draw(im), ImageFont.load_default(14 * densite)
    fleche = desc["id"] in VENTS
    contour = dict(fill="#191919", stroke_width=round(2 * densite), stroke_fill="white")
    for a, b in np.ndindex(v.shape):
        x, y = px[a, b], py[a, b]
        if not np.isfinite(v[a, b]) or not (-maille < x < l + maille and -maille < y < h + maille):
            continue
        if fleche:
            y += 11 * densite
            force = np.hypot(ux[a, b], vy[a, b])
            if force > 0.1:
                dx, dy = ux[a, b] / force, -vy[a, b] / force
                cx, cy, r = x, y - 22 * densite, 11 * densite
                bout = (cx + dx * r, cy + dy * r)
                pointe = [bout] + [(bout[0] - 9 * densite * (dx * np.cos(t) - dy * np.sin(t)),
                                    bout[1] - 9 * densite * (dx * np.sin(t) + dy * np.cos(t))) for t in (0.5, -0.5)]
                for teinte, large in (("white", 5), ("#191919", 2.4)):
                    d.line([(cx - dx * r, cy - dy * r), bout], fill=teinte, width=round(large * densite))
                    d.polygon(pointe, fill=teinte, outline=teinte)
        d.text((x, y), f"{v[a, b]:.{desc['dec']}f}".replace(".", ","), font=police, anchor="mm", **contour)
    return _png(im)
