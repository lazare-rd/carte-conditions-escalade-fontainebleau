# Conditions d'escalade à Fontainebleau

Application locale : pour chaque heure, une carte des conditions (rocher sec et froid, ou non)
en forêt de Fontainebleau. La valeur d'un pixel signifie « conditions sur un bloc qui se
trouverait ici ».

**État : étapes a (météo), b (terrain, zone pilote), c (modèle du rocher), d (grille pilote)
et e (API et interface).** Les observations et la commande `evaluer` ne sont pas encore faites.

## Installation

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Lancement

```
cd web && npm install && npm run build && cd ..     # une fois, puis après chaque changement de web/
.venv/bin/python -m bleau.cli servir                # http://127.0.0.1:8000
```

Le serveur n'écoute que sur 127.0.0.1 et refuse les requêtes venant d'un autre site. Le port se
règle dans `config.yaml`. Seul le fond de carte (Plan IGN) demande une connexion.
Développement : `servir` dans un terminal, `cd web && npm run dev` dans un autre.

## Commandes météo

| Commande | Effet |
|---|---|
| `python -m bleau.cli amorcer --jours 14` | historique depuis l'archive publique Open-Meteo |
| `python -m bleau.cli telecharger` | archive le dernier run Météo-France en entier et le début des précédents |
| `python -m bleau.cli telecharger --jours 14` | amorçage depuis les GRIB d'origine (environ 110 Mo par run, 12 Go au total) |
| `python -m bleau.cli importer fichier.grib2` | import manuel d'un run GRIB1/GRIB2 |
| `python -m bleau.cli resume` | variables, unités, min/max du dernier run et de l'historique |
| `python -m bleau.cli terrain` | couches de la zone pilote (environ 160 Mo, moins d'une minute) et images de contrôle |
| `python -m bleau.cli terrain --zone complete --estimer` | volume à télécharger pour toute la zone |
| `python -m bleau.cli calculer` | cartes horaires du dernier run archivé (à lancer après `telecharger`) |
| `python -m bleau.cli vent` | cartes du vent local, vents d'ouest et de nord-est |
| `python -m bleau.cli sechage` | durées de séchage selon le vent, sensibilité à D, Wmax et Mmax |
| `python -m pytest` | tests, sans réseau |

Toutes sont idempotentes. Exemple de cron (AROME : un run toutes les 3 h) :

    20 */3 * * *  cd /chemin/bleau && .venv/bin/python -m bleau.cli telecharger >> donnees/cron.log 2>&1 && .venv/bin/python -m bleau.cli calculer >> donnees/cron.log 2>&1

## Sources météo

- **Météo-France, AROME 0,025°** (données ouvertes). Paquets SP1 (T, HR, vent, `tp`, `ssrd`),
  SP3 (`strd`), SP2 (altitude, échéance 0). `meteofetch` a servi de référence pour les URL et les
  paquets ; le téléchargement est réécrit ici pour contrôler la taille reçue et supprimer chaque
  GRIB dès sa lecture. Licence ouverte Etalab 2.0. Constaté le 26/12/2026 : les runs d'il y a
  14 jours sont encore en ligne (durée de conservation non documentée).
- **Open-Meteo, bucket public `s3://openmeteo/data_run`** (dépôt open-data annoncé CC BY 4.0,
  données d'origine Météo-France). Chaque run AROME y est conservé séparément environ 3 mois.
  Il n'y a pas d'infrarouge descendant. Leur archive stocke `shortwave_radiation` avec une
  conversion erronée (× 1,296, documentée dans leur code source) ; elle est corrigée à la lecture
  et a été vérifiée contre le GRIB d'origine du même run.

## Couches de terrain

Grille Lambert-93 à 25 m, GeoTIFF dans `donnees/terrain/<zone>/`. Sources IGN, Licence Ouverte 2.0 :
LiDAR HD en WMS-Raster, demandé directement à la résolution utile (MNT 5 m, MNH 1 m), et BD Forêt V2
en WFS. Sur 500 × 500 m, la fraction couverte à 1 m s'écarte d'au plus 0,03 de celle à 0,5 m.

| Couche | Calcul |
|---|---|
| `altitude` | moyenne du MNT dans le pixel |
| `horizon` | 36 bandes, azimut 0° = nord, sens horaire ; œil à 1,5 m, de 15 m à 2 km |
| `svf` | `1 - moyenne(sin² horizon)`, relief seul |
| `couvert_local` | fraction MNH > 3 m, rayon 20 m |
| `couvert_amont` | 8 bandes (N, NE, … NO), même fraction sur 100 m dans un secteur de 45° |
| `type` | 0 ouvert, 1 feuillu, 2 résineux, 3 mixte |

Le calcul reprend à la tuile près après une coupure et ne conserve pas les sources.

## Modèle

Les équations sont commentées dans le code, et tous les paramètres sont dans `config.yaml`.

- `bleau/forcages.py` : soleil (Erbs, horizon, couvert), infrarouge, vent par face, pluie.
- `bleau/rocher.py` : bilan d'eau et d'énergie d'une face, pas de 10 min, semi-implicite.
- `bleau/simulation.py` : enchaînement horaire, départs sec et saturé, score V0.

Choix faits là où la spec laissait une liberté :

- **PAI des pixels « ouverts » :** celui du type mixte, car certains portent des arbres.
- **Soleil très bas :** tout le rayonnement est traité en diffus au-delà de 87° de zénith.
- **Réflexion du sol :** facteur de vue 0,5 pour les faces verticales.
- **Interception :** Penman avec albédo 0,2 et le terme de vent du score V0.
- **Vent selon la face :** linéaire entre 1,0 (au vent), 0,8 (de côté) et 0,5 (sous le vent).
- **Dans l'heure :** température et vapeur de l'air linéaires, flux, vent et pluie constants.

## Calcul sur la grille

`bleau/grille.py` simule tous les pixels, par blocs de 40 000 points, depuis le début de l'historique.
Il garde l'état du rocher à minuit des derniers jours et repart du plus récent qui précède
l'affichage, à condition que ni les paramètres, ni le terrain, ni la météo passée n'aient changé.
Mesuré sur la zone pilote (40 000 pixels, 5 faces, 2 départs, 4 cœurs) : 21 s pour 381 h, 6,5 s avec
reprise, 640 Mo de mémoire, 61 Mo par run.

## Interface

- `bleau/api.py` (routes), `bleau/rendu.py` (images), `bleau/coordonnees.py` (saisie GPS), `web/`.
- Échelle de couleur absolue, de 0 à 1, jamais étirée. La clarté croît avec le score : l'ordre se
  lit sans distinguer rouge et vert. Vent : 0 à 2,5 m/s.
- Motifs : hachures (mouillé), points (condensation), tirets verticaux noir et blanc (incertain).
  En vue « moyenne », un motif s'affiche s'il touche au moins 3 faces sur 5.
- Point : la simulation est refaite à la demande (1 à 3 s) pour donner toutes les composantes.
- Import d'un GRIB par l'interface : 500 Mo au plus, puis recalcul des cartes.

## Conventions

- UTC en interne ; Europe/Paris réservé à l'affichage.
- T, HR et vent sont instantanés à l'heure indiquée ; pluie, `ssrd` et `strd` portent sur l'heure
  qui **se termine** à l'heure indiquée, et n'existent pas à l'échéance 0.
- Historique : pour chaque heure et chaque variable, échéance la plus courte disponible. Une heure
  sans donnée reste vide et est signalée ; rien n'est inventé.
- Cumuls acceptés dans les deux conventions (depuis le run, ou horaire), d'après `stepRange`.
- Infrarouge absent : `eps = 1,24 (e/T)^(1/7) × (1 + 0,22 c^2,75)`, plafonné à 1 (Brutsaert 1975 et
  1982, `c` = nébulosité). L'attribut `strd_origine` et le champ `strd_estime` le signalent. Comparée au `strd` d'AROME sur 54 h de décembre 2026, toutes très nuageuses :
  biais +9 W/m², écart-type 21 W/m². C'est de l'ordre de 1 °C sur la surface du rocher.

## Hypothèses et limites

- Hors périmètre : comptes utilisateur, déploiement, dévers, forme réelle des blocs, microclimat
  forestier de température et d'humidité.
- L'humidité relative n'agit que par la condensation, à moins de 0,5 °C du point de rosée, et par le
  séchage. Le grès n'absorbe pas l'humidité de l'air : par temps froid et brumeux (94 %), une face
  sèche garde un score proche de 0,95, sans doute trop optimiste.
- Un score de 0,75 peut correspondre à un grès encore humide sous la surface : la fiche du point le
  signale, la couleur seule ne le montre pas.
- Le relief ne fait que freiner le vent : l'accélération sur les crêtes et platières n'est pas modélisée.
- Le couvert compte tout ce qui dépasse 3 m, bâtiments compris (Barbizon).
- La BD Forêt V2 est plus ancienne que le LiDAR : des pixels classés « ouvert » portent des arbres.
- Les précipitations AROME comprennent la neige : elle est traitée comme de l'eau liquide.
- `Wmax` et `D` sont ajustés sur la seule contrainte « 1 à 2 h au soleil et au vent » ; les
  coefficients de vent sont des estimations non testées. Avec elles, 2 h de séchage au soleil (5 °C, 75 %) demandent 2,5 m/s sur la
  face, soit par vent d'ouest environ 35 km/h de vent AROME à Apremont et plus de 70 km/h à Isatis.
