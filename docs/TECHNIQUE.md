# Documentation technique

Pour installer et utiliser l'application, voir le [README](../README.md).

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
- **Vent à 100 m** (`u100`, `v100`) : pris chez Open-Meteo pour tous les runs. Météo-France ne le publie
  que dans HP1 (800 Mo par tranche de 6 h, en direction et vitesse). `completer_vent100`, lancé par
  `telecharger` et `amorcer`, l'ajoute aux runs archivés des 14 derniers jours qui ne l'ont pas.
  Comparé au HP1 d'origine (run du 27/12/2026 03 h, échéances 0 et 3 h) : écart d'au plus 0,06 m/s, l'arrondi.

- **Autres modèles** (`bleau/meteo/modeles.py`, section `comparaison` de `config.yaml`) : ICON-D2 et HARMONIE DMI, même
  bucket. Archivés à part (`icond2_*.nc`, `dmi_*.nc`), sur la grille d'AROME : interpolation linéaire entre les trois mailles
  voisines (Delaunay), poids gardés dans `meteo/maillage_*.npz`. Le vent est interpolé en composantes.
  - ICON-D2 : grille triangulaire native depuis le 30/11/2026 (l'ancienne grille régulière n'est plus alimentée). Vent à
    100 m = moyenne de 80 et 120 m ; rayonnement = direct + diffus.
  - Infrarouge toujours estimé (voir « Conventions »), alors qu'AROME fournit le sien par `telecharger` : une petite
    part des écarts entre modèles vient de là.
  - Vérifié sur 76 runs (12/10 au 26/12/2026, un point) : la direction du vent à 100 m du DMI s'écarte de −0,5° ± 1° de celle d'AROME,
    donc par rapport au nord vrai (la grille conique tourne de 8,7° ici) ; par ciel clair, le rayonnement vaut 0,99 (ICON-D2) et 1,01 (DMI)
    fois la théorie : pas de correction × 1,296 pour eux.

## Pluie mesurée

`bleau/meteo/mesures.py`. `archive.serie` remplace la pluie prévue par la pluie mesurée, heure par heure, pour tous les
modèles, et l'indique dans `pluie_source` (0 prévue, 1 stations, 2 radar). Rien d'autre ne change dans le calcul.

**Sources des stations** (Licence Ouverte 2.0), réunies dans `meteo/mesures/stations.csv`, 100 jours gardés :

- Fichiers horaires par département (« données climatologiques de base »), sans clé, publiés une fois par jour. Leur nom
  contient les deux dernières années : au 1er janvier, celui de l'année d'avant est essayé aussi.
- API `DPPaquetObs/v2`, avec clé : mesure disponible 2 à 5 min après l'heure, sur 5 jours environ (constaté le 28/12/2026 ;
  la documentation dit 24 h). Les fichiers publics complètent au-delà.

**Fausses pluies :** 58 des 270 heures de pluie de Fontainebleau (octobre à décembre 2026) sont un seul basculement
d'auget de 0,2 mm, isolé. Il est retiré s'il n'a plu ni à cette station l'heure d'avant ou d'après, ni ailleurs à une heure près.

**Répartition :** en chaque maille, moyenne des stations (77 et 91, à 45 km au plus) pondérée par `1 / distance³`.

Vérifié du 1/10 au 27/12/2026, en cachant tour à tour Fontainebleau, Milly, Nemours et Courdimanche, puis en comparant à
leur mesure (runs AROME de 6 h en 6 h, verdict « sec » du score V0) :

| Pluie utilisée | Verdict faux | dont « sec » à tort | Écart moyen sur 48 h |
|---|---|---|---|
| Prévue par AROME | 16,5 % | 8,7 % | 1,7 mm |
| Mesurée par les autres stations | 9,8 % | 3,0 % | 0,8 mm |

L'exposant 3 a été choisi sur cette même période, parmi d'autres méthodes (exposants 1 et 2, station la plus proche, correction
d'AROME par les écarts aux stations) : le gain réel peut être un peu plus faible. Corriger AROME plutôt que le
remplacer donnait 14 % de verdicts faux.

**Radar :** mosaïque `LAME_D_EAU` de l'API `DPRadar/v1` (ODIM HDF5, 500 m, cumul de 5 min), lue toutes les 5 min faute d'archive,
moyennée sur les mailles d'AROME (`radar_*.npz`, un par heure). Une heure compte à partir de 10 images sur 12. Le radar donne la forme
de la pluie, les stations de la zone sa quantité : l'écart entre chaque station et sa maille est réparti en `1 / distance³`, puis
ajouté (`corriger_radar`). Avec moins de 3 stations, ou avant leur mesure (2 à 5 min après l'heure), le radar est pris seul.

Pourquoi : le 28/12/2026 de 22 h à 22 h 30 UTC, sur 1 200 stations de France, une dizaine de stations voisines (Creuse, Corrèze) mesuraient
0,2 à 0,4 mm là où le radar ne voyait rien, sans doute de la bruine sous son faisceau. Le radar seul aurait donné un rocher
sec à tort. Cette demi-heure était presque sèche partout : le gain sous une vraie pluie n'est pas vérifié.

**Choix des stations :** celles que l'utilisateur écarte sont dans `meteo/mesures/ecartees.json`, toujours téléchargées mais
retirées avant la répartition. `GET /api/stations` donne la part de chacune (poids moyen sur les mailles de la zone, parmi les
stations qui ont mesuré ces 48 h) ; `PUT /api/stations/{id}` change le choix. Les cartes notent le choix avec lequel elles
sont calculées (`stations_ecartees`) : s'il a changé, `/api/etat` répond `stations_a_jour: false` et l'interface propose
`POST /api/calcul`. Les états sauvegardés ne resservent pas, puisque la météo passée a changé.

**Température, humidité et vent ne sont pas corrigés.** Aux mêmes stations, corriger la température par l'erreur des 6 dernières
heures la réduit de 0,8 à 0,6 ou 0,7 °C pendant 3 h, et n'apporte presque rien après 6 h.

## Couches de terrain

Grille Lambert-93 à 25 m, GeoTIFF dans `donnees/terrain/<zone>/`. Sources IGN, Licence Ouverte 2.0 :
LiDAR HD en WMS-Raster, demandé directement à la résolution utile (MNT 5 m, MNH 1 m), et BD Forêt V2
en WFS. Sur 500 × 500 m, la fraction couverte à 1 m s'écarte d'au plus 0,03 de celle à 0,5 m.

| Couche | Calcul |
|---|---|
| `altitude` | moyenne du MNT dans le pixel ; RGE ALTI là où le LiDAR HD manque ou à 25 m d'un de ses trous (écart médian ≤ 0,3 m) |
| `horizon` | 36 bandes, azimut 0° = nord, sens horaire ; œil à 1,5 m, de 15 m à 2 km |
| `svf` | `1 - moyenne(sin² horizon)`, relief seul |
| `couvert_local` | fraction MNH > 3 m, rayon 20 m |
| `couvert_amont` | 8 bandes (N, NE, … NO), même fraction sur 100 m dans un secteur de 45° |
| `type` | 0 ouvert, 1 feuillu, 2 résineux, 3 mixte |
| `f_relief`, `deviation` | 24 bandes (tous les 15°) : facteur du relief et déviation du vent en degrés |
| `couvert_hiver`, `couvert_ete` | 24 bandes : vent à 1,5 m / vent à 100 m selon les arbres |
| `pente_hiver`, `pente_ete` | 24 bandes : vent poussé entre les arbres par la pente / vent à 100 m |

`sources_vent.npz` garde à 10 m ce dont ces six couches dépendent : la commande `vent` les refait sans
télécharger. `vol_lidar.txt` dit si le vol LiDAR était sans feuilles. Constaté le 27/12/2026 : tous les vols sur la zone datent
du 27/01 au 20/03/2024, donc sans feuilles. Sur la zone pilote, la fraction couverte médiane des feuillus
(0,88) reste supérieure à celle des résineux (0,83) : la sous-estimation semble limitée.

Le calcul reprend à la tuile près après une coupure et ne conserve pas les sources.

## Modèle

Les équations sont commentées dans le code, et tous les paramètres sont dans `config.yaml`.

- `bleau/forcages.py` : soleil (Erbs, horizon, couvert), infrarouge, vent par face, pluie.
- `bleau/rocher.py` : bilan d'eau en surface et d'énergie d'une face, pas de 10 min, semi-implicite.
- `bleau/simulation.py` : enchaînement horaire, départs sec et saturé, score V0.
- `bleau/noyau.py` : les mêmes équations, compilées ensemble pour les cartes (voir « Calcul sur la grille »).

Choix faits là où la spec laissait une liberté :

- **PAI des pixels « ouverts » :** celui du type mixte, car certains portent des arbres.
- **Soleil très bas :** tout le rayonnement est traité en diffus au-delà de 87° de zénith.
- **Réflexion du sol :** facteur de vue 0,5 pour les faces verticales.
- **Interception :** Penman avec albédo 0,2 et le terme de vent du score V0, avec le vent à 10 m pour lequel la formule est établie.
- **Vent selon la face :** linéaire entre 1,0 (au vent), 0,8 (de côté) et 0,5 (sous le vent).
- **Dans l'heure :** température et vapeur de l'air linéaires, flux, vent et pluie constants.

### Séchage

    temps de séchage = W / E          E = (ρ_roche − ρ_air) / r_air          r_air = 1256 / (5 + 4 × vent)

| Terme | Sens | Dépend de |
|---|---|---|
| `W` | eau en surface, 0,2 mm au plus (`Wmax`) ; le surplus ruisselle | pluie, condensation |
| `ρ_roche` | vapeur saturée à la température de la roche | soleil, air, ciel, évaporation |
| `ρ_air` | vapeur dans l'air sur place | température et humidité |
| `r_air` | résistance de l'air (s/m) | vent sur la face |

`E` est recalculé toutes les 10 min. S'il est négatif, la roche condense et `W` augmente. La température
de la roche vient du bilan d'énergie : soleil, infrarouge, air (`h = 5 + 4 × vent`), évaporation et échange avec
la profondeur. Le vent agit donc deux fois : il évacue la vapeur et ramène la roche vers la température de l'air.

La résistance de la roche `r_roche` est nulle tant que la surface est mouillée. Comme l'eau absorbée par le
grès n'est pas modélisée (elle dépend trop de sa nature), il ne reste rien à évaporer ensuite : le terme disparaît.

Avec un rayonnement net imposé et sans inertie, à 8 °C, 75 %, 1 m/s et 0,2 mm : 7,5 h. De 0,2 à 3 m/s : 12 à 4 h.
De 50 à 95 % d'humidité : 3,6 à 38 h. `tests/test_rocher.py` vérifie ces chiffres. Le modèle complet donne
d'autres durées, car la roche stocke de la chaleur et rayonne : la commande `sechage` les affiche.

### Score V1

Pour chaque face, à chaque heure :

    score = sec_film × sec_cond

| Terme | Vaut 1 quand | Vaut 0 quand |
|---|---|---|
| `sec_film` | aucun film d'eau (`W` = 0) | `W` ≥ 0,05 mm |
| `sec_cond` | roche à 2 °C ou plus au-dessus du point de rosée | roche au point de rosée ou en dessous |

Entre les deux, la variation est linéaire. Le séchage restant et l'avertissement « pas encore sec »
gardent un seuil physique de 0,45 °C au-dessus du point de rosée, et les points blancs 0,25 °C. Le score V0 est la
part sèche d'un seul film d'eau, sans terrain, soleil ni faces. Ni V0 ni V1 ne jugent la température ou
l'adhérence : elles dépendent trop du grimpeur.

### Air sous les arbres

    F = couvert à 100 m × (1 − exp(−0,5 × PAI))
    T = T_AROME − 2 °C × F × min(1, rayonnement / 600 W/m²)
    déficit de vapeur = déficit AROME × (1 − 0,3 × F)

Le couvert est la moyenne de `couvert_local` et des 8 secteurs de `couvert_amont`. Le PAI dépend du
type d'arbre et de la saison. L'air ne perd jamais de vapeur et ne dépasse pas la saturation. V0
garde l'air d'AROME. Ordres de grandeur : Zellweger et al. 2019 (2,1 °C en été) et von Arx et al.
(0,40 à 0,52 kPa en été sous couvert dense, 0,11 kPa au plus sous couvert clair). Les 30 % sont une
estimation ; aucune mesure d'hiver n'a été trouvée.

### Vent sur une face

    vent = AROME à 100 m × √((relief × couvert)² + pente²) × face        (jamais moins de 0,2 m/s)

`bleau/vent.py`. On part de 100 m car le vent à 10 m contient déjà la rugosité moyenne de la maille : la forêt
serait comptée deux fois. Si ce niveau manque sur les 14 derniers jours, le calcul s'arrête.

**Relief**, sur le MNT sol nu lissé (gaussienne, σ = 15 m) :

    s = A · FFT⁻¹[ FFT(z) · (k·u)² / |k| ]                 F_lin = clip(1 + s, 0,5, 1,6)
    t = A · FFT⁻¹[ FFT(z) · (k·u)(k·n) / |k| ]             déviation = atan(t / F_lin)
    F_relief = (1 − w) · F_lin + w · 0,25                  w = smoothstep(Sx, début, plein)

`s` accélère les crêtes et ralentit les creux ; `t`, tiré de la même théorie, projeté sur la normale `n`, dévie le vent :
il se rapproche de l'axe des vallées et contourne les buttes. La face exposée et la pluie battante suivent la
direction déviée. `Sx` est l'angle maximal vers le vent entre 20 et 300 m (Winstral), moyenné sur ± 15°. Les
seuils vont de 8° et 17° (ouvert) à 4° et 10° (forêt), selon le couvert entre le point et la crête. Dans
l'abri, la déviation est ramenée à zéro : la théorie n'y dit rien.

**Couvert**, à 10 m : hauteur `h` (90e centile) et fraction couverte `fc` dans un rayon de 25 m, comptées sur le MNH à 1 m
(natif 0,5 m). `PAI_été = −ln(1 − fc) / 0,5`, au plus 5 ; `PAI_hiver` = 0,25 × (feuillus), 1 × (résineux),
0,625 × (mixtes et « ouverts » boisés). Profil sous couvert de Massman et al. (2017), raccordé au profil
logarithmique ouvert (0,48) pour `fc` entre 0,1 et 0,5, plancher 0,03. Puis relaxation dans le sens du vent : longueur
`2·Lc` en forêt (`Lc = h / (0,2·PAI)`, 20 à 200 m), `4·h_amont` en terrain ouvert.

**Pente au vent, sous les arbres.** Une colline crée une différence de pression qui pousse l'air entre les troncs. Le vent y est
le plus fort sur la pente au vent, avant la crête, alors que `relief × couvert` ne fait que multiplier un vent presque nul :

    s_p = pression · FFT⁻¹[ FFT(z) · exp(−20 m · |k|) · (k·u)² / |k| ]
    d(u²)/dx + 2 u² / Lc = 2 · ds_p/dx                     pente = (1 − w) · √max(u², 0)

`s_p` est le même gain que `s`, sans l'amplification `A`. La seconde équation équilibre pression, frein du feuillage (`Lc`
ci-dessus, Finnigan et Belcher 2004) et inertie de l'air (Poggi et al. 2008, connus par leurs résumés). Hors forêt et sur les pentes
sous le vent, `pente` vaut 0 ; le vent obtenu ne dépasse pas celui du terrain ouvert au même endroit (0,48 × `F_lin`).
La théorie suppose des collines basses et larges, et rien n'a été mesuré ici : `pression` (1 par défaut) est à caler.

**Saison :** les cartes d'hiver et d'été sont mélangées à la date (moyenne géométrique pour le couvert, moyenne des carrés pour la pente ; feuilles en avril et en novembre comme pour le soleil).

Mesuré sur la zone pilote : relief de 0,25 à 1,37 (1er et 99e centiles), déviation médiane 1°, 95e centile 7,5°.
Interpoler entre deux directions coûte moins de 0,02 sur chaque facteur (95e centile). Avec 8 m/s à 100 m, vent
d'ouest, médiane avant la face : feuillus 1,0 m/s en hiver et 0,3 en été, résineux 0,3, terrain ouvert 3,4.
Ces médianes portent sur `relief × couvert` seul. Avec `pente`, en forêt dense, en hiver et selon la direction du vent : de 0,3 à 1,2-1,4 m/s sur
les pentes au vent de 5 à 10°, à 1,8-2,1 au-delà ; écart de 0,1 m/s au plus sur le plat et sous le vent. Sur un bloc d'Apremont, du 14 au 30/12/2026
(humidité médiane 94 %), le séchage après une averse par vent de sud passe de 8 à 3 h à 87 % d'humidité, mais de 15 à 13 h à 92 %.

### Pluie sur une face

    côté = pluie au sol × (0,2 + capture × dérive × vent × cos(angle))          dessus = pluie au sol
    dérive = (1 − g) × 0,222 × P^(−0,12) + g × 0,125          g = couvert à 20 m × part d'égouttage

- **Dérive** (s/m) : inverse de la vitesse de chute. En terrain ouvert, c'est la formule de Lacy, reprise par
  ISO 15927-3 : `0,222 × vent × P^0,88`. `P` est la pluie au-dessus des arbres, car c'est elle qui fixe la taille des
  gouttes, et non ce qui traverse le feuillage.
- **Égouttage :** 69 % de l'eau sous les feuillus en feuilles et 51 % sous les résineux tombent des arbres (Levia et
  al. 2019) ; 40 % sous les feuillus nus est une estimation. Ces gouttes de 2 à 4 mm tombent à environ 8 m/s.
- **Capture :** 0,5, estimation. Le vent contourne le bloc et emporte une partie des gouttes. Sur des façades, les
  mesures vont de 9 à 120 % de la formule en terrain ouvert (Blocken et Carmeliet 2010), et de 33 à 58 % sur la
  façade au vent d'un bâtiment de 6 m (Hens 2010). Aucune mesure trouvée sur des blocs.
- **0,2 :** part de la pluie du dessus reçue par tous les côtés (ruissellement, éclaboussures), estimation.

## Calcul sur la grille

`bleau/grille.py` simule tous les pixels, un modèle météo après l'autre (résultats d'AROME dans `resultats/<zone>/`, des autres dans
`resultats/<zone>/<modèle>/`), à partir de 16 jours avant l'affichage au plus : la météo plus ancienne n'a plus d'effet.
Le terrain n'est lu qu'une fois pour tous les modèles.
Il garde l'état du rocher à minuit des derniers jours et repart du plus récent qui précède
l'affichage, à condition que ni les paramètres, ni le terrain, ni la météo passée n'aient changé.
Seuls les pixels de forêt (BD Forêt) et ceux à moins de 50 m sont calculés : 836 663 sur 1 577 600. Les
tableaux n'ont pas d'axes y, x mais un axe « pixel actif », dont `actifs.npy` donne la position.

Le calcul est dans `bleau/noyau.py`, compilé par numba. Chaque cœur prend 256 points et déroule toutes les heures sans sortir
du cache ; les boucles sont vectorisées, en float32. Quand les départs sec et saturé diffèrent de moins de 0,001 °C et
0,0001 mm (0,5 unité de score au plus), un seul est calculé. Écart avec les fonctions de référence, en float64 : 1 unité au
plus (1/200 de score, 1/20 m/s), sur moins de 0,1 % des valeurs ; moins d'un motif sur 100 000 change, pile sur un seuil.

Mesuré sur 4 cœurs, par modèle, sur 824 317 pixels (zone pilote répétée) : 8 s pour 381 h (389 s avant ce noyau), 3,4 s avec reprise (96 s avant).
S'y ajoutent 3 à 4 s communes à tous les modèles, et environ 15 s de compilation au premier lancement. 2,8 Go de mémoire au plus,
1,3 Go par run et 135 Mo par état. Mesures faites avant l'ajout des couches `pente`, qui demandent environ 0,3 Go de plus (calculé). La reprise passe la moitié de son temps à lire l'archive météo et à écrire les fichiers.

## Interface

- `bleau/api.py` (routes), `bleau/rendu.py` (images), `bleau/coordonnees.py` (saisie GPS), `web/`.
- Échelle de couleur absolue, de 0 à 1, jamais étirée. La clarté croît avec le score : l'ordre se
  lit sans distinguer rouge et vert. Vent : 0 à 2,5 m/s.
- Motifs : hachures (mouillé), points (condensation), tirets verticaux noir et blanc (incertain).
  En vue « moyenne », un motif s'affiche s'il touche au moins 2 côtés sur 4. « Meilleure » et « moyenne » ignorent le dessus.
- Le serveur dessine la partie visible, à la résolution de l'écran et en projection Mercator : les
  motifs gardent la même taille à tous les zooms. Transparent là où rien n'est calculé.
- `bleau/donnees.py` : couches météo, arbres et relief, sans interpolation. `/api/etat` décrit toutes les
  couches (nom, unité, échelle, vues) et `/api/valeur` lit celle du curseur, avec le score.
- Le graphique « Ce qui gêne » affiche `1 − sec_film` et `1 − sec_cond`. L'API et `evaluation.csv` gardent les parts sèches (1 = sec).
- Point : la simulation est refaite à la demande (1 à 3 s) pour donner toutes les composantes.
- `/api/comparaison` (`bleau/comparaison.py`) refait cette simulation avec chaque autre modèle, sur 16 jours de passé au plus.
  Le modèle de la carte (`?modele=`, accepté par toutes les routes de lecture) y garde sa place, sans valeurs.
  Pas de moyenne entre modèles : « sec ou trempé » deviendrait « un peu humide ». Une erreur reste dans la ligne du modèle.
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

## Observations

`bleau/observations.py`. Table SQLite, heures en UTC. `evaluer` simule chaque point noté sur les 16 jours
qui précèdent (72 h continues au moins) et compare à « sec » (1) ou « humide / mouillé » (0) :
V1 = `sec_film × sec_cond`, V0 = part sèche de son film d'eau. Ces parts ne sont pas de
vraies probabilités, le Brier les traite comme telles. L'adhérence notée est comparée au score.

`bleau/lieux.py` garde les lieux enregistrés (nom unique, latitude, longitude) dans le même fichier, table `lieux`.

## Blocs

`bleau/blocs.py` extrait de la base SQLite de Boolder les passages de 6c et plus, et les secteurs avec leur contour (`areas.geojson`), vers `bleau/blocs.json` (0,8 Mo, suivi par git, un
passage par ligne), servi tel quel par `/api/blocs`. Filtre et recherche se font dans le navigateur (`web/src/blocs.ts`). La photo,
environ 200 Ko, est chargée par le navigateur depuis `assets.boolder.com` sans retarder la fiche, et demandée dès le survol.

## Développement

`servir` dans un terminal, `cd web && npm run dev` dans un autre. Tests, sans réseau :
`.venv/bin/python -m pytest`.

**Les équations existent en deux versions** : `forcages.py`, `simulation.py` et `rocher.py` servent à la fiche d'un point et de référence ;
`noyau.py` sert aux cartes. Changez les deux : `tests/test_noyau.py` échoue si elles diffèrent.

Si vous modifiez le modèle dans le code, augmentez `VERSION` dans `bleau/grille.py` : les états
sauvegardés ne seront pas réutilisés. Un changement de `config.yaml` est détecté tout seul.
