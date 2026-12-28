# Conditions d'escalade à Fontainebleau

Une application locale qui affiche, heure par heure, où le rocher est sec en forêt de
Fontainebleau. Chaque pixel de 25 m répond à la question : « quelles seraient les conditions sur un
bloc qui se trouverait ici ? »

![Carte du score sur toute la forêt](docs/interface.png)

> **Le grès humide est fragile.** Ce score ne remplace pas une vérification sur place : dans le
> doute, ne grimpez pas. Le modèle n'a pas encore été validé par des observations de terrain.

**Zone couverte :** toute la forêt, 34 × 29 km, de Milly-la-Forêt à la Seine (Trois Pignons compris).
Seuls les bois et leurs abords (50 m) sont colorés. À l'est de la longitude 2,81 (Thomery, Moret), la
carte reste vide : l'IGN n'y publie pas encore la hauteur des arbres.

- [Installer](#installer) · [Utiliser au quotidien](#utiliser-au-quotidien) ·
  [Pluie mesurée](#pluie-mesurée) · [Lire la carte](#lire-la-carte) · [Voir les données](#voir-les-données-derrière-le-score) · [Comprendre un point](#comprendre-un-point)
- [Noter ses observations](#noter-ses-observations) · [Automatiser](#automatiser-la-mise-à-jour) · [Importer un GRIB](#importer-un-run-à-la-main) ·
  [Réglages](#réglages) · [Debug](#debug) · [Limites](#limites)
- [Documentation technique](docs/TECHNIQUE.md) : sources, équations, choix du modèle

## Installer

Il faut Linux ou macOS (sous Windows : WSL), **Python 3.11 ou plus**, **Node.js 20.19 ou plus**
(22.12 ou plus en version 22), git, une connexion internet et environ 6 Go de disque.
L'installation a été vérifiée sous Linux seulement. Aucune clé ni aucun compte météo n'est nécessaire ;
une clé gratuite ajoute la [pluie mesurée en direct](#pluie-mesurée).

**1. Récupérer le code** (dépôt privé : votre compte GitHub doit y avoir accès)

```bash
git clone https://github.com/lazare-rd/carte-conditions-escalade-fontainebleau.git
```

```bash
cd carte-conditions-escalade-fontainebleau
```

Toutes les commandes suivantes se lancent depuis ce dossier.

**2. Installer le programme**

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```

**3. Construire l'interface**

```bash
cd web && npm install && npm run build && cd ..
```

**4. Préparer le terrain** : relief et forêt de l'IGN. Environ 6 Go transférés, 200 Mo conservés,
20 minutes ou plus selon la connexion, une seule fois. En cas de coupure, relancez : le travail fait est gardé.

```bash
.venv/bin/python -m bleau.cli terrain --confirmer
```

**5. Récupérer 14 jours de météo passée**, pour connaître l'état du rocher au départ. Environ 3 minutes.

```bash
.venv/bin/python -m bleau.cli amorcer
```

Passez ensuite à la section suivante pour la première prévision.

## Utiliser au quotidien

**1. Télécharger la dernière prévision** : 1 à 2 minutes, jusqu'à 2 Go transférés, presque rien
conservé sur le disque.

```bash
.venv/bin/python -m bleau.cli telecharger
```

**2. Calculer les cartes**, pour les trois modèles météo : environ 30 secondes la première fois, puis 15 (mesuré sur 4 cœurs).
Après une installation ou une mise à jour du code, comptez 15 secondes de plus, une seule fois. Pour un seul modèle, ajoutez
`--modele arome0025` (ou `icond2`, `dmi`).

```bash
.venv/bin/python -m bleau.cli calculer
```

**3. Lancer l'application**, puis ouvrir <http://127.0.0.1:8000>. `Ctrl+C` l'arrête.

```bash
.venv/bin/python -m bleau.cli servir
```

L'application n'est accessible que depuis votre ordinateur. Vous pouvez la laisser tourner : après
un nouveau calcul, il suffit de recharger la page.

Météo-France lance une prévision toutes les 3 heures et la publie quelques heures plus tard. Elle
couvre environ 2 jours.

**Après plus d'une journée sans mise à jour**, comblez d'abord le trou, puis reprenez à l'étape 1 :

```bash
.venv/bin/python -m bleau.cli amorcer
```

## Pluie mesurée

L'état du rocher dépend de la pluie des derniers jours. Dès qu'une heure est passée, la pluie **mesurée** autour de la
forêt y remplace la pluie prévue, pour les trois modèles. La prévision à venir ne change pas.

| | Stations de Météo-France | Radar de pluie |
|---|---|---|
| Sans clé | oui, mises à jour une fois par jour | non |
| Avec une clé gratuite | oui, chaque heure | oui, toutes les 5 minutes |

`telecharger` et `amorcer` récupèrent ce qui est disponible : sans clé, il n'y a rien à faire.

**Ajouter une clé :**

1. Créez un compte sur <https://portail-api.meteofrance.fr>.
2. Abonnez-vous à « Package Observations » (`DPPaquetObs`) et à « Données Radar » (`DPRadar`).
3. Générez ensuite une clé (« API Key »), avec la plus longue durée proposée. Une seule sert aux deux.
4. Collez-la, seule, dans le fichier `donnees/cle_meteofrance.txt`. Git ignore ce dossier. La variable
   `METEOFRANCE_API_KEY` convient aussi.

**Le radar n'a pas d'archive :** il ne sert que pour les heures où l'ordinateur l'a lu toutes les 5 minutes (10 images sur 12
au moins). Ajoutez cette ligne à `crontab -e`, avec le bon chemin. Les autres heures utilisent les stations.

```
*/5 * * * *  cd /chemin/carte-conditions-escalade-fontainebleau && .venv/bin/python -m bleau.cli mesurer >> donnees/cron.log 2>&1
```

La fiche d'un point suit les nouvelles mesures toute seule ; pour les cartes, relancez `calculer`. La fiche indique
combien d'heures de pluie sont mesurées, et la couche « Pluie » dit pour chaque heure si elle est mesurée ou prévue.

**Voir et choisir les stations :** les gouttes bleues de la carte sont les stations prises en compte, les blanches en
pointillé celles qui sont ignorées. Le menu « Stations de pluie » donne pour chacune sa part dans la pluie mesurée, son cumul
sur 48 h et l'heure de sa dernière mesure.

- Décochez une station pour que les trois modèles l'ignorent, par exemple si sa mesure semble fausse. Le choix est gardé.
- La fiche d'un point suit aussitôt. Les cartes attendent un calcul : cliquez sur « Recalculer les cartes », qui met à jour le
  modèle affiché (environ 10 minutes pour toute la forêt, car les 14 jours passés sont refaits).
- S'il reste moins de 3 stations, la pluie prévue est utilisée. Pour les heures lues par le radar, les stations de la
  zone (Fontainebleau, Nemours, Milly et Courdimanche) corrigent sa quantité de pluie.

## Lire la carte

La barre du bas change l'heure affichée (heure de Paris), des 24 h précédant la prévision jusqu'à sa fin.

**Modèle météo** : AROME, ICON-D2 ou HARMONIE DMI. Le choix vaut pour tout ce qui suit : score, vent, couches météo,
heures disponibles et fiche d'un point. L'heure affichée est gardée si la nouvelle prévision la contient. Un modèle
grisé n'a pas encore de cartes : lancez `calculer`.

**Couche**
- **Score du bloc (V1) :** le modèle complet, avec terrain, soleil, vent local et séchage de chaque face.
- **Score simple (V0) :** la météo seule, sans terrain. Il sert de comparaison.
- **Vent au niveau du bloc :** en m/s, après l'effet du relief et des arbres.

**Face**
- **Dessus, nord, est, sud ou ouest :** la face du bloc tournée dans cette direction.
- **Meilleure face :** y a-t-il au moins un côté grimpable ? Le dessus ne compte pas.
- **Moyenne des 4 côtés :** l'état général du bloc, sans le dessus.

**Couleurs.** L'échelle va toujours de 0 (rouge sombre) à 1 (vert clair). Elle n'est jamais ajustée
aux conditions du jour : une carte toute rouge veut dire que c'est mauvais partout.

**Motifs**

| Motif | Sens |
|---|---|
| Hachures blanches | **Mouillé** : un film d'eau couvre la surface |
| Points blancs | **Condensation** : la roche est au point de rosée, ou presque |
| Tirets verticaux noir et blanc | **Incertain** : le résultat dépend de l'état du rocher il y a 14 jours. La couleur montre le cas le plus pessimiste |

**À savoir :** le score ne juge que la surface. Une face verte peut cacher un grès encore humide à
l'intérieur, donc fragile, surtout après une longue pluie : vérifiez sur place.

## Voir les données derrière le score

Le menu « Couche » affiche aussi ce que lit le modèle :

| Groupe | Couches |
|---|---|
| Météo (modèle choisi) | température, humidité, vent à 10 m et à 100 m, pluie, rayonnement solaire, infrarouge du ciel |
| Arbres (IGN) | type de forêt, couvert à 20 m, couvert à 100 m par direction, vent restant sous les arbres en été et en hiver |
| Relief (IGN) | altitude, hauteur de l'horizon par direction, effet du relief sur le vent, ciel visible |

- La météo d'AROME garde ses mailles d'origine, d'environ 2,5 km ; celle des autres modèles est ramenée à ces mêmes mailles. La valeur est écrite dans chacune. La météo suit
  le curseur des heures ; les arbres et le relief ne changent pas.
- Passez le curseur sur la carte : la valeur et le score du bloc à cet endroit s'affichent sous la
  légende. Sur écran tactile, touchez la carte.
- L'échelle de la météo couvre toutes les heures affichées : elle ne bouge pas d'une heure à l'autre,
  mais change d'une prévision à l'autre.
- Le vent à 100 m est celui dont part le modèle. Il vient d'Open-Meteo, parfois quelques minutes après le
  reste. **S'il manque, `calculer` s'arrête et le dit** : relancez `telecharger` un peu plus tard.

## Comprendre un point

Cliquez sur la carte, ou saisissez des coordonnées puis « Placer » :

- `48.4461, 2.6372`
- `48°26'46"N 2°38'14"E`

La fiche s'ouvre en 1 à 3 secondes :

- **Tableau des faces :** score, état et séchage restant. Cliquez sur une face pour en voir le détail.
  « Après la fin de la prévision » veut dire que la face ne sèche pas d'ici là.
- **Phrase d'explication :** ce qui limite le score, du plus gênant au moins gênant. Elle affiche
  « Rocher pas encore sec, ne grimpez pas » dès qu'il reste de l'eau en surface.
- **Pluie reçue en 48 h :** quantité tombée sur la face choisie, part poussée par le vent, d'où venait ce vent
  et heure à laquelle l'essentiel (90 %) était tombé. Une face peut rester mouillée à cause d'un vent de la veille, même s'il a tourné
  depuis. La courbe du même nom compare les cinq faces.
- **Selon le modèle météo :** voir ci-dessous.
- **Pourquoi ce vent :** du vent prévu à 100 m au vent sur la face, facteur par facteur. Relief : plus de 1
  sur une crête, 0,25 dans un creux abrité, avec la déviation du vent si elle atteint 5°. Arbres et hauteur :
  0,48 en terrain ouvert, 0,03 au minimum sous un couvert dense. Pente au vent, sous les arbres : plus de 1 là où le
  vent monte la pente, car la colline pousse l'air entre les troncs ; 1 ailleurs.
- **Météo et terrain :** air prévu par AROME et air corrigé sous les arbres, pluie avant et après les arbres, soleil, altitude, couvert.
- **Courbes :** survolez pour lire les valeurs, cliquez pour aller à cette heure.

La courbe « Ce qui gêne » montre d'où vient un mauvais score. Tout se lit dans le même sens :
**0 = rien à signaler, 1 = phénomène au maximum.** Une seule courbe à 1 suffit à mettre le score à 0.
Le score juge l'humidité du rocher, pas la chaleur ni l'adhérence, qui dépendent trop de la peau de
chacun : un rocher sec en plein été peut avoir un score de 1.

| Courbe | 0 | 1 |
|---|---|---|
| Film d'eau | surface sans eau | surface mouillée (0,05 mm ou plus) |
| Condensation | roche à 2 °C ou plus au-dessus du point de rosée | roche au point de rosée ou en dessous |

### Enregistrer ses lieux

Pour retrouver un secteur ou un bloc sans ressaisir ses coordonnées :

- depuis la fiche d'un point, « Enregistrer ce lieu », puis donnez-lui un nom ;
- ou dans « Mes lieux », « + Ajouter un lieu », avec un nom et des coordonnées GPS.

Vos lieux restent enregistrés d'une fois sur l'autre et apparaissent sur la carte. Cliquez sur leur nom, dans la liste ou sur
la carte, pour ouvrir leur fiche ; ✎ change le nom ou la position, ✕ supprime. Un lieu doit être dans le cadre noir de la carte.

### Voir les blocs de 6c et plus

La carte montre les 5 140 blocs de 6c et plus recensés par [Boolder](https://www.boolder.com) : de petits points, qui
grossissent un peu de près. Les 90 secteurs ont un contour en tirets et un nom, en rouge si Boolder y signale un avertissement. Dans la section « Blocs 6c et plus » :

- **Afficher les blocs sur la carte :** décochez pour les cacher ;
- **Afficher les secteurs :** de même pour les contours et les noms ;
- **Cotations :** cliquez sur une ou plusieurs cotations pour ne voir qu'elles, sur « Toutes » pour revenir ;
- **Chercher :** tapez une partie du nom d'un bloc ou d'un secteur, sans vous soucier des accents. La recherche porte sur tous ces blocs, même
  filtrés ou cachés.

Passez le curseur sur un bloc pour lire son nom, cliquez pour ouvrir sa fiche : lien bleau.info, photo avec le tracé, blocs voisins,
puis les mêmes conditions que pour n'importe quel point. Les photos viennent du site de Boolder et demandent une connexion.
Un bloc hors du cadre noir a une fiche, mais pas de conditions.

Cliquez sur le nom d'un secteur pour le cadrer et lire sa description. **Les avertissements (secteur fermé après un incendie, période de
chasse…) sont repris de Boolder tels quels**, à la date de la dernière mise à jour ci-dessous : vérifiez avant de partir.

Pour reprendre les derniers ajouts de Boolder, puis recharger la page :

```bash
.venv/bin/python -m bleau.cli blocs
```

### Comparer les modèles météo

La carte et la fiche suivent le modèle choisi dans le menu. Quelques secondes après l'ouverture de la fiche, le même point est
aussi calculé avec les deux autres : la section « Comparaison des modèles » les montre toujours tous. À côté d'AROME :

| Modèle | Service | Maille | Prévision | Intérêt |
|---|---|---|---|---|
| ICON-D2 | allemand (DWD) | 2,1 km | 48 h | conçu indépendamment d'AROME |
| HARMONIE DMI | danois (DMI) | 2 km | 60 h | de la même famille qu'AROME, donc moins indépendant |

- **« Sec selon 2 modèles sur 3 »** : les modèles ne sont pas d'accord, la prévision est incertaine. S'ils sont d'accord, elle
  est plus solide, pas certaine.
- « Sec » a le même sens que dans la colonne « Séchage restant », pour la face choisie.
- La pluie déjà mesurée est la même pour tous les modèles. Seule la pluie prévue les distingue : la fiche indique combien
  d'heures sont mesurées.
- Un modèle absent ou trop ancien est signalé dans sa ligne ; la carte et les autres modèles restent utilisables.

`telecharger` et `amorcer` mettent ces modèles à jour. Il faut 72 h de passé : **sur une installation existante, le premier
`telecharger` récupère 14 jours**, ce qui prend quelques minutes de plus. Pour retirer un modèle, supprimez son
bloc dans `comparaison`, dans `config.yaml`.

## Noter ses observations

Cliquez sur le point où vous étiez, puis « Noter ce que j'ai vu ici ». Indiquez l'heure, la face, l'état
du rocher (sec, humide, mouillé), le vent ressenti et, si vous avez grimpé, l'adhérence. Une sortie
passée convient aussi. Vos notes sont listées dans « Mes observations », où vous pouvez les supprimer.

**Notez aussi les jours où tout va bien :** en ne relevant que les erreurs, on fausse la comparaison.

Pour comparer vos notes au modèle :

```bash
.venv/bin/python -m bleau.cli evaluer
```

La commande refait le calcul pour chaque lieu et heure notés, avec les réglages actuels, et affiche :

- **sec ou non sec :** score de Brier de V1, de V0 et d'une réponse constante (plus bas = mieux) ;
- **adhérence :** corrélation de rang entre le score et votre note (1 = même classement) ;
- **désaccords :** les cas où le modèle est trop optimiste ou trop pessimiste ;
- **pluie mesurée :** le score de Brier avec elle, et avec la seule pluie prévue ;
- **vent :** ce que le modèle calcule quand vous ressentez un vent nul, faible ou fort.

Sous 30 observations, le résultat est « non concluant ». Le détail est dans `donnees/evaluation.csv`.
Une note n'est comparable que si la météo des 3 jours précédents est archivée : pour une sortie plus
ancienne (3 mois au plus), lancez d'abord `amorcer --jours N`. Vos notes ne modifient jamais le
modèle toutes seules.

## Automatiser la mise à jour

Avec `cron`, tant que l'ordinateur est allumé. Ouvrez `crontab -e` et ajoutez cette ligne, avec le
bon chemin :

```
20 */3 * * *  cd /chemin/carte-conditions-escalade-fontainebleau && .venv/bin/python -m bleau.cli telecharger >> donnees/cron.log 2>&1 && .venv/bin/python -m bleau.cli calculer >> donnees/cron.log 2>&1
```

Chaque passage peut transférer 1 Go ou plus : espacez-les si votre connexion est limitée. Le journal
est dans `donnees/cron.log`.

## Importer un run à la main

Dans l'application : « Données météo », choisir le fichier, « Importer ». Les cartes sont recalculées.
Le fichier doit être un GRIB1 ou GRIB2 d'AROME, de 500 Mo au plus, avec température, humidité,
vent à 10 m, pluie et rayonnement solaire. S'il manque une variable, le message dit laquelle.
Sans vent à 100 m dans le fichier, lancez aussi `telecharger`.

Ou en ligne de commande, suivi de `calculer` :

```bash
.venv/bin/python -m bleau.cli importer fichier.grib2
```

## Toutes les commandes

À faire précéder de `.venv/bin/python -m bleau.cli`. Les relancer est sans danger.

| Commande | Effet |
|---|---|
| `servir` | lance l'application |
| `telecharger` | dernière prévision Météo-France, début des précédentes, et runs manquants des autres modèles |
| `telecharger --jours 14` | historique depuis Météo-France : plus précis qu'`amorcer`, mais 12 Go et environ 20 minutes |
| `amorcer` | historique depuis Open-Meteo, léger ; l'infrarouge du ciel est alors estimé |
| `mesurer` | ajoute la pluie mesurée : stations, et radar avec une clé ([détails](#pluie-mesurée)) |
| `calculer` | cartes horaires de chaque modèle ; `--modele icond2` pour un seul, `--tout` pour repartir de zéro |
| `importer fichier` | ajoute un GRIB |
| `evaluer` | compare vos observations aux scores V1 et V0 |
| `resume` | contenu et valeurs extrêmes des données météo ; `--modele icond2` ou `dmi` pour un autre modèle |
| `terrain` | couches de terrain, avec images de contrôle |
| `vent` | refait les couches de vent après un changement de réglage, avec une image ; sans téléchargement |
| `sechage` | durées de séchage selon le vent, l'humidité, la quantité d'eau et la température |

## Réglages

Tout est dans `config.yaml`, commenté. Relancez `calculer`, puis `servir`, après un changement.
Pour `vent: relief`, `couvert` ou `directions`, lancez d'abord `vent`.

| Réglage | Quand y toucher |
|---|---|
| `serveur: port` | le port 8000 est déjà pris |
| `vent: couvert: cd` | le vent en forêt paraît trop faible (baissez) ou trop fort (augmentez) |
| `vent: couvert: hiver_feuillu` | le vent sous les feuillus nus paraît trop faible (baissez) ou trop fort (augmentez) |
| `vent: relief: abri`, `debut_…`, `plein_…` | les creux paraissent trop ou pas assez abrités |
| `vent: relief: pression` | en forêt, les pentes face au vent sèchent trop vite (baissez) ou trop lentement (augmentez) ; 0 supprime l'effet |
| `mesures: actif` | pour revenir à la seule pluie prévue (`false`) |
| `foret: humidification`, `refroidissement` | l'air en forêt paraît trop sec (augmentez) ou trop humide (baissez) |
| `pluie: capture` | les faces au vent paraissent trop (baissez) ou pas assez (augmentez) mouillées par rapport aux autres |
| `rocher: Wmax` | le rocher sèche plus vite (augmentez) ou plus lentement (baissez) qu'en réalité |
| `rocher: h1` | l'effet du vent sur le séchage paraît trop faible (augmentez) ou trop fort (baissez) |
| `score: marge_rosee` | par temps humide, le score paraît trop bas (baissez) ou trop haut (augmentez) |

Les données sont dans `donnees/`, hors du dépôt. Les cartes d'anciennes prévisions s'effacent seules
(seule la dernière est gardée, 1,3 Go par modèle, plus environ 0,5 Go pour accélérer le calcul suivant). Si vous supprimez ce dossier, refaites les étapes 4 et 5.
**Vos observations et vos lieux y sont aussi**, dans `observations.sqlite` : c'est le seul fichier irremplaçable, sauvegardez-le.

**Zone plus petite, pour des essais rapides :** mettez `emprise: pilote` (5 × 5 km autour de Franchard
et Apremont), puis lancez `terrain` (1 minute) et `calculer` (moins d'une minute).

## Debug

| Message ou symptôme | Solution |
|---|---|
| « Interface non construite » ou « plus ancienne que le code » | après l'installation ou un `git pull` : `cd web && npm install && npm run build`, puis relancez `servir` |
| « can't access property … is undefined » en plaçant un point | même cause, page d'une ancienne version : reconstruisez l'interface comme ci-dessus, relancez `servir` et rechargez avec `Ctrl+Maj+R` |
| « Serveur injoignable » | `servir` est arrêté : relancez-le |
| « le port 8000 est déjà pris » | une application tourne déjà, peut-être dans une ancienne version : arrêtez-la, ou changez `serveur: port` |
| « Cette page est d'une ancienne version » | rechargez avec `Ctrl+Maj+R` |
| « hors de la zone calculée » | le point est hors du cadre noir de la carte |
| « La hauteur des arbres n'est pas publiée ici » | le point est à l'est de la longitude 2,81 : voir « Zone couverte » |
| « Cartes calculées par une version précédente » | lancez `calculer` |
| « Déjà en cours » | un autre téléchargement ou calcul tourne : attendez qu'il finisse |
| Longs messages `HDF5-DIAG … No such file or directory` à propos d'un `.tmp` | sans gravité : HDF5 les affiche en créant un fichier, qui est bien écrit |
| « Vent AROME à 100 m absent » | relancez `telecharger` un peu plus tard ; pour des jours plus anciens, `amorcer --jours N` |
| « Réglages du vent modifiés » | lancez `vent`, puis `calculer` |
| « Couche absente … f_relief.tif » | terrain d'une version précédente : refaites l'étape 4 de l'installation |
| « Clé Météo-France refusée » | elle a expiré, ou il manque un abonnement : voir [Pluie mesurée](#pluie-mesurée). Les stations restent lues une fois par jour |
| Prévision ancienne | lancez `telecharger`, `calculer`, puis rechargez la page |
| Score visible mais pas le fond de carte | le Plan IGN demande une connexion internet |
| Rien ne s'explique | `resume` montre ce que contiennent les données météo |

## Limites

**Pas encore prouvé :** sans au moins 30 observations, rien ne montre que V1 prédit mieux que V0.

- Hors périmètre : comptes utilisateur, déploiement, dévers, forme réelle des blocs.
- L'air sous les arbres est corrigé par une règle simple (jusqu'à 2 °C plus frais au soleil, jusqu'à
  30 % moins sec). Les 30 % sont une estimation, et rien n'a été vérifié en hiver.
- Des observations de terrain ont montré que le modèle était trop optimiste avant cette correction et
  la marge de 2 °C ; leur effet n'a pas encore été confronté à des relevés.
- Le grès n'absorbe pas l'humidité de l'air. Pour en tenir compte, le score baisse dès que la roche est
  à moins de 2 °C du point de rosée. Cette marge est un choix, pas une mesure.
- L'eau absorbée par le grès n'est pas modélisée : elle dépend trop de la nature du grès, qui varie d'un
  bloc à l'autre. « Sec » veut donc dire sec en surface ; rien ne signale un grès humide à l'intérieur.
- Vent : les seuils d'abri et la valeur 0,25 sont des hypothèses. L'air est supposé neutre : la nuit par temps
  calme, le vent près du sol est sans doute surestimé. Les tourbillons et rafales ne sont pas modélisés.
- Vent sur les pentes boisées : la poussée de la pente au vent vient d'une théorie pour collines basses, sans mesure sur
  des blocs. Sa force (`pression`) est donc à caler avec vos observations.
- Le LiDAR a été volé sans feuilles (janvier à mars 2024) : la densité des feuillus peut être sous-estimée.
- Le couvert compte tout ce qui dépasse 3 m, bâtiments compris (Barbizon).
- La BD Forêt V2 est plus ancienne que le LiDAR : des pixels classés « ouvert » portent des arbres.
- Les précipitations AROME comprennent la neige : elle est traitée comme de l'eau liquide.
- La pluie mesurée vient de stations situées jusqu'à 45 km : une averse très locale peut leur échapper. Le radar comble ce
  manque, seulement aux heures où il a été lu.
- La pluie poussée par le vent vient de formules établies en terrain ouvert et sur des bâtiments. La part qui
  touche vraiment un bloc (`pluie: capture`, 0,5) et le ruissellement (0,2) sont des estimations.
- La quantité d'eau retenue (`Wmax`, 0,2 mm) et l'effet du vent sur l'évaporation (`h0`, `h1`) sont des
  valeurs choisies, pas mesurées sur des blocs. Le temps de séchage est presque proportionnel à `Wmax`.

## Données et licences

- Prévisions : Météo-France, AROME (Licence Ouverte 2.0) ; historique via Open-Meteo (CC BY 4.0).
- Pluie mesurée : Météo-France, stations et radar (Licence Ouverte 2.0).
- Modèles comparés : ICON-D2 (Deutscher Wetterdienst) et HARMONIE-AROME (Danmarks Meteorologiske Institut), via Open-Meteo (CC BY 4.0).
- Relief, forêt et fond de carte : IGN, Géoplateforme (Licence Ouverte 2.0).
- Blocs : [Boolder](https://github.com/boolder-org/boolder-data) (CC BY 4.0), réduits aux 6c et plus. Photos affichées depuis leur site.
