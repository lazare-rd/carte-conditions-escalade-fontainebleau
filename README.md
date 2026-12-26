# Conditions d'escalade à Fontainebleau

Application locale : pour chaque heure, une carte des conditions (rocher sec et froid, ou non)
en forêt de Fontainebleau. La valeur d'un pixel signifie « conditions sur un bloc qui se
trouverait ici ».

**État : étape a (météo, archive, amorçage).** Le terrain, le modèle du rocher, l'API et
l'interface ne sont pas encore faits.

## Installation

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Commandes météo

| Commande | Effet |
|---|---|
| `python -m bleau.cli amorcer --jours 14` | historique depuis l'archive publique Open-Meteo |
| `python -m bleau.cli telecharger` | archive le dernier run Météo-France en entier et le début des précédents |
| `python -m bleau.cli telecharger --jours 14` | amorçage depuis les GRIB d'origine (environ 110 Mo par run, 12 Go au total) |
| `python -m bleau.cli importer fichier.grib2` | import manuel d'un run GRIB1/GRIB2 |
| `python -m bleau.cli resume` | variables, unités, min/max du dernier run et de l'historique |
| `python -m pytest` | tests, sans réseau |

Toutes sont idempotentes. Exemple de cron (AROME : un run toutes les 3 h) :

    20 */3 * * *  cd /chemin/bleau && .venv/bin/python -m bleau.cli telecharger >> donnees/cron.log 2>&1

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
- Les précipitations AROME comprennent la neige : elle est traitée comme de l'eau liquide.
- `Wmax` et `D` seront ajustés sur la seule contrainte « 1 à 2 h au soleil et au vent » ; les
  coefficients de vent sont des estimations non testées.
