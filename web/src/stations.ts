import * as maplibregl from "maplibre-gl";
import { appel, heureLongue, nb, pc, type Station, type Stations } from "./api";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const MEMOIRE = "stations", GOUTTE = "M9 1.5C6 6 3 9 3 13a6 6 0 0 0 12 0c0-4-3-7-6-11.5Z";

let carte: maplibregl.Map, apres: () => Promise<void>;
let donnees: Stations;
let visibles = true, enCours = false;
let marques: maplibregl.Marker[] = [], bulle: maplibregl.Popup | null = null, ouverte = "";

const compte = (s: Station) => donnees.actif && s.active && !s.muette;

/** Le rôle de la station dans le calcul, en une phrase. */
function role(s: Station): string {
  if (!donnees.actif) return "Ignorée : la pluie mesurée est désactivée dans config.yaml";
  if (!s.active) return "Désactivée : ignorée par le modèle";
  if (s.muette) return "Ignorée : aucune mesure depuis 48 h";
  return `Prise en compte, pour ${s.part < 0.01 ? "moins de 1\u00a0%" : pc(s.part)} de la pluie mesurée`;
}
const releve = (s: Station) => `À ${s.km} km du centre`
  + (s.pluie_48h == null ? "" : ` · ${nb(s.pluie_48h)} mm en 48 h`) + ` · dernière mesure ${heureLongue(s.derniere)}`;

/** Une fois le style de la carte prêt. suite : appelée après chaque changement de choix. */
export async function installerStations(c: maplibregl.Map, suite: () => Promise<void>) {
  carte = c;
  apres = suite;
  try { visibles = localStorage.getItem(MEMOIRE) !== "non"; } catch { /* stockage refusé */ }
  donnees = await appel<Stations>("/api/stations");
  $<HTMLInputElement>("voir-stations").checked = visibles;
  $("voir-stations").addEventListener("change", (e) => {
    visibles = (e.target as HTMLInputElement).checked;
    try { localStorage.setItem(MEMOIRE, visibles ? "oui" : "non"); } catch { /* stockage refusé */ }
    dessiner();
  });
  $("cadrer-stations").addEventListener("click", () => {
    const b = new maplibregl.LngLatBounds();
    donnees.stations.forEach((s) => b.extend([s.lon, s.lat]));
    if (!visibles) $("voir-stations").click();
    carte.fitBounds(b, { padding: innerWidth > 1000 ? { left: 370, right: 60, top: 60, bottom: 140 } : 40 });
  });
  dessiner();
  $("stations").hidden = false;
}

async function choisir(s: Station, active: boolean) {
  if (enCours) return;
  enCours = true;
  dessiner();
  let probleme = "";
  try {
    donnees = await appel<Stations>(`/api/stations/${s.id}`, { method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active }) });
    dessiner();
    await apres();
  } catch (e) {
    probleme = (e as Error).message;
  }
  enCours = false;
  dessiner(probleme);
}

function dessiner(probleme = "") {
  const l = donnees.stations, n = l.filter(compte).length;
  $("nb-stations").textContent = l.length ? `${n} sur ${l.length} prises en compte` : "aucune";
  const aide = $("aide-stations");
  aide.classList.toggle("erreur", !!probleme || (l.length > 0 && n < donnees.minimum));
  aide.textContent = probleme || (!l.length ? "Aucune mesure pour l'instant : lancez « mesurer » ou « telecharger »."
    : !donnees.actif ? "La pluie mesurée est désactivée dans config.yaml."
    : n < donnees.minimum ? `Il faut au moins ${donnees.minimum} stations : le modèle utilise la pluie prévue.`
    : "Décochez une station pour que le modèle l'ignore. Les plus proches de la forêt comptent le plus.")
    + (donnees.actif && donnees.radar_48h ? ` Sur ${donnees.radar_48h} des 48 dernières heures, le radar complète la mesure : les stations de la zone corrigent alors sa quantité de pluie.` : "");
  $("cadrer-stations").hidden = !l.length;
  $("liste-stations").replaceChildren(...l.map((s) => {
    const li = document.createElement("li"), coche = document.createElement("input"), nom = document.createElement("button");
    const infos = document.createElement("small"), etat = document.createElement("small");
    coche.type = "checkbox";
    coche.checked = s.active;
    coche.disabled = enCours || !donnees.actif;
    coche.setAttribute("aria-label", `Prendre en compte ${s.nom}`);
    coche.addEventListener("change", () => void choisir(s, coche.checked));
    nom.type = "button";
    nom.title = "Voir sur la carte";
    etat.textContent = role(s);
    infos.textContent = releve(s);
    nom.append(s.nom, etat, infos);
    nom.addEventListener("click", () => {
      if (!visibles) $("voir-stations").click();
      carte.easeTo({ center: [s.lon, s.lat] });
      ouvrir(s);
    });
    li.append(nom);
    li.prepend(coche);
    return li;
  }));
  marques.forEach((m) => m.remove());
  marques = !visibles ? [] : l.map((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `station${compte(s) ? "" : " ignoree"}`;
    b.title = `${s.nom} : ${role(s)}`;
    b.setAttribute("aria-label", b.title);
    b.innerHTML = `<svg viewBox="0 0 18 22" aria-hidden="true"><path d="${GOUTTE}"/></svg>`;
    b.addEventListener("click", (e) => { e.stopPropagation(); ouvrir(s); });      // sinon la carte place aussi un point
    return new maplibregl.Marker({ element: b }).setLngLat([s.lon, s.lat]).addTo(carte);
  });
  const s = l.find((x) => x.id === ouverte);
  if (s && visibles) ouvrir(s);
  else bulle?.remove();
}

function ouvrir(s: Station) {
  bulle?.remove();
  const el = document.createElement("div"), titre = document.createElement("h2"), b = document.createElement("button");
  const lignes = [role(s), releve(s)].map((t) => Object.assign(document.createElement("p"), { textContent: t }));
  titre.textContent = `Station ${s.nom}`;
  b.type = "button";
  b.textContent = s.active ? "Désactiver" : "Activer";
  b.disabled = enCours || !donnees.actif;
  b.addEventListener("click", () => void choisir(s, !s.active));
  el.append(titre, ...lignes, b);
  el.style.display = "contents";
  bulle = new maplibregl.Popup({ className: "bulle-station", offset: 12, maxWidth: "260px", focusAfterOpen: false })
    .setLngLat([s.lon, s.lat]).setDOMContent(el).addTo(carte);
  ouverte = s.id;
  bulle.on("close", () => { ouverte = ""; });
}
