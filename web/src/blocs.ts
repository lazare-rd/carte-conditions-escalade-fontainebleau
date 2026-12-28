import * as maplibregl from "maplibre-gl";
import { appel, echapper, type Bloc, type Secteur } from "./api";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const TYPES: Record<string, string> = { wall: "mur", slab: "dalle", overhang: "dévers", roof: "toit", traverse: "traversée" };
const MAX_RESULTATS = 30, MAX_SECTEURS = 5, VOISINS_M = 5;
const COUCHE = "blocs", CONTOURS = "contours", NOMS = "noms-secteurs", MEMOIRE = "blocs";

let carte: maplibregl.Map, ouvrir: (b: Bloc) => void;
let blocs: Bloc[] = [];
let secteurs: Secteur[] = [];
let visibles = true, secteursVisibles = true;
const cotations = new Set<string>();                   // vide : toutes

/** « Le Cœur, à gauche » → « lecoeuragauche » : la recherche ignore accents, espaces et ponctuation. */
const simplifier = (t: string) =>
  t.toLowerCase().replace(/œ/g, "oe").replace(/æ/g, "ae").normalize("NFKD").replace(/[^\p{L}\p{N}]/gu, "");

const nombre = (n: number) => n.toLocaleString("fr-FR");
const photo = (b: Bloc) => `https://assets.boolder.com/proxy/topos/${b.photo}`;

/** Une fois le style de la carte prêt. */
export async function installer(c: maplibregl.Map, action: (b: Bloc) => void) {
  carte = c;
  ouvrir = action;
  const d = await appel<{ champs: string[]; secteurs: Secteur[]; blocs: unknown[][] }>("/api/blocs");
  blocs = d.blocs.map((v) => {
    const b = Object.fromEntries(d.champs.map((n, i) => [n, v[i]])) as unknown as Bloc;
    return { ...b, cle: simplifier(b.nom), cleCourte: simplifier(b.nom.replace(/^(les? |la |l['’])/i, "")) };
  });
  const nb = new Map<string, number>();
  for (const b of blocs) nb.set(b.secteur, (nb.get(b.secteur) ?? 0) + 1);
  secteurs = d.secteurs.map((s) => ({ ...s, cle: simplifier(s.nom), nb: nb.get(s.nom) ?? 0 }));
  lireMemoire();
  const attribution = "Blocs et secteurs : Boolder (CC BY 4.0)";
  carte.addSource(CONTOURS, { type: "geojson", attribution, data: { type: "FeatureCollection",
    features: secteurs.map((s) => ({ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [s.contour] } })) } });
  carte.addLayer({ id: CONTOURS, type: "line", source: CONTOURS, paint: {
    "line-color": "#191919", "line-width": 1, "line-opacity": selonZoom(11, 0.35, 14, 0.6), "line-dasharray": [4, 3] } });
  carte.addSource(COUCHE, { type: "geojson", attribution, data: { type: "FeatureCollection",
    features: blocs.map((b, i) => ({ type: "Feature", properties: { i, c: b.cotation }, geometry: { type: "Point", coordinates: [b.lon, b.lat] } })) } });
  carte.addLayer({ id: COUCHE, type: "circle", source: COUCHE, paint: {
    "circle-color": "#191919", "circle-stroke-color": "#ffffff",       // un liseré sépare les points qui se touchent
    "circle-stroke-width": selonZoom(14, 0, 16, 0.8), "circle-stroke-opacity": 0.8 } });
  // Noms : les secteurs connus d'abord, les autres là où la place le permet ; plus rien de près, pour voir les blocs.
  carte.addSource(NOMS, { type: "geojson", attribution, data: { type: "FeatureCollection",
    features: secteurs.map((s, i) => ({ type: "Feature", properties: { i, nom: s.nom, priorite: s.priorite, alerte: !!s.avertissement },
      geometry: { type: "Point", coordinates: s.centre } })) } });
  carte.addLayer({ id: NOMS, type: "symbol", source: NOMS, minzoom: 11, maxzoom: 16,
    layout: { "text-field": ["get", "nom"], "text-font": ["sans-serif"], "text-size": 12, "text-max-width": 8, "text-padding": 6,
      "symbol-sort-key": ["get", "priorite"] },
    paint: { "text-color": ["case", ["get", "alerte"], "#a3161b", "#191919"], "text-halo-color": "#ffffffd9", "text-halo-width": 1.4 } });
  preparerCotations();
  appliquer();
  survoler();
  $("blocs").hidden = false;
}

// --- Affichage et filtre ---
const selonZoom = (...v: number[]) => ["interpolate", ["linear"], ["zoom"], ...v] as maplibregl.ExpressionSpecification;

function lireMemoire() {
  try {
    const m = JSON.parse(localStorage.getItem(MEMOIRE) ?? "{}");
    visibles = m.visibles !== false;
    secteursVisibles = m.secteurs !== false;
    for (const c of m.cotations ?? []) if (blocs.some((b) => b.cotation === c)) cotations.add(c);
  } catch { /* réglage illisible : valeurs par défaut */ }
}

function appliquer() {
  carte.setLayoutProperty(COUCHE, "visibility", visibles ? "visible" : "none");
  for (const c of [CONTOURS, NOMS]) carte.setLayoutProperty(c, "visibility", secteursVisibles ? "visible" : "none");
  $<HTMLInputElement>("voir-secteurs").checked = secteursVisibles;
  carte.setFilter(COUCHE, cotations.size ? ["in", ["get", "c"], ["literal", [...cotations]]] : null);
  // De loin, de petits points, un peu plus marqués quand un filtre en laisse peu.
  const peu = cotations.size > 0;
  carte.setPaintProperty(COUCHE, "circle-radius", peu ? selonZoom(11, 1.6, 13, 2.4, 15, 3.2, 17, 4.5) : selonZoom(11, 0.8, 13, 1.4, 15, 2.8, 17, 4.5));
  carte.setPaintProperty(COUCHE, "circle-opacity", peu ? 0.85 : selonZoom(11, 0.45, 14, 0.7, 15.5, 0.85));
  $<HTMLInputElement>("voir-blocs").checked = visibles;
  $("nb-blocs").textContent = !visibles ? "masqués"
    : nombre(cotations.size ? blocs.filter((b) => cotations.has(b.cotation)).length : blocs.length);
  $("cotations").querySelectorAll("button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.value ? cotations.has(b.value) : !cotations.size)));
  try { localStorage.setItem(MEMOIRE, JSON.stringify({ visibles, secteurs: secteursVisibles, cotations: [...cotations] })); } catch { /* stockage refusé */ }
}

function preparerCotations() {
  $("cotations").replaceChildren(...["", ...new Set(blocs.map((b) => b.cotation).sort())].map((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.value = c;
    b.textContent = c || "Toutes";
    b.addEventListener("click", () => {
      if (!c) cotations.clear();
      else if (!cotations.delete(c)) cotations.add(c);
      visibles = true;                                 // choisir une cotation, c'est vouloir la voir
      appliquer();
    });
    return b;
  }));
  $("voir-blocs").addEventListener("change", (e) => { visibles = (e.target as HTMLInputElement).checked; appliquer(); });
  $("voir-secteurs").addEventListener("change", (e) => { secteursVisibles = (e.target as HTMLInputElement).checked; appliquer(); });
}

// --- Survol et clic ---
/** Blocs affichés à cet endroit de l'écran, du plus proche au plus lointain. */
function sous(p: maplibregl.Point): Bloc[] {
  if (!carte?.getLayer(COUCHE)) return [];
  const m = matchMedia("(pointer: coarse)").matches ? 12 : 5;
  const ecart = (b: Bloc) => carte.project([b.lon, b.lat]).dist(p);
  return carte.queryRenderedFeatures([[p.x - m, p.y - m], [p.x + m, p.y + m]], { layers: [COUCHE] })
    .map((f) => blocs[f.properties.i]).sort((a, b) => ecart(a) - ecart(b));
}
export const blocSous = (p: maplibregl.Point): Bloc | undefined => sous(p)[0];

// --- Secteurs ---
const secteurSous = (p: maplibregl.Point): Secteur | undefined =>
  carte?.getLayer(NOMS) && secteurs[carte.queryRenderedFeatures(p, { layers: [NOMS] })[0]?.properties.i];

/** Clic sur le nom d'un secteur. */
export function ouvrirSecteurSous(p: maplibregl.Point): boolean {
  const s = secteurSous(p);
  if (s) allerAuSecteur(s);
  return !!s;
}

let infoSecteur: maplibregl.Popup | undefined;

/** Cadre le secteur et le décrit dans une bulle posée sur son bord nord, sans cacher ses blocs. */
function allerAuSecteur(s: Secteur) {
  const [lons, lats] = [s.contour.map((p) => p[0]), s.contour.map((p) => p[1])];
  const [o, e, sud, n] = [Math.min(...lons), Math.max(...lons), Math.min(...lats), Math.max(...lats)];
  const grand = innerWidth > 1000;
  if (!grand) scrollTo({ top: 0 });
  carte.fitBounds([[o, sud], [e, n]], { maxZoom: 17, padding: grand
    ? { left: 350, right: document.body.classList.contains("avec-panneau") ? 474 : 30, top: 200, bottom: 120 } : { left: 15, right: 15, top: 180, bottom: 90 } });
  const el = document.createElement("div");
  el.innerHTML = `<h2>${echapper(s.nom)}</h2><p>${s.nb ? `${nombre(s.nb)} bloc${s.nb > 1 ? "s" : ""} de 6c et plus` : "Aucun bloc de 6c et plus"}</p>
    ${s.avertissement ? `<p class="avertissement">${echapper(s.avertissement)}</p>` : ""}
    ${s.description ? `<p class="description">${echapper(s.description)}</p>` : ""}`;
  infoSecteur?.remove();
  infoSecteur = new maplibregl.Popup({ className: "bulle-secteur", anchor: "bottom", maxWidth: "300px", focusAfterOpen: false })
    .setLngLat([(o + e) / 2, n]).setDOMContent(el).addTo(carte);
}

function survoler() {
  const bulle = new maplibregl.Popup({ closeButton: false, closeOnClick: false, className: "bulle-bloc", offset: 8, maxWidth: "260px" });
  let vu: Bloc | undefined, minuterie = 0;
  const quitter = () => { vu = undefined; clearTimeout(minuterie); bulle.remove(); carte.getCanvas().style.cursor = ""; };
  carte.on("mousemove", (e) => {
    if (e.originalEvent.buttons) return;
    const nom = secteurSous(e.point), b = nom ? undefined : sous(e.point)[0];
    if (b !== vu || !b) quitter();
    if (nom) carte.getCanvas().style.cursor = "pointer";
    if (!b || b === vu) return;
    vu = b;
    carte.getCanvas().style.cursor = "pointer";
    bulle.setLngLat([b.lon, b.lat]).setText(`${b.nom} ${b.cotation}`).addTo(carte);
    // La photo est demandée dès que le curseur s'arrête sur un bloc : elle est souvent prête au clic.
    if (b.photo) minuterie = window.setTimeout(() => { new Image().src = photo(b); }, 150);
  });
  carte.on("mouseout", quitter);
  carte.on("movestart", quitter);
  carte.on("click", quitter);
}

// --- Recherche par nom ---
function chercher(ouvrirSeul = false) {
  const cle = simplifier($<HTMLInputElement>("nom-bloc").value), liste = $("resultats"), info = $("etat-recherche");
  // Nom exact (« carnage » trouve « Le Carnage »), puis début du nom, puis le reste ; les plus fréquentés d'abord.
  const rang = (b: Bloc) => (b.cle === cle || b.cleCourte === cle ? 0 : b.cle.startsWith(cle) || b.cleCourte.startsWith(cle) ? 1 : 2);
  const trouves = cle ? blocs.filter((b) => b.cle.includes(cle)).sort((a, b) => rang(a) - rang(b) || b.popularite - a.popularite) : [];
  const lieux = cle ? secteurs.filter((s) => s.cle.includes(cle))
    .sort((a, b) => Number(b.cle.startsWith(cle)) - Number(a.cle.startsWith(cle)) || a.priorite - b.priorite).slice(0, MAX_SECTEURS) : [];
  info.textContent = !cle ? "" : !trouves.length && !lieux.length ? "Aucun secteur ni bloc 6c ou plus ne porte ce nom."
    : trouves.length > MAX_RESULTATS ? `${MAX_RESULTATS} premiers blocs sur ${nombre(trouves.length)}` : "";
  liste.replaceChildren(...[...lieux.map(boutonSecteur), ...trouves.slice(0, MAX_RESULTATS).map((b) => bouton(b, b.secteur))].map((b) => {
    const li = document.createElement("li");
    li.append(b);
    return li;
  }));
  if (ouvrirSeul && trouves.length + lieux.length === 1) liste.querySelector("button")!.click();
}
$("nom-bloc").addEventListener("input", () => chercher());
$("recherche").addEventListener("submit", (e) => { e.preventDefault(); chercher(true); });

function aller(b: Bloc) {
  carte.easeTo({ center: [b.lon, b.lat], zoom: Math.max(carte.getZoom(), 16.5) });
  if (innerWidth <= 1000) scrollTo({ top: 0 });        // petit écran : la carte est au-dessus des réglages
  ouvrir(b);
}

function bouton(b: Bloc, detail = "") {
  const e = document.createElement("button");
  e.type = "button";
  e.innerHTML = `${echapper(b.nom)} <strong>${b.cotation}</strong>${detail ? `<small>${echapper(detail)}</small>` : ""}`;
  e.addEventListener("click", () => aller(b));
  return e;
}

function boutonSecteur(s: Secteur) {
  const e = document.createElement("button");
  e.type = "button";
  e.innerHTML = `<strong>${echapper(s.nom)}</strong><small>Secteur, ${nombre(s.nb)} bloc${s.nb > 1 ? "s" : ""} de 6c et plus</small>`;
  e.addEventListener("click", () => allerAuSecteur(s));
  return e;
}

// --- Fiche ---
function voisins(b: Bloc) {
  const kx = 111_320 * Math.cos((b.lat * Math.PI) / 180);
  const m = (a: Bloc) => Math.hypot((a.lon - b.lon) * kx, (a.lat - b.lat) * 111_320);
  return blocs.filter((a) => a !== b && m(a) < VOISINS_M).sort((x, y) => m(x) - m(y));
}

/** Ce que la fiche d'un bloc a de plus que celle d'un point. Créé une fois : la photo ne clignote pas quand la fiche est redessinée. */
export function decrireBloc(b: Bloc): HTMLElement {
  const el = document.createElement("section"), alerte = secteurs.find((s) => s.nom === b.secteur)?.avertissement;
  el.className = "bloc";
  el.innerHTML = `<p>${[b.cotation, TYPES[b.type], b.assis ? "départ assis" : "", b.secteur].filter(Boolean).map((t) => echapper(t!)).join(" · ")}</p>
    ${b.bleau ? `<p><a href="https://bleau.info/a/${b.bleau}.html" target="_blank" rel="noreferrer">Voir sur bleau.info ↗</a></p>` : ""}
    ${alerte ? `<p class="avertissement">Secteur ${echapper(b.secteur)}. ${echapper(alerte)}</p>` : ""}
    ${b.photo ? `<figure><img src="${photo(b)}" alt="Photo du bloc ${echapper(b.nom)}" referrerpolicy="no-referrer">
      ${b.trace.length > 1 ? `<svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
        ${["bord", "trait"].map((c) => `<g class="${c}"><path d="M${b.trace.map((q) => q.join(" ")).join("L")}"/><path class="depart" d="M${b.trace[0].join(" ")}h0"/></g>`).join("")}</svg>` : ""}
      <figcaption>Photo : Boolder</figcaption></figure>` : ""}`;
  const figure = el.querySelector("figure"), img = el.querySelector("img");
  img?.addEventListener("load", () => figure!.classList.add("prete"));
  img?.addEventListener("error", () => figure!.remove());
  const autres = voisins(b);
  if (autres.length) {
    const p = document.createElement("p");
    p.className = "voisins";
    p.append(`À moins de ${VOISINS_M} m : `, ...autres.map((a) => bouton(a)));
    el.append(p);
  }
  return el;
}
