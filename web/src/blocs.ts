import * as maplibregl from "maplibre-gl";
import { appel, echapper, type Bloc } from "./api";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const TYPES: Record<string, string> = { wall: "mur", slab: "dalle", overhang: "dévers", roof: "toit", traverse: "traversée" };
const MAX_RESULTATS = 30, VOISINS_M = 5;
const COUCHE = "blocs", MEMOIRE = "blocs";

let carte: maplibregl.Map, ouvrir: (b: Bloc) => void;
let blocs: Bloc[] = [];
let visibles = true;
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
  const d = await appel<{ champs: string[]; blocs: unknown[][] }>("/api/blocs");
  blocs = d.blocs.map((v) => {
    const b = Object.fromEntries(d.champs.map((n, i) => [n, v[i]])) as unknown as Bloc;
    return { ...b, cle: simplifier(b.nom), cleCourte: simplifier(b.nom.replace(/^(les? |la |l['’])/i, "")) };
  });
  lireMemoire();
  carte.addSource(COUCHE, { type: "geojson", attribution: "Blocs : Boolder (CC BY 4.0)", data: { type: "FeatureCollection",
    features: blocs.map((b, i) => ({ type: "Feature", properties: { i, c: b.cotation }, geometry: { type: "Point", coordinates: [b.lon, b.lat] } })) } });
  carte.addLayer({ id: COUCHE, type: "circle", source: COUCHE, paint: {
    "circle-color": "#191919", "circle-stroke-color": "#191919",
    "circle-stroke-width": selonZoom(14, 0, 15.5, 1.2), "circle-stroke-opacity": 0.75 } });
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
    for (const c of m.cotations ?? []) if (blocs.some((b) => b.cotation === c)) cotations.add(c);
  } catch { /* réglage illisible : valeurs par défaut */ }
}

function appliquer() {
  carte.setLayoutProperty(COUCHE, "visibility", visibles ? "visible" : "none");
  carte.setFilter(COUCHE, cotations.size ? ["in", ["get", "c"], ["literal", [...cotations]]] : null);
  // De loin, de petits points, un peu plus marqués quand un filtre en laisse peu ; de près, des anneaux presque vides.
  const peu = cotations.size > 0;
  carte.setPaintProperty(COUCHE, "circle-radius", peu ? selonZoom(11, 1.6, 13, 2.4, 15, 3.2, 17, 5) : selonZoom(11, 0.8, 13, 1.4, 15, 3, 17, 5));
  carte.setPaintProperty(COUCHE, "circle-opacity", peu ? selonZoom(11, 0.75, 14, 0.7, 15.5, 0.12) : selonZoom(11, 0.4, 14, 0.5, 15.5, 0.12));
  $<HTMLInputElement>("voir-blocs").checked = visibles;
  $("nb-blocs").textContent = !visibles ? "masqués"
    : nombre(cotations.size ? blocs.filter((b) => cotations.has(b.cotation)).length : blocs.length);
  $("cotations").querySelectorAll("button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.value ? cotations.has(b.value) : !cotations.size)));
  try { localStorage.setItem(MEMOIRE, JSON.stringify({ visibles, cotations: [...cotations] })); } catch { /* stockage refusé */ }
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

function survoler() {
  const bulle = new maplibregl.Popup({ closeButton: false, closeOnClick: false, className: "bulle-bloc", offset: 8, maxWidth: "260px" });
  let vu: Bloc | undefined, minuterie = 0;
  const quitter = () => { vu = undefined; clearTimeout(minuterie); bulle.remove(); carte.getCanvas().style.cursor = ""; };
  carte.on("mousemove", (e) => {
    if (e.originalEvent.buttons) return;
    const [b] = sous(e.point);
    if (b === vu) return;
    quitter();
    if (!b) return;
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
  info.textContent = !cle ? "" : !trouves.length ? "Aucun bloc 6c ou plus ne porte ce nom."
    : trouves.length > MAX_RESULTATS ? `${MAX_RESULTATS} premiers sur ${nombre(trouves.length)}` : "";
  liste.replaceChildren(...trouves.slice(0, MAX_RESULTATS).map((b) => {
    const li = document.createElement("li");
    li.append(bouton(b, b.secteur));
    return li;
  }));
  if (ouvrirSeul && trouves.length === 1) aller(trouves[0]);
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

// --- Fiche ---
function voisins(b: Bloc) {
  const kx = 111_320 * Math.cos((b.lat * Math.PI) / 180);
  const m = (a: Bloc) => Math.hypot((a.lon - b.lon) * kx, (a.lat - b.lat) * 111_320);
  return blocs.filter((a) => a !== b && m(a) < VOISINS_M).sort((x, y) => m(x) - m(y));
}

/** Ce que la fiche d'un bloc a de plus que celle d'un point. Créé une fois : la photo ne clignote pas quand la fiche est redessinée. */
export function decrireBloc(b: Bloc): HTMLElement {
  const el = document.createElement("section");
  el.className = "bloc";
  el.innerHTML = `<p>${[b.cotation, TYPES[b.type], b.assis ? "départ assis" : "", b.secteur].filter(Boolean).map((t) => echapper(t!)).join(" · ")}</p>
    ${b.bleau ? `<p><a href="https://bleau.info/a/${b.bleau}.html" target="_blank" rel="noreferrer">Voir sur bleau.info ↗</a></p>` : ""}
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
