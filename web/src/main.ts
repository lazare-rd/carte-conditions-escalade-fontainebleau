import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import * as maplibregl from "maplibre-gl";
import urlWorker from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { appel, heureLongue, jour, heureSeule, nb, type Etat, type Point } from "./api";
import { afficher, type Choix } from "./panneau";

maplibregl.setWorkerUrl(urlWorker);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const couche = $<HTMLSelectElement>("couche"), vue = $<HTMLSelectElement>("vue");
const curseur = $<HTMLInputElement>("curseur"), opacite = $<HTMLInputElement>("opacite");
const panneau = $("panneau"), erreur = $("erreur");

let etat: Etat;                                        // absent tant que l'API n'a pas répondu
let stylePret = false;
let choix: Choix | null = null;
let repere: maplibregl.Marker | null = null;
let demande = 0;

const tuiles = (nom: string, format: string) =>
  "https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&STYLE=normal&TILEMATRIXSET=PM" +
  `&LAYER=${nom}&FORMAT=${format}&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}`;

const carte = new maplibregl.Map({
  container: "carte", center: [2.61, 48.424], zoom: 12.6, attributionControl: false,
  style: {
    version: 8,
    sources: { plan: {
      type: "raster", tiles: [tuiles("GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2", "image/png")], tileSize: 256, maxzoom: 18,
      attribution: "Fond, relief et forêt © IGN – Géoplateforme (Licence Ouverte 2.0) | Météo : Météo-France AROME, Open-Meteo (CC BY 4.0)" } },
    layers: [{ id: "plan", type: "raster", source: "plan" }],
  },
});
carte.addControl(new maplibregl.AttributionControl({ compact: false }), "bottom-right");
carte.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
carte.addControl(new maplibregl.ScaleControl({}), "bottom-right");
carte.dragRotate.disable();
carte.touchZoomRotate.disableRotation();

const url = (k: number) =>
  `/api/carte/${couche.value}/${vue.value}/${k}.png?v=${encodeURIComponent(etat.version)}`;

function dessinerCarte() {
  if (!etat) return;
  const k = Number(curseur.value);
  $("heure").textContent = heureLongue(etat.heures[k]);
  vue.disabled = couche.value === "score_v0";
  if (!stylePret) return;
  const coordinates = etat.coins as [[number, number], [number, number], [number, number], [number, number]];
  const s = carte.getSource("score") as maplibregl.ImageSource | undefined;
  if (s) s.updateImage({ url: url(k), coordinates });
  else {
    carte.addSource("score", { type: "image", url: url(k), coordinates });
    carte.addLayer({ id: "score", type: "raster", source: "score",
      paint: { "raster-opacity": Number(opacite.value) / 100, "raster-fade-duration": 0, "raster-resampling": "linear" } });
    carte.addSource("cadre", { type: "geojson", data: { type: "Feature", properties: {},
      geometry: { type: "LineString", coordinates: [...etat.coins, etat.coins[0]] } } });
    carte.addLayer({ id: "cadre", type: "line", source: "cadre", paint: { "line-color": "#191919", "line-width": 1.5 } });
  }
}

function dessinerLegende() {
  if (!etat) return;
  const vent = couche.value === "vent", l = etat.legende;
  const motifs = couche.value === "score_v1" ? `
    <ul>
      <li><i class="motif mouille"></i>Mouillé</li><li><i class="motif condensation"></i>Condensation</li>
      <li><i class="motif incertain"></i>Incertain</li>
    </ul>
    <p>Un pixel décrit un bloc qui se trouverait là, pas un bloc réel. La couleur est celle du cas le plus pessimiste.</p>` : "";
  $("legende").innerHTML = `
    <div class="rampe" style="background:linear-gradient(90deg,${(vent ? l.vent : l.score).join(",")})"></div>
    <div class="bornes">${vent ? `<span>0 m/s</span><span>${nb(l.vent_max / 2, 2)}</span><span>${nb(l.vent_max)} et plus</span>`
      : "<span>0 mauvais</span><span>0,5</span><span>1 sec et froid</span>"}</div>${motifs}`;
}

function dessinerPanneau() {
  panneau.hidden = !choix;
  document.body.classList.toggle("avec-panneau", !!choix);
  if (choix) afficher(panneau, choix, (d) => {
    choix = { ...choix!, ...d };
    if (d.k != null) {
      const i = etat.heures.findIndex((h) => h.slice(0, 19) === choix!.point.heures[d.k!]);
      if (i >= 0) { curseur.value = String(i); dessinerCarte(); }
    }
    dessinerPanneau();
  }, () => { choix = null; demande++; repere?.remove(); repere = null; dessinerPanneau(); });
}

function changerHeure() {
  dessinerCarte();
  if (!etat || !choix) return;
  const i = choix.point.heures.indexOf(etat.heures[Number(curseur.value)].slice(0, 19));
  if (i >= 0) { choix.k = i; dessinerPanneau(); }
}

async function placer(lat: number, lon: number) {
  if (!etat) return;
  const moi = ++demande;
  erreur.textContent = "";
  repere ??= new maplibregl.Marker({ color: "#191919" });
  const avant = repere.getLngLat() as maplibregl.LngLat | undefined;
  repere.setLngLat([lon, lat]).addTo(carte);
  document.body.classList.add("attente");
  try {
    const point = await appel<Point>(`/api/point?lat=${lat}&lon=${lon}`);
    if (moi !== demande) return;                       // un autre point a été demandé entre-temps
    const k = Math.max(0, point.heures.indexOf(etat.heures[Number(curseur.value)].slice(0, 19)));
    const f = etat.faces.indexOf(vue.value);
    choix = { point, k, face: f >= 0 ? f : choix?.face ?? 3, version: etat.version };
    dessinerPanneau();
  } catch (e) {
    if (moi !== demande) return;
    erreur.textContent = (e as Error).message;
    if (choix && avant) repere.setLngLat(avant);
    else { repere.remove(); repere = null; }
  } finally {
    if (moi === demande) document.body.classList.remove("attente");
  }
}

function preparerTemps() {
  const n = etat.heures.length;
  curseur.max = String(n - 1);
  const maintenant = Date.now();
  const proche = etat.heures.reduce((a, h, k) =>
    Math.abs(Date.parse(h + "Z") - maintenant) < Math.abs(Date.parse(etat.heures[a] + "Z") - maintenant) ? k : a, 0);
  curseur.value = String(proche);
  $("jours").innerHTML = etat.heures.map((h, k) => ({ h, k })).filter(({ h }) => Number.parseInt(heureSeule(h)) === 0)
    .map(({ h, k }) => `<span style="left:${(100 * k) / (n - 1)}%">${jour(h)}</span>`).join("");
  const run = heureLongue(etat.run);
  $("run").textContent = `Run AROME du ${run} (heure de Paris). ` + (etat.strd_estime_h
    ? `Infrarouge estimé, et non fourni par le modèle, sur ${etat.strd_estime_h} h de l'historique.` : "Infrarouge fourni par le modèle.");
}

async function charger() {
  etat = await appel<Etat>("/api/etat");
  preparerTemps();
  dessinerLegende();
  dessinerCarte();
}

couche.addEventListener("change", () => { dessinerLegende(); dessinerCarte(); });
vue.addEventListener("change", () => {
  dessinerCarte();
  if (!etat) return;
  const f = etat.faces.indexOf(vue.value);
  if (choix && f >= 0) { choix.face = f; dessinerPanneau(); }
});
curseur.addEventListener("input", changerHeure);
const decaler = (d: number) => { curseur.value = String(Number(curseur.value) + d); changerHeure(); };
$("avant").addEventListener("click", () => decaler(-1));
$("apres").addEventListener("click", () => decaler(1));
opacite.addEventListener("input", () => carte.getLayer("score") && carte.setPaintProperty("score", "raster-opacity", Number(opacite.value) / 100));

$("gps").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const { lat, lon } = await appel<{ lat: number; lon: number }>(`/api/coordonnees?q=${encodeURIComponent($<HTMLInputElement>("coord").value)}`);
    carte.easeTo({ center: [lon, lat] });
    await placer(lat, lon);
  } catch (err) {
    erreur.textContent = (err as Error).message;
  }
});
carte.on("click", (e) => {
  $<HTMLInputElement>("coord").value = `${e.lngLat.lat.toFixed(5)}, ${e.lngLat.lng.toFixed(5)}`;
  void placer(e.lngLat.lat, e.lngLat.lng);
});

$("import").addEventListener("submit", async (e) => {
  e.preventDefault();
  const info = $("etat-import"), corps = new FormData();
  corps.append("fichier", $<HTMLInputElement>("fichier").files![0]);
  info.className = "";
  info.textContent = "Lecture du fichier…";
  try {
    const r = await appel<{ run: string; echeances: number }>("/api/meteo/import", { method: "POST", body: corps });
    info.textContent = `Run du ${heureLongue(r.run)} importé (${r.echeances} échéances). Calcul des cartes…`;
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 2000));
      const s = await appel<Etat>("/api/etat");
      if (s.calcul.erreur) throw new Error(`Calcul interrompu : ${s.calcul.erreur}`);
      if (!s.calcul.en_cours) break;
    }
    await charger();
    if (choix) await placer(choix.point.lat, choix.point.lon);
    info.textContent = "Cartes à jour.";
  } catch (err) {
    info.className = "erreur";
    info.textContent = (err as Error).message;
  }
});

let largeur = innerWidth;
addEventListener("resize", () => { if (innerWidth !== largeur) { largeur = innerWidth; dessinerPanneau(); } });
carte.once("style.load", () => { stylePret = true; dessinerCarte(); });
charger().catch((e) => { erreur.textContent = (e as Error).message; });
