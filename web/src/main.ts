import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import * as maplibregl from "maplibre-gl";
import urlWorker from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { appel, heureLongue, jour, heureSeule, nb, type Bloc, type Comparaison, type Couche, type Etat, type Lieu, type N, type Observation, type Point } from "./api";
import { afficher, afficherBloc, NOMS, type Choix, type EnTete } from "./panneau";
import { blocSous, decrireBloc, installer, ouvrirSecteurSous } from "./blocs";
import { installerStations } from "./stations";

maplibregl.setWorkerUrl(urlWorker);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const modele = $<HTMLSelectElement>("modele"), couche = $<HTMLSelectElement>("couche"), vue = $<HTMLSelectElement>("vue");
const curseur = $<HTMLInputElement>("curseur"), opacite = $<HTMLInputElement>("opacite");
const panneau = $("panneau"), erreur = $("erreur");

let etat: Etat;                                        // absent tant que l'API n'a pas répondu
let stylePret = false;
let choix: Choix | null = null;
let repere: maplibregl.Marker | null = null;
let demande = 0;
let faceVue = 3;                                       // gardée d'un point à l'autre
let bloc: (Bloc & EnTete) | null = null, attenteBloc = "";   // bloc ouvert ; message tant que choix est absent
let lieux: Lieu[] = [];

const tuiles = (nom: string, format: string) =>
  "https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&STYLE=normal&TILEMATRIXSET=PM" +
  `&LAYER=${nom}&FORMAT=${format}&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}`;

const carte = new maplibregl.Map({
  container: "carte", center: [2.61, 48.424], zoom: 12.6, attributionControl: false,
  style: {
    version: 8,
    sources: { plan: {
      type: "raster", tiles: [tuiles("GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2", "image/png")], tileSize: 256, maxzoom: 18,
      attribution: "Fond, relief et forêt © IGN – Géoplateforme (Licence Ouverte 2.0) | Météo : Météo-France AROME, DWD ICON-D2, DMI HARMONIE, Open-Meteo (CC BY 4.0)" } },
    layers: [{ id: "plan", type: "raster", source: "plan" }],
  },
});
carte.addControl(new maplibregl.AttributionControl({ compact: false }), "bottom-right");
carte.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
carte.addControl(new maplibregl.ScaleControl({}), "bottom-right");
carte.dragRotate.disable();
carte.touchZoomRotate.disableRotation();

/** Image de la partie visible, avec une marge pour les petits déplacements. */
function imageVisible(k: number) {
  const b = carte.getBounds(), marge = 0.25, { clientWidth: w, clientHeight: h } = carte.getCanvas();
  const dx = (b.getEast() - b.getWest()) * marge, dy = (b.getNorth() - b.getSouth()) * marge;
  const [o, e, s, n] = [b.getWest() - dx, b.getEast() + dx, b.getSouth() - dy, b.getNorth() + dy];
  const f = 1 + 2 * marge, d = Math.min(devicePixelRatio || 1, 2, Math.sqrt(11e6 / (w * h * f * f)));
  const q = new URLSearchParams({ modele: etat.modele, v: etat.version, ouest: o.toFixed(6), sud: s.toFixed(6), est: e.toFixed(6), nord: n.toFixed(6),
    l: String(Math.round(w * f * d)), h: String(Math.round(h * f * d)), densite: d.toFixed(2) });
  return {
    url: `/api/carte/${couche.value}/${vue.value}/${k}.png?${q}`,
    coordinates: [[o, n], [e, n], [e, s], [o, s]] as [[number, number], [number, number], [number, number], [number, number]],
  };
}

function dessinerCarte() {
  if (!etat) return;
  const k = Number(curseur.value);
  $("heure").textContent = heureLongue(etat.heures[k]);
  lire();
  if (!stylePret) return;
  const s = carte.getSource("score") as maplibregl.ImageSource | undefined;
  if (s) s.updateImage(imageVisible(k));
  else {
    const [lons, lats] = [etat.coins.map((c) => c[0]), etat.coins.map((c) => c[1])];
    carte.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]], { animate: false,
      padding: innerWidth > 1000 ? { left: 340, right: 20, top: 20, bottom: 110 } : 10 });
    carte.addSource("score", { type: "image", ...imageVisible(k) });
    carte.on("moveend", dessinerCarte);
    carte.on("resize", dessinerCarte);
    carte.addLayer({ id: "score", type: "raster", source: "score",
      paint: { "raster-opacity": Number(opacite.value) / 100, "raster-fade-duration": 0, "raster-resampling": "linear" } },
      carte.getLayer("contours") && "contours");        // toujours sous les secteurs et les blocs
    carte.addSource("cadre", { type: "geojson", data: { type: "Feature", properties: {},
      geometry: { type: "LineString", coordinates: [...etat.coins, etat.coins[0]] } } });
    carte.addLayer({ id: "cadre", type: "line", source: "cadre", paint: { "line-color": "#191919", "line-width": 1.5 } });
  }
}

const decrite = () => etat.couches.find((c) => c.id === couche.value)!;
const unite = (c: Couche) => (c.unite ? (c.unite === "°" ? "" : "\u00a0") + c.unite : "");
const surFaces = (c: Couche) => c.vues.some((v) => v.id === "meilleure");
const vueChoisie: Record<string, string> = { faces: "meilleure", directions: "dir_moyenne" };   // gardées d'une couche à l'autre

function preparerCouches() {
  const avant = couche.value, groupes = new Map<string, HTMLOptGroupElement>();
  for (const c of etat.couches) {
    if (!groupes.has(c.groupe)) {
      const g = document.createElement("optgroup");
      g.label = c.groupe;
      groupes.set(c.groupe, g);
    }
    groupes.get(c.groupe)!.append(new Option(c.nom, c.id));
  }
  couche.replaceChildren(...groupes.values());
  if (avant) couche.value = avant;
  preparerVues();
}

function preparerVues() {
  const c = decrite();
  vue.replaceChildren(...c.vues.map((v) => new Option(v.nom, v.id)));
  $("choix-vue").hidden = c.vues.length < 2;
  $("nom-vue").textContent = surFaces(c) ? "Face" : "Direction";
  if (c.vues.length > 1) vue.value = vueChoisie[surFaces(c) ? "faces" : "directions"];
}

function dessinerLegende() {
  if (!etat) return;
  const c = decrite(), motifs = c.id === "score_v1" ? `
    <ul>
      <li><i class="motif mouille"></i>Mouillé</li><li><i class="motif condensation"></i>Condensation</li>
      <li><i class="motif incertain"></i>Incertain</li>
    </ul>` : "";
  const borne = (v: number, suite = "") => `<span>${nb(v, Number.isInteger(v) ? 0 : c.dec || 1)}${unite(c)}${suite}</span>`;
  const echelle = c.categories
    ? `<ul>${c.categories.map((k) => `<li><i class="pastille" style="background:${k.couleur}"></i>${k.nom}</li>`).join("")}</ul>`
    : `<div class="rampe" style="background:linear-gradient(90deg,${c.couleurs.join(",")})"></div>
    <div class="bornes">${c.id.startsWith("score") ? "<span>0 mauvais</span><span>0,5</span><span>1 sec</span>"
      : borne(c.min, c.sature_min ? " et moins" : "") + borne((c.min + c.max) / 2) + borne(c.max, c.sature_max ? " et plus" : "")}</div>`;
  $("legende").innerHTML = `${echelle}${motifs}${c.note ? `<p>${c.note}</p>` : ""}`;
}

// --- Valeur sous le curseur ---
let ou: maplibregl.LngLat | null = null, minuterie = 0, lecture = 0;

function lire(delai = 80) {
  clearTimeout(minuterie);
  const moi = ++lecture;
  if (!ou || !etat) return;
  minuterie = window.setTimeout(async () => {
    const c = decrite();
    const q = new URLSearchParams({ modele: etat.modele, couche: c.id, vue: vue.value, k: curseur.value, lat: String(ou!.lat), lon: String(ou!.lng) });
    try {
      const r = await appel<{ valeur: N; texte: string; score: N }>(`/api/valeur?${q}`);
      if (moi !== lecture) return;
      const valeur = c.categories ? r.texte || "aucune donnée"
        : r.valeur == null ? "aucune donnée" : nb(r.valeur, c.dec) + unite(c) + (r.texte ? ` (${r.texte})` : "");
      $("lecture").textContent = `Sous le curseur : ${valeur}`
        + (c.id === "score_v1" ? "" : ` · score du bloc ${r.score == null ? "non calculé" : nb(r.score, 2)}`);
    } catch {
      if (moi === lecture) $("lecture").textContent = "Valeur illisible.";
    }
  }, delai);
}
carte.on("mousemove", (e) => { ou = e.lngLat; lire(); });

function dessinerPanneau() {
  panneau.hidden = !choix && !bloc;
  document.body.classList.toggle("avec-panneau", !panneau.hidden);
  if (choix) faceVue = choix.face;
  else if (bloc) afficherBloc(panneau, bloc, attenteBloc, fermer);
  if (choix) afficher(panneau, choix, (d) => {
    choix = { ...choix!, ...d };
    if (d.k != null) {
      const i = etat.heures.findIndex((h) => h.slice(0, 19) === choix!.point.heures[d.k!]);
      if (i >= 0) { curseur.value = String(i); dessinerCarte(); }
    }
    dessinerPanneau();
  }, fermer, ouvrirObservation,
  () => { const p = choix!.point; ouvrirLieu(lieuEn(p.lat, p.lon), `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}`, bloc?.nom); },
  lieuEn(choix.point.lat, choix.point.lon)?.nom, bloc ?? undefined);
}

function fermer() {
  choix = bloc = null;
  demande++;
  document.body.classList.remove("attente");
  repere?.remove();
  repere = null;
  dessinerPanneau();
}

function changerHeure() {
  dessinerCarte();
  if (!etat || !choix) return;
  const i = choix.point.heures.indexOf(etat.heures[Number(curseur.value)].slice(0, 19));
  if (i >= 0) { choix.k = i; dessinerPanneau(); }
}

/** b : le bloc à cet endroit, dont la fiche s'ouvre tout de suite ; les conditions suivent. */
async function placer(lat: number, lon: number, b: Bloc | null = null) {
  if (!etat && !b) return;
  const moi = ++demande;
  erreur.textContent = "";
  if (b?.id !== bloc?.id && (b || !choix)) {           // un point sans bloc ne remplace la fiche ouverte qu'une fois calculé
    bloc = b && { ...b, el: decrireBloc(b) };
    choix = null;
    panneau.scrollTop = 0;
  }
  if (b && !choix) {
    attenteBloc = etat ? "Calcul des conditions…" : "Conditions indisponibles : aucune carte n'est chargée.";
    dessinerPanneau();
  }
  repere ??= new maplibregl.Marker({ color: "#191919" });
  const avant = repere.getLngLat() as maplibregl.LngLat | undefined;
  repere.setLngLat([lon, lat]).addTo(carte);
  if (!etat) return;
  document.body.classList.add("attente");
  try {
    const point = await appel<Point>(`/api/point?modele=${etat.modele}&lat=${lat}&lon=${lon}`);
    if (moi !== demande) return;                       // un autre point a été demandé entre-temps
    const k = Math.max(0, point.heures.indexOf(etat.heures[Number(curseur.value)].slice(0, 19)));
    const f = etat.faces.indexOf(vue.value);
    choix = { point, k, face: f >= 0 ? f : faceVue, version: etat.version };
    if (!b) bloc = null;
    dessinerPanneau();
    void comparer(lat, lon, moi);
  } catch (e) {
    if (moi !== demande) return;
    if (b && !choix) {                                 // bloc hors de la zone calculée, par exemple
      attenteBloc = `Conditions indisponibles. ${(e as Error).message}`;
      dessinerPanneau();
      return;
    }
    erreur.textContent = (e as Error).message;
    if (choix && avant) repere.setLngLat(avant);
    else { repere.remove(); repere = null; }
  } finally {
    if (moi === demande) document.body.classList.remove("attente");
  }
}

/** Les autres modèles arrivent après la fiche, sans la retarder ni l'empêcher de s'ouvrir. */
async function comparer(lat: number, lon: number, moi: number) {
  const r = await appel<Comparaison>(`/api/comparaison?modele=${choix!.point.modele.id}&lat=${lat}&lon=${lon}`).catch((e: Error) => e.message);
  if (moi !== demande || !choix) return;
  choix.comparaison = r;
  dessinerPanneau();
}

/** Garde l'heure affichée si la nouvelle prévision la contient, sinon va à la plus proche ; au départ, maintenant. */
function preparerTemps(voulue = Date.now()) {
  const n = etat.heures.length;
  curseur.max = String(n - 1);
  const proche = etat.heures.reduce((a, h, k) =>
    Math.abs(Date.parse(h + "Z") - voulue) < Math.abs(Date.parse(etat.heures[a] + "Z") - voulue) ? k : a, 0);
  curseur.value = String(proche);
  $("jours").innerHTML = etat.heures.map((h, k) => ({ h, k })).filter(({ h }) => Number.parseInt(heureSeule(h)) === 0)
    .map(({ h, k }) => `<span style="left:${(100 * k) / (n - 1)}%">${jour(h)}</span>`).join("");
  const run = heureLongue(etat.run);
  $("run").textContent = `Run ${etat.modeles.find((m) => m.id === etat.modele)!.nom} du ${run} (heure de Paris). ` + (etat.strd_estime_h
    ? `Infrarouge estimé, et non fourni par le modèle, sur ${etat.strd_estime_h} h de l'historique.` : "Infrarouge fourni par le modèle.");
}

function preparerModeles() {
  modele.replaceChildren(...etat.modeles.map((m) => {
    const o = new Option(m.calcule ? m.nom : `${m.nom} (cartes non calculées)`, m.id);
    o.disabled = !m.calcule;
    return o;
  }));
  modele.value = etat.modele;
}

let chargement = 0;

async function charger(id?: string) {
  const moi = ++chargement;
  const nouveau = await appel<Etat>("/api/etat" + (id ? `?modele=${id}` : ""));
  if (moi !== chargement) return;                      // un autre modèle a été choisi entre-temps
  const heure = etat && id ? Date.parse(etat.heures[Number(curseur.value)] + "Z") : undefined;
  etat = nouveau;
  preparerModeles();
  preparerTemps(heure);
  preparerCouches();
  dessinerLegende();
  dessinerCarte();
  dessinerPerimees();
}

modele.addEventListener("change", async () => {
  erreur.textContent = "";
  document.body.classList.add("attente");
  try {
    await charger(modele.value);
    if (repere) { const { lat, lng } = repere.getLngLat(); await placer(lat, lng, bloc); }
  } catch (e) {
    modele.value = etat.modele;                        // la carte affichée n'a pas changé
    erreur.textContent = (e as Error).message;
  } finally {
    document.body.classList.remove("attente");
  }
});
couche.addEventListener("change", () => { preparerVues(); dessinerLegende(); dessinerCarte(); });
vue.addEventListener("change", () => {
  vueChoisie[surFaces(decrite()) ? "faces" : "directions"] = vue.value;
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
  ou = e.lngLat;                                       // écrans tactiles : pas de survol
  lire(0);
  if (ouvrirSecteurSous(e.point)) return;
  const b = blocSous(e.point);
  if (b) { ouvrirBloc(b); return; }
  $<HTMLInputElement>("coord").value = `${e.lngLat.lat.toFixed(5)}, ${e.lngLat.lng.toFixed(5)}`;
  void placer(e.lngLat.lat, e.lngLat.lng);
});

function ouvrirBloc(b: Bloc) {
  $<HTMLInputElement>("coord").value = `${b.lat}, ${b.lon}`;
  void placer(b.lat, b.lon, b);
}

async function finDuCalcul() {
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 2000));
    const s = await appel<Etat>("/api/etat");
    if (s.calcul.erreur) throw new Error(`Calcul interrompu : ${s.calcul.erreur}`);
    if (!s.calcul.en_cours) return;
  }
}

/** Relit cartes et fiche ouverte, sans changer de modèle ni d'heure. */
async function actualiser() {
  await charger(etat.modele);
  if (repere) { const { lat, lng } = repere.getLngLat(); await placer(lat, lng, bloc); }
}

// --- Stations de pluie : un autre choix change la fiche tout de suite, les cartes après un calcul ---
let recalcul = false;

function dessinerPerimees(message = "") {
  const boite = $("perimees");
  boite.hidden = !recalcul && !message && etat.stations_a_jour;
  boite.classList.toggle("echec", !!message);
  $("recalculer").hidden = recalcul;
  $("texte-perimees").textContent = message || (recalcul
    ? "Calcul des cartes en cours. Vous pouvez continuer à utiliser la carte."
    : `Cartes ${etat.modeles.find((m) => m.id === etat.modele)!.nom} calculées avec un autre choix de stations. `
      + "La fiche d'un point suit déjà le nouveau. Le calcul prend environ 10 minutes pour toute la forêt.");
}

$("recalculer").addEventListener("click", async () => {
  recalcul = true;
  dessinerPerimees();
  let echec = "";
  try {
    await appel(`/api/calcul?modele=${etat.modele}`, { method: "POST" });
    await finDuCalcul();
    await actualiser();
  } catch (e) {
    echec = (e as Error).message;
  }
  recalcul = false;
  dessinerPerimees(echec);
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
    await finDuCalcul();
    await charger();
    if (choix) await placer(choix.point.lat, choix.point.lon, bloc);
    info.textContent = "Cartes à jour.";
  } catch (err) {
    info.className = "erreur";
    info.textContent = (err as Error).message;
  }
});

// --- Lieux enregistrés ---
const dialogueLieu = $<HTMLDialogElement>("dialogue-lieu"), formulaireLieu = $<HTMLFormElement>("lieu");
let marques: maplibregl.Marker[] = [], lieuModifie: Lieu | undefined;

function lieuEn(lat: number, lon: number) {
  return lieux.find((l) => Math.abs(l.lat - lat) < 6e-6 && Math.abs(l.lon - lon) < 6e-6);
}

function ouvrirLieu(l: Lieu | undefined, coordonnees: string, nom = "") {
  lieuModifie = l;
  $("titre-lieu").textContent = l ? "Modifier le lieu" : "Ajouter un lieu";
  $("erreur-lieu").textContent = "";
  const champ = (n: string) => formulaireLieu.elements.namedItem(n) as HTMLInputElement;
  champ("nom").value = l?.nom ?? nom.slice(0, 60);
  champ("coordonnees").value = l ? `${l.lat}, ${l.lon}` : coordonnees;
  dialogueLieu.showModal();
}

function allerAuLieu(l: Lieu) {
  $<HTMLInputElement>("coord").value = `${l.lat}, ${l.lon}`;
  carte.easeTo({ center: [l.lon, l.lat] });
  void placer(l.lat, l.lon);
}

async function listerLieux() {
  lieux = await appel<Lieu[]>("/api/lieux");
  $("nb-lieux").textContent = String(lieux.length);
  const bouton = (texte: string, nom: string, action: () => void) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = texte;
    if (nom) { b.title = nom; b.setAttribute("aria-label", nom); }
    b.addEventListener("click", action);
    return b;
  };
  $("liste-lieux").replaceChildren(...lieux.map((l) => {
    const li = document.createElement("li");
    li.append(bouton(l.nom, "", () => allerAuLieu(l)),
      bouton("✎", `Modifier ${l.nom}`, () => ouvrirLieu(l, "")),
      bouton("✕", `Supprimer ${l.nom}`, async () => {
        if (!confirm(`Supprimer « ${l.nom} » ?`)) return;
        try {
          await appel(`/api/lieux/${l.id}`, { method: "DELETE" });
          await listerLieux();
        } catch (e) { erreur.textContent = (e as Error).message; }
      }));
    return li;
  }));
  marques.forEach((m) => m.remove());
  marques = lieux.map((l) => {
    const b = bouton("", `Ouvrir ${l.nom}`, () => allerAuLieu(l)), nom = document.createElement("span");
    b.className = "lieu";
    nom.textContent = l.nom;
    b.append(document.createElement("i"), nom);
    b.addEventListener("click", (e) => e.stopPropagation());      // sinon la carte place aussi un point sous le nom
    // Le centre du rond, à gauche du nom, est sur le lieu.
    return new maplibregl.Marker({ element: b, anchor: "left", offset: [-6.5, 0] }).setLngLat([l.lon, l.lat]).addTo(carte);
  });
  dessinerPanneau();                                   // le titre de la fiche suit le nom du lieu
}

$("ajouter-lieu").addEventListener("click", () => ouvrirLieu(undefined, $<HTMLInputElement>("coord").value));
$("annuler-lieu").addEventListener("click", () => dialogueLieu.close());
formulaireLieu.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const r = await appel<{ lat: number; lon: number }>(lieuModifie ? `/api/lieux/${lieuModifie.id}` : "/api/lieux", {
      method: lieuModifie ? "PUT" : "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(formulaireLieu))) });
    dialogueLieu.close();
    $<HTMLDetailsElement>("mes-lieux").open = true;
    await listerLieux();
    const l = lieuEn(r.lat, r.lon), p = choix?.point;
    if (l && !(p && lieuEn(p.lat, p.lon) === l)) allerAuLieu(l);
  } catch (err) {
    $("erreur-lieu").textContent = (err as Error).message;
  }
});
listerLieux().catch(() => {});                         // un serveur arrêté est déjà signalé par charger()

// --- Observations de terrain ---
const dialogue = $<HTMLDialogElement>("dialogue"), formulaire = $<HTMLFormElement>("observation");
const ETATS: Record<string, string> = { sec: "sec", humide: "humide", mouille: "mouillé" };
// « 2026-12-27 14:00 » à Paris, au format attendu par le champ date.
const pourChamp = (d: Date) => new Intl.DateTimeFormat("sv-SE", { timeZone: "Europe/Paris",
  year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(d).replace(" ", "T");
let lieuObs = { lat: 0, lon: 0 };

function ouvrirObservation() {
  if (!choix) return;
  const p = choix.point, choisie = new Date(p.heures[choix.k] + "Z"), maintenant = new Date();
  lieuObs = { lat: p.lat, lon: p.lon };
  formulaire.reset();
  $("erreur-obs").textContent = "";
  $("lieu-obs").textContent = `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}`;
  const champ = (n: string) => formulaire.elements.namedItem(n) as HTMLInputElement;
  champ("heure").max = pourChamp(maintenant);
  champ("heure").value = pourChamp(choisie < maintenant ? choisie : maintenant);
  champ("face").value = p.faces[choix.face];
  dialogue.showModal();
}

async function listerObservations() {
  const l = await appel<Observation[]>("/api/observations");
  $("nb-obs").textContent = String(l.length);
  $("liste-obs").replaceChildren(...l.map((o) => {
    const li = document.createElement("li"), aller = document.createElement("button"), suppr = document.createElement("button");
    aller.textContent = `${heureLongue(o.heure)} : ${NOMS[o.face].toLowerCase()}, ${ETATS[o.etat]}` + (o.note ? ` (${o.note})` : "");
    aller.addEventListener("click", () => {
      carte.easeTo({ center: [o.lon, o.lat] });
      void placer(o.lat, o.lon);
    });
    suppr.textContent = "✕";
    suppr.setAttribute("aria-label", "Supprimer cette observation");
    suppr.addEventListener("click", async () => {
      if (!confirm("Supprimer cette observation ?")) return;
      await appel(`/api/observations/${o.id}`, { method: "DELETE" }).catch((e) => { erreur.textContent = (e as Error).message; });
      await listerObservations();
    });
    li.append(aller, suppr);
    return li;
  }));
}

$("annuler-obs").addEventListener("click", () => dialogue.close());
formulaire.addEventListener("submit", async (e) => {
  e.preventDefault();
  const d = Object.fromEntries(new FormData(formulaire)) as Record<string, string>;
  try {
    await appel("/api/observations", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...d, ...lieuObs, adherence: d.adherence ? Number(d.adherence) : null }) });
    dialogue.close();
    $<HTMLDetailsElement>("mes-observations").open = true;
    await listerObservations();
  } catch (err) {
    $("erreur-obs").textContent = (err as Error).message;
  }
});
listerObservations().catch(() => {});                  // un serveur arrêté est déjà signalé par charger()

let largeur = innerWidth;
addEventListener("resize", () => { if (innerWidth !== largeur) { largeur = innerWidth; dessinerPanneau(); } });
carte.once("style.load", () => {
  stylePret = true;
  dessinerCarte();
  installerStations(carte, async () => { if (etat) await actualiser(); }).catch(() => {});      // serveur arrêté : déjà signalé
  installer(carte, ouvrirBloc).catch((e) => { erreur.textContent = `Blocs indisponibles : ${(e as Error).message}`; });
});
charger().then(() => { if (bloc && !choix) void placer(bloc.lat, bloc.lon, bloc); })
  .catch((e) => { $("heure").textContent = "Aucune carte"; erreur.textContent = (e as Error).message; });
