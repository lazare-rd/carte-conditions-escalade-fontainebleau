import { graphe, type Serie } from "./graphe";
import { heureLongue, nb, type N, type Point } from "./api";

export const NOMS: Record<string, string> = { dessus: "Dessus", nord: "Nord", est: "Est", sud: "Sud", ouest: "Ouest" };
const TEINTES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"];
const VENTS = ["nord", "nord-est", "est", "sud-est", "sud", "sud-ouest", "ouest", "nord-ouest"];
const origine = (a: N) => (a == null ? "–" : VENTS[Math.round(a / 45) % 8]);
const de = (a: N) => (/^[eo]/.test(origine(a)) ? "de l'" : "du ") + origine(a);
/** Effet du relief en mots : accélération, abri, déviation. */
function relief(f: N, avant: N, apres: N): string {
  if (f == null || avant == null || apres == null) return "";
  const ecart = Math.round(((apres - avant + 540) % 360) - 180);
  return (f > 1.05 ? "vent accéléré" : f < 0.6 ? "abrité" : f < 0.95 ? "vent freiné" : "sans effet notable")
    + (Math.abs(ecart) >= 5 ? `, dévié de ${Math.abs(ecart)}° : vient ${de(apres)}` : "");
}
const pc = (v: N | undefined) => (v == null ? "–" : `${Math.round(v * 100)} %`);

function etatFace(p: Point, k: number, f: number): string {
  const v = (n: "sec_film" | "sec_cond") => p.par_face[n][k][f] ?? 1;
  const mots: string[] = [];
  if (v("sec_film") < 0.5) mots.push("mouillé");
  const ecart = v("sec_cond") * p.marge_rosee;
  if (ecart < p.rosee_motif) mots.push("condensation");
  else if (ecart < p.rosee_sec) mots.push("proche de la condensation");
  if (p.verglas[k][f]) mots.push("verglas possible");
  return mots.join(", ") || (v("sec_film") < p.seuil_sec ? "presque sec" : "sec");
}

function sechage(p: Point, k: number, f: number): string {
  const h = p.par_face.sechage[k][f];
  if (h == null) return "après la fin de la prévision";
  if (h === 0) return "sec";
  const min = Math.round(h * 6) * 10;
  return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, "0")}`;
}

/** Phrase qui nomme les facteurs limitants, du plus au moins pénalisant. */
function pourquoi(p: Point, k: number, f: number): string {
  const q = p.par_face, a = (n: keyof typeof q) => q[n][k][f] ?? 0, s = a("score");
  const presDeRosee = a("sec_cond") * p.marge_rosee < p.rosee_sec;
  const causes: [number, string][] = [
    [a("sec_film"), `un film d'eau de ${nb(a("W"), 2)} mm couvre la surface`],
    [a("sec_cond"), `la roche (${nb(a("Ts"))} °C) est ${presDeRosee ? "au point de rosée ou presque" : "proche du point de rosée"} (${nb(p.meteo.rosee[k])} °C) : ${
      presDeRosee ? "elle condense ou ne sèche pas" : "elle peut être grasse"}`],
  ];
  const limites = causes.filter(([v]) => v < 0.9).sort((x, y) => x[0] - y[0]).map(([, t]) => t);
  const humide = a("sec_film") < p.seuil_sec || presDeRosee;
  const avis = humide ? "Rocher pas encore sec, ne grimpez pas" : s >= 0.7 ? "Bonnes conditions" : s >= 0.4 ? "Conditions moyennes" : "Mauvaises conditions";
  return `<strong>${avis} (score ${nb(s, 2)})</strong> : ` +
    (limites.length ? limites.join(" ; ") : "rocher sec, loin du point de rosée") + ".";
}

/** Pluie reçue par la face depuis 48 h, part poussée par le vent et date. */
function eauRecue(p: Point, k: number, f: number): string {
  const q = p.par_face, h = p.fin_pluie[k][f];
  if (h == null) return "Pluie reçue en 48 h : aucune, ou des traces.";
  const vent = q.pluie_poussee[k][f] ?? 0, o = q.pluie_origine[k][f];
  return `Pluie reçue en 48 h : <strong>${nb(q.pluie_cumul[k][f], 2)} mm</strong>`
    + (o != null && vent >= 0.05 ? `, dont ${pc(vent)} poussés par un vent ${de(o).replace("de l'", "d'").replace("du ", "de ")}` : "")
    + `. L'essentiel était tombé avant ${heureLongue(h)}.`;
}

export interface Choix { point: Point; k: number; face: number; version: string }

export function afficher(el: HTMLElement, c: Choix, changer: (d: Partial<Choix>) => void,
  fermer: () => void, noter: () => void) {
  const { point: p, k, face: f } = c, q = p.par_face, v = p.vent, t = p.terrain;
  const hauteur = el.scrollTop, larg = Math.max(280, el.clientWidth - 34);
  const facteur = (nom: string, x: N, aide: string) =>
    `<tr><td>${nom}<small>${aide}</small></td><td>× ${nb(x, 2)}</td></tr>`;
  el.innerHTML = `
    <header><h2>${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}</h2><button class="fermer" aria-label="Fermer">✕</button></header>
    <p class="sous-titre">${heureLongue(p.heures[k])}</p>
    <table class="faces"><thead><tr><th>Face</th><th>Score</th><th>État</th><th>Séchage restant</th></tr></thead><tbody>
      ${p.faces.map((n, i) => `<tr data-face="${i}" class="${i === f ? "active" : ""}">
        <td><button aria-pressed="${i === f}">${NOMS[n]}</button></td>
        <td>${nb(q.score[k][i], 2)}${p.incertain[k][i] ? `<small>incertain : ${nb(q.score[k][i], 2)} à ${nb(q.score_max[k][i], 2)}</small>` : ""}</td>
        <td>${etatFace(p, k, i)}</td><td>${sechage(p, k, i)}</td></tr>`).join("")}
    </tbody></table>
    <p class="pourquoi">Face ${NOMS[p.faces[f]].toLowerCase()}. ${pourquoi(p, k, f)}</p>
    <p class="eau">${eauRecue(p, k, f)}</p>
    <p class="v0">Score simple sans terrain (V0) : ${nb(p.score_v0[k], 2)}</p>
    <button class="noter">Noter ce que j'ai vu ici</button>
    <div id="graphes-score"></div>
    <h3>Pourquoi ce vent</h3>
    <table class="vent"><tbody>
      <tr><td>Vent AROME à 100 m<small>vient ${de(v.origine[k])}</small></td><td>${nb(v.arome[k])} m/s</td></tr>
      ${facteur("Relief", v.f_relief[k], relief(v.f_relief[k], v.origine[k], v.origine_locale[k]))}
      ${facteur("Arbres et hauteur", v.f_couvert[k], "de 100 m au niveau du bloc ; 0,48 en terrain ouvert")}
      ${facteur(`Face ${NOMS[p.faces[f]].toLowerCase()}`, q.f_face[k][f], "au vent 1, de côté 0,8, sous le vent 0,5")}
      <tr class="total"><td>Vent sur la face<small>jamais moins de 0,2 m/s</small></td><td>${nb(q.vent[k][f])} m/s</td></tr>
    </tbody></table>
    <div id="graphes-vent"></div>
    <h3>Météo et terrain</h3>
    <dl>
      <dt>Air AROME</dt><dd>${nb(p.meteo.t_arome[k])} °C, ${nb(p.meteo.hr_arome[k], 0)} % d'humidité</dd>
      <dt>Air sur place</dt><dd>${nb(p.meteo.t[k])} °C, ${nb(p.meteo.hr[k], 0)} % d'humidité, rosée à ${nb(p.meteo.rosee[k])} °C ; effet de la forêt : ${pc(p.meteo.f_foret[k])}</dd>
      <dt>Pluie de l'heure</dt><dd>${nb(p.meteo.pluie[k])} mm, dont ${nb(p.meteo.pluie_sol[k])} mm sous les arbres</dd>
      <dt>Soleil</dt><dd>${(p.meteo.ssrd[k] ?? 0) < 1 ? "nuit" : `${nb(p.meteo.ssrd[k], 0)} W/m² à découvert, ${nb(q.soleil[k][f], 0)} W/m² sur la face ;
        ${p.soleil.visible[k] ? `les arbres laissent passer ${pc(p.soleil.tau_direct[k])} du direct` : "soleil caché par le relief ou sous l'horizon"}`}</dd>
      <dt>Terrain</dt><dd>${t.altitude} m, ${pc(t.couvert_local)} de couvert, type ${t.type}, ${pc(t.svf)} du ciel dégagé par le relief</dd>
    </dl>
    <div id="graphes-meteo"></div>`;

  el.querySelector(".fermer")!.addEventListener("click", fermer);
  el.querySelector(".noter")!.addEventListener("click", noter);
  el.querySelectorAll<HTMLElement>("tr[data-face]").forEach((r) =>
    r.addEventListener("click", () => changer({ face: Number(r.dataset.face) })));

  const parFace = (n: keyof typeof q): Serie[] => p.faces.map((nom, i) => ({
    nom: NOMS[nom], couleur: TEINTES[i], valeurs: q[n].map((l) => l[i]), epais: i === f }));
  const col = (n: keyof typeof q) => q[n].map((l) => l[f]);
  // Le modèle calcule des parts « sèches » (1 = rien à signaler) ; on affiche la gêne, dans l'autre sens.
  const gene = (l: N[]) => l.map((x) => (x == null ? null : 1 - x));
  const nomFace = NOMS[p.faces[f]].toLowerCase();
  const ajouter = (id: string, titre: string, unite: string, series: Serie[], o: { min?: number; max?: number; decimales?: number } = {}) =>
    el.querySelector(id)!.append(graphe({ titre, unite, series, heures: p.heures, choisie: k, choisir: (i) => changer({ k: i }), ...o }, larg));
  ajouter("#graphes-score", "Score par face", "0 à 1", parFace("score"), { min: 0, max: 1, decimales: 2 });
  ajouter("#graphes-score", `Composantes, face ${nomFace}`, "0 = rien, 1 = au maximum", [
    { nom: "Film d'eau", couleur: TEINTES[0], valeurs: gene(col("sec_film")) },
    { nom: "Condensation", couleur: TEINTES[2], valeurs: gene(col("sec_cond")) },
  ], { min: 0, max: 1, decimales: 2 });
  ajouter("#graphes-score", "Film d'eau par face", "mm", parFace("W"), { min: 0, max: 0.2, decimales: 3 });
  ajouter("#graphes-score", "Pluie reçue par face en 48 h", "mm", parFace("pluie_cumul"), { min: 0, decimales: 2 });
  ajouter("#graphes-score", "Température de surface par face", "°C", [
    ...parFace("Ts"), { nom: "Point de rosée", couleur: "#191919", valeurs: p.meteo.rosee, tirets: true }]);
  ajouter("#graphes-vent", `Vent, face ${nomFace}`, "m/s", [
    { nom: "AROME à 100 m", couleur: "#666666", valeurs: v.arome, tirets: true },
    { nom: "Sur la face", couleur: TEINTES[0], valeurs: col("vent") }], { min: 0 });
  ajouter("#graphes-meteo", "Pluie à découvert", "mm/h", [{ nom: "Pluie", couleur: TEINTES[0], valeurs: p.meteo.pluie }], { min: 0 });
  ajouter("#graphes-meteo", `Soleil, face ${nomFace}`, "W/m²", [
    { nom: "À découvert (horizontal)", couleur: "#666666", valeurs: p.meteo.ssrd, tirets: true },
    { nom: "Sur la face", couleur: TEINTES[1], valeurs: col("soleil") }], { min: 0, decimales: 0 });
  el.scrollTop = hauteur;
}

