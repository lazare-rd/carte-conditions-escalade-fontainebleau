import { graphe, type Serie } from "./graphe";
import { echapper, heureLongue, nb, pc, type AutreModele, type Comparaison, type N, type Point } from "./api";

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

function sechage(h: N): string {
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
  const m = p.pluie_mesuree[k];
  const origine = !m.mesurees ? " Pluie prévue, sans mesure."
    : ` Pluie mesurée sur ${m.mesurees} h de ces 48 h${m.radar ? `, dont ${m.radar} h par le radar` : ""}${m.mesurees < 48 ? ", prévue sinon" : ""}.`;
  if (h == null) return "Pluie reçue en 48 h : aucune, ou des traces." + origine;
  const vent = q.pluie_poussee[k][f] ?? 0, o = q.pluie_origine[k][f];
  return `Pluie reçue en 48 h : <strong>${nb(q.pluie_cumul[k][f], 2)} mm</strong>`
    + (o != null && vent >= 0.05 ? `, dont ${pc(vent)} poussés par un vent ${de(o).replace("de l'", "d'").replace("du ", "de ")}` : "")
    + `. L'essentiel était tombé avant ${heureLongue(h)}.` + origine;
}

/** Une ligne par modèle, à l'heure k et sur la face f ; `couvert` : la prévision du modèle va jusque-là. */
interface Ligne { nom: string; couvert: boolean; motif: string | null; score: N; sechage: N; pluie: N }

function lignes(p: Point, c: Comparaison, k: number, f: number): Ligne[] {
  const q = p.par_face, i = c.heures.indexOf(p.heures[k]);
  return c.modeles.map((m) => m.affiche
    ? { nom: `${m.nom} (carte)`, couvert: true, motif: null, score: q.score[k][f], sechage: q.sechage[k][f], pluie: q.pluie_cumul[k][f] }
    : { nom: m.nom, couvert: !m.motif && i >= 0 && m.couvert![i], motif: m.motif,
      score: m.score?.[i]?.[f] ?? null, sechage: m.sechage?.[i]?.[f] ?? null, pluie: m.pluie_cumul?.[i]?.[f] ?? null });
}

function accord(l: Ligne[]): string {
  const vus = l.filter((x) => x.couvert), secs = vus.filter((x) => x.sechage === 0).length, n = vus.length;
  if (n < 2) return "Aucun autre modèle à comparer à cette heure.";
  if (secs === n) return `<strong>Sec selon les ${n} modèles.</strong>`;
  if (!secs) return `<strong>Pas sec selon les ${n} modèles.</strong>`;
  return `<strong>Sec selon ${secs} modèle${secs > 1 ? "s" : ""} sur ${n}</strong> : prévision incertaine.`;
}

function autresModeles(p: Point, c: Choix["comparaison"], k: number, f: number): string {
  if (!c) return `<p class="v0">Calcul en cours…</p>`;
  if (typeof c === "string") return `<p class="v0">Comparaison impossible : ${echapper(c)}</p>`;
  const l = lignes(p, c, k, f);
  return `<p>Face ${NOMS[p.faces[f]].toLowerCase()}. ${accord(l)}</p>
    <table class="modeles"><thead><tr><th>Modèle</th><th>Score</th><th>Séchage restant</th><th>Pluie en 48 h</th></tr></thead><tbody>
    ${l.map((x) => `<tr><td>${echapper(x.nom)}</td>${x.couvert
      ? `<td>${nb(x.score, 2)}</td><td>${sechage(x.sechage)}</td><td>${nb(x.pluie, 2)} mm</td>`
      : `<td colspan="3">${x.motif ? echapper(x.motif) : "pas de prévision à cette heure"}</td>`}</tr>`).join("")}
    </tbody></table>`;
}

/** comparaison : absente pendant le calcul, texte en cas d'erreur. */
export interface Choix { point: Point; k: number; face: number; version: string; comparaison?: Comparaison | string }

/** Bloc de Boolder : son nom sert de titre, `el` vient juste en dessous. */
export interface EnTete { nom: string; el: HTMLElement }

const entete = (titre: string) =>
  `<header><h2>${echapper(titre)}</h2><button class="fermer" aria-label="Fermer">✕</button></header>`;

/** Fiche d'un bloc dont les conditions ne sont pas encore, ou pas, connues. */
export function afficherBloc(el: HTMLElement, bloc: EnTete, message: string, fermer: () => void) {
  el.innerHTML = `${entete(bloc.nom)}<p class="v0" role="status">${echapper(message)}</p>`;
  el.querySelector("header")!.after(bloc.el);
  el.querySelector(".fermer")!.addEventListener("click", fermer);
}

export function afficher(el: HTMLElement, c: Choix, changer: (d: Partial<Choix>) => void,
  fermer: () => void, noter: () => void, enregistrer: () => void, lieu?: string, bloc?: EnTete) {
  const { point: p, k, face: f } = c, q = p.par_face, v = p.vent, t = p.terrain, nom = echapper(p.modele.nom);
  const titre = bloc?.nom ?? lieu, position = `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}`;
  const hauteur = el.scrollTop, larg = Math.max(280, el.clientWidth - 34);
  const facteur = (nom: string, x: N, aide: string) =>
    `<tr><td>${nom}<small>${aide}</small></td><td>× ${nb(x, 2)}</td></tr>`;
  el.innerHTML = `
    ${entete(titre ?? position)}
    <p class="sous-titre">${titre ? `${position}<br>` : ""}${heureLongue(p.heures[k])}, selon ${nom}</p>
    <table class="faces"><thead><tr><th>Face</th><th>Score</th><th>État</th><th>Séchage restant</th></tr></thead><tbody>
      ${p.faces.map((n, i) => `<tr data-face="${i}" class="${i === f ? "active" : ""}">
        <td><button aria-pressed="${i === f}">${NOMS[n]}</button></td>
        <td>${nb(q.score[k][i], 2)}${p.incertain[k][i] ? `<small>incertain : ${nb(q.score[k][i], 2)} à ${nb(q.score_max[k][i], 2)}</small>` : ""}</td>
        <td>${etatFace(p, k, i)}</td><td>${sechage(q.sechage[k][i])}</td></tr>`).join("")}
    </tbody></table>
    <p class="pourquoi">Face ${NOMS[p.faces[f]].toLowerCase()}. ${pourquoi(p, k, f)}</p>
    <p class="eau">${eauRecue(p, k, f)}</p>
    <p class="v0">Score simple sans terrain (V0) : ${nb(p.score_v0[k], 2)}</p>
    <button class="noter">Noter ce que j'ai vu ici</button>
    <button class="noter enregistrer">${lieu ? "Modifier ce lieu" : "Enregistrer ce lieu"}</button>
    <h3>Comparaison des modèles</h3>
    ${autresModeles(p, c.comparaison, k, f)}
    <div id="graphes-modeles"></div>
    <h3>Détail avec ${nom}</h3>
    <div id="graphes-score"></div>
    <h3>Pourquoi ce vent</h3>
    <table class="vent"><tbody>
      <tr><td>Vent ${nom} à 100 m<small>vient ${de(v.origine[k])}</small></td><td>${nb(v.arome[k])} m/s</td></tr>
      ${facteur("Relief", v.f_relief[k], relief(v.f_relief[k], v.origine[k], v.origine_locale[k]))}
      ${facteur("Arbres et hauteur", v.f_couvert[k], "de 100 m au niveau du bloc ; 0,48 en terrain ouvert")}
      ${facteur("Pente au vent, sous les arbres", v.f_pente[k], "vent poussé entre les arbres par la pente ; 1 ailleurs")}
      ${facteur(`Face ${NOMS[p.faces[f]].toLowerCase()}`, q.f_face[k][f], "au vent 1, de côté 0,8, sous le vent 0,5")}
      <tr class="total"><td>Vent sur la face<small>jamais moins de 0,2 m/s</small></td><td>${nb(q.vent[k][f])} m/s</td></tr>
    </tbody></table>
    <div id="graphes-vent"></div>
    <h3>Météo et terrain</h3>
    <dl>
      <dt>Air ${nom}</dt><dd>${nb(p.meteo.t_arome[k])} °C, ${nb(p.meteo.hr_arome[k], 0)} % d'humidité</dd>
      <dt>Air sur place</dt><dd>${nb(p.meteo.t[k])} °C, ${nb(p.meteo.hr[k], 0)} % d'humidité, rosée à ${nb(p.meteo.rosee[k])} °C ; effet de la forêt : ${pc(p.meteo.f_foret[k])}</dd>
      <dt>Pluie de l'heure</dt><dd>${nb(p.meteo.pluie[k])} mm, dont ${nb(p.meteo.pluie_sol[k])} mm sous les arbres</dd>
      <dt>Soleil</dt><dd>${(p.meteo.ssrd[k] ?? 0) < 1 ? "nuit" : `${nb(p.meteo.ssrd[k], 0)} W/m² à découvert, ${nb(q.soleil[k][f], 0)} W/m² sur la face ;
        ${p.soleil.visible[k] ? `les arbres laissent passer ${pc(p.soleil.tau_direct[k])} du direct` : "soleil caché par le relief ou sous l'horizon"}`}</dd>
      <dt>Terrain</dt><dd>${t.altitude} m, ${pc(t.couvert_local)} de couvert, type ${t.type}, ${pc(t.svf)} du ciel dégagé par le relief</dd>
    </dl>
    <div id="graphes-meteo"></div>`;
  if (bloc) el.querySelector("header")!.after(bloc.el);

  el.querySelector(".fermer")!.addEventListener("click", fermer);
  el.querySelector(".noter")!.addEventListener("click", noter);
  el.querySelector(".enregistrer")!.addEventListener("click", enregistrer);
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
  const comp = c.comparaison;
  if (comp && typeof comp !== "string") {
    const i = p.heures.map((h) => comp.heures.indexOf(h));
    // Une couleur par modèle, la même quel que soit celui de la carte ; ce dernier est en trait épais.
    const parModele = (carte: N[], v: (m: AutreModele, j: number) => N): Serie[] => comp.modeles.map((m, n) => ({
      nom: m.nom, couleur: TEINTES[n % TEINTES.length], epais: m.affiche,
      valeurs: m.affiche ? carte : i.map((j) => (m.motif || j < 0 ? null : v(m, j))) })).filter((_, n) => !comp.modeles[n].motif);
    if (comp.modeles.some((m) => !m.affiche && !m.motif)) {
      ajouter("#graphes-modeles", `Score par modèle, face ${nomFace}`, "0 à 1", parModele(col("score"), (m, j) => m.score![j][f]), { min: 0, max: 1, decimales: 2 });
      ajouter("#graphes-modeles", "Pluie à découvert par modèle", "mm/h", parModele(p.meteo.pluie, (m, j) => m.pluie![j]), { min: 0 });
    }
  }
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
    { nom: `${p.modele.nom} à 100 m`, couleur: "#666666", valeurs: v.arome, tirets: true },
    { nom: "Sur la face", couleur: TEINTES[0], valeurs: col("vent") }], { min: 0 });
  ajouter("#graphes-meteo", "Pluie à découvert", "mm/h", [{ nom: "Pluie", couleur: TEINTES[0], valeurs: p.meteo.pluie }], { min: 0 });
  ajouter("#graphes-meteo", `Soleil, face ${nomFace}`, "W/m²", [
    { nom: "À découvert (horizontal)", couleur: "#666666", valeurs: p.meteo.ssrd, tirets: true },
    { nom: "Sur la face", couleur: TEINTES[1], valeurs: col("soleil") }], { min: 0, decimales: 0 });
  el.scrollTop = hauteur;
}

