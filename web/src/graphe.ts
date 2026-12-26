import { echapper, heureCourte, heureSeule, jour, nb, type N } from "./api";

export interface Serie { nom: string; couleur: string; valeurs: N[]; tirets?: boolean; epais?: boolean }
export interface Options {
  titre: string; unite: string; series: Serie[]; heures: string[]; decimales?: number;
  min?: number; max?: number; choisie: number; choisir: (k: number) => void;
}

const H = 150, G = 34, D = 8, HAUT = 8, BAS = 20;

function graduations(min: number, max: number): number[] {
  const brut = (max - min) / 3, p = 10 ** Math.floor(Math.log10(brut));
  const pas = [1, 2, 2.5, 5, 10].map((m) => m * p).find((x) => x >= brut)!;
  const r: number[] = [];
  for (let v = Math.ceil(min / pas) * pas; v <= max + 1e-9; v += pas) r.push(+v.toFixed(6));
  return r;
}

/** Courbes horaires : repère vertical et valeurs au survol, clic pour changer d'heure. */
export function graphe(o: Options, largeur: number): HTMLElement {
  const el = document.createElement("figure");
  el.className = "graphe";
  const n = o.heures.length;
  const tout = o.series.flatMap((s) => s.valeurs).filter((v): v is number => v != null);
  let min = o.min ?? Math.min(...tout), max = o.max ?? Math.max(...tout);
  if (max - min < 1e-6) max = min + 1;
  const x = (k: number) => G + (k * (largeur - G - D)) / (n - 1);
  const y = (v: number) => HAUT + ((max - v) * (H - HAUT - BAS)) / (max - min);
  const trace = (v: N[]) => {
    let d = "", leve = true;
    v.forEach((q, k) => {
      if (q == null) { leve = true; return; }
      d += `${leve ? "M" : "L"}${x(k).toFixed(1)},${y(q).toFixed(1)}`;
      leve = false;
    });
    return d;
  };
  const grille = graduations(min, max).map((v) =>
    `<line class="grille" x1="${G}" x2="${largeur - D}" y1="${y(v)}" y2="${y(v)}"/>
     <text class="axe" x="${G - 5}" y="${y(v) + 3.5}" text-anchor="end">${v.toLocaleString("fr-FR")}</text>`).join("");
  const minuits = o.heures.map((h, k) => (heureSeule(h).startsWith("00") || heureSeule(h) === "0 h" ? k : -1)).filter((k) => k >= 0);
  const jours = minuits.map((k) => `<line class="minuit" x1="${x(k)}" x2="${x(k)}" y1="${HAUT}" y2="${H - BAS}"/>` +
    (x(k) < largeur - 50 ? `<text class="axe" x="${x(k) + 4}" y="${H - 6}">${jour(o.heures[k])}</text>` : "")).join("");

  el.innerHTML = `
    <figcaption>${echapper(o.titre)} <span>${echapper(o.unite)}</span></figcaption>
    ${o.series.length > 1 ? `<div class="cles">${o.series.map((s) =>
      `<span><i style="border-top:${s.tirets ? "2px dashed" : "3px solid"} ${s.couleur}"></i>${echapper(s.nom)}</span>`).join("")}</div>` : ""}
    <div class="zone"><svg width="${largeur}" height="${H}" role="img" aria-label="${echapper(o.titre)}">
      ${grille}${jours}
      ${o.series.map((s) => `<path d="${trace(s.valeurs)}" fill="none" stroke="${s.couleur}" stroke-width="${s.epais ? 3 : 2}"
        stroke-linejoin="round" ${s.tirets ? 'stroke-dasharray="5 4"' : ""}/>`).join("")}
      <line class="choisie" x1="${x(o.choisie)}" x2="${x(o.choisie)}" y1="${HAUT}" y2="${H - BAS}"/>
      <line class="survol" y1="${HAUT}" y2="${H - BAS}" visibility="hidden"/>
    </svg><div class="bulle" hidden></div></div>`;
  const svg = el.querySelector("svg")!, bulle = el.querySelector<HTMLElement>(".bulle")!;
  const survol = el.querySelector<SVGLineElement>(".survol")!;
  const indice = (e: PointerEvent | MouseEvent) =>
    Math.max(0, Math.min(n - 1, Math.round(((e.clientX - svg.getBoundingClientRect().left - G) * (n - 1)) / (largeur - G - D))));
  svg.addEventListener("pointermove", (e) => {
    const k = indice(e);
    survol.setAttribute("x1", String(x(k)));
    survol.setAttribute("x2", String(x(k)));
    survol.setAttribute("visibility", "visible");
    bulle.innerHTML = `<b>${heureCourte(o.heures[k])}</b>` + o.series.map((s) =>
      `<span><i style="background:${s.couleur}"></i>${echapper(s.nom)} <b>${nb(s.valeurs[k], o.decimales ?? 1)}</b></span>`).join("");
    bulle.hidden = false;
    bulle.style.left = `${x(k) > largeur / 2 ? x(k) - bulle.offsetWidth - 10 : x(k) + 10}px`;
  });
  svg.addEventListener("pointerleave", () => { bulle.hidden = true; survol.setAttribute("visibility", "hidden"); });
  svg.addEventListener("click", (e) => o.choisir(indice(e)));
  return el;
}
