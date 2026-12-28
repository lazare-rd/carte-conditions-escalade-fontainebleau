export type N = number | null;
export type ParFace = Record<
  "Ts" | "W" | "sec_film" | "sec_cond" | "soleil" | "vent" |
  "f_face" | "pluie" | "pluie_cumul" | "pluie_poussee" | "pluie_origine" | "score" | "score_max" | "sechage", N[][]>;

export interface Couche {
  id: string; groupe: string; nom: string; unite: string; dec: number; note: string;
  vues: { id: string; nom: string }[]; couleurs: string[]; min: number; max: number;
  sature_min?: boolean; sature_max?: boolean; categories?: { nom: string; couleur: string }[];
}

export interface Etat {
  modele: string; modeles: { id: string; nom: string; calcule: boolean }[];
  run: string; heures: string[]; faces: string[]; coins: [number, number][]; version: string;
  strd_estime_h: number; debut_simulation: string;
  couches: Couche[];
  stations_a_jour: boolean;                            // faux : cartes calculées avec un autre choix de stations
  calcul: { en_cours: boolean; erreur: string | null };
}

export interface Point {
  modele: { id: string; nom: string };
  lat: number; lon: number; faces: string[]; heures: string[]; par_face: ParFace;
  pluie_mesuree: { mesurees: number; radar: number }[];
  fin_pluie: (string | null)[][]; incertain: boolean[][]; verglas: boolean[][];
  meteo: Record<"t_arome" | "hr_arome" | "f_foret" | "t" | "hr" | "rosee" | "pluie" | "pluie_sol" | "ssrd" | "strd", N[]>;
  vent: { arome: N[]; origine: N[]; local: N[]; origine_locale: N[]; f_relief: N[]; f_couvert: N[]; f_pente: N[] };
  soleil: { visible: (boolean | null)[]; tau_direct: N[]; tau_diffus: N[] };
  score_v0: N[]; seuil_sec: number;
  marge_rosee: number; rosee_sec: number; rosee_motif: number;
  terrain: { altitude: number; svf: number; couvert_local: number; type: string };
}

/** affiche : c'est le modèle de la carte, dont les valeurs sont dans Point. motif : pourquoi un modèle ne peut pas être comparé. */
export interface AutreModele {
  id: string; nom: string; affiche: boolean; motif: string | null;
  run?: string; couvert?: boolean[]; score?: N[][]; sechage?: N[][]; pluie_cumul?: N[][]; pluie?: N[];
}
export interface Comparaison { heures: string[]; modeles: AutreModele[] }

/** part : poids moyen dans la pluie mesurée (0 à 1). muette : aucune mesure depuis 48 h. */
export interface Station {
  id: string; nom: string; lat: number; lon: number; km: number; active: boolean; muette: boolean;
  derniere: string; pluie_48h: N; part: number;
}
/** radar_48h : heures des dernières 48 mesurées par le radar, que corrigent les stations de la zone. */
export interface Stations { actif: boolean; minimum: number; radar_48h: number; stations: Station[] }

export interface Lieu { id: number; nom: string; lat: number; lon: number }

/** Champs de bleau/blocs.py ; cle : le nom simplifié pour la recherche, et sans son article. */
export interface Bloc {
  id: number; nom: string; cotation: string; lat: number; lon: number; secteur: string; type: string; assis: number;
  bleau: N; popularite: number; photo: N; trace: [number, number][]; cle: string; cleCourte: string;
}

/** Secteur de Boolder. centre et contour : longitude, latitude ; nb : blocs de 6c et plus. */
export interface Secteur {
  nom: string; priorite: number; centre: [number, number]; contour: [number, number][];
  description: string; avertissement: string; cle: string; nb: number;
}

export interface Observation {
  id: number; heure: string; lat: number; lon: number; face: string; etat: string; vent: string;
  adherence: N; note: string;
}

// Nom du script construit : le serveur refuse une page d'une autre version que la sienne.
const PAGE = import.meta.env.DEV ? "dev" : import.meta.url.split("/").pop()!;

export async function appel<T>(url: string, options?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url, { ...options, headers: { ...options?.headers, "X-Page": PAGE } });
  } catch {
    throw new Error("Serveur injoignable : relancez `python -m bleau.cli servir`.");
  }
  const j = await r.json().catch(() => ({ detail: `Erreur ${r.status}` }));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : `Erreur ${r.status}`);
  return j as T;
}

// Les heures de l'API sont en UTC, l'affichage en heure de Paris.
const format = (o: Intl.DateTimeFormatOptions) => {
  const f = new Intl.DateTimeFormat("fr-FR", { timeZone: "Europe/Paris", ...o });
  return (h: string) => f.format(new Date(h.slice(0, 19) + "Z"));
};
export const heureLongue = format({ weekday: "long", day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" });
export const heureCourte = format({ weekday: "short", hour: "2-digit", minute: "2-digit" });
export const jour = format({ weekday: "short", day: "numeric" });
export const heureSeule = format({ hour: "numeric" });

export const nb = (v: N | undefined, d = 1) =>
  v == null ? "–" : v.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });

export const pc = (v: N | undefined) => (v == null ? "–" : `${Math.round(v * 100)} %`);
export const echapper = (t: string) =>
  t.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
