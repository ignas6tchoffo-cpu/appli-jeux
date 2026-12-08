"""Motifs « rares » communs à l'EuroMillions, au Loto et à l'EuroDreams (3 décembre 2026, demande d'IG).

Un motif est une particularité d'une grille :
  - « 2 paires » : deux paires séparées de numéros qui se suivent (ex. 6-7 et 13-14) ;
  - « triplet » : au moins 3 numéros qui se suivent (ex. 10-11-12) ;
  - « 5 éléments » (EuroMillions) : exactement 5 éléments (numéros + étoiles) en commun avec un tirage passé.

Pour chaque motif on regarde, dans l'historique, les vrais tirages qui l'avaient et l'écart (en tirages) entre deux
de ces tirages. Trois choix pour une grille qui a le motif :
  - Indifférent : on garde tout ;
  - Éliminer : la grille est écartée ;
  - Garder avec délai : la grille est gardée seulement si le nombre de tirages écoulés depuis le dernier vrai
    tirage qui avait ce motif (en comptant le tirage visé) tombe dans la zone choisie. Les zones (plus court à plus
    long, autour de la moyenne, tranche la plus chargée, au bout de N tirages) sont calculées automatiquement sur
    les tirages d'avant la date visée, donc recalculées après chaque tirage, et restent modifiables.
Une grille qui n'a pas le motif n'est jamais concernée.

Ces critères décrivent le passé : l'étude du 3 décembre 2026 a montré que ces motifs sortent comme au hasard.
Ils servent à choisir une grille, pas à augmenter les chances.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

PAIRES2, TRIPLET, CINQ = "paires2", "triplet", "cinq"
# formes ajoutées à la Méthode optimum (3 décembre 2026, après-midi)
SUITE4, DIZ3, DIZ45, FIN3, FIN45 = "suite4", "diz3", "diz45", "fin3", "fin45"
NOMS = {PAIRES2: "2 paires de numéros qui se suivent (ex. 6-7 et 13-14)",
        TRIPLET: "3 numéros ou plus qui se suivent (ex. 10-11-12)",
        CINQ: "5 éléments en commun avec un tirage passé (5 numéros, 4 + 1 étoile ou 3 + 2 étoiles)",
        SUITE4: "4 numéros ou plus qui se suivent (ex. 21-22-23-24)",
        DIZ3: "3 numéros dans une même dizaine (ex. 31, 34, 38), pas plus",
        DIZ45: "4 ou 5 numéros (ou plus) dans une même dizaine (ex. 1, 4, 6, 9)",
        FIN3: "3 numéros avec la même finale (ex. 19, 29, 39), pas plus",
        FIN45: "4 ou 5 numéros avec la même finale (ex. 19, 29, 39, 49)"}
COURTS = {PAIRES2: "2 paires qui se suivent", TRIPLET: "triplet qui se suit", CINQ: "5 éléments communs",
          SUITE4: "4 qui se suivent", DIZ3: "3 dans une même dizaine", DIZ45: "4 ou 5 dans une même dizaine",
          FIN3: "3 avec la même finale", FIN45: "4 ou 5 avec la même finale"}
FORMES = [PAIRES2, TRIPLET, SUITE4, DIZ3, DIZ45, FIN3, FIN45]   # motifs qui ne regardent que les numéros
CHOIX = ["indifferent", "eliminer", "delai"]
NOMS_CHOIX = {"indifferent": "Indifférent (on garde tout)", "eliminer": "Éliminer ces grilles",
              "delai": "Garder avec un délai"}
TYPES = ["extremes", "moyenne", "tranche", "au_bout"]
NOMS_TYPES = {"extremes": "Entre le plus court et le plus long", "moyenne": "Autour de la moyenne (réglable)",
              "tranche": "Tranche la plus chargée", "au_bout": "Au bout de N tirages (réglable)"}
AIDES_CHOIX = {
    "indifferent": "👉 Indifférent : les grilles avec ce motif sont gardées comme les autres.",
    "eliminer": "👉 Éliminer : toutes les grilles qui ont ce motif sont écartées.",
    "delai": "👉 Garder avec un délai : une grille qui a ce motif n'est gardée que si le nombre de tirages écoulés "
             "depuis le dernier vrai tirage qui l'avait (en comptant le tirage visé) tombe dans la zone choisie. "
             "Une grille sans ce motif n'est pas concernée.",
}
AIDES_TYPES = {
    "extremes": "Entre le plus court et le plus long écart déjà vus entre deux tirages avec ce motif.",
    "moyenne": "Pré-rempli avec la zone où tombent 80 % des écarts observés ; tu peux élargir ou resserrer.",
    "tranche": "La plage la plus courte qui contient la moitié des écarts observés.",
    "au_bout": "Pré-rempli avec l'écart moyen observé : le motif est accepté seulement si au moins N tirages se sont "
               "écoulés depuis le dernier. Tu peux changer N.",
}
SANS_FIN = 10 ** 6
MIN_CAS = 3


def a_motif(g: np.ndarray, dmax: int = 4) -> Dict[str, np.ndarray]:
    """Pour des grilles de numéros (n, k) : un booléen par motif de forme (voir FORMES).
    dmax : numéro de la dernière dizaine (EuroMillions 40-50 et Loto 40-49 : 4 ; EuroDreams 30-40 : 3)."""
    g = np.sort(np.asarray(g, dtype=np.int64).reshape(len(g), -1), axis=1)
    if not len(g):
        return {m: np.zeros(0, dtype=bool) for m in FORMES}
    d = np.diff(g, axis=1) == 1
    L = np.ones(len(g), dtype=np.int64)
    plus_long = np.ones(len(g), dtype=np.int64)
    nb2 = np.zeros(len(g), dtype=np.int64)
    for j in range(d.shape[1]):
        nb2 += (~d[:, j]) & (L == 2)
        L = np.where(d[:, j], L + 1, 1)
        plus_long = np.maximum(plus_long, L)
    nb2 += L == 2
    diz = np.minimum(g // 10, dmax)
    md = np.stack([(diz == x).sum(1) for x in range(dmax + 1)], axis=1).max(1)
    u = g % 10
    mu = np.stack([(u == x).sum(1) for x in range(10)], axis=1).max(1)
    return {PAIRES2: (nb2 >= 2) & (plus_long == 2), TRIPLET: plus_long >= 3, SUITE4: plus_long >= 4,
            DIZ3: md == 3, DIZ45: md >= 4, FIN3: mu == 3, FIN45: mu >= 4}


def evenements_cinq(elements: np.ndarray, taille: int) -> np.ndarray:
    """Tirages ayant EXACTEMENT 5 éléments en commun avec au moins un tirage plus ancien (et aucun à 6 ou plus).
    elements : (tirages, éléments) codés de 1 à taille-1."""
    e = np.asarray(elements, dtype=np.int64)
    n = len(e)
    if not n:
        return np.zeros(0, dtype=bool)
    o = np.zeros((n, taille), dtype=np.float32)
    o[np.arange(n)[:, None], e] = 1
    nc = o @ o.T
    nc[np.triu_indices(n)] = 0                       # seulement les tirages plus anciens
    return nc.max(axis=1) == 5


@dataclass(frozen=True)
class ZoneEcarts:
    nb_cas: int                 # vrais tirages (d'avant la date visée) qui avaient le motif
    nb_tirages: int
    moyenne: float              # écart moyen entre deux cas, en tirages
    plus_court: int
    plus_long: int
    bas: int                    # zone de 80 %
    haut: int
    tranche: Tuple[int, int]    # plus courte plage contenant la moitié des écarts
    au_bout: int                # écart moyen arrondi (valeur proposée pour « au bout de N tirages »)
    moyenne_jours: float
    jours_par_tirage: float
    depuis: int                 # écart si le tirage visé avait le motif (tirages écoulés depuis le dernier cas)
    dernier: Optional[object]   # date du dernier cas
    hasard: Optional[float] = None   # écart moyen attendu au hasard (tirages)

    def plage(self, typ: str) -> Tuple[int, int]:
        if typ == "extremes":
            return self.plus_court, self.plus_long
        if typ == "moyenne":
            return self.bas, self.haut
        if typ == "tranche":
            return self.tranche
        return self.au_bout, SANS_FIN

    def jours(self, x) -> int:
        return int(round(x * self.jours_par_tirage))


def tranche_chargee(v: np.ndarray, part: float = 0.5) -> Tuple[int, int]:
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    m = max(1, int(np.ceil(part * n)))
    larg = v[m - 1:] - v[:n - m + 1]
    i = int(np.argmin(larg))
    return int(np.floor(v[i])), int(np.ceil(v[i + m - 1]))


def zone_ecarts(drapeaux: np.ndarray, dates, fin: int, hasard: Optional[float] = None) -> Optional[ZoneEcarts]:
    """Écarts entre les tirages (parmi les `fin` premiers) qui avaient le motif."""
    f = np.asarray(drapeaux[:fin], dtype=bool)
    idx = np.nonzero(f)[0]
    if len(idx) < MIN_CAS:
        return None
    jours = np.array([d.toordinal() for d in dates[:fin]], dtype=np.int64)
    gt = np.diff(idx)
    gj = np.diff(jours[idx])
    a, b = np.percentile(gt, (10, 90))
    recents = jours[-min(fin, 200):]
    jpt = float(np.diff(recents).mean()) if len(recents) > 1 else 3.5
    return ZoneEcarts(int(len(idx)), int(fin), float(gt.mean()), int(gt.min()), int(gt.max()),
                      int(np.floor(a)), int(np.ceil(b)), tranche_chargee(gt), max(1, int(round(gt.mean()))),
                      float(gj.mean()), jpt, int(fin - idx[-1]), dates[idx[-1]], hasard)


@dataclass
class RegleMotif:
    choix: str = "indifferent"            # indifferent, eliminer, delai
    type: str = "tranche"                 # extremes, moyenne, tranche, au_bout
    plage: Optional[Tuple[int, int]] = None   # zone résolue (tirages écoulés), None = calculée

    @property
    def active(self) -> bool:
        return self.choix != "indifferent"

    def zone(self, z: Optional[ZoneEcarts]) -> Optional[Tuple[int, int]]:
        if self.plage is not None:
            return tuple(self.plage)
        return z.plage(self.type) if z is not None else None

    def accepte(self, z: Optional[ZoneEcarts]) -> bool:
        """Pour « Garder avec délai » : le motif est-il accepté au tirage visé ?"""
        if self.choix == "indifferent":
            return True
        if self.choix == "eliminer":
            return False
        p = self.zone(z)
        if z is None or p is None:
            return True                     # pas assez de cas : aucune contrainte
        return p[0] <= z.depuis <= p[1]

    def texte(self, m: str, z: Optional[ZoneEcarts] = None) -> str:
        if self.choix == "eliminer":
            return f"{COURTS[m]} : grilles éliminées"
        p = self.zone(z)
        zt = texte_zone(p)
        etat = ""
        if z is not None:
            etat = f" ; {z.depuis} tirage(s) depuis le dernier : " + ("accepté" if self.accepte(z) else "refusé")
        return f"{COURTS[m]} : gardé si l'écart est {zt}{etat}"


def texte_zone(p) -> str:
    if p is None:
        return "sans contrainte (pas assez de cas)"
    if p[1] >= SANS_FIN:
        return f"d'au moins {p[0]} tirages"
    return f"entre {p[0]} et {p[1]} tirages"


def nom_critere(m: str) -> str:
    return f"Motif : {COURTS[m]}"


def masques(regles: Dict[str, RegleMotif], zones: Dict[str, Optional[ZoneEcarts]],
            a: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Une entrée par motif activé. a : booléen « la grille a le motif »."""
    out = {}
    for m, r in (regles or {}).items():
        if r is None or not r.active or m not in a:
            continue
        ok = r.accepte(zones.get(m))
        out[nom_critere(m)] = ~a[m] if not ok else np.ones(len(a[m]), dtype=bool)
    return out


def resume(regles: Dict[str, RegleMotif], zones: Optional[Dict[str, Optional[ZoneEcarts]]] = None) -> List[str]:
    return [r.texte(m, (zones or {}).get(m)) for m, r in (regles or {}).items() if r is not None and r.active]


def hasard_moyen(toutes: np.ndarray, dmax: int = 4) -> Dict[str, float]:
    """Écart moyen attendu au hasard (1 / part des grilles qui ont le motif)."""
    a = a_motif(toutes, dmax)
    return {m: (1.0 / float(v.mean()) if v.mean() else float("inf")) for m, v in a.items()}


def elimines_optimum(eurodreams: bool = False) -> List[str]:
    """Formes éliminées d'office par la Méthode optimum (choix d'IG, 3 décembre 2026) : 4 qui se suivent, 4 et 5
    dans une même dizaine, 4 et 5 avec la même finale. « 3 dans une même dizaine » et « 3 avec la même finale »
    restent au choix dans les 3 jeux (Indifférent par défaut). Le paramètre est gardé pour l'EuroDreams."""
    return [SUITE4, DIZ45, FIN45]


def regles_optimum(eurodreams: bool = False) -> Dict[str, "RegleMotif"]:
    return {m: RegleMotif("eliminer") for m in elimines_optimum(eurodreams)}


# déjà couvert par les critères de la Moyenne des tirages (zones des vrais tirages du 03/12/2026)
COUVERT_MOYENNE = {SUITE4: "déjà écarté (paires qui se suivent)", DIZ3: "autorisé (dizaine : 2 à 3)",
                   DIZ45: "déjà écarté (dizaine : 2 à 3)", FIN3: "déjà écarté (même finale : 1 à 2)",
                   FIN45: "déjà écarté (même finale : 1 à 2)"}


# --- interface (Streamlit) --------------------------------------------------------------------------

def _j(x) -> str:
    x = int(round(x))
    if x >= 730:
        return f"{x} j (≈ {x / 365.25:.1f} ans)".replace(".", ",")
    if x >= 60:
        return f"{x} j (≈ {x / 30.44:.0f} mois)"
    return f"{x} j"


def bloc(prefixe: str, m: str, z: Optional[ZoneEcarts], T, sur_changement=None) -> Optional[RegleMotif]:
    """Une ligne de réglage pour un motif : Indifférent / Éliminer / Garder avec délai (zones pré-remplies)."""
    import streamlit as st
    ss = st.session_state
    k = f"{prefixe}{m}"
    ss.setdefault(k, "indifferent")
    ss.setdefault(f"{k}_type", "tranche")
    if z is not None and ss.get(f"{k}_T") != (T, z.nb_tirages):     # recalculé automatiquement à chaque tirage
        ss[f"{k}_de"], ss[f"{k}_a"], ss[f"{k}_n"], ss[f"{k}_T"] = z.bas, z.haut, z.au_bout, (T, z.nb_tirages)
    c1, c2, c3, c4, c5 = st.columns([2.2, 1.6, 1.8, 0.8, 0.8])
    c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>{NOMS[m]}</div>", unsafe_allow_html=True)
    choix = c2.selectbox(f"Choix {m}", CHOIX, key=k, format_func=NOMS_CHOIX.get, label_visibility="collapsed",
                         on_change=sur_changement)
    regle = RegleMotif(choix)
    if choix == "delai":
        typ = c3.selectbox(f"Délai {m}", TYPES, key=f"{k}_type", format_func=NOMS_TYPES.get,
                           label_visibility="collapsed", on_change=sur_changement)
        regle.type = typ
        if typ == "moyenne":
            a = int(c4.number_input(f"De ({m})", 0, 100000, key=f"{k}_de", label_visibility="collapsed",
                                    on_change=sur_changement, help="Minimum en tirages (compris)."))
            b = int(c5.number_input(f"À ({m})", 0, 100000, key=f"{k}_a", label_visibility="collapsed",
                                    on_change=sur_changement, help="Maximum en tirages (compris)."))
            regle.plage = (min(a, b), max(a, b))
        elif typ == "au_bout":
            n = int(c4.number_input(f"N ({m})", 0, 100000, key=f"{k}_n", label_visibility="collapsed",
                                    on_change=sur_changement, help="Nombre minimum de tirages écoulés."))
            regle.plage = (n, SANS_FIN)
            c5.markdown("<div style='padding-top:.55rem'>tirages</div>", unsafe_allow_html=True)
        elif z is not None:
            p = z.plage(typ)
            c4.markdown(f"<div style='padding-top:.55rem'>{p[0]} à {p[1]}</div>", unsafe_allow_html=True)
    txt = AIDES_CHOIX[choix] + (" " + AIDES_TYPES[regle.type] if choix == "delai" else "")
    st.caption(txt)
    if z is None:
        st.caption("Pas encore assez de cas dans l'historique pour calculer les écarts : ce critère n'écarte rien.")
    else:
        hz = f" (hasard : 1 tous les {z.hasard:.0f})" if z.hasard else ""
        etat = ""
        if choix == "delai":
            etat = (f" **Au tirage visé : {z.depuis} tirage(s) depuis le dernier cas → les grilles avec ce motif sont "
                    + ("acceptées**." if regle.accepte(z) else "écartées**."))
        st.caption(f"Historique avant le {T:%d/%m/%Y} : {z.nb_cas} tirages sur {z.nb_tirages} avaient ce motif, 1 tous "
                   f"les {z.moyenne:.0f} tirages en moyenne{hz}. Écart entre deux cas : plus court {z.plus_court}, "
                   f"plus long {z.plus_long} tirages, moyenne {_j(z.moyenne_jours)} · 80 % entre {z.bas} et {z.haut} · "
                   f"tranche la plus chargée {z.tranche[0]} à {z.tranche[1]} tirages · dernier cas le "
                   f"{z.dernier:%d/%m/%Y}." + etat)
    return regle if regle.active else None


def bloc_plusieurs(prefixe: str, liste, zones: Dict[str, Optional[ZoneEcarts]], T,
                   sur_changement=None) -> Dict[str, RegleMotif]:
    """Plusieurs lignes de réglage ; renvoie seulement les règles actives."""
    out: Dict[str, RegleMotif] = {}
    for m in liste:
        r = bloc(prefixe, m, zones.get(m), T, sur_changement)
        if r is not None:
            out[m] = r
    return out


def lignes_jour_j(liste, zones: Dict[str, Optional[ZoneEcarts]], colonnes_methodes, valeurs=None) -> list:
    """Repères du jour J : une ligne par motif dans le tableau des méthodes (Indifférent par défaut, sauf ce que
    `valeurs` = {colonne: {motif: texte}} précise)."""
    out = []
    valeurs = valeurs or {}
    for m in liste:
        z = zones.get(m)
        ligne = {"Critère": f"{NOMS[m]} : écart entre deux vrais tirages (tirages)",
                 "Moyenne des vrais tirages": f"1 tous les {z.moyenne:.0f}" if z else "pas assez de cas"}
        for col in colonnes_methodes:
            ligne[col] = valeurs.get(col, {}).get(m, "aucune contrainte (Indifférent ; Garder avec délai au choix)")
        out.append(ligne)
    return out


def tableau_jour_j(liste, zones: Dict[str, Optional[ZoneEcarts]], T):
    """Repères du jour J : détail des écarts entre vrais tirages avec chaque motif, et état au tirage visé."""
    import pandas as pd
    import streamlit as st
    lignes = []
    for m in liste:
        z = zones.get(m)
        if z is None:
            lignes.append({"Motif": NOMS[m], "Vrais tirages avec ce motif": "pas assez de cas"})
            continue
        lignes.append({
            "Motif": NOMS[m],
            "Vrais tirages avec ce motif": f"{z.nb_cas} sur {z.nb_tirages}",
            "1 tous les (tirages)": f"{z.moyenne:.0f}" + (f" (hasard {z.hasard:.0f})" if z.hasard else ""),
            "Écart moyen (jours)": _j(z.moyenne_jours),
            "Plus court / plus long": f"{z.plus_court} / {z.plus_long}",
            "80 % des écarts": f"{z.bas} à {z.haut}",
            "Tranche la plus chargée": f"{z.tranche[0]} à {z.tranche[1]}",
            "Au bout de N (proposé)": str(z.au_bout),
            "Au jour J : tirages écoulés": f"{z.depuis} (dernier cas le {z.dernier:%d/%m/%Y})",
            "Dans la tranche ?": "oui" if z.tranche[0] <= z.depuis <= z.tranche[1] else "non",
        })
    st.markdown("##### Motifs : délais entre vrais tirages")
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption(f"Écarts comptés en tirages, sur les tirages publiés avant le {T:%d/%m/%Y}. « Tirages écoulés » compte "
               "le tirage visé : c'est l'écart qu'aurait ce tirage s'il avait le motif. Par défaut ces critères sont "
               "sur Indifférent dans toutes les méthodes ; tu peux choisir « Éliminer » ou « Garder avec un délai » "
               "dans « Passé de la grille » du générateur. Ces repères décrivent le passé : ils ne changent pas les "
               "chances d'une grille.")
