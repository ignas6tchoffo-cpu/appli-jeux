"""Pages Streamlit de la rubrique EuroDreams. Appelée par app.py quand le jeu choisi est EuroDreams."""
from __future__ import annotations

from dataclasses import replace

import html
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from keno import bilan as B
from keno import motifs as K
from keno import ui as U
from keno.config import charger_regles as charger_regles_keno

from . import analyses as A
from . import autres_jeux as AJ
from . import correlation as C
from . import etude as E
from . import export as X
from . import historique as H
from . import moyenne as MY
from . import optimum as O
from . import suivi as S
from .config import charger_regles
from .db import connecter
from .generateur import zones_motifs, CriteresED, compter_restantes, controler_grille, generer, numeros_chauds_froids, retards_dream
from .moteur import (CASES, NIVEAUX, SANS_LIMITE, ReglesRarete, ma_methode_moyenne, niveaux_moyenne, zones_niveaux, TablesRarete, analyser_grille, charger_historique, gains_historiques,
                     grilles_valides, ma_methode, montant, nom_case, retro_test, variantes_proches)

R = charger_regles()
RK = charger_regles_keno()
INDIF = "Indifférent"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]
PAGES = {
    "Accueil": "🏠  Accueil",
    "Recherche de tirages": "🔎  Recherche de tirages",
    "Analyser une grille": "🎯  Analyser une grille",
    "Rétro-test d'un tirage passé": "⏪  Rétro-test d'un tirage passé",
    "Étude des comportements": "🧪  Étude des comportements",
    "Repères du jour J": "📅  Repères du jour J",
    "Générateur de grilles": "🎲  Générateur de grilles",
    "Mes grilles jouées": "🎫  Mes grilles jouées",
    "Bilan": "📒  Bilan",
    "Statistiques": "📊  Statistiques",
    "Quasi-répétitions": "🔁  Quasi-répétitions",
    "Règles et avertissements": "📘  Règles et avertissements",
}


# --- outils -------------------------------------------------------------------------------

def cnx():
    return connecter()


def euros(x: float, dec: int = 2) -> str:
    return f"{x:,.{dec}f} €".replace(",", " ").replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %".replace(".", ",")


def entier(x) -> str:
    return f"{int(x):,}".replace(",", " ")


def date_longue(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def heure(hh: str) -> str:
    return hh.replace(":", "h")


def prochain_tirage(maintenant: datetime | None = None) -> date:
    maintenant = maintenant or datetime.now()
    limite = time.fromisoformat(R.heure_limite_jeu)
    j = maintenant.date()
    if R.est_jour_de_tirage(j) and maintenant.time() < limite:
        return j
    return R.prochain_jour_de_tirage(j, inclus=False)


@st.cache_data(show_spinner=False)
def _historique(cle: str):
    with cnx() as c:
        return charger_historique(c)


def hist():
    with cnx() as c:
        n, d = c.execute("SELECT COUNT(*), MAX(date_tirage) FROM ed_tirages").fetchone()
        g = c.execute("SELECT COUNT(r3) FROM ed_tirages").fetchone()[0]
    return _historique(f"{n}-{d}-{g}")


@st.cache_resource(show_spinner=False, max_entries=16)
def _tables(cle: str, _h):
    return TablesRarete.depuis(_h)


@st.cache_resource(show_spinner=False)
def _autres(cle: str):
    with cnx() as c:
        return AJ.charger(c)


def autres() -> AJ.AutresJeux:
    """Historiques Loto et EuroMillions (pour le filtre de corrélation)."""
    with cnx() as c:
        cle = "-".join(str(x) for x in c.execute(
            "SELECT (SELECT COUNT(*) FROM ed_loto), (SELECT MAX(date_tirage) FROM ed_loto), "
            "(SELECT COUNT(*) FROM ed_euromillions), (SELECT MAX(date_tirage) FROM ed_euromillions)").fetchone())
        if AJ.historique_loto_complet(c):      # historique complet de la rubrique Loto
            cle += "-loto-" + "-".join(str(x) for x in c.execute(
                "SELECT COUNT(*), MAX(date_tirage) FROM loto_tirages").fetchone())
    return _autres(cle)


def tables(h):
    """Paires et triplets déjà sortis, calculés sur l'historique donné (éventuellement coupé à une date)."""
    return _tables(f"{len(h)}-{h.dates[0] if len(h) else ''}-{h.dates[-1] if len(h) else ''}", h)


@st.cache_data(show_spinner=False)
def _zones(cle: str, T: date, cle_autres: str):
    return MY.calculer_zones(hist(), T, autres())


def zones(T: date) -> MY.ZonesTirages:
    """Zones habituelles des vrais tirages d'avant T (préréglage « Moyenne des tirages »)."""
    h = hist()
    a = autres()
    return _zones(f"{len(h)}-{h.dates[-1] if len(h) else ''}", T, f"{len(a.loto)}-{len(a.em)}")


@st.cache_data(show_spinner=False)
def _zones_opt(cle: str, T: date):
    return O.calculer_zones(hist(), T)


def zones_opt(T: date) -> O.ZonesOptimum:
    """Zones de la méthode optimum (délais de retour des groupes, limites par mois) pour le tirage visé T."""
    h = hist()
    return _zones_opt(f"{len(h)}-{h.dates[-1] if len(h) else ''}", T)


def boules(numeros, dream=None, trouves=(), dream_ok: bool = False, petite: bool = False,
           style: str = "tiree", dreams=None, dream_tire=None) -> str:
    t = set(trouves)
    cls = " petite" if petite else ""
    out = '<div class="boules">' + "".join(
        U.boule_span(n, ("tiree" if n in t else style) + cls, n in t) for n in sorted(numeros))
    drs = dreams if dreams is not None else ([dream] if dream is not None else [])
    if drs:
        out += '<span class="sep-dream">+</span>'
        out += "".join(U.boule_span(d, "dream" + cls, bool((dream_ok and len(drs) == 1) or d == dream_tire))
                       for d in drs)
    return out + "</div>"


def ligne_tirage(d: date, numeros, dream: int, trouves=(), dream_ok=False, score: str = "", extra: str = "") -> str:
    return (f'<div class="tirage"><div class="date">{d:%d/%m/%Y}<small>{JOURS[d.weekday()]}</small></div>'
            f'{boules(numeros, dream, trouves, dream_ok, petite=True)}'
            + (f'<span class="score">{html.escape(score)}</span>' if score else "")
            + (f'<div class="legende" style="width:100%">{extra}</div>' if extra else "") + "</div>")


def chiffre(titre: str, valeur: str, legende: str = "", couleur: str = "") -> str:
    return U.carte(titre, f'<div class="chiffre {couleur}">{html.escape(valeur)}</div>'
                   + (f'<div class="legende">{legende}</div>' if legende else ""))


def couleur_solde(x: float) -> str:
    return "vert" if x > 0 else "rouge" if x < 0 else ""


def info_historique(h) -> str:
    if not len(h):
        return "aucun tirage en base"
    return f"{len(h)} tirages utilisés, du {h.dates[0]:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y}"


def rappel_independance(h):
    st.caption("ℹ️ " + S.avertissements(R, len(h))[0])


def choisir_dreams(cle: str, titre: str = "N°Dream", maxi: int = 1) -> list[int]:
    with st.container(key=f"grille-dream-{cle}"):
        if maxi == 1:
            v = st.pills(titre, list(range(1, R.dreams_total + 1)), selection_mode="single", key=f"dr_{cle}")
            return [int(v)] if v else []
        v = st.pills(titre, list(range(1, R.dreams_total + 1)), selection_mode="multi", key=f"dr_{cle}")
        return sorted(int(x) for x in (v or []))


def telechargements(feuilles: dict, nom: str, cle: str):
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Exporter en Excel", X.vers_excel(feuilles), f"{nom}.xlsx", key=f"{cle}_xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c2.download_button("Exporter en CSV", X.vers_csv(feuilles), f"{nom}.csv", key=f"{cle}_csv", mime="text/csv",
                       width="stretch")


# --- réglages de la méthode de rareté -------------------------------------------------------------
#
# Deux jeux de réglages indépendants, gardés quand on change de rubrique :
#   « ed_c »  critères d'Analyser une grille et du Générateur (tout sur Indifférent au départ) ;
#   « ed_m »  méthode testée par le Rétro-test et l'Étude (méthode d'origine au départ).

PRESETS = {"mes": "Mes seuils (recalculés à chaque tirage)",
           "souple": "Souple EuroDreams", "moyen": "Moyen EuroDreams", "strict": "Strict EuroDreams",
           "perso": "Personnalisé (mes propres jours)"}
JOURS_PRESETS = {k: tuple(int(x) for x in v) for k, v in R.brut["rarete"]["prereglages"].items()}
CHOIX_CASE = ["indifferent", "rejeter", "T4", "T5", "jours"]
NOMS_CHOIX = {"indifferent": INDIF, "rejeter": "Rejeter", "T4": "Accepté si ≥ T4 jours",
              "T5": "Accepté si ≥ T5 jours", "jours": "Accepté si ≥ N jours"}
PREFIXES_PAGES = {"ed_c_": ("Analyser une grille", "Générateur de grilles"),
                  "sel_ed_c_": ("Analyser une grille", "Générateur de grilles"),
                  "dr_c_": ("Analyser une grille", "Générateur de grilles"),
                  "ed_g_": ("Générateur de grilles",),
                  "ed_jj_": ("Repères du jour J",),
                  "ed_m_": ("Rétro-test d'un tirage passé", "Étude des comportements")}


def garder_reglages(page: str):
    """Streamlit oublie la valeur d'un widget qui n'est pas affiché : on recopie les réglages des
    rubriques qui ne sont pas à l'écran pour les retrouver au retour."""
    for k in list(st.session_state):
        for pref, pages in PREFIXES_PAGES.items():
            if str(k).startswith(pref) and page not in pages:
                st.session_state[k] = st.session_state[k]


def seuils_mes(reference: date):
    return R.seuils(reference, manuel=False)


def appliquer_methode(p: str, methode=True):
    """methode : "moyenne" (ma méthode du 2 décembre), True (méthode d'origine du cahier) ou False (aucune règle)."""
    cases = ma_methode_moyenne() if methode == "moyenne" else ma_methode() if methode else {}
    for k, d in CASES:
        st.session_state[f"{p}_case_{k}_{int(d)}"] = cases.get((k, d), "indifferent")
    st.session_state[f"{p}_niv"] = methode == "moyenne"
    if methode:
        st.session_state[f"{p}_preset"] = "mes"


def _cinq_moyenne(p: str):
    """Case « Comparer aussi 5 éléments » : les cases de 5 éléments passent sur Indifférent, ou reviennent au rejet."""
    v = "indifferent" if st.session_state[f"{p}_niv5"] else "rejeter"
    for k, d in NIVEAUX[5]:
        st.session_state[f"{p}_case_{k}_{int(d)}"] = v


def niveaux_compares(cases: dict) -> tuple:
    """Niveaux comparés à la moyenne des vrais tirages : tous ceux de 6 à 0 qui ne sont pas rejetés d'office."""
    return tuple(k for k in range(6, -1, -1)
                 if not (k in NIVEAUX and all(cases.get(c) == "rejeter" for c in NIVEAUX[k])))


def _liste(n) -> str:
    n = [str(x) for x in n]
    return ", ".join(n[:-1]) + " et " + n[-1] if len(n) > 1 else (n[0] if n else "aucun")


def resume_actif(p: str) -> bool:
    """Vrai si au moins une case de rareté n'est pas sur Indifférent."""
    return any(st.session_state.get(f"{p}_case_{k}_{int(d)}", "indifferent") != "indifferent" for k, d in CASES)


def resume_rarete(p: str) -> str:
    """Une phrase simple : la règle de rareté en service."""
    ss = st.session_state
    cases = {(k, d): ss.get(f"{p}_case_{k}_{int(d)}", "indifferent") for k, d in CASES}
    if not resume_actif(p):
        return "**En service : aucune règle de rareté.** Le passé de la grille n'est pas pris en compte."
    if ss.get(f"{p}_niv"):
        rej = [k for k in sorted(NIVEAUX, reverse=True) if all(cases.get(c) == "rejeter" for c in NIVEAUX[k])]
        txt = (f"**En service : Ma méthode.** {_liste(rej)} éléments communs avec un tirage passé : grille "
               f"rejetée. {_liste(niveaux_compares(cases))} éléments : comparés à la moyenne des vrais tirages.")
        if any(v not in ("indifferent", "rejeter") for v in cases.values()):
            txt += " Quelques cases ont été retouchées à la main (voir le détail)."
        return txt
    r5 = ma_methode_moyenne()
    if all(cases[c] == r5.get(c, "indifferent") for c in cases):
        return ("**En service : rejet à 5 éléments (Méthode optimum).** 7, 6 et 5 éléments communs avec un tirage "
                "passé : grille rejetée.")
    ref = ma_methode()
    if all(cases[c] == ref.get(c, "indifferent") for c in cases):
        return "**En service : Méthode du cahier** (ancienne méthode, voir le détail)."
    return "**En service : règles personnalisées** (voir le détail)."


def initialiser_rarete(p: str, methode):
    if f"{p}_preset" not in st.session_state:
        st.session_state[f"{p}_preset"] = "mes"
        appliquer_methode(p, methode)
    for k, d in CASES:
        st.session_state.setdefault(f"{p}_case_{k}_{int(d)}", "indifferent")
        st.session_state.setdefault(f"{p}_casej_{k}_{int(d)}", 365)
    st.session_state.setdefault(f"{p}_niv", False)


def _preset_change(p: str):
    v = st.session_state[f"{p}_preset"]
    if v in JOURS_PRESETS:
        st.session_state[f"{p}_t4"], st.session_state[f"{p}_t5"] = JOURS_PRESETS[v]


def _jours_change(p: str):
    st.session_state[f"{p}_preset"] = "perso"


def bloc_rarete(h, p: str, methode_par_defaut, avec_reference: bool = True,
                ouvert: bool = False, plat: bool = False,
                reference_fixe: date | None = None) -> tuple[ReglesRarete, date, dict]:
    """Seuils T4 / T5 et tableau des règles case par case. Renvoie (règles, date de référence, options
    pour le rétro-test et l'étude)."""
    initialiser_rarete(p, methode_par_defaut)
    auto = reference_fixe or prochain_tirage()
    reference = auto
    titre = "⚙️  Méthode de rareté (comparaison avec les tirages passés)"
    if plat:
        st.markdown(f"**{titre}**")
    with (st.container() if plat else st.expander(titre, expanded=ouvert)):
        st.markdown(resume_rarete(p))
        if p in ("em_c", "ed_c"):
            st.caption("Pour changer de méthode, utilise les boutons en haut de la page : « Ma méthode », « Moyenne "
                       "des tirages », « Méthode optimum » ou « Tout sur Indifférent ». Ici, tu n'as rien à régler.")
        else:
            bh0, bh1, _ = st.columns([1, 1, 2])
            meth_, _m, _i = reglage_actif(p)
            bh0.button("Ma méthode", key=f"btn_{p}_moy", on_click=appliquer_methode, args=(p, "moyenne"),
                       width="stretch", type="primary" if meth_ else "secondary",
                       help="7, 6 et 5 éléments rejetés ; 4, 3, 2, 1 et 0 comparés à la moyenne.")
            bh1.button("Tout sur Indifférent", key=f"btn_{p}_indif", on_click=appliquer_methode, args=(p, False),
                       width="stretch", type="primary" if not resume_actif(p) else "secondary")
        detail = st.toggle("Voir le détail et les méthodes avancées", key=f"{p}_avance",
                           help="Le tableau case par case, les seuils T4 / T5 et les anciennes méthodes. "
                                "Facultatif : la méthode fonctionne sans y toucher.")
        if not detail:
            st.markdown(f"<style>div.st-key-{p}_detail {{ display:none !important; }}</style>", unsafe_allow_html=True)
        with st.container(key=f"{p}_detail"):
            st.info("**Comment ça marche.** On compare la grille à chaque tirage passé : combien de **numéros** en "
                    "commun (0 à 6), et est-ce le **même N°Dream** ? Pour chaque cas, vous choisissez :\n"
                    "- **Indifférent** : ce cas ne compte pas ;\n"
                    "- **Rejeter** : un seul tirage passé dans ce cas suffit à écarter la grille ;\n"
                    "- **Accepté si ≥ T4 / T5 / N jours** : ce cas est accepté seulement si le tirage date d'au "
                    "moins ce nombre de jours (un tirage plus récent écarte la grille).\n\n"
                    "**T4** et **T5** sont deux durées en jours que vous réglez ci-dessous (T4 sert d'habitude pour "
                    "4 bons éléments, T5 pour 5).\n\n"
                    "**Ma méthode** : 7, 6 et 5 éléments communs font rejeter la grille (éléments = bons numéros + 1 si "
                    "même N°Dream). Pour 4, 3, 2, 1 et 0 éléments, on compte les tirages passés de la grille à chaque "
                    "niveau, et on compare à ce qu'ont eu les vrais tirages : la grille est gardée si elle est dans la "
                    "normale (la zone où sont 80 % des vrais tirages). La méthode d'origine du cahier reste en option.")
            st.markdown("**Méthodes avancées (anciennes versions)**")
            b1, _ = st.columns([1, 3])
            b1.button("Méthode du cahier", key=f"btn_{p}_methode", on_click=appliquer_methode, args=(p, True),
                      width="stretch", help="Méthode d'origine : 7 et 6 éléments rejetés, 5 éléments seulement après T5 "
                                            "jours, 4 éléments seulement après T4 jours.")
            if reference_fixe is not None:
                st.caption(f"Date de référence : {date_longue(reference_fixe)} (le tirage visé, choisi en haut de la "
                           "page). L'âge de chaque tirage passé est compté jusqu'à cette date.")
            elif avec_reference:
                c1, c2 = st.columns(2)
                mode_ref = c1.radio("Date de référence", ["Prochain tirage", "Choisir une date"], horizontal=True,
                                    key=f"{p}_ref_mode", help="L'âge d'un tirage est compté en jours jusqu'à cette date.")
                if mode_ref == "Choisir une date":
                    reference = c2.date_input("Date de référence choisie", auto, format="DD/MM/YYYY", key=f"{p}_ref")
                else:
                    c2.markdown(f"<div style='padding-top:1.9rem'>{date_longue(auto)} (défaut)</div>",
                                unsafe_allow_html=True)
            st.markdown("**Seuils T4 et T5**")
            preset = st.session_state[f"{p}_preset"]
            if preset == "mes":
                s_ = seuils_mes(reference)
                st.session_state[f"{p}_t4"], st.session_state[f"{p}_t5"] = s_.t4, s_.t5
            elif f"{p}_t4" not in st.session_state:
                st.session_state[f"{p}_t4"], st.session_state[f"{p}_t5"] = JOURS_PRESETS.get(preset, (490, 882))
            c1, c2, c3 = st.columns([2, 1, 1])
            c1.selectbox("Réglage de départ", list(PRESETS), key=f"{p}_preset", on_change=_preset_change, args=(p,),
                         format_func=lambda k: PRESETS[k] + (f" : T4 = {JOURS_PRESETS[k][0]} j, T5 = {JOURS_PRESETS[k][1]} j"
                                                             if k in JOURS_PRESETS else ""),
                         help="« Mes seuils » : vos valeurs d'origine (490 et 882 jours au 27/11/2026), qui s'allongent "
                              "un peu à chaque tirage, en proportion de l'âge d'EuroDreams. Souple, Moyen et Strict "
                              "viennent de l'historique EuroDreams : durée entre deux tirages qui ont eu 4 (ou 5) "
                              "bons éléments. Souple = les plus courtes jamais vues, Moyen = 90 % des cas sont plus "
                              "longs, Strict = 75 % des cas sont plus longs. Changez les jours à droite : le réglage "
                              "passe en « Personnalisé ».")
            t4 = int(c2.number_input("T4 (jours)", 0, 5000, key=f"{p}_t4", on_change=_jours_change, args=(p,)))
            t5 = int(c3.number_input("T5 (jours)", 0, 5000, key=f"{p}_t5", on_change=_jours_change, args=(p,)))
            st.markdown("**Règles par cas** (une ligne par nombre de bons numéros)")
            entete = st.columns([1.8, 2.4, 0.9, 2.4, 0.9])
            entete[1].caption("avec le même N°Dream")
            entete[3].caption("avec un N°Dream différent")
            cases: dict = {}
            for k in range(6, -1, -1):
                cols = st.columns([1.8, 2.4, 0.9, 2.4, 0.9])
                cols[0].markdown(f"<div style='padding-top:.45rem;font-weight:700'>{k} numéro{'s' if k > 1 else ''} "
                                 f"commun{'s' if k > 1 else ''}</div>", unsafe_allow_html=True)
                for j, d in ((1, True), (3, False)):
                    cle = f"{p}_case_{k}_{int(d)}"
                    v = cols[j].selectbox(nom_case(k, d), CHOIX_CASE, key=cle, format_func=NOMS_CHOIX.get,
                                          label_visibility="collapsed")
                    if v == "jours":
                        n = int(cols[j + 1].number_input(f"N jours ({k}, {d})", 0, 5000, key=f"{p}_casej_{k}_{int(d)}",
                                                         label_visibility="collapsed"))
                        cases[(k, d)] = n
                    elif v != "indifferent":
                        cases[(k, d)] = v
            st.caption("Exemple de lecture : « 4 bons numéros, N°Dream différent : Accepté si ≥ T4 jours » "
                       "écarte la grille si un tirage de moins de T4 jours a 4 de ses numéros (avec un autre N°Dream).")
            cand = niveaux_compares(cases)
            st.markdown("**Comparaison avec la moyenne des vrais tirages**")
            avec_niv = st.checkbox(f"Comparer {_liste(cand)} éléments communs à la moyenne des vrais tirages",
                                   key=f"{p}_niv",
                                   help="Pour chaque niveau, la grille doit avoir un nombre de tirages passés dans la "
                                        "zone où sont 80 % des vrais tirages (chaque vrai tirage d'avant la date est "
                                        "comparé à tous les autres). Les niveaux rejetés d'office dans le tableau ne "
                                        "sont pas comparés.")
            niveaux = ()
            if avec_niv:
                st.session_state[f"{p}_niv5"] = all(cases.get(c) is None for c in NIVEAUX[5])
                st.checkbox("Comparer aussi 5 éléments à la moyenne (au lieu de le rejeter d'office)", key=f"{p}_niv5",
                            on_change=_cinq_moyenne, args=(p,),
                            help="Décoché (réglage de départ) : 7, 6 et 5 éléments communs rejettent la grille. Coché : "
                                 "seuls 7 et 6 la rejettent ; 5 éléments est comparé à la normale des vrais tirages, "
                                 "comme 4, 3, 2, 1 et 0 (en général 0 ou 1 tirage).")
                niveaux = cand
                if len(h):
                    zn = zones_niveaux(h)
                    fin = h.avant(reference)
                    lignes = []
                    for n in niveaux:
                        b, ht, m = zn.zone(fin, n)
                        lignes.append({"Éléments communs": n, "Moyenne des vrais tirages": f"{m:.1f}".replace(".", ","),
                                       "Zone habituelle (80 %)": f"{b} à {ht}" if ht < SANS_LIMITE else
                                       "pas assez de tirages"})
                    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    if preset == "mes":
        params = {"manuel": False}
        s_ = seuils_mes(reference)
    else:
        params = {"manuel": True, "t4": t4, "t5": t5}
        s_ = R.seuils(reference, **params)
    rr = ReglesRarete(s_, cases, niveaux)
    return rr, reference, {"seuils": params, "cases": cases, "niveaux": list(niveaux)}


def bandeau_verdict(a, h, controle=None):
    """Verdict principal = méthode de rareté (Valide ou Rejetée). Avec une liste de contrôle, un résumé
    « n critères respectés sur N » s'affiche juste en dessous."""
    s = a.regles_rarete.seuils
    actives = a.regles_rarete.actives
    raison = a.raison().capitalize() if actives else ("Aucune règle de rareté activée : la grille est valide "
                                                     "par défaut (réglez-les dans la carte « 2. Passé de la grille »).")
    cls, titre = ("ok", "✅  Grille valide") if a.valide else ("ko", "⛔  Grille rejetée")
    U.afficher(f'<div class="verdict {cls}"><h2>{titre} (méthode de rareté)</h2><p>{html.escape(raison)}</p>'
               f'<p style="font-size:.9rem">{info_historique(h)} · référence {a.reference:%d/%m/%Y} · '
               f'T4 = {s.t4} jours · T5 = {s.t5} jours</p></div>')
    if controle is not None:
        actifs = [l for l in controle if l.ok is not None]
        rates = [l for l in actifs if l.ok is False]
        if not actifs:
            st.info("Autres critères : aucun n'est activé (tous sur « Indifférent »). Réglez-les avec "
                    "« ⚙️ Régler ce bloc » dans les cartes ci-dessous : ils comptent alors dans ce résumé.")
        else:
            txt = f"**{len(actifs) - len(rates)} critère(s) respecté(s) sur {len(actifs)}** (les critères sur " \
                  "« Indifférent » ne comptent pas)."
            if rates:
                txt += " Non respectés : " + " ; ".join(l.critere for l in rates[:5]) + ("…" if len(rates) > 5 else "") + "."
            (st.success if not rates else st.warning)(txt)


def afficher_controle(controle):
    st.markdown("##### Liste de contrôle")
    ordre = sorted(controle, key=lambda l: {False: 0, True: 1, None: 2}[l.ok])
    st.dataframe(pd.DataFrame([{"": "✅" if l.ok else ("❌" if l.ok is False else "·"), "Critère": l.critere,
                                "Votre grille": l.valeur, "Demandé": l.condition} for l in ordre]),
                 hide_index=True, width="stretch", height=min(38 * (len(controle) + 1), 600),
                 column_config={"": st.column_config.TextColumn(width="small")})
    st.caption("✅ critère respecté · ❌ non respecté · « · » critère sur Indifférent, affiché pour information.")


def afficher_correlation(d: C.DetailCorrel, titre: bool = True):
    if titre:
        st.markdown(f"##### Corrélation avec les tirages précédents : {d.total} élément(s) corrélé(s) sur 7")
    st.dataframe(pd.DataFrame([{"": "🔗" if e.correle else "·", "Élément": e.element,
                                "Corrélé avec": " et ".join(e.liens) if e.liens else "aucune corrélation"}
                               for e in d.elements]), hide_index=True, width="stretch",
                 column_config={"": st.column_config.TextColumn(width=30),
                                "Élément": st.column_config.TextColumn(width=110)})
    st.caption(f"{d.nb_numeros} numéro(s) corrélé(s) sur 6 · N°Dream {'corrélé' if d.dream_correle else 'non corrélé'}"
               f" · réglages : {d.regles.resume()}.")


def afficher_analyse(a, h, cle: str, montrer_variante: bool = True, controle=None, correl=None,
                     entete: bool = True):
    if entete:
        bandeau_verdict(a, h, controle)
        U.afficher(U.carte("Grille analysée", boules(a.numeros, a.dream)))
    if entete and controle is not None:
        afficher_controle(controle)
        if correl is not None:
            afficher_correlation(correl)
        st.caption("Réglages propres au générateur, qui ne s'appliquent pas à une grille déjà saisie : nombre de "
                   "grilles, candidates tirées, numéros communs entre deux grilles, N°Dream tous différents, "
                   "couverture (chaque numéro au plus X fois), ordre de choix et graine aléatoire.")
    elif entete:
        st.caption("Règles de rareté appliquées : " + " ; ".join(a.regles_rarete.resume()))
    att = E.attendus_par_niveau(len(h), R)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        U.afficher(chiffre("Maximum de bons éléments", f"{a.max_communs} / 7"))
    with c2:
        p = a.plus_recent_3
        U.afficher(chiffre("Dernier tirage à 3 bons éléments ou plus", f"{p.date_tirage:%d/%m/%Y}" if p else "aucun",
                           f"il y a {p.age} jours · {p.elements} bons éléments" if p else ""))
    with c3:
        U.afficher(chiffre("Triplets déjà sortis", str(a.triplets), f"cumul des 15 paires : {a.paires}"))
    with c4:
        pop = int(A.popularite(np.array([a.numeros]), h.numeros(len(h) - 1) if len(h) else None)[0])
        U.afficher(chiffre("Popularité estimée", f"{pop} / 100", f"{A.classe_popularite(pop)} (estimation)"))
    st.markdown("##### Tirages par nombre de bons éléments")
    st.caption("Bon élément = un numéro de votre grille sorti dans ce tirage (bon numéro), plus 1 si le N°Dream "
               "est le même (bon N°Dream). Exemple : 3 bons numéros + bon N°Dream = 4 bons éléments sur 7.")
    st.dataframe(pd.DataFrame([{"Bons éléments": k, "Tirages": a.comptes[k],
                                "Grille au hasard (moyenne)": round(att[k], 2),
                                "Dont bloquants": sum(1 for c in a.par_niveau.get(k, []) if c.bloquant)}
                               for k in range(7, -1, -1)]), hide_index=True, width="stretch")
    st.markdown("##### Détail des tirages passés, par nombre de bons éléments (bons numéros + N°Dream)")
    for k in range(7, -1, -1):
        lignes = a.par_niveau[k]
        nb_b = sum(1 for c in lignes if c.bloquant)
        titre = f"{k} {'bons éléments' if k > 1 else 'bon élément'} : {len(lignes)} tirage(s)" + (f" · {nb_b} bloquant(s)" if nb_b else "")
        with st.expander(titre, expanded=bool(nb_b)):
            if not lignes:
                st.caption("Aucun tirage.")
                continue
            df = pd.DataFrame([{"Date": c.date_tirage.strftime("%d/%m/%Y"), "Âge (jours)": c.age,
                                "Bons numéros": " ".join(map(str, c.communs)),
                                "N°Dream identique": "oui" if c.dream_identique else "non",
                                "Statut": "bloquant" if c.bloquant else "accepté"} for c in lignes])
            total = pd.DataFrame([{"Date": "TOTAL", "Âge (jours)": None, "Bons numéros": f"{len(lignes)} tirage(s)",
                                   "N°Dream identique": "", "Statut": f"{nb_b} bloquant(s)"}])
            st.dataframe(pd.concat([df, total], ignore_index=True), hide_index=True, width="stretch")
    afficher_bilan(a.bilan, h, f"{cle}_bilan")
    if montrer_variante and a.regles_rarete.actives and not a.valide:
        with st.spinner("Recherche d'une variante valide..."):
            v = variantes_proches(h, a.numeros, a.dream, R, a.regles_rarete, a.reference, 3, tables(h))
        st.markdown("##### Variantes valides les plus proches")
        if not v:
            st.info("Aucune variante valide en changeant un ou deux numéros (ou le N°Dream).")
        for x in v:
            quoi = (f"N°Dream {a.dream} → {x['dream']}" if x["dream_change"] else
                    "remplacer " + ", ".join(map(str, x["retires"])) + " par " + ", ".join(map(str, x["ajoutes"])))
            U.afficher(f'<div class="tirage">{boules(x["numeros"], x["dream"], petite=True)}'
                       f'<span class="legende">{html.escape(quoi)} · {x["triplets"]} triplet(s) déjà sorti(s) · '
                       f'cumul des paires {x["paires"]}</span></div>')
    telechargements(X.feuilles_analyse(a), "analyse_" + "-".join(map(str, a.numeros)) + f"_D{a.dream}", cle)


def afficher_bilan(b, h, cle: str):
    """Bilan des gains sur l'historique (barème réel de chaque tirage), avec filtres période et rangs (6.9)."""
    st.markdown("##### Gains que cette grille aurait obtenus sur l'historique")
    with st.expander("Filtres du bilan (période, rangs)"):
        c1, c2, c3 = st.columns(3)
        debut = c1.date_input("Du", h.dates[0], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key=f"{cle}_du")
        fin = c2.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key=f"{cle}_au")
        rangs = c3.multiselect("Rangs comptés", list(range(1, 7)), list(range(1, 7)), key=f"{cle}_rangs",
                               format_func=lambda r: f"Rang {r} ({R.rangs[r]['libelle']})")
    idx = [i for i, d in enumerate(h.dates) if debut <= d <= fin]
    lignes = [l for l in b.lignes if debut <= l.date_tirage <= fin]
    total = 0.0
    tab = []
    for r in range(1, 7):
        fois, mont = 0, 0.0
        for l in lignes:
            if r in l.rangs and r in rangs:
                i = h.indice(l.date_tirage)
                fois += l.rangs[r]
                mont += l.rangs[r] * montant(h, i, r, R)[0]
        total += mont
        tab.append({"Rang": f"{r} · {R.rangs[r]['libelle']}", "Fois": fois, "Montant": mont})
    investi = len(idx) * b.prix
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Mises", euros(investi), f"{len(idx)} tirages × {euros(b.prix)}"))
    with c2:
        U.afficher(chiffre("Gains", euros(total), "montants réellement versés à chaque tirage"))
    with c3:
        U.afficher(chiffre("Solde net", euros(total - investi), "", couleur_solde(total - investi)))
    st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch",
                 column_config={"Montant": st.column_config.NumberColumn(format="%.2f €")})
    rentes = [x for x in b.rentes if debut <= x[0] <= fin and x[1] in rangs]
    for d, r, m, ans in rentes:
        st.info(f"Rang {r} le {d:%d/%m/%Y} : rente de {euros(m, 0)} par mois pendant {ans} ans "
                f"(compté {euros(m * 12 * ans, 0)} dans le total).")


# --- pages ---------------------------------------------------------------------------------------

def page_accueil(h):
    U.bandeau("EuroDreams FDJ · analyse et suivi",
              "Tout l'historique depuis le premier tirage du 6 novembre 2023 : recherche, analyse de grilles, "
              "méthode de rareté, générateur et suivi de vos jeux.")
    maj = st.session_state.get("ed_maj")
    if maj is not None and maj.statut != "ok":
        (st.error if maj.statut == "erreur" else st.warning)(maj.resume().replace("\n", "  \n"))
    for ra in st.session_state.get("ed_maj_autres") or []:
        if ra.statut == "erreur":
            st.warning("Historique " + ra.resume().replace("\n", "  \n"))
    c1, c2 = st.columns([3, 2])
    if len(h):
        i = len(h) - 1
        with c1:
            U.afficher(U.carte(f"Dernier tirage · {date_longue(h.dates[i])}", boules(h.numeros(i), int(h.dreams[i]))))
            g3 = h.gain("r3", i)
            if g3 is not None:
                st.caption(f"5 bons numéros : {euros(g3)} · 4 : {euros(h.gain('r4', i) or 0)} · "
                           f"3 : {euros(h.gain('r5', i) or 0)} · 2 : {euros(h.gain('r6', i) or 0)}")
    p = prochain_tirage()
    with c2:
        U.afficher(chiffre("Prochain tirage", date_longue(p).capitalize(),
                           f"Tirage vers {heure(R.heure_tirage)} · grilles à valider avant {heure(R.heure_limite_jeu)}"))
        if len(h):
            U.afficher(chiffre("Historique", f"{len(h)} tirages", f"du {h.dates[0]:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y}"))
    st.markdown("#### Accès rapide")
    raccourcis = [("🎯", "Analyser une grille"), ("🎲", "Générateur de grilles"), ("⏪", "Rétro-test d'un tirage passé"),
                  ("🎫", "Mes grilles jouées")]
    for col, (icone, nom) in zip(st.columns(4), raccourcis):
        col.button(f"{icone}  {nom}", key=f"ed_go_{nom}", on_click=lambda n=nom: st.session_state.update(ed_page=n),
                   width="stretch")
    rappel_independance(h)

    st.markdown("#### Historique des tirages")
    st.caption(f"EuroDreams : {info_historique(h)} · {autres().info()} (pour le filtre de corrélation, mis à jour "
               "tout seul après chaque tirage).")
    if st.button("Mettre à jour maintenant", type="primary", key="ed_maj_btn"):
        with st.spinner("Téléchargement du fichier FDJ..."), cnx() as c:
            r = H.mettre_a_jour(c, forcer=True)
        (st.error if r.statut == "erreur" else st.success)(r.resume().replace("\n", "  \n"))
        with st.spinner("Téléchargement des historiques Loto et EuroMillions..."), cnx() as c:
            for ra in AJ.mettre_a_jour(c, forcer=True):
                (st.error if ra.statut == "erreur" else st.success)(ra.resume().replace("\n", "  \n"))
        st.cache_data.clear()
    with st.expander("Importer un fichier FDJ téléchargé à la main"):
        st.markdown(f"Fichier zip ou CSV de la page [historique EuroDreams de la FDJ]({R.brut['historique']['page']}), "
                    "ou fichier texte « AAAA-MM-JJ n1 n2 n3 n4 n5 n6 dream ». Si un contrôle échoue, rien n'est importé.")
        f = st.file_uploader("Fichier", type=["zip", "csv", "txt"], key="ed_import")
        if f is not None and st.button("Importer ce fichier", key="ed_import_btn"):
            with cnx() as c:
                r = H.importer_contenu(c, f.getvalue(), f"fichier {f.name}", R)
            (st.error if r.statut == "erreur" else st.success)(r.resume().replace("\n", "  \n"))
            st.cache_data.clear()
    with st.expander("Comparer un fichier avec l'historique FDJ (amorçage ou recoupement)"):
        st.caption("Compare ligne à ligne un fichier (par exemple eurodreams_tirages.txt ou une archive "
                   "euro-millions.com) avec les tirages en base. En cas de différence, le fichier FDJ l'emporte : "
                   "rien n'est modifié ici.")
        f = st.file_uploader("Fichier à comparer", type=["txt", "csv", "zip"], key="ed_comp")
        if f is not None:
            with cnx() as c:
                r = H.comparer(c, f.getvalue(), f.name)
            msg = (f"{r['lus']} tirages lus : {r['identiques']} identiques, {len(r['differences'])} différent(s), "
                   f"{len(r['absents_base'])} absent(s) de la base, {len(r['absents_fichier'])} tirage(s) en base "
                   f"absent(s) du fichier.")
            (st.success if not r["differences"] and not r["absents_base"] else st.warning)(msg)
            for d, base, fich in r["differences"][:30]:
                st.write(f"{d:%d/%m/%Y} : FDJ {base[0]} + {base[1]} · fichier {fich[0]} + {fich[1]}")
    with st.expander("Saisir un tirage à la main"):
        jour = st.date_input("Date du tirage", R.prochain_jour_de_tirage(h.dates[-1], False) if len(h) else date.today(),
                             format="DD/MM/YYYY", key="ed_saisie_date")
        nums = U.choisir_numeros("ed_saisie", "Les 6 numéros sortis", maxi=6, mini=6, options=range(1, 41),
                                 hasard=False)
        drs = choisir_dreams("saisie", "N°Dream sorti")
        if st.button("Enregistrer le tirage", disabled=len(nums) != 6 or len(drs) != 1, key="ed_saisie_btn"):
            with cnx() as c:
                r = H.saisir_tirage(c, jour, nums, drs[0], R)
            (st.error if r.statut == "erreur" else st.success)(r.resume().replace("\n", "  \n"))
            st.cache_data.clear()
    with st.expander("Journal des mises à jour"):
        with cnx() as c:
            j = pd.read_sql("SELECT lance_le AS 'Date', source AS Source, nb_ajoutes AS 'Ajoutés', "
                            "statut AS Statut, message AS Message FROM ed_imports ORDER BY id DESC LIMIT 30", c)
        st.dataframe(j, hide_index=True, width="stretch")


def page_recherche(h):
    U.bandeau("Recherche de tirages", "Tous les tirages depuis le 6 novembre 2023, par date, période, numéros "
                                      "ou N°Dream.")
    premier, dernier = h.dates[0], h.dates[-1]
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("ed_recherche", "Numéros recherchés (cliquez pour choisir)", maxi=6,
                                 options=range(1, 41), hasard=False)
        drs = choisir_dreams("recherche", "N°Dream (un ou plusieurs)", maxi=5)
    with droite:
        mode = st.radio("Les tirages doivent contenir", ["Tous les numéros choisis", "Au moins une partie"],
                        horizontal=True, disabled=len(nums) < 2, key="ed_rech_mode")
        au_moins = None
        if mode == "Au moins une partie" and len(nums) >= 2:
            au_moins = st.slider("Nombre minimum de numéros présents", 1, len(nums), max(1, len(nums) - 1),
                                 key="ed_rech_min")
        periode = st.selectbox("Période", ["Tout l'historique", "Un jour précis", "30 derniers jours",
                                           "3 derniers mois", "Cette année", "Choisir les dates"], key="ed_rech_per")
        debut, fin = premier, dernier
        if periode == "Un jour précis":
            debut = fin = st.date_input("Date", dernier, premier, dernier, format="DD/MM/YYYY", key="ed_rech_jour")
        elif periode == "30 derniers jours":
            debut = dernier - timedelta(days=29)
        elif periode == "3 derniers mois":
            debut = dernier - timedelta(days=91)
        elif periode == "Cette année":
            debut = max(premier, date(dernier.year, 1, 1))
        elif periode == "Choisir les dates":
            c1, c2 = st.columns(2)
            debut = c1.date_input("Du", premier, premier, dernier, format="DD/MM/YYYY", key="ed_rech_du")
            fin = c2.date_input("Au", dernier, premier, dernier, format="DD/MM/YYYY", key="ed_rech_au")
        tri = st.radio("Trier par", ["Plus récents", "Plus anciens", "Plus de numéros trouvés"], horizontal=True,
                       disabled=not nums, key="ed_rech_tri")
    idx = A.rechercher(h, debut, fin, nums, drs, au_moins)
    nb_periode = len(A.rechercher(h, debut, fin))
    choisis = set(nums)
    trouves = {i: len(choisis & set(h.numeros(i))) for i in idx}
    ordre = (idx if tri == "Plus anciens" else sorted(idx, key=lambda i: (-trouves[i], -i))
             if tri == "Plus de numéros trouvés" and nums else list(reversed(idx)))
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Tirages trouvés", str(len(idx)), f"sur {nb_periode} tirages de la période"))
    with c2:
        U.afficher(chiffre("Fréquence", pct(len(idx) / nb_periode if nb_periode else 0), "des tirages de la période"))
    with c3:
        der = h.dates[max(idx)] if idx else None
        U.afficher(chiffre("Dernière fois", f"{der:%d/%m/%Y}" if der else "jamais",
                           f"il y a {(dernier - der).days} jour(s)" if der else ""))
    if ordre:
        par_page = 25
        pages = (len(ordre) - 1) // par_page + 1
        num = st.select_slider("Page", list(range(1, pages + 1)), 1, format_func=lambda x: f"{x} / {pages}",
                               key="ed_rech_page") if pages > 1 else 1
        U.afficher("".join(ligne_tirage(h.dates[i], h.numeros(i), int(h.dreams[i]), choisis,
                                        bool(drs) and int(h.dreams[i]) in drs,
                                        f"{trouves[i]}/{len(nums)} trouvés" if nums else "")
                           for i in ordre[(num - 1) * par_page: num * par_page]))
        df = pd.DataFrame([{"Date": h.dates[i].strftime("%d/%m/%Y"), "Numéros": " ".join(map(str, h.numeros(i))),
                            "N°Dream": int(h.dreams[i])} for i in ordre])
        st.download_button("Télécharger ces tirages (CSV)", df.to_csv(sep=";", index=False).encode("utf-8-sig"),
                           "recherche_eurodreams.csv", "text/csv", key="ed_rech_csv")
    else:
        st.info("Aucun tirage ne correspond à ces critères.")


@st.cache_resource(show_spinner=False)
def _hasard_fiche(n: int):
    from .generateur import grilles_hasard
    return grilles_hasard(n, R)


def choisir_date_visee(h, nums, drs, p: str = "ed_ag") -> date:
    """Date du tirage visé par l'analyse : le prochain tirage, ou un tirage passé. Si la grille saisie est un
    tirage déjà sorti, sa date est proposée toute seule. Seuls les tirages d'avant cette date sont utilisés."""
    auto = prochain_tirage()
    g = (tuple(sorted(nums)), tuple(drs))
    if len(nums) == 6 and len(drs) == 1 and st.session_state.get(f"{p}_derniere_grille") != g:
        st.session_state[f"{p}_derniere_grille"] = g
        idx = [i for i in range(1, len(h)) if h.numeros(i) == sorted(nums) and int(h.dreams[i]) == drs[0]]
        if idx:
            st.session_state[f"{p}_date_mode"] = "Un tirage passé"
            st.session_state[f"{p}_date"] = h.dates[idx[-1]]
            st.session_state[f"{p}_auto"] = h.dates[idx[-1]]
        else:
            st.session_state.pop(f"{p}_auto", None)
    with st.container(key=f"carte_{p}_date", border=True):
        c1, c2 = st.columns([1.3, 2])
        mode = c1.radio("📅 Date du tirage visé", ["Prochain tirage", "Un tirage passé"], key=f"{p}_date_mode",
                        horizontal=True,
                        help="Prochain tirage : la grille est analysée comme une grille à jouer. Un tirage passé : "
                             "l'analyse se place à la date de ce tirage. Seuls les tirages d'AVANT cette date sont "
                             "utilisés (rareté, délais, Moyenne des tirages, Méthode optimum, corrélation, derniers "
                             "tirages, chauds et froids, bons numéros passés, gains...), comme si on était juste "
                             "avant ce tirage.")
        if mode == "Prochain tirage":
            c2.markdown(f"<div style='padding-top:1.9rem'>{date_longue(auto).capitalize()} · tout l'historique "
                        f"({entier(len(h))} tirages) est utilisé</div>", unsafe_allow_html=True)
            return auto
        d = c2.selectbox("Tirage passé", list(reversed(h.dates[1:])), key=f"{p}_date",
                         format_func=lambda x: date_longue(x).capitalize())
        if st.session_state.get(f"{p}_auto") == d:
            st.caption(f"Ta grille est le tirage du {d:%d/%m/%Y} : l'analyse se place juste avant ce tirage. "
                       "Choisis « Prochain tirage » pour l'analyser comme une grille à jouer.")
        else:
            st.caption(f"Seuls les {entier(h.avant(d))} tirages d'avant le {d:%d/%m/%Y} sont utilisés ; les "
                       "tirages suivants sont ignorés.")
        return d


def resultat_reel(h, jour: date, nums, drs):
    """Pour un tirage passé : le vrai tirage du jour et ce que la grille y a gagné."""
    i = h.indice(jour)
    bons = sorted(set(nums) & set(h.numeros(i)))
    dream_ok = int(h.dreams[i]) in drs
    b = gains_historiques(h, nums, drs, R, [i])
    l = b.lignes[0] if b.lignes else None
    rangs = ", ".join(f"rang {r} ({R.rangs[r]['libelle']})" + (f" ×{n}" if n > 1 else "")
                      for r, n in sorted(l.rangs.items())) if l and l.rangs else "aucun rang"
    gain = euros(l.gain) if l else euros(0)
    U.afficher(U.carte(f"Tirage réel du {date_longue(jour)}",
                       boules(h.numeros(i), int(h.dreams[i]), bons, dream_ok)
                       + f'<div class="legende">Ta grille : {len(bons)} bon(s) numéro(s), N°Dream '
                         f'{"trouvé" if dream_ok else "non trouvé"} · {html.escape(rangs)} · gain {gain}</div>'))


def page_analyse(h):
    U.bandeau("Analyser une grille", "Votre grille décrite critère par critère, comparée à des grilles tirées au "
                                     "hasard, avec le verdict de la méthode de rareté et les gains sur l'historique.")
    multiple = st.toggle("Grille multiple (7 à 10 numéros et/ou plusieurs N°Dream)", key="ed_ag_multiple",
                         help="Option : la grille simple (6 numéros + 1 N°Dream) reste le mode par défaut.")
    c_reset = st.columns([3, 1])
    if c_reset[1].button("Effacer la grille", key="ed_ag_reset", width="stretch"):
        U.vider("ed_ag")
        st.session_state.pop("dr_ag", None)
        st.rerun()
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("ed_ag", "Vos numéros" + (" (6 à 10)" if multiple else " (6)"),
                                 maxi=10 if multiple else 6, mini=6, options=range(1, 41))
    with droite:
        drs = choisir_dreams("ag", "N°Dream" + (" (1 à 5)" if multiple else ""), maxi=5 if multiple else 1)
        if multiple and nums and drs:
            try:
                st.markdown(f"**{R.nb_grilles_simples(len(nums), len(drs))} grilles simples · "
                            f"{euros(R.prix(len(nums), len(drs)))} par tirage**")
            except ValueError as e:
                st.error(str(e))
    pret = bool(nums and drs) and len(nums) >= 6
    ref_visee = choisir_date_visee(h, nums, drs)
    boutons_reglages(st.columns(4), ref_visee, "ed_ag")
    zone_compte = st.container()
    h_complet, h = h, h.tranche(0, h.avant(ref_visee))      # seuls les tirages d'avant la date visée comptent
    est_multiple = pret and multiple and (len(nums) > 6 or len(drs) > 1)
    if est_multiple:
        try:
            R.verifier_multiple(len(nums), len(drs))
        except ValueError as e:
            st.error(str(e))
            pret = est_multiple = False
    # 1. zones du résultat, remplies après lecture des réglages (affichés dans chaque carte)
    zone_verdict = st.container()
    from .generateur import THEMES, NON_APPLICABLES, controler_lot
    tableaux, cibles = {}, {}
    for cle, titre in THEMES.items():
        with st.container(key=f"carte_ed_fiche_{cle}"):
            st.markdown(f"#### {titre}")
            tableaux[cle] = st.container()
            cibles[cle] = st.expander("⚙️  Régler ce bloc (mêmes réglages que le générateur)")
    zone_suite = st.container()
    c, ref, rr = formulaire_criteres(h, ouvrir_rarete=True, cibles=cibles, reference=ref_visee)
    with zone_compte:
        bloc_restantes(c, ref, "ed_ag")
    if pret and ref_visee in h_complet.dates:
        with zone_verdict:
            resultat_reel(h_complet, ref_visee, nums, drs)
    if not pret:
        with zone_verdict:
            st.info("Choisissez vos numéros et votre N°Dream : chaque carte ci-dessous décrira votre grille. "
                    "Les réglages de chaque carte sont facultatifs (tout est sur « Indifférent » au départ).")
        return
    if est_multiple:
        from itertools import combinations
        combis = [(list(x), d) for x in combinations(sorted(nums), 6) for d in drs]
        g = np.array([x for x, _ in combis])
        dr = np.array([d for _, d in combis])
        lot = controler_lot(h, c, R, g, dr, ref, tables(h))
        with zone_verdict:
            ok = grilles_valides(h, g, dr, rr, ref)
            U.afficher(f'<div class="verdict {"ok" if ok.all() else "ko"}"><h2>Grille multiple : '
                       f'{int(ok.sum())} grille(s) simple(s) valide(s) sur {len(combis)} (méthode de rareté)</h2>'
                       f'<p style="font-size:.9rem">{info_historique(h)} · référence {ref:%d/%m/%Y} · '
                       f'{euros(R.prix(len(nums), len(drs)))} par tirage</p></div>')
            if lot:
                tous = sum(1 for v in lot.values() if v[0] == v[1])
                st.markdown(f"**{tous} critère(s) réglé(s) sur {len(lot)} respecté(s) par toutes les grilles simples.**")
            U.afficher(U.carte("Grille multiple", boules(nums, dreams=drs)))
        theme_de = {l.critere: l.theme for l in controler_grille(h, c, R, combis[0][0], combis[0][1], ref, tables(h))}
        noms = {"Popularité": "Popularité estimée (sur 100)"}
        for cle in THEMES:
            with tableaux[cle]:
                lignes = [(nom, v) for nom, v in lot.items()
                          if THEME_FILTRE.get(nom, theme_de.get(noms.get(nom, nom), "passe")) == cle]
                if lignes:
                    st.dataframe(pd.DataFrame([{"": "✅" if a == b else ("❌" if a == 0 else "≈"), "Critère réglé": nom,
                                                "Grilles simples qui le respectent": f"{a} sur {b}"}
                                               for nom, (a, b) in lignes]), hide_index=True, width="stretch",
                                 column_config={"": st.column_config.TextColumn(width="small")})
                else:
                    st.caption("Aucun critère réglé dans ce bloc. Pour le détail critère par critère d'une grille "
                               "simple, désactivez « Grille multiple ».")
        with zone_suite:
            b = gains_historiques(h, nums, drs, R)
            afficher_bilan(b, h, "ed_agm")
            with st.expander(f"Les {len(combis)} grilles simples contenues"):
                st.dataframe(pd.DataFrame([{"Numéros": " ".join(map(str, x)), "N°Dream": d,
                                            "Rareté": "valide" if v else "rejetée"} for (x, d), v in zip(combis, ok)]),
                             hide_index=True, width="stretch", height=300)
            rappel_independance(h)
        return
    a = analyser_grille(h, nums, drs[0], R, ref, rr, tables(h))
    controle = controler_grille(h, c, R, nums, drs[0], ref, tables(h), hasard=_hasard_fiche(20000))
    with zone_verdict:
        bandeau_verdict(a, h, controle)
        note_moyenne(ref)
        U.afficher(U.carte("Grille analysée", boules(a.numeros, a.dream)))
    vrais_ref = zones(ref).par_libelle()
    zo = zones_opt(ref)
    for k, zd in zo.delais.items():
        vrais_ref[O.nom_critere_delai(k)] = MY.Zone(zd.moyenne, zd.bas, zd.haut, zd.nb)
    for k, zm in zo.mois.items():
        vrais_ref[O.nom_critere_mois(k)] = MY.Zone(zm.moyenne, zm.bas, zm.haut, zo.nb_tirages)

    def vrais(l):
        z = vrais_ref.get(l.critere)
        if z is None:
            return ""
        try:
            v = float(str(l.valeur).split()[0].replace(",", "."))
        except (ValueError, IndexError):
            return z.texte()
        if l.ok is None:
            return "pour information (critère sur Indifférent) · " + z.texte()
        return ("✅ dans la normale · " if z.contient(v) else "⚠️ hors normale · ") + z.texte()
    for cle in THEMES:
        with tableaux[cle]:
            lignes = [l for l in controle if l.theme == cle]
            st.dataframe(pd.DataFrame([{"": "✅" if l.ok else ("❌" if l.ok is False else "·"), "Critère": l.critere,
                                        "Votre grille": l.valeur, "Vrais tirages": vrais(l),
                                        "Repère (grilles au hasard)": l.repere,
                                        "Votre réglage": l.condition} for l in lignes]),
                         hide_index=True, width="stretch", height=min(36 * (len(lignes) + 1) + 4, 640),
                         column_config={"": st.column_config.TextColumn(width=30),
                                        "Critère": st.column_config.TextColumn(width=300),
                                        "Votre grille": st.column_config.TextColumn(width=110),
                                        "Vrais tirages": st.column_config.TextColumn(width=300),
                                        "Repère (grilles au hasard)": st.column_config.TextColumn(width=380),
                                        "Votre réglage": st.column_config.TextColumn(width=140)})
            if cle == "correl" and c.correl_sources is not None:
                afficher_correlation(C.detailler(nums, drs[0], c.correl_sources, c.correl), titre=False)
            if cle == "passe":
                st.caption("Le détail des tirages proches (3 bons éléments ou plus) est plus bas.")
    with zone_suite:
        st.caption(f"« Vrais tirages » : moyenne et zone où tombent 80 % des tirages publiés avant le "
                   f"{ref:%d/%m/%Y}, mesurés comme votre grille. "
                   "✅ respecté · ❌ non respecté · « · » critère sur Indifférent : la valeur et le repère sont "
                   "donnés pour information. « Rare » : moins de 5 % des grilles au hasard font aussi extrême ; "
                   "« peu fréquent » : moins de 20 %.")
        st.markdown("##### Réglages qui ne s'appliquent pas à une grille saisie")
        st.dataframe(pd.DataFrame([{"Réglage du générateur": n, "Pourquoi": p} for n, p in NON_APPLICABLES]),
                     hide_index=True, width="stretch")
        afficher_analyse(a, h, "ed_ag", entete=False)
        rappel_independance(h)


# nom du filtre (générateur) -> thème, pour la grille multiple
THEME_FILTRE = {"Popularité": "popularite", "Numéros de 1 à 31": "popularite", "Multiples de 5": "popularite",
                "Suite régulière": "popularite", "Pairs / impairs": "forme", "Numéros qui se suivent": "forme",
                "Numéros bas / hauts": "forme", "Dizaines couvertes": "forme", "Somme des numéros": "forme",
                "Numéros par dizaine": "forme", "Même dernier chiffre": "forme",
                "Écart plus petit / plus grand": "forme", "N°Dream imposé ou exclu": "forme",
                "Corrélation : numéros corrélés": "correl", "Corrélation : N°Dream corrélé": "correl",
                "Corrélation : éléments corrélés": "correl", "Numéros imposés": "numeros", "Numéros exclus": "numeros"}


def page_analyse_multiple(h, nums, drs, rr, ref):
    from itertools import combinations
    combis = [(list(c), d) for c in combinations(nums, 6) for d in drs]
    g = np.array([c for c, _ in combis])
    dr = np.array([d for _, d in combis])
    ok = grilles_valides(h, g, dr, rr, ref)
    U.afficher(f'<div class="verdict {"ok" if ok.all() else "ko"}"><h2>Grille multiple : '
               f'{int(ok.sum())} grille(s) simple(s) valide(s) sur {len(combis)}</h2>'
               f'<p style="font-size:.9rem">{info_historique(h)} · référence {ref:%d/%m/%Y} · T4 = {rr.seuils.t4} '
               f'jours · T5 = {rr.seuils.t5} jours · {euros(R.prix(len(nums), len(drs)))} par tirage</p></div>')
    st.caption("Pour une grille multiple, seules les règles de rareté sont appliquées à chaque grille simple : "
               + " ; ".join(rr.resume()))
    U.afficher(U.carte("Grille multiple", boules(nums, dreams=drs)))
    b = gains_historiques(h, nums, drs, R)
    afficher_bilan(b, h, "ed_agm")
    with st.expander(f"Les {len(combis)} grilles simples contenues"):
        st.dataframe(pd.DataFrame([{"Numéros": " ".join(map(str, c)), "N°Dream": d,
                                    "Verdict": "valide" if v else "rejetée"} for (c, d), v in zip(combis, ok)]),
                     hide_index=True, width="stretch", height=300)
        st.caption("Pour le détail d'une grille simple, désactivez « Grille multiple » et saisissez-la.")


def page_retro(h):
    U.bandeau("Rétro-test d'un tirage passé", "Il n'y a qu'une combinaison gagnante par tirage. Pour chacune, la "
                                              "méthode est appliquée avec les seuils recalculés à sa date et "
                                              "uniquement les tirages qui la précèdent.")
    c1, c2 = st.columns([1, 2])
    choix = c1.radio("Tester", ["Un mois entier", "Un tirage", "Une période"], key="ed_rt_mode")
    dernier = h.dates[-1]
    if choix == "Un tirage":
        d = c2.selectbox("Tirage", list(reversed(h.dates)), format_func=lambda x: date_longue(x).capitalize(),
                         key="ed_rt_tirage")
        debut = fin = d
    elif choix == "Un mois entier":
        mois = sorted({(d.year, d.month) for d in h.dates}, reverse=True)
        y, m = c2.selectbox("Mois", mois, format_func=lambda x: f"{MOIS[x[1] - 1]} {x[0]}", key="ed_rt_mois")
        debut = date(y, m, 1)
        fin = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    else:
        a, b = c2.columns(2)
        debut = a.date_input("Du", dernier - timedelta(days=60), h.dates[0], dernier, format="DD/MM/YYYY",
                             key="ed_rt_du")
        fin = b.date_input("Au", dernier, h.dates[0], dernier, format="DD/MM/YYYY", key="ed_rt_au")
    st.button("Remettre ma méthode", key="ed_rt_reset", on_click=reinitialiser_methode,
              help="Revient à ma méthode (7, 6 et 5 éléments rejetés ; 4, 3, 2, 1 et 0 éléments comparés à la "
                   "moyenne des vrais tirages).")
    rr, _, options = bloc_rarete(h, "ed_m", methode_par_defaut="moyenne", avec_reference=False)
    lignes = retro_test(h, R, debut, fin, options)
    if not lignes:
        st.info("Aucun tirage sur cette période.")
        return
    ok = sum(1 for l in lignes if l.valide)
    st.caption("Règles appliquées : " + " ; ".join(ReglesRarete(lignes[-1].seuils, options["cases"],
                                                                 tuple(options["niveaux"])).resume())
               + (" (T4 et T5 recalculés à la date de chaque tirage)" if not options["seuils"]["manuel"] else ""))
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Tirages réels valides", f"{ok} / {len(lignes)}", pct(ok / len(lignes))))
    er = E.etude_rarete(h, R, debut, fin, options, 20000)
    comp = er.comparaison()
    with c2:
        U.afficher(chiffre("Grilles au hasard valides", pct(comp["part_hasard"]),
                           "mêmes dates, mêmes règles (20 000 grilles)"))
    with c3:
        U.afficher(chiffre("Conclusion", "hasard" if comp["p_valeur"] >= 0.05 else "écart à surveiller",
                           comp["conclusion"]))
    for l in reversed(lignes):
        if l.valide:
            score = "valide"
        else:
            score = "rejeté"
        extra = (f"{l.nb_avant} tirages avant · T4 {l.seuils.t4} j · T5 {l.seuils.t5} j · maximum "
                 f"{l.max_communs} bons éléments · {l.nb_3} tirage(s) à 3 bons éléments")
        if l.bloquants:
            extra += "<br>Bloquants : " + " ; ".join(f"{d:%d/%m/%Y} ({k} éléments, {a} jours)"
                                                       for d, k, a in l.bloquants)
        U.afficher(ligne_tirage(l.date_tirage, l.numeros, l.dream, score=score, extra=extra))
    telechargements(X.feuilles_retro(lignes), f"retro_test_{debut:%Y%m%d}_{fin:%Y%m%d}", "ed_rt")
    with st.expander("🔗  Corrélation de ces tirages avec leurs tirages précédents"):
        st.dataframe(pd.DataFrame([{
            "Date": l.date_tirage.strftime("%d/%m/%Y"),
            "Tirage": " ".join(map(str, l.numeros)) + f" + {l.dream}",
            "Éléments corrélés": (d := C.detailler(l.numeros, l.dream, C.sources_pour(h, autres(), l.date_tirage))).total,
            "Détail": d.texte().rsplit(" — ", 1)[0]} for l in reversed(lignes)]), hide_index=True, width="stretch")
    with st.expander("📈  Étude de la corrélation sur tout l'historique (la même que dans Étude des comportements)"):
        page_correlation(h, cle="ed_rt")
    rappel_independance(h)


def page_etude(h):
    U.bandeau("Étude des comportements", "Chaque régularité est comparée à un grand échantillon de grilles tirées "
                                         "au hasard : l'écart est-il réel ou dû à la chance ?")
    c1, c2, c3 = st.columns([2, 2, 1])
    n = int(c1.number_input("Grilles au hasard pour la comparaison (20 000)", 1000, 200000,
                            int(R.brut["etude"]["grilles_hasard"]), 1000, key="ed_et_n"))
    graine = int(c2.number_input("Graine aléatoire (12345)", 0, 10 ** 9, 12345, key="ed_et_graine",
                                 help="Numéro de départ du hasard qui fabrique les grilles de comparaison. La même "
                                      "graine redonne exactement les mêmes résultats ; en changer permet de vérifier "
                                      "qu'une conclusion ne dépend pas d'un tirage au sort particulier."))
    if c3.button("Réinitialiser", key="ed_et_reset", width="stretch"):
        reinitialiser_methode()
        for k in ("ed_et_n", "ed_et_graine"):
            st.session_state.pop(k, None)
        st.rerun()
    st.caption(info_historique(h))
    t1, t6, t2, t3, t4, t5, t7 = st.tabs(["Filtre de rareté", "Corrélation avec les tirages précédents",
                                          "Structure des tirages", "N°Dream", "Popularité",
                                          "Calibrage des seuils T4 / T5", "Grilles rares contre hasard"])
    with t7:
        h0 = hist()
        B.page_rares(f"{len(h0)}-{h0.dates[-1] if len(h0) else ''}", lambda: E.jeu_rares(hist(), R), "ed", graine)
    with t5:
        page_calibrage(h, graine)
    with t6:
        page_correlation(h, graine)
    with t1:
        _, _, options = bloc_rarete(h, "ed_m", methode_par_defaut="moyenne", avec_reference=False)
        with st.spinner("Calcul sur tous les tirages..."):
            er = E.etude_rarete(h, R, None, None, options, n, graine)
        comp = er.comparaison()
        c1, c2 = st.columns(2)
        with c1:
            U.afficher(chiffre("Tirages réels qui passent le filtre", pct(comp["part_reels"]),
                               f"{comp['valides_reels']} sur {comp['nb_reels']} (seuils recalculés à chaque date)"))
        with c2:
            U.afficher(chiffre("Grilles au hasard qui le passent", pct(comp["part_hasard"]),
                               f"{entier(comp['nb_hasard'])} grilles placées aux mêmes dates"))
        (st.success if comp["p_valeur"] >= 0.05 else st.warning)(
            f"Conclusion : {comp['conclusion']} (p-valeur {comp['p_valeur']:.3f}).")
        st.markdown("##### Maximum de bons éléments avec les tirages précédents")
        st.dataframe(pd.DataFrame([{"Maximum": r["max"], "Tirages réels": r["reels"],
                                    "Part réels": pct(r["part_reels"]), "Part hasard": pct(r["part_hasard"])}
                                   for r in er.repartition()]), hide_index=True, width="stretch")
        st.caption("Lecture : si les deux colonnes se ressemblent, les tirages réels se comportent comme des grilles "
                   "au hasard face au filtre. Le filtre ne permet donc pas de deviner le prochain tirage.")
    with t2:
        lignes = E.comparer_structure(h, n, graine)
        st.dataframe(pd.DataFrame([{
            "Caractéristique": E.NOMS_STRUCTURE[l["caracteristique"]],
            "Moyenne observée": round(l["moyenne_observee"], 2), "Moyenne au hasard": round(l["moyenne_hasard"], 2),
            "Plage normale (95 %)": f"{l['plage_hasard_95'][0]:.2f} – {l['plage_hasard_95'][1]:.2f}",
            "Conclusion": l["conclusion"]} for l in lignes]), hide_index=True, width="stretch")
        choix = st.selectbox("Répartition", [l["caracteristique"] for l in lignes], format_func=E.NOMS_STRUCTURE.get,
                             key="ed_et_rep")
        rep = next(l for l in lignes if l["caracteristique"] == choix)["repartition"]
        st.bar_chart(pd.DataFrame({"Valeur": [r["valeur"] for r in rep], "Tirages réels": [r["observe"] for r in rep],
                                   "Hasard": [r["hasard"] for r in rep]}).set_index("Valeur"),
                     color=[U.BLEU, U.ORANGE], stack=False)
        st.caption("Sur beaucoup de caractéristiques testées, il est normal qu'une sur vingt sorte de la plage "
                   "normale par pure chance.")
    with t3:
        d = E.comparer_dreams(h)
        st.dataframe(pd.DataFrame([{"N°Dream": k, "Tirages": v, "Attendu au hasard": round(d["attendu"], 1)}
                                   for k, v in d["observe"].items()]), hide_index=True, width="stretch")
        (st.success if d["p_valeur"] >= 0.05 else st.warning)(f"Conclusion : {d['conclusion']} "
                                                              f"(p-valeur {d['p_valeur']:.3f}).")
    with t4:
        p = E.popularite_vs_hasard(h, n, graine)
        st.markdown("L'indice de popularité estime à quel point une combinaison ressemble à ce que beaucoup de "
                    "joueurs cochent : dates de naissance (1 à 31), suites, motifs réguliers. **C'est une estimation** : "
                    "la FDJ ne publie pas les combinaisons jouées.")
        c1, c2 = st.columns(2)
        with c1:
            U.afficher(chiffre("Indice moyen des tirages réels", f"{p['moyenne_reels']:.1f} / 100"))
        with c2:
            U.afficher(chiffre("Indice moyen au hasard", f"{p['moyenne_hasard']:.1f} / 100"))
        st.dataframe(pd.DataFrame([{"Popularité": c["classe"], "Tirages réels": pct(c["reels"]),
                                    "Grilles au hasard": pct(c["hasard"])} for c in p["classes"]]),
                     hide_index=True, width="stretch")
        if p["lien_gagnants"]:
            st.markdown("##### Lien avec les gagnants réels")
            st.dataframe(pd.DataFrame([{"Popularité du tirage": l["classe"], "Tirages": l["tirages"],
                                        "Gagnants à 4 numéros pour 1 000 gagnants à 2": round(l["gagnants_4_pour_1000_a_2"], 2)}
                                       for l in p["lien_gagnants"]]), hide_index=True, width="stretch")
            st.caption("Si les tirages « populaires » ont plus de gagnants, leurs gains sont plus partagés. Une "
                       "combinaison populaire a les mêmes chances de sortir.")


@st.cache_data(show_spinner=False)
def _etude_correl(cle: str, sources: tuple, tol: int, nb: int, graine: int):
    return C.etude(hist(), autres(), C.ReglesCorrel(sources, tol, True), nb, graine, R.numeros_total, R.dreams_total)


def page_correlation(h, graine: int = 12345, cle: str = "ed_et"):
    """Test de mesure : les vrais tirages sont-ils plus corrélés avec les tirages précédents que le hasard ?"""
    st.markdown("Pour chaque tirage EuroDreams depuis le 9 novembre 2023, on compte ses éléments corrélés avec les "
                "**tirages précédents** des trois jeux (dernier EuroDreams, dernier EuroMillions et dernier Loto "
                "publiés avant son jour, jamais ceux du même jour). On fait le même compte pour des grilles tirées au "
                "hasard, placées aux mêmes dates.")
    c1, c2, c3 = st.columns([3, 1, 1])
    choisies = c1.multiselect("Sources", list(C.SOURCES), list(C.SOURCES), format_func=NOMS_SOURCES_COURTS.get,
                              key=f"{cle}_cor_src")
    sources = tuple(k for k in C.SOURCES if k in choisies)
    tol = c2.selectbox("Tolérance", [0, 1, 2], index=1, key=f"{cle}_cor_tol", format_func=lambda t: f"±{t}")
    nb = int(c3.selectbox("Grilles au hasard", [20000, 100000, 500000], key=f"{cle}_cor_nb",
                          format_func=entier))
    if not sources:
        st.info("Choisissez au moins une source.")
        return
    with st.spinner("Comparaison sur tout l'historique..."):
        e = _etude_correl(f"{len(h)}-{h.dates[-1]}-{autres().info()}", sources, int(tol), nb, int(graine))
    if not e.nb_reels:
        st.warning("Historiques Loto ou EuroMillions absents : mettez-les à jour depuis l'accueil EuroDreams.")
        return
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Vrais tirages : moyenne", f"{e.reels.mean():.2f} / 7".replace(".", ","),
                           f"{e.nb_reels} tirages, du {e.premiere_date:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y}"))
    with c2:
        U.afficher(chiffre("Grilles au hasard : moyenne", f"{e.hasard.mean():.2f} / 7".replace(".", ","),
                           f"{entier(len(e.hasard))} grilles aux mêmes dates"))
    with c3:
        U.afficher(chiffre("Numéros couverts par les sources", pct(e.couverture_moy, 0),
                           "part moyenne des numéros 1 à 40 corrélés d'office"))
    (st.success if e.p_valeur >= 0.05 else st.warning)(f"Verdict : {e.conclusion} (p-valeur {e.p_valeur:.3f}).")
    rep = e.repartition()
    st.markdown("##### Répartition du nombre d'éléments corrélés (sur 7)")
    st.bar_chart(pd.DataFrame({"Éléments corrélés": [r["total"] for r in rep],
                               "Vrais tirages": [100 * r["part_reels"] for r in rep],
                               "Grilles au hasard": [100 * r["part_hasard"] for r in rep]}).set_index("Éléments corrélés"),
                 color=[U.BLEU, U.ORANGE], stack=False, y_label="% des tirages ou des grilles")
    st.dataframe(pd.DataFrame([{"Éléments corrélés": r["total"], "Vrais tirages": r["reels"],
                                "Part vrais tirages": pct(r["part_reels"]), "Part hasard": pct(r["part_hasard"])}
                               for r in rep]), hide_index=True, width="stretch")
    st.markdown("##### Petits gains selon le nombre d'éléments corrélés")
    st.caption("Chaque grille au hasard est vérifiée contre le vrai tirage de sa date. Si le filtre aidait à gagner "
               "au moins un petit lot, les grilles très corrélées gagneraient plus souvent que les autres.")
    gs = e.gains_selon_total()
    st.dataframe(pd.DataFrame([{"Éléments corrélés": g["total"], "Grilles": entier(g["grilles"]),
                                "Au moins 2 bons numéros (rang 6 ou mieux)": pct(g["gain_2"]),
                                "Au moins 3 bons numéros (rang 5 ou mieux)": pct(g["gain_3"])} for g in gs]),
                 hide_index=True, width="stretch")
    st.caption(f"Toutes grilles confondues : {pct(e.taux_gain_global)} gagnent au moins le rang 6 (en théorie "
               f"{pct(1 / R.brut['probabilites_rangs'][6] + 1 / R.brut['probabilites_rangs'][5] + 1 / R.brut['probabilites_rangs'][4] + 1 / R.brut['probabilites_rangs'][3])}). "
               "Les lignes avec peu de grilles varient beaucoup par simple chance : regardez surtout les grandes.")


@st.cache_data(show_spinner=False)
def _calibrage(cle: str, par_tirage: int, graine: int):
    return E.calibrage(hist(), R, par_tirage=par_tirage, graine=graine)


def page_calibrage(h, graine: int):
    st.markdown("Pour chaque réglage de T4 et T5, on regarde combien de **vrais tirages** auraient passé la méthode "
                "(avec seulement les tirages qui les précèdent), et combien de **grilles au hasard** placées aux "
                "mêmes dates. Si la méthode « colle » à la façon dont sortent les tirages, la première part doit "
                "être nettement plus haute que la seconde. Les règles 6 et 7 éléments restent appliquées.")
    par = int(st.select_slider("Grilles au hasard par tirage", [500, 1000, 2000, 5000], 2000, key="ed_cal_n"))
    with st.spinner("Calcul sur tout l'historique (quelques secondes)..."):
        res = _calibrage(f"{len(h)}-{h.dates[-1]}", par, graine)
    if not res:
        st.info("Pas assez de tirages.")
        return
    st.caption(f"{res[0]['nb_reels']} tirages étudiés, du {res[0]['debut']:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y} "
               "(les 40 premiers sont ignorés : trop peu d'historique avant eux).")
    s = R.seuils(prochain_tirage())
    meilleur = max(res, key=lambda r: r["ecart"])
    significatifs = [r for r in res if r["ecart"] > 0 and r["p_valeur"] < 0.05 / len(res)]
    c1, c2 = st.columns(2)
    with c1:
        U.afficher(chiffre("Meilleur réglage trouvé", f"T4 = {meilleur['t4']} · T5 = {meilleur['t5']}",
                           f"vrais tirages {pct(meilleur['part_reels'])} contre hasard {pct(meilleur['part_hasard'])}"))
    with c2:
        U.afficher(chiffre("Votre réglage actuel", f"T4 = {s.t4} · T5 = {s.t5}", "recalculé à chaque date"))
    if significatifs:
        st.warning("Au moins un réglage fait passer les vrais tirages nettement plus souvent que le hasard, même en "
                   "tenant compte du nombre de réglages essayés. À confirmer sur les prochains tirages.")
    else:
        st.success("Aucun réglage ne fait passer les vrais tirages plus souvent que le hasard au-delà de ce que la "
                   "chance explique (en tenant compte des " + str(len(res)) + " réglages essayés). Les tirages se "
                   "comportent comme du hasard : la méthode reste un critère de goût, sans effet sur vos chances.")
    df = pd.DataFrame([{"T4 (jours)": r["t4"], "T5 (jours)": r["t5"], "Vrais tirages qui passent": pct(r["part_reels"]),
                        "Grilles au hasard qui passent": pct(r["part_hasard"]),
                        "Écart (points)": round(100 * r["ecart"], 1), "p-valeur": round(r["p_valeur"], 3)}
                       for r in res])
    t5_choisi = st.selectbox("T5 pour le graphique", sorted({r["t5"] for r in res}), index=3, key="ed_cal_t5")
    graph = pd.DataFrame([{"T4 (jours)": r["t4"], "Vrais tirages": 100 * r["part_reels"],
                           "Grilles au hasard": 100 * r["part_hasard"]} for r in res if r["t5"] == t5_choisi])
    st.line_chart(graph, x="T4 (jours)", y=["Vrais tirages", "Grilles au hasard"], color=["#6a1b9a", "#ff9ad5"],
                  y_label="% qui passent")
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Lecture : plus T4 et T5 sont grands, plus la méthode élimine de grilles. Un écart positif veut dire "
               "que les vrais tirages passent plus souvent que le hasard. Avec beaucoup de réglages essayés, un ou "
               "deux écarts avec une p-valeur sous 0,05 arrivent par simple chance.")


def plage(col, titre: str, cle: str, mini: int, maxi: int, defaut: tuple[int, int], aide: str = ""):
    """Filtre « Indifférent » ou une plage de valeurs : renvoie None ou (min, max)."""
    m = col.selectbox(titre, [INDIF, "Choisir"], key=f"ed_c_{cle}_m", help=aide or None)
    if m == INDIF:
        return None
    st.session_state.setdefault(f"ed_c_{cle}", tuple(defaut))
    return col.slider(f"{titre} (de... à...)", mini, maxi, key=f"ed_c_{cle}", label_visibility="collapsed")


def choix_nombre(col, titre: str, cle: str, maxi: int, defaut: int, aide: str = ""):
    """Indifférent / Exactement / Au moins / Au plus / Entre : renvoie None ou (min, max)."""
    m = col.selectbox(titre, [INDIF, "Exactement", "Au moins", "Au plus", "Entre"], key=f"ed_c_{cle}_m",
                      help=aide or None)
    if m == INDIF:
        return None
    if m == "Entre":
        a, b = col.columns(2)
        st.session_state.setdefault(f"ed_c_{cle}_de", max(defaut - 1, 0))
        st.session_state.setdefault(f"ed_c_{cle}_a", min(defaut + 1, maxi))
        v1 = int(a.number_input(f"De ({titre})", 0, maxi, key=f"ed_c_{cle}_de",
                                label_visibility="collapsed", help="Minimum (compris)"))
        v2 = int(b.number_input(f"À ({titre})", 0, maxi, key=f"ed_c_{cle}_a",
                                label_visibility="collapsed", help="Maximum (compris)"))
        return (min(v1, v2), max(v1, v2))
    st.session_state.setdefault(f"ed_c_{cle}_v", defaut)
    v = int(col.number_input(f"Valeur ({titre})", 0, maxi, key=f"ed_c_{cle}_v", label_visibility="collapsed"))
    return {"Exactement": (v, v), "Au moins": (v, None), "Au plus": (None, v)}[m]


NOMS_SOURCES_COURTS = {"ed": "EuroDreams précédent", "em": "EuroMillions (numéros)", "et": "Étoiles EuroMillions",
                       "lp": "Loto principal", "ls": "Loto second tirage", "ch": "Numéro Chance"}


def _carte(cle: str, cibles: dict | None):
    """Carte du formulaire : sa propre carte (générateur) ou une zone fournie (résultat d'Analyser une grille)."""
    return cibles[cle] if cibles else st.container(key=f"carte_ed_{cle}")


def _titre(txt: str, cibles: dict | None):
    if not cibles:
        st.markdown(f"#### {txt}")


def bloc_correlation(h, ref: date, cibles: dict | None = None):
    """Filtre « corrélation avec les tirages précédents » : renvoie (règles, sources, nums, dream, total)."""
    with _carte("correl", cibles):
        _titre("2 bis. Corrélation avec les tirages précédents (EuroDreams, EuroMillions, Loto)", cibles)
        st.caption("Un élément de la grille est « corrélé » s'il est égal à un numéro du dernier tirage publié "
                   "avant le tirage visé, ou à ce numéro ± la tolérance. On ne prend jamais un tirage du même jour : "
                   "on ne peut pas le connaître au moment de jouer. Les numéros (1 à 40) sont comparés aux numéros "
                   "des sources, le N°Dream aux N°Dream, étoiles et numéro Chance.")
        s = C.sources_pour(h, autres(), ref)
        st.markdown(f"**Tirages précédents utilisés pour le tirage du {ref:%d/%m/%Y}**  \n"
                    + "  \n".join(s.lignes() or ["aucun tirage disponible"]))
        cols = st.columns(6)
        sources = tuple(k for col, k in zip(cols, C.SOURCES)
                        if col.checkbox(NOMS_SOURCES_COURTS[k], True, key=f"ed_c_cor_src_{k}", help=C.SOURCES[k]))
        c1, c2 = st.columns(2)
        tol = c1.selectbox("Tolérance", [0, 1, 2], index=1, key="ed_c_cor_tol",
                           format_func=lambda t: "même numéro seulement (±0)" if t == 0 else f"même numéro ou ±{t}",
                           help="Avec ±1, le 27 est corrélé à un 26, un 27 ou un 28 des tirages précédents.")
        prio = c2.selectbox("Priorité du Loto", ["oui", "non"], key="ed_c_cor_prio",
                            format_func={"oui": "Appliquée (défaut) : le second tirage seulement si rien au principal",
                                         "non": "Non appliquée : les deux tirages du Loto sont listés"}.get,
                            help="Cela change seulement le détail affiché : un numéro proche du second tirage est "
                                 "corrélé dans les deux cas.")
        c1, c2, c3 = st.columns(3)
        nums = choix_nombre(c1, "Numéros corrélés (sur 6)", "cor_nums", 6, 4)
        dream = c2.selectbox("N°Dream corrélé", ["indifferent", "oui", "non"], key="ed_c_cor_dream",
                             format_func={"indifferent": INDIF, "oui": "Oui", "non": "Non"}.get)
        total = choix_nombre(c3, "Éléments corrélés au total (sur 7)", "cor_total", 7, 5)
        st.caption("⚠️ Étude sur tout l'historique (rubrique Étude des comportements, onglet Corrélation) : les vrais "
                   "tirages ne sont pas plus corrélés que des grilles au hasard, et le taux de petits gains est le même "
                   "quel que soit le nombre d'éléments corrélés. Ce filtre ne change pas les chances de gagner.")
    return C.ReglesCorrel(sources, int(tol), prio == "oui"), s, nums, dream, total


AIDE_MOYENNE = ("Chaque critère est réglé sur la zone où tombent 80 % des vrais tirages publiés avant le tirage "
                "visé (depuis le 06/11/2023). La méthode de rareté et la popularité restent sur Indifférent ; vous "
                "pouvez ensuite tout modifier. Option (case sous le bouton) : les délais de retour des groupes de 4, "
                "3 et 2 numéros autour de la moyenne.")


def moyenne_avec_delais() -> bool:
    return bool(st.session_state.get("ed_moy_delais", True))


def choix_delais_moyenne(cle: str, T: date | None = None):
    """Case « délais de retour autour de la moyenne » sous le bouton Moyenne des tirages (gardée d'une rubrique à
    l'autre). Si Moyenne des tirages est en service, elle est réappliquée tout de suite."""
    ss = st.session_state
    w = f"{cle}_moydel"
    ss[w] = moyenne_avec_delais()

    def change():
        ss["ed_moy_delais"] = bool(ss[w])
        if T is not None and ss.get("ed_c_moy_T") is not None and ss.get("ed_c_opt_T") is None:
            poser_moyenne(T)
    st.checkbox("Avec les délais de retour (groupes de 4, 3 et 2) autour de la moyenne", key=w, on_change=change,
                help="Coché (par défaut) : Moyenne des tirages règle aussi le délai moyen de retour des groupes de 4, "
                     "3 et 2 numéros sur la zone de 80 % des vrais tirages. Décoché : Moyenne des tirages reste comme "
                     "avant, sans ces délais.")


def vider_criteres():
    """Tous les critères sur « Indifférent » (les réglages de génération ne bougent pas)."""
    for k in list(st.session_state):
        if str(k).startswith(("ed_c_", "sel_ed_c_", "dr_c_")):
            del st.session_state[k]
    U.vider("ed_c_imposes")
    U.vider("ed_c_exclus")


def poser_moyenne(T: date):
    """Tout sur Indifférent, puis chaque critère sur la zone habituelle des vrais tirages d'avant T."""
    vider_criteres()
    ss = st.session_state
    zt = zones(T)
    for k, cr in MY.CRITERES.items():
        z = zt.zones.get(k)
        if z is None:
            continue
        mini, maxi = cr.bornes
        a, b = max(mini, min(maxi, z.bas)), max(mini, min(maxi, z.haut))
        if cr.sorte == "plage":
            ss[f"ed_c_{cr.mode or cr.cle + '_m'}"], ss[f"ed_c_{cr.cle}"] = cr.choisir, (a, b)
        elif cr.sorte == "nombre":
            ss[f"ed_c_{cr.cle}_m"], ss[f"ed_c_{cr.cle}_de"], ss[f"ed_c_{cr.cle}_a"] = "Entre", a, b
        else:
            ss[f"ed_c_mode_{cr.cle}"], ss[f"ed_c_nmin_{cr.cle}"], ss[f"ed_c_nmax_{cr.cle}"] = "Entre", a, b
    poser_reglages_optimum(O.regles_moyenne(zones_opt(T), moyenne_avec_delais()), T)
    ss["ed_c_moy_T"] = T


def poser_reglages_optimum(ro: O.ReglesOptimum, T: date):
    """Recopie des règles « optimum » dans les réglages à l'écran (délais de retour, limites par mois)."""
    ss = st.session_state
    zo = zones_opt(T)
    for k in O.TAILLES:
        choix, iv = ro.delais.get(k, ("indifferent", None))
        ss[f"ed_c_opt_d{k}"] = choix
        zd = zo.delais.get(k)
        if zd is not None:
            de, a = iv or (zd.bas, zd.haut)
            ss[f"ed_c_opt_d{k}_de"], ss[f"ed_c_opt_d{k}_a"], ss[f"ed_c_opt_d{k}_T"] = int(de), int(a), T
    for k in O.LIMITES_MOIS:
        v = ro.mois.get(k)
        ss[f"ed_c_opt_m{k}"] = INDIF if v is None else "Au plus"
        if v is not None:
            ss[f"ed_c_opt_m{k}_v"] = int(v)


BASES_OPTIMUM = {"moyenne": "Moyenne des tirages", "indifferent": "Indifférent (feuille vierge)"}


def base_optimum() -> str:
    return st.session_state.get("ed_opt_base", "moyenne")


FORMES_OPT = (K.SUITE4, K.DIZ45, K.FIN45, K.FIN3, K.DIZ3)


def poser_motifs_optimum():
    """Formes éliminées d'office par la Méthode optimum ; les autres lignes restent sur Indifférent."""
    for m in K.elimines_optimum(True):
        st.session_state[f"ed_c_mot_{m}"] = "eliminer"


def poser_optimum(T: date, base: str | None = None):
    """Bouton « Méthode optimum ». Base « Moyenne des tirages » (par défaut) : tous les critères de la moyenne des
    tirages, puis les critères optimum. Base « Indifférent » : feuille vierge, puis seulement les critères optimum.
    Critères optimum : rejet à 7, 6 et 5 éléments, tranche la plus chargée pour les délais de retour des groupes de
    4, 3 et 2 numéros, limites par mois (au plus 2 tirages à 3 numéros, 5 à 2 numéros)."""
    base = base or base_optimum()
    if base == "indifferent":
        vider_criteres()
    else:
        poser_moyenne(T)
    appliquer_methode("ed_c", "moyenne")
    st.session_state["ed_c_niv"] = False
    poser_reglages_optimum(O.regles_optimum(zones_opt(T)), T)
    poser_motifs_optimum()
    st.session_state["ed_c_opt_T"] = T
    st.session_state["ed_c_opt_base"] = base


def nom_optimum(base: str | None = None) -> str:
    base = base or st.session_state.get("ed_c_opt_base") or base_optimum()
    return "Méthode optimum, base " + ("Indifférent" if base == "indifferent" else "Moyenne des tirages")


def choix_base_optimum(cle: str, T: date | None = None):
    """Choix de la base de la Méthode optimum (gardé d'une rubrique à l'autre). Si la Méthode optimum est en
    service, elle est réappliquée tout de suite avec la nouvelle base."""
    ss = st.session_state
    w = f"{cle}_optbase"
    ss[w] = base_optimum()

    def change():
        ss["ed_opt_base"] = ss[w]
        if T is not None and ss.get("ed_c_opt_T") is not None:
            poser_optimum(T, ss[w])
    st.radio("Base de la Méthode optimum", list(BASES_OPTIMUM), key=w, format_func=BASES_OPTIMUM.get,
             on_change=change,
             help="Moyenne des tirages (par défaut) : la Méthode optimum part de tous les critères réglés sur la "
                  "moyenne des vrais tirages, puis ajoute ses propres critères. Indifférent : elle part d'une feuille "
                  "vierge (tout sur Indifférent) et n'ajoute que ses propres critères : rejet à 7, 6 et 5 éléments, "
                  "délais de retour des groupes de 4, 3 et 2 numéros sur leur tranche la plus chargée, limites par "
                  "mois. Il reste alors bien plus de combinaisons.")


AIDE_MA_METHODE = ("Ma méthode : 7, 6 et 5 éléments communs avec un tirage passé rejetés, 4, 3, 2, 1 et 0 comparés à "
                   "la moyenne des vrais tirages. Les autres critères repassent sur « Indifférent ».")
AIDE_OPTIMUM = ("Méthode optimum : le rejet direct à 7, 6 et 5 éléments communs, les délais de retour des groupes de "
                "4, 3 et 2 numéros (par défaut sur leur tranche la plus chargée ; tu peux choisir un autre réglage pour "
                "chaque groupe dans « 2. Passé de la grille »), et les limites par mois (au plus 2 tirages à 3 "
                "numéros communs, au plus 5 à 2 numéros). Choisis sa base juste en dessous du bouton : « Moyenne des "
                "tirages » (par défaut, tous les autres critères sur la moyenne des vrais tirages) ou « Indifférent » "
                "(feuille vierge, seulement les critères optimum). Tout reste modifiable."
                " Elle élimine aussi d'office les grilles avec 4 numéros ou plus qui se suivent, 4 ou 5 numéros dans une même dizaine, et 4 ou 5 numéros avec la même finale ; « 3 dans une même dizaine » et « 3 avec la même finale » restent au choix (Indifférent par défaut).")
AIDE_INDIF = "Remet tous les critères sur « Indifférent » (ils sont partagés entre Analyser une grille et le générateur)."


def poser_ma_methode():
    """Bouton « Ma méthode » : critères sur Indifférent, puis la méthode de rareté « Ma méthode »."""
    vider_criteres()
    appliquer_methode("ed_c", "moyenne")


def reglage_actif(p: str = "ed_c") -> tuple[bool, bool, bool]:
    """(Ma méthode, Moyenne des tirages, Tout sur Indifférent) : quel bouton est en service."""
    ss = st.session_state
    meth = bool(ss.get(f"{p}_niv")) and resume_actif(p)
    moy = ss.get(f"{p}_moy_T") is not None and ss.get(f"{p}_opt_T") is None
    return meth, moy, not resume_actif(p) and ss.get(f"{p}_moy_T") is None


def optimum_actif(p: str = "ed_c") -> bool:
    return st.session_state.get(f"{p}_opt_T") is not None


def boutons_reglages(cols, T: date, cle: str):
    """Les 3 boutons des réglages ; celui (ou ceux) en service est en couleur."""
    meth, moy, indif = reglage_actif()
    cols[0].button("Ma méthode", key=f"{cle}_meth", width="stretch", on_click=poser_ma_methode,
                   type="primary" if meth else "secondary", help=AIDE_MA_METHODE)
    cols[1].button("Moyenne des tirages", key=f"{cle}_moy", width="stretch", on_click=poser_moyenne, args=(T,),
                   type="primary" if moy else "secondary", help=AIDE_MOYENNE)
    with cols[1]:
        choix_delais_moyenne(cle, T)
    opt = optimum_actif()
    cols[2].button("Méthode optimum", key=f"{cle}_opt", width="stretch", on_click=poser_optimum, args=(T,),
                   type="primary" if opt else "secondary", help=AIDE_OPTIMUM)
    with cols[2]:
        choix_base_optimum(cle, T)
    cols[3].button("Tout sur Indifférent", key=f"{cle}_indif", width="stretch", on_click=vider_criteres,
                   type="primary" if indif else "secondary", help=AIDE_INDIF)
    if meth:
        ss = st.session_state
        ss[f"{cle}_cinq"] = all(ss.get(f"ed_c_case_{k}_{int(s)}", "indifferent") == "indifferent" for k, s in NIVEAUX[5])

        def cinq():
            ss["ed_c_niv5"] = bool(ss[f"{cle}_cinq"])
            _cinq_moyenne("ed_c")
        st.checkbox("Ma méthode : comparer aussi 5 éléments à la moyenne (au lieu de le rejeter d'office)",
                    key=f"{cle}_cinq", on_change=cinq,
                    help="Décoché : 7, 6 et 5 éléments communs rejettent la grille. Coché : seuls 7 et 6 la "
                         "rejettent ; 5 éléments est comparé à la normale des vrais tirages, comme 4, 3, 2, 1 et 0.")
    actifs = [n for n, a in (("Ma méthode", meth), ("Moyenne des tirages", moy), (nom_optimum() if opt else "", opt),
                             ("Tout sur Indifférent", indif)) if a] or ["une méthode avancée (voir « Méthode de rareté » plus bas)"]
    st.caption("En service : **" + " + ".join(actifs) + "** (le bouton en couleur). Tu peux ensuite ajuster chaque "
               "critère.")


def note_moyenne(T: date):
    """Rappel sous les boutons quand « Moyenne des tirages » a été appliqué."""
    t0 = st.session_state.get("ed_c_moy_T")
    if t0 is None:
        return
    t1 = st.session_state.get("ed_c_opt_T")
    if t1 is not None:
        if t1 == T:
            st.caption(f"« {nom_optimum()} » appliquée pour le tirage du {T:%d/%m/%Y}. " + AIDE_OPTIMUM)
        else:
            st.warning(f"« Méthode optimum » a été calculée pour le tirage du {t1:%d/%m/%Y}, et la date visée est "
                       f"maintenant le {T:%d/%m/%Y}. Clique de nouveau sur « Méthode optimum » pour recalculer.")
        return
    if t0 == T:
        st.caption(f"« Moyenne des tirages » appliquée pour le tirage du {T:%d/%m/%Y} : calculée sur "
                   f"{entier(zones(T).nb_tirages)} tirages. " + AIDE_MOYENNE)
    else:
        st.warning(f"« Moyenne des tirages » a été calculée pour le tirage du {t0:%d/%m/%Y}, et la date visée est "
                   f"maintenant le {T:%d/%m/%Y}. Cliquez de nouveau sur « Moyenne des tirages » pour recalculer.")


def _j(x) -> str:
    """Durée en jours, avec l'équivalent en mois ou en années."""
    x = int(round(x))
    if x >= 730:
        return f"{x} j (≈ {x / 365.25:.1f} ans)".replace(".", ",")
    if x >= 60:
        return f"{x} j (≈ {x / 30.44:.0f} mois)"
    return f"{x} j"


AIDE_DELAIS = (
    "**Pourquoi ce critère ?** Une grille de 6 numéros contient 15 groupes de 4 numéros, 20 groupes de 3 et 15 "
    "paires. Beaucoup sont déjà sortis ensemble dans un tirage passé. Si ta grille sortait au tirage visé, chacun de "
    "ces groupes « reviendrait » après un certain délai : le nombre de jours depuis sa dernière sortie. On prend le "
    "**délai moyen** des groupes déjà sortis. Une grille dont aucun groupe de cette taille n'est jamais sorti n'est "
    "pas concernée (elle passe).\n\n"
    "**Ce que l'étude du 3 décembre 2026 a montré** (320 tirages) : un même groupe de 4 numéros est ressorti 140 fois "
    "(écart moyen ≈ 1 an, de 11 jours à 3 ans, le plus souvent entre 3 et 6 mois) ; un groupe de 3, 1 696 fois "
    "(écart moyen ≈ 11 mois) ; une paire, 4 023 fois (écart moyen ≈ 5 mois). Les grilles au hasard donnent les mêmes "
    "chiffres : ce critère aide à choisir une grille « dans la normale », il ne change pas les chances.\n\n"
    "**Pondération** : un tirage de 2024 avait peu d'historique derrière lui, une grille d'aujourd'hui en a 3 ans. "
    "Chaque vrai tirage est donc classé parmi les grilles possibles de son propre jour, puis ce classement est reporté "
    "au tirage visé. Tout est recalculé automatiquement après chaque nouveau tirage.\n\n"
    "**Les choix** : *Entre le plus court et le plus long* (tous les vrais tirages y sont) ; *Autour de la "
    "moyenne* (pré-rempli avec la zone où sont 80 % des vrais tirages, tu peux l'élargir ou le resserrer) ; "
    "*Tranche la plus chargée* (la plage la plus courte qui contient la moitié des vrais tirages : c'est le réglage "
    "de la Méthode optimum, qui élimine le plus de grilles).")

AIDE_CHOIX_DELAI = {
    "indifferent": "👉 Indifférent : ce délai n'écarte aucune grille.",
    "extremes": "👉 Entre le plus court et le plus long : on garde tout ce que les vrais tirages ont déjà fait. "
                "Écarte très peu de grilles.",
    "moyenne": "👉 Autour de la moyenne : pré-rempli avec la zone où tombent 80 % des vrais tirages (recalculée après "
               "chaque tirage). Tu peux élargir ou resserrer les deux bornes.",
    "tranche": "👉 Tranche la plus chargée : la plage la plus courte qui contient la moitié des vrais tirages. C'est "
               "le réglage de départ de la Méthode optimum, celui qui écarte le plus de grilles.",
}

AIDE_MOIS = (
    "**Pourquoi ce critère ?** Mois par mois dans l'historique, on compte les tirages qui ont exactement 3 (ou 2) "
    "numéros en commun avec la grille, et on regarde le mois le plus chargé. L'étude du 3 décembre 2026 : pour une "
    "grille, le mois le plus chargé compte en général 1 ou 2 tirages à 3 numéros (3 ou plus : 6,5 % des vrais "
    "tirages) et 3 à 5 tirages à 2 numéros (6 ou plus : 5 %). D'où les règles de départ : au plus 2 et au plus 5. "
    "Les grilles au hasard donnent les mêmes chiffres : c'est un repère, pas un avantage.")


def bloc_optimum(h, ref: date) -> O.ReglesOptimum | None:
    """Délais de retour des groupes de 4, 3 et 2 numéros et limites par mois (Méthode optimum)."""
    ss = st.session_state
    st.markdown("**Délais de retour des groupes de numéros et limites par mois (Méthode optimum)**")
    zo = zones_opt(ref)
    if not zo.delais:
        st.caption("Pas encore assez de tirages pour ces critères.")
        return None
    with st.expander("ℹ️  Comment ça marche (à lire une fois)"):
        st.markdown(AIDE_DELAIS)
        st.markdown(AIDE_MOIS)
    delais, mois = {}, {}
    for k in O.TAILLES:
        zd = zo.delais.get(k)
        if zd is None:
            continue
        ss.setdefault(f"ed_c_opt_d{k}", "indifferent")
        if ss.get(f"ed_c_opt_d{k}_T") != ref:          # moyenne recalculée automatiquement à chaque tirage
            ss[f"ed_c_opt_d{k}_de"], ss[f"ed_c_opt_d{k}_a"], ss[f"ed_c_opt_d{k}_T"] = zd.bas, zd.haut, ref
        c1, c2, c3, c4 = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Délai moyen de retour des {O.nom_groupe(k)}"
                    "</div>", unsafe_allow_html=True)
        choix = c2.selectbox(f"Délai {k}", O.CHOIX_DELAI, key=f"ed_c_opt_d{k}", format_func=O.NOMS_CHOIX_DELAI.get,
                             label_visibility="collapsed")
        iv = None
        if choix == "moyenne":
            a = int(c3.number_input(f"De ({k}, jours)", 0, 5000, key=f"ed_c_opt_d{k}_de", label_visibility="collapsed",
                                    help="Minimum en jours (compris). Pré-rempli avec la zone de 80 % des vrais tirages."))
            b = int(c4.number_input(f"À ({k}, jours)", 0, 5000, key=f"ed_c_opt_d{k}_a", label_visibility="collapsed",
                                    help="Maximum en jours (compris)."))
            iv = (min(a, b), max(a, b))
        elif choix != "indifferent":
            iv = zd.plage(choix)
            c3.markdown(f"<div style='padding-top:.55rem'>{iv[0]} à {iv[1]} j</div>", unsafe_allow_html=True)
        delais[k] = (choix, iv)
        r = zd.retours
        st.caption(AIDE_CHOIX_DELAI[choix])
        st.caption(f"Aujourd'hui (pondéré, {zd.nb} vrais tirages) : moyenne {_j(zd.moyenne)} · plus court "
                   f"{_j(zd.plus_court)} · plus long {_j(zd.plus_long)} · 80 % entre {zd.bas} et {zd.haut} j · tranche "
                   f"la plus chargée {zd.tranche[0]} à {zd.tranche[1]} j"
                   + (f" · {zd.sans} vrais tirages n'avaient aucun groupe de {k} déjà sorti" if zd.sans else "")
                   + (f". Retours d'un même groupe observés : {entier(r['nb'])}, écart moyen {_j(r['moyenne'])}, "
                      f"de {r['min']} j à {_j(r['max'])}." if r else "."))
    for k, defaut in O.LIMITES_MOIS.items():
        zm = zo.mois.get(k)
        c1, c2, c3, _ = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Tirages à {k} numéros communs dans un même "
                    "mois (le plus chargé)</div>", unsafe_allow_html=True)
        m = c2.selectbox(f"Mois {k}", [INDIF, "Au plus"], key=f"ed_c_opt_m{k}", label_visibility="collapsed")
        v = None
        if m == "Au plus":
            ss.setdefault(f"ed_c_opt_m{k}_v", defaut)
            v = int(c3.number_input(f"Au plus ({k})", 0, 30, key=f"ed_c_opt_m{k}_v", label_visibility="collapsed"))
        mois[k] = v
        if zm is not None:
            rep_ = " · ".join(f"{x} : {100 * p:.0f} %" for x, p in sorted(zm.repartition.items()))
            st.caption(f"Vrais tirages, mois le plus chargé : moyenne {zm.moyenne:.1f} · 80 % entre {zm.bas} et "
                       f"{zm.haut} · répartition {rep_}. Règle de départ : au plus {defaut}.".replace(".", ",", 1))
    ro = O.ReglesOptimum(delais, mois)
    return ro if ro.actives else None


# --- nombre exact de combinaisons restantes ----------------------------------------------------------

TOTAL_COMBIS = 3838380 * 5
AIDE_RESTANTES = ("Il existe 19 191 900 combinaisons EuroDreams (3 838 380 façons de choisir 6 numéros sur 40, fois "
                  "5 N°Dream). Le compteur les passe TOUTES au crible des critères activés, sans tirage au sort : le "
                  "chiffre est exact. Le générateur tire ses grilles uniquement dans ce reste. Chaque combinaison "
                  "restante a exactement la même chance de sortir qu'une autre : réduire l'espace sert à choisir plus "
                  "vite une grille « dans la normale », pas à augmenter les chances. Le compte est refait après "
                  "chaque nouveau tirage.")


def _cle_criteres(c: CriteresED) -> str:
    sans = replace(c, nombre=0, candidates=0, max_communs_entre=None, dreams_differents=False,
                   max_utilisations=None, tri="", graine=None)
    return repr(sans)


@st.cache_data(show_spinner=False, max_entries=64)
def _restantes(cle_hist: str, cle_crit: str, T: date, _c: CriteresED):
    h = hist()
    h = h.tranche(0, h.avant(T))        # seuls les tirages d'avant le tirage visé comptent
    return compter_restantes(h, _c, R, T, tables(h))


def restantes(c: CriteresED, T: date, progression=None):
    h = hist()
    return _restantes(f"{len(h)}-{h.dates[-1] if len(h) else ''}", _cle_criteres(c), T, c)


def restantes_connues(c: CriteresED, T: date) -> bool:
    return (_cle_criteres(c), T, len(hist())) in st.session_state.setdefault("ed_restantes_vues", set())


def texte_restantes(r) -> str:
    return (f"**{entier(r.restantes)} combinaisons restantes** sur {entier(r.total)} "
            f"({100 * r.part:.2f} %)".replace(".", ",") + ".")


def bloc_restantes(c: CriteresED, T: date, cle: str):
    """Compteur exact des combinaisons qui respectent tous les critères activés (sur les 19 191 900)."""
    ss = st.session_state
    vues = ss.setdefault("ed_restantes_vues", set())
    marque = (_cle_criteres(c), T, len(hist()))
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown("**🔢 Combinaisons restantes avec ces réglages**")
        clic = c2.button("Compter", key=f"{cle}_compter", width="stretch", type="primary" if marque not in vues else "secondary",
                         help="Compte exactement, sur toutes les combinaisons possibles. Prend de quelques secondes à "
                              "une minute ; le résultat est gardé tant que les réglages et l'historique ne changent pas.")
        if clic:
            with st.spinner("Comptage sur les 19 191 900 combinaisons..."):
                restantes(c, T)
            vues.add(marque)
        if marque in vues:
            r = restantes(c, T)
            st.markdown(texte_restantes(r) + " Le générateur tire ses grilles uniquement dans ce reste.")
            if r.eliminees:
                with st.expander("Combinaisons écartées par chaque critère (dans l'ordre où ils sont appliqués)"):
                    st.dataframe(pd.DataFrame([{"Critère": k, "Combinaisons écartées": entier(v)}
                                               for k, v in sorted(r.eliminees.items(), key=lambda kv: -kv[1])]),
                                 hide_index=True, width="stretch")
        else:
            st.caption("Clique sur « Compter » pour connaître le nombre exact de combinaisons qui respectent tous les "
                       "critères activés (sur 19 191 900).")
        st.caption(AIDE_RESTANTES)


def criteres_methode(methode: str, T: date) -> CriteresED:
    """Critères d'une méthode, construits directement (sans passer par l'écran) pour le tableau des Repères du
    jour J. methode : indifferent, moyenne, ma_methode, optimum_moyenne, optimum_indifferent."""
    kw: dict = {}
    if methode in ("moyenne", "optimum_moyenne"):
        zt = zones(T)
        z = {k: (max(cr.bornes[0], min(cr.bornes[1], zt.zones[k].bas)), max(cr.bornes[0], min(cr.bornes[1], zt.zones[k].haut)))
             for k, cr in MY.CRITERES.items() if k in zt.zones}
        corres = {"dates": "nb_dates", "mult5": "nb_multiples_5", "pairs": "pairs", "bas": "bas", "dizaines": "dizaines",
                  "somme": "somme", "max_dizaine": "max_par_dizaine", "max_unite": "max_meme_finale",
                  "ecart": "amplitude", "tri": "max_triplets", "pai": "max_paires"}
        kw = {corres[k]: v for k, v in z.items() if k in corres}
        if "consecutifs" in z:
            kw["consecutifs"], kw["nb_consecutifs"] = "plage", z["consecutifs"]
        kw["nb_niveau"] = {int(k[3:]): v for k, v in z.items() if k.startswith("niv")}
        if "correl" in z:
            kw.update(correl=C.ReglesCorrel(), correl_sources=C.sources_pour(hist(), autres(), T),
                      correl_total=z["correl"])
    if methode == "moyenne":
        kw["optimum"] = O.regles_moyenne(zones_opt(T), moyenne_avec_delais())
    if methode == "ma_methode":
        kw["rarete"] = ReglesRarete(seuils_mes(T), ma_methode_moyenne(), niveaux_moyenne())
    if methode.startswith("optimum"):
        kw["rarete"] = ReglesRarete(seuils_mes(T), ma_methode_moyenne(), ())
        kw["optimum"] = O.regles_optimum(zones_opt(T))
        kw["motifs"] = K.regles_optimum(True)
    return CriteresED(**kw)


NOMS_METHODES = {"indifferent": "Tout sur Indifférent", "moyenne": "Moyenne des tirages", "ma_methode": "Ma méthode",
                 "optimum_moyenne": "Méthode optimum, base Moyenne des tirages",
                 "optimum_indifferent": "Méthode optimum, base Indifférent"}


def tableau_restantes_methodes(T: date):
    """Repères du jour J : combinaisons restantes pour chaque méthode, réglages de départ."""
    ss = st.session_state
    st.markdown("##### Combinaisons restantes pour chaque méthode (réglages de départ)")
    marque = ("methodes", T, len(hist()), moyenne_avec_delais())
    vues = ss.setdefault("ed_restantes_vues", set())
    if st.button("Compter pour chaque méthode", key="ed_jj_compter", type="secondary" if marque in vues else "primary",
                 help="Compte exactement, sur les 19 191 900 combinaisons, ce qui reste avec chaque méthode. Peut "
                      "prendre une à deux minutes la première fois après un tirage."):
        barre = st.progress(0.0, "Comptage...")
        for i, m in enumerate(NOMS_METHODES):
            barre.progress(i / len(NOMS_METHODES), f"Comptage : {NOMS_METHODES[m]}...")
            restantes(criteres_methode(m, T), T)
        barre.empty()
        vues.add(marque)
    if marque in vues:
        lignes = []
        for m, nom in NOMS_METHODES.items():
            r = restantes(criteres_methode(m, T), T)
            if m == "moyenne":
                nom += " (avec les délais de retour)" if moyenne_avec_delais() else " (sans les délais de retour)"
            lignes.append({"Méthode": nom, "Combinaisons restantes": entier(r.restantes),
                           "Part des 19 191 900": f"{100 * r.part:.2f} %".replace(".", ",")})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption(AIDE_RESTANTES)


def formulaire_criteres(h, ouvrir_rarete: bool = False, cibles: dict | None = None,
                        reference: date | None = None) -> tuple[CriteresED, date, ReglesRarete]:
    """Tous les critères d'une grille, communs au Générateur et à Analyser une grille.
    Tout est sur « Indifférent » au départ ; les réglages sont gardés d'une rubrique à l'autre."""
    if not cibles:
        T = reference or prochain_tirage()
        boutons_reglages(st.columns(4), T, "ed_c_btn")
        note_moyenne(T)
    with _carte("popularite", cibles):
        _titre("Popularité : le seul réglage qui peut changer ce que vous gagnez", cibles)
        st.caption("Toutes les grilles ont la même chance de sortir. Mais les gains des rangs 3 à 5 sont partagés "
                   "entre les gagnants : une grille que peu de gens jouent rapporte davantage si elle gagne. Les "
                   "joueurs choisissent souvent des dates (1 à 31), des multiples de 5, des suites et des dessins.")
        c1, c2, c3 = st.columns(3)
        pop_max = choix_nombre(c1, "Indice de popularité (sur 100)", "popi", 100, 30,
                               "Plus l'indice est bas, moins la combinaison est jouée par les autres. "
                               "Exemple : « Au plus 30 » ou « Entre 10 et 30 ».")
        nb_dates = plage(c2, "Numéros de 1 à 31 (les dates)", "dates", 0, 6, (2, 4),
                         "Une grille au hasard en a 4 ou 5 en moyenne : en mettre moins la rend moins populaire.")
        nb_m5 = plage(c2, "Multiples de 5", "mult5", 0, 6, (0, 1))
        suite = c3.selectbox("Suite régulière de 4 numéros (ex. 5-10-15-20 ou 7-8-9-10)",
                             ["indifferent", "sans", "avec"], key="ed_c_suite",
                             format_func={"indifferent": INDIF, "sans": "Sans suite régulière",
                                          "avec": "Avec au moins une suite"}.get,
                             help="Beaucoup de joueurs jouent des suites : les éviter rend la grille moins populaire.")
    with _carte("forme", cibles):
        _titre("1. Forme de la grille", cibles)
        c1, c2, c3 = st.columns(3)
        with c1:
            pm = choix_nombre(st, "Numéros pairs (sur 6)", "npairs", 6, 3,
                              "Le reste est impair. Exemple : « Entre 2 et 4 » pairs.")
            nb_consec = choix_nombre(st, "Paires de numéros qui se suivent (ex. 12-13)", "nconsec", 5, 1,
                                     "« Exactement 0 » = aucun numéro qui se suit ; « Au moins 1 » = au moins une paire.")
        with c2:
            bas = choix_nombre(st, "Numéros bas, de 1 à 20 (sur 6)", "nbas", 6, 3,
                               "Le reste est haut (21 à 40). Exemple : « Entre 2 et 4 » numéros bas.")
            dm = st.selectbox("Dizaines couvertes (1-9, 10-19, 20-29, 30-40)", [INDIF, "Choisir"], key="ed_c_dizm")
            if dm == "Choisir":
                st.session_state.setdefault("ed_c_diz", (3, 4))
            diz = st.slider("Nombre de dizaines", 1, 4, key="ed_c_diz") if dm == "Choisir" else None
        with c3:
            sm = st.selectbox("Somme des 6 numéros", [INDIF, "Choisir une plage"], key="ed_c_somm")
            if sm != INDIF:
                st.session_state.setdefault("ed_c_somme", (100, 150))
            somme = st.slider("Plage de somme", 21, 225, key="ed_c_somme") if sm != INDIF else None
            if sm != INDIF:
                st.caption("Une grille au hasard a une somme moyenne de 123.")
        c1, c2, c3 = st.columns(3)
        dmode = c1.selectbox("N°Dream", ["Choix libre", "Imposer", "Exclure"], key="ed_c_drmode")
        drs_sel = []
        if dmode != "Choix libre":
            with c2:
                drs_sel = choisir_dreams("c_gen", "N°Dream à " + ("imposer" if dmode == "Imposer" else "exclure"), maxi=5)
        c1, c2, c3 = st.columns(3)
        mpd = choix_nombre(c1, "Numéros dans la dizaine la plus remplie", "ndiz", 6, 2,
                           "Le plus grand nombre de numéros tombant dans une même dizaine (1-9, 10-19, 20-29, 30-40).")
        mfi = choix_nombre(c2, "Numéros avec le même dernier chiffre (le plus fréquent)", "nfin", 6, 2,
                           "Par exemple 3, 13 et 23 finissent tous par 3 : cela fait 3.")
        ampl = plage(c3, "Écart entre le plus petit et le plus grand numéro", "ampl", 5, 39, (25, 39),
                     "Une grille au hasard a un écart moyen d'environ 29.")
    with _carte("passe", cibles):
        _titre("2. Passé de la grille (tous les tirages depuis le 06/11/2023"
               + (f", jusqu'au {h.dates[-1]:%d/%m/%Y})" if len(h) and h.dates[-1] < hist().dates[-1] else ")"),
               cibles)
        rr, ref, _ = bloc_rarete(h, "ed_c", methode_par_defaut=False, ouvert=ouvrir_rarete, plat=bool(cibles),
                                 reference_fixe=reference)
        st.caption("Règles de rareté : " + " ; ".join(rr.resume()))
        ro = bloc_optimum(h, ref)
        st.markdown("**Numéros qui se suivent : 2 paires, triplet** (délai depuis le dernier vrai tirage qui en "
                    "avait)")
        zmo = zones_motifs(h, ref)
        mot = K.bloc_plusieurs("ed_c_mot_", (K.PAIRES2, K.TRIPLET), zmo, ref)
        st.markdown("**Suites, dizaines, finales** (la Méthode optimum élimine d'office les 3 premières ; « 3 avec "
                    "la même finale » et « 3 dans une même dizaine » restent au choix)")
        mot.update(K.bloc_plusieurs("ed_c_mot_", FORMES_OPT, zmo, ref))
        st.markdown("**Nombre de tirages où la grille a eu exactement k bons éléments**")
        st.caption(f"Pour une grille, on regarde les {len(h)} tirages passés et on compte combien ont 7, 6, 5... "
                   "bons éléments avec elle (bons numéros, plus 1 si même N°Dream). Exemple : « 4 éléments : "
                   "Au plus 0 » ne garde que les grilles qui n'ont jamais eu 4 bons éléments avec un tirage ; « 3 éléments : "
                   "Entre 5 et 15 » garde celles qui en ont eu de 5 à 15. La "
                   "colonne de droite donne ce qu'une grille au hasard obtient en moyenne, pour vous repérer. "
                   "Laissez « Indifférent » si vous ne voulez pas de règle à ce niveau.")
        att = E.attendus_par_niveau(len(h), R)
        MODES = [INDIF, "Exactement", "Au moins", "Au plus", "Entre"]
        niveaux = {}
        for k in range(7, -1, -1):
            c1, c2, c3, c3b, c4 = st.columns([1.3, 1.6, 1, 1, 1.8])
            c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>{k} élément{'s' if k > 1 else ''}</div>",
                        unsafe_allow_html=True)
            m = c2.selectbox(f"Règle {k}", MODES, key=f"ed_c_mode_{k}", label_visibility="collapsed",
                             help="« Entre » : donnez un minimum (case de gauche) et un maximum (case de droite), "
                                  "bornes comprises." if k == 7 else None)
            if m == "Entre":
                base = int(round(att[k]))
                st.session_state.setdefault(f"ed_c_nmin_{k}", max(base - 1, 0))
                st.session_state.setdefault(f"ed_c_nmax_{k}", base + 1)
                vmin = int(c3.number_input(f"De ({k})", 0, 1000, key=f"ed_c_nmin_{k}",
                                           label_visibility="collapsed", help="Minimum (compris)"))
                vmax = int(c3b.number_input(f"À ({k})", 0, 1000, key=f"ed_c_nmax_{k}",
                                            label_visibility="collapsed", help="Maximum (compris)"))
                if vmax < vmin:
                    vmin, vmax = vmax, vmin
                niveaux[k] = (vmin, vmax)
            elif m != INDIF:
                st.session_state.setdefault(f"ed_c_n_{k}", int(round(att[k])))
                v = int(c3.number_input(f"N ({k})", 0, 1000, key=f"ed_c_n_{k}", label_visibility="collapsed"))
                niveaux[k] = {"Exactement": (v, v), "Au moins": (v, None), "Au plus": (None, v)}[m]
            c4.markdown(f"<div style='padding-top:.55rem' class='legende'>hasard : en moyenne "
                        f"{att[k]:.2f}".replace(".", ",") + " tirage(s)</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        tm = choix_nombre(c1, "Triplets déjà sortis ensemble", "ntri", 20, 0,
                          "Nombre de groupes de 3 numéros de la grille déjà sortis ensemble dans un tirage.")
        pmax = choix_nombre(c2, "Cumul des 15 paires", "npai", 1000, 70,
                            "Somme, pour les 15 paires de numéros de la grille, du nombre de fois où elles sont sorties ensemble.")
        groupes = numeros_chauds_froids(h, R)
        st.markdown("**Derniers tirages, numéros chauds, froids et en retard**")
        c1, c2, c3 = st.columns(3)
        nb_der = int(c1.number_input("Derniers tirages pris en compte", 1, 20, 1, key="ed_c_nbder"))
        repris = plage(c1, "Numéros déjà sortis dans ces tirages", "repris", 0, 6, (0, 1))
        chauds = plage(c2, "Numéros chauds", "chauds", 0, 6, (1, 2),
                       "Les 10 plus sortis depuis 2023 : " + ", ".join(map(str, sorted(groupes["chauds"]))))
        froids = plage(c2, "Numéros froids", "froids", 0, 6, (1, 2),
                       "Les 10 moins sortis depuis 2023 : " + ", ".join(map(str, sorted(groupes["froids"]))))
        retard = plage(c3, "Numéros en retard", "retard", 0, 6, (1, 2),
                       "Les 10 absents depuis le plus longtemps : " + ", ".join(map(str, sorted(groupes["en_retard"]))))
        st.caption("Chauds : " + " ".join(map(str, sorted(groupes["chauds"]))) + " · froids : "
                   + " ".join(map(str, sorted(groupes["froids"]))) + " · en retard : "
                   + " ".join(map(str, sorted(groupes["en_retard"]))))
        c1, c2 = st.columns(2)
        drpd = c1.selectbox(f"N°Dream par rapport au dernier tiré ({int(h.dreams[-1])})",
                            ["indifferent", "different", "identique"], key="ed_c_drpd",
                            format_func={"indifferent": INDIF, "different": "Différent du dernier",
                                         "identique": "Identique au dernier"}.get)
        retd = retards_dream(h, R)
        drm = choix_nombre(c2, "N°Dream absent depuis... tirages", "ndrret", 100, 3,
                           "Retards actuels : " + ", ".join(f"{d} → {retd[d]}" for d in range(1, R.dreams_total + 1)))
    regles_cor, sources_cor, cor_nums, cor_dream, cor_total = bloc_correlation(h, ref, cibles)
    with _carte("numeros", cibles):
        _titre("3. Numéros et N°Dream imposés ou exclus", cibles)
        t1, t2 = st.tabs(["Numéros à imposer", "Numéros à exclure"])
        with t1:
            imposes = U.choisir_numeros("ed_c_imposes", "Numéros qui doivent être dans la grille", maxi=6,
                                        options=range(1, 41), hasard=False)
        with t2:
            exclus = U.choisir_numeros("ed_c_exclus", "Numéros interdits", maxi=34, options=range(1, 41), rouge=True,
                                       hasard=False)
    c = CriteresED(pairs=pm, consecutifs="plage" if nb_consec else "indifferent", nb_consecutifs=nb_consec or 1,
                   bas=bas, dizaines=diz, somme=somme,
                   dreams_imposes=drs_sel if dmode == "Imposer" else [],
                   dreams_exclus=drs_sel if dmode == "Exclure" else [], popularite_max=pop_max,
                   rarete=rr if rr.actives else None, nb_niveau=niveaux,
                   max_triplets=tm, max_paires=pmax, imposes=imposes, exclus=exclus,
                   max_par_dizaine=mpd,
                   max_meme_finale=mfi, amplitude=ampl, nb_dates=nb_dates,
                   nb_multiples_5=nb_m5, suite_reguliere=suite, repris_derniers=repris, nb_derniers=nb_der,
                   nb_chauds=chauds, nb_froids=froids, nb_en_retard=retard, dream_dernier=drpd,
                   dream_retard_min=drm, optimum=ro, motifs=mot,
                   correl=regles_cor, correl_sources=sources_cor, correl_nums=cor_nums, correl_dream=cor_dream,
                   correl_total=cor_total)
    return c, ref, rr


def reinitialiser_methode():
    for k in list(st.session_state):
        if str(k).startswith("ed_m_"):
            del st.session_state[k]


def reinitialiser_criteres():
    for k in list(st.session_state):
        if str(k).startswith(("ed_c_", "sel_ed_c_", "dr_c_", "ed_g_")):
            del st.session_state[k]
    U.vider("ed_c_imposes")
    U.vider("ed_c_exclus")
    st.session_state.pop("ed_generees", None)


# --- Repères du jour J ------------------------------------------------------------------------------

def _moy_txt(m: float) -> str:
    return f"{m:.1f}".replace(".", ",")


def envoyer_generateur(T: date, methode, cinq: bool):
    """« Envoyer au générateur » : critères sur la moyenne des vrais tirages d'avant T ; « Ma méthode » en plus
    si demandé (avec 5 éléments comparé à la moyenne si la case est cochée) ; methode == "optimum" : Méthode optimum."""
    if methode == "optimum":
        poser_optimum(T)
        st.session_state["ed_page"] = "Générateur de grilles"
        return
    poser_moyenne(T)
    if methode:
        appliquer_methode("ed_c", "moyenne")
        if cinq:
            st.session_state["ed_c_niv5"] = True
            _cinq_moyenne("ed_c")
    st.session_state["ed_page"] = "Générateur de grilles"


def page_jour_j(h):
    U.bandeau("Repères du jour J", "Pour la date choisie, chaque critère calculé sur les vrais tirages publiés avant "
                                   "elle, sans saisir de grille. Ces repères décrivent le passé ; ils ne prédisent pas "
                                   "le tirage.")
    if not len(h):
        return
    prochain = prochain_tirage()
    st.session_state.setdefault("ed_jj_T", prochain)
    c1, c2 = st.columns([1, 2])
    T = c1.date_input("Tirage visé (jour J)", min_value=h.dates[1], format="DD/MM/YYYY", key="ed_jj_T",
                      help="Seuls les tirages publiés avant cette date comptent.")
    c2.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
    cinq = c2.checkbox("Ma méthode : comparer aussi 5 éléments à la moyenne (au lieu de le rejeter d'office)",
                       key="ed_jj_cinq")
    with st.spinner("Calcul des repères..."):
        zt = zones(T)
        zn = zones_niveaux(h)
        fin = h.avant(T)
    rejets = (7, 6) if cinq else (7, 6, 5)
    st.caption(f"Tirage du {date_longue(T)} : {entier(zt.nb_tirages)} tirages publiés avant cette date.")
    ind = "aucune contrainte"
    lignes = []
    for k in range(7, -1, -1):
        z = zt.zones.get(f"niv{k}")
        if k in rejets:
            meth = "rejet direct (aucun tirage accepté)"
        else:
            b, ht, _ = zn.zone(fin, k)
            meth = f"entre {b} et {ht}" if ht < SANS_LIMITE else "pas assez de tirages"
        moy80 = f"entre {z.bas} et {z.haut}" if z else "pas assez de tirages"
        lignes.append({"Critère": MY.libelle_niveau(k), "Moyenne des vrais tirages": _moy_txt(z.moyenne) if z else "",
                       "Moyenne des tirages (80 %)": moy80, "Ma méthode": meth,
                       "Méthode optimum, base Moyenne": "rejet direct (aucun tirage accepté)" if k >= 5 else moy80,
                       "Méthode optimum, base Indifférent": "rejet direct (aucun tirage accepté)" if k >= 5 else ind,
                       "Indifférent": ind})
    for k, cr in MY.CRITERES.items():
        z = zt.zones.get(k)
        if k.startswith("niv") or z is None:
            continue
        lignes.append({"Critère": cr.libelle, "Moyenne des vrais tirages": _moy_txt(z.moyenne),
                       "Moyenne des tirages (80 %)": f"entre {z.bas} et {z.haut}", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": f"entre {z.bas} et {z.haut}",
                       "Méthode optimum, base Indifférent": ind, "Indifférent": ind})
    zo = zones_opt(T)
    moy_del = moyenne_avec_delais()
    for k, zd in zo.delais.items():
        lignes.append({"Critère": f"Délai moyen de retour des {O.nom_groupe(k)} (jours)",
                       "Moyenne des vrais tirages": f"{zd.moyenne:.0f}",
                       "Moyenne des tirages (80 %)": f"entre {zd.bas} et {zd.haut}" if moy_del else
                       "pas utilisé (case décochée)", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": f"entre {zd.tranche[0]} et {zd.tranche[1]} (tranche la plus chargée)",
                       "Méthode optimum, base Indifférent": f"entre {zd.tranche[0]} et {zd.tranche[1]} (tranche la plus chargée)",
                       "Indifférent": ind})
    for k, zm in zo.mois.items():
        lignes.append({"Critère": f"Tirages à {k} numéros communs dans un même mois (le plus chargé)",
                       "Moyenne des vrais tirages": _moy_txt(zm.moyenne),
                       "Moyenne des tirages (80 %)": "pas utilisé", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": f"au plus {O.LIMITES_MOIS[k]}",
                       "Méthode optimum, base Indifférent": f"au plus {O.LIMITES_MOIS[k]}", "Indifférent": ind})
    zmo = zones_motifs(h, T)
    elim = {m: "éliminé d'office" for m in K.elimines_optimum(True)}
    couv = K.COUVERT_MOYENNE
    lignes += K.lignes_jour_j((K.PAIRES2, K.TRIPLET, *FORMES_OPT), zmo,
                              ("Moyenne des tirages (80 %)", "Ma méthode", "Méthode optimum, base Moyenne",
                               "Méthode optimum, base Indifférent", "Indifférent"),
                              {"Moyenne des tirages (80 %)": couv,
                               "Méthode optimum, base Moyenne": {**couv, **elim},
                               "Méthode optimum, base Indifférent": elim})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    comp = ", ".join(str(k) for k in range(6, -1, -1) if k not in rejets)
    st.caption("Moyenne des tirages : la zone où tombent 80 % des vrais tirages. Ma méthode : rejet direct à "
               f"{', '.join(str(k) for k in rejets)} éléments communs, puis {comp} éléments comparés à la zone des "
               "vrais tirages (chaque vrai tirage comparé à tous les autres). Indifférent : le critère n'écarte "
               "aucune grille. Méthode optimum : le rejet direct à 7, 6 et 5 éléments, les délais de retour des groupes "
               "de 4, 3 et 2 numéros sur leur tranche la plus chargée (la moitié des vrais tirages, pondérés par la "
               "longueur de leur historique) et les limites par mois. Base Moyenne : en plus de tous les critères de "
               "la moyenne des tirages. Base Indifférent : en partant d'une feuille vierge, seulement ces critères.")
    K.tableau_jour_j((K.PAIRES2, K.TRIPLET, *FORMES_OPT), zmo, T)
    tableau_restantes_methodes(T)
    ok = T == prochain
    c1, c2, c3 = st.columns([1, 1, 1])
    c1.button("Envoyer au générateur", key="ed_jj_go", type="primary", width="stretch", disabled=not ok,
              on_click=envoyer_generateur, args=(T, False, cinq),
              help="Ouvre le générateur, chaque critère réglé sur la moyenne des tirages. Vous pouvez ensuite tout "
                   "ajuster.")
    with c1:
        choix_delais_moyenne("ed_jj")
    c2.button("Envoyer avec Ma méthode en plus", key="ed_jj_go_m", width="stretch", disabled=not ok,
              on_click=envoyer_generateur, args=(T, True, cinq),
              help="Même chose, et la méthode de rareté (Ma méthode) est activée en plus.")
    c3.button("Envoyer avec la Méthode optimum", key="ed_jj_go_o", width="stretch", disabled=not ok,
              on_click=envoyer_generateur, args=(T, "optimum", cinq), help=AIDE_OPTIMUM)
    with c3:
        choix_base_optimum("ed_jj")
    if not ok:
        st.caption(f"Le générateur prépare toujours le prochain tirage (le {prochain:%d/%m/%Y}). Pour envoyer les "
                   "repères, choisissez cette date.")


def reglages_utilises() -> str:
    """Réglages du générateur, notés avec chaque grille enregistrée (onglet « Bilan »)."""
    ss = st.session_state
    parts = ([nom_optimum()] if ss.get("ed_c_opt_T") else
             ["Moyenne des tirages"] if ss.get("ed_c_moy_T") else [])
    if any(ss.get(f"ed_c_case_{k}_{int(d)}", "indifferent") != "indifferent" for k, d in CASES):
        if not ss.get("ed_c_opt_T"):
            parts.append("Ma méthode" if ss.get("ed_c_niv") else "Méthode du cahier")
    return " + ".join(parts) or "critères personnels, sans méthode de rareté"


def page_generateur(h):
    U.bandeau("Générateur de grilles", f"Grilles pour le tirage du {prochain_tirage():%d/%m/%Y} (à valider avant "
                                       f"{heure(R.heure_limite_jeu)}). Tous les filtres sont sur « Indifférent » au "
                                       "départ : activez seulement ceux que vous voulez. Les mêmes critères servent "
                                       "dans « Analyser une grille ».")
    st.button("Réinitialiser tous les réglages", key="ed_gen_reset", on_click=reinitialiser_criteres,
              help="Remet tous les critères sur « Indifférent » (ils sont aussi utilisés par Analyser une grille).")
    st.caption(info_historique(h))
    gen = R.brut["generateur"]
    c_crit, ref, rr = formulaire_criteres(h)
    bloc_restantes(c_crit, ref, "ed_gen")
    with st.container(key="carte_ed_reglages"):
        st.markdown("#### 4. Réglages de la génération")
        c1, c2, c3, c4 = st.columns(4)
        nombre = int(c1.number_input(f"Grilles à générer ({gen['nb_grilles']})", 1, 30, int(gen["nb_grilles"]),
                                     key="ed_g_nombre"))
        cand = int(c2.number_input(f"Candidates tirées ({entier(gen['candidates'])})", 10000, 1000000,
                                   int(gen["candidates"]), 10000, key="ed_g_cand"))
        maxc = c3.selectbox(f"Numéros communs max. entre deux grilles ({gen['max_communs_entre_grilles']})",
                            [INDIF] + list(range(6)), index=1 + int(gen["max_communs_entre_grilles"]), key="ed_g_maxc")
        drdiff = c4.checkbox("N°Dream tous différents", bool(gen["dreams_differents"]), key="ed_g_drdiff",
                             help="Coché : les grilles proposées n'ont pas toutes le même N°Dream (on fait tourner "
                                  "les N°Dream possibles). Décoché : le N°Dream peut se répéter.")
        tri = st.radio("Ordre de choix parmi les grilles qui passent tous les filtres",
                       ["indifferent", "rarete", "popularite", "mixte"], key="ed_g_tri_ordre", index=1, horizontal=True,
                       format_func={"indifferent": "Indifférent (au hasard)", "rarete": "Les plus rares d'abord",
                                    "popularite": "Les moins jouées d'abord", "mixte": "Mélange des deux"}.get,
                       help="Souvent, des milliers de grilles passent les filtres : il faut en choisir quelques-unes. "
                            "Indifférent : au hasard parmi elles. Les plus rares : celles dont les groupes de 3 et de "
                            "2 numéros sont le moins souvent sortis ensemble. Les moins jouées : celles que les autres "
                            "joueurs choisissent le moins (on partage moins le gain si elles gagnent). Mélange : une "
                            "note de rareté et une note de popularité, on prend les meilleures moyennes. Les chances "
                            "de gagner sont les mêmes dans tous les cas.")
        mu = st.selectbox("Chaque numéro utilisé au plus... fois dans l'ensemble des grilles (couverture)",
                          [INDIF] + list(range(1, 6)), key="ed_g_maxutil",
                          help="Avec 1, les grilles ne partagent aucun numéro : 6 grilles couvrent 36 des 40 numéros.")
        c1, c2 = st.columns(2)
        fixe = c1.checkbox("Fixer la graine aléatoire (pour refaire exactement le même tirage)", key="ed_g_fixe",
                           help="Le générateur tire des grilles au hasard : chaque clic donne des grilles différentes. "
                                "La « graine » est un numéro de départ pour ce hasard. Avec la même graine et les "
                                "mêmes réglages, vous retrouvez exactement les mêmes grilles. Laissez décoché pour "
                                "avoir de nouvelles grilles à chaque fois.")
        graine = int(c2.number_input("Graine", 0, 10 ** 9, 2026, key="ed_g_graine")) if fixe else None

    if st.button("🎲  Générer les grilles", type="primary", key="ed_btn_generer"):
        c = replace(c_crit, nombre=nombre, candidates=cand, max_communs_entre=None if maxc == INDIF else int(maxc),
                    dreams_differents=drdiff, graine=graine, max_utilisations=None if mu == INDIF else int(mu),
                    tri=tri)
        try:
            with st.spinner(f"Tirage de {entier(cand)} candidates et vérification sur tout l'historique..."):
                st.session_state.ed_generees = (generer(h, c, R, ref), ref, rr, c)
        except ValueError as e:
            st.error(str(e))
    res = st.session_state.get("ed_generees")
    if not res:
        return
    r, ref, rr_utilisees = res[:3]
    c_corr = res[3] if len(res) > 3 else None
    st.markdown("#### Résultat")
    st.info(f"Filtres appliqués : {' ; '.join(r.filtres)}. Référence {ref:%d/%m/%Y}. {entier(r.candidates)} "
            f"candidates tirées, {entier(r.valides)} respectent tous les filtres.")
    if r.message:
        (st.error if not r.grilles else st.warning)(r.message)
    export = []
    for n, g in enumerate(r.grilles, 1):
        a = analyser_grille(h, g.numeros, g.dream, R, ref, rr_utilisees, tables(h))
        proches = [c for k in range(7, 2, -1) for c in a.par_niveau[k]][:3]
        txt_proches = " ; ".join(f"{c.date_tirage:%d/%m/%Y} ({c.elements} éléments, {c.age} j)" for c in proches)
        export.append({"numeros": g.numeros, "dream": g.dream, "verdict": "valide" if a.valide else "rejetée",
                       "triplets": g.triplets, "paires": g.paires, "popularite": g.popularite,
                       "max_communs": a.max_communs, "proche": txt_proches})
        with st.container(key=f"carte_ed_grille_{n}"):
            st.markdown(f"#### Grille {n}")
            U.afficher(boules(g.numeros, g.dream))
            s = A.structure(g.numeros)
            st.markdown(f"**Popularité {g.popularite}/100 : {A.classe_popularite(g.popularite)}** "
                        f"({', '.join(A.raisons_popularite(g.numeros)) or 'aucun motif très joué'})")
            st.caption(f"{'Valide' if a.valide else 'Rejetée'} · {g.triplets} triplet(s) déjà sorti(s) · cumul des "
                       f"paires {g.paires} · popularité {g.popularite}/100 · {s['pairs']} pairs · {s['bas']} bas · "
                       f"somme {s['somme']} · plus proches : {txt_proches or 'aucun tirage à 3 bons éléments ou plus'}")
            if st.button(f"Enregistrer comme grille jouée ({euros(R.mise)})", key=f"ed_jouer{n}"):
                with cnx() as cc:
                    alertes = S.alertes_budget(cc, RK, prochain_tirage(), R.mise)
                    S.ajouter_grille(cc, R, prochain_tirage(), g.numeros, [g.dream],
                                     note=B.note_generateur(reglages_utilises()))
                st.success(f"Grille enregistrée pour le tirage du {prochain_tirage():%d/%m/%Y}.")
                for x in alertes:
                    st.warning(x)
            if c_corr is not None:
                dc = C.detailler(g.numeros, g.dream, c_corr.correl_sources, c_corr.correl)
                st.caption(f"Corrélation avec les tirages précédents : **{dc.total} élément(s) sur 7** · "
                           + dc.texte().rsplit(" — ", 1)[0])
            with st.expander("Analyse complète de cette grille"):
                afficher_analyse(a, h, f"ed_gen{n}", montrer_variante=False)
    if export:
        telechargements(X.feuilles_grilles(export), f"grilles_eurodreams_{ref:%Y%m%d}", "ed_gen_exp")
    rappel_independance(h)


def page_grilles(h):
    U.bandeau("Mes grilles jouées", "Enregistrez vos grilles : elles sont vérifiées toutes seules après chaque "
                                    "tirage. Le budget est commun à tous les jeux.")
    with cnx() as c:
        liste = S.grilles(c, R, h)
    with st.expander("➕  Ajouter une grille", expanded=not liste):
        multiple = st.toggle("Grille multiple", key="ed_gj_multiple")
        gauche, droite = st.columns([3, 2], gap="large")
        with gauche:
            nums = U.choisir_numeros("ed_jouee", "Numéros joués" + (" (6 à 10)" if multiple else " (6)"),
                                     maxi=10 if multiple else 6, mini=6, options=range(1, 41))
        with droite:
            drs = choisir_dreams("jouee", "N°Dream", maxi=5 if multiple else 1)
            jour = st.date_input("Date du tirage (lundi ou jeudi)", prochain_tirage(), format="DD/MM/YYYY",
                                 key="ed_gj_date")
            prix = None
            if nums and drs:
                try:
                    prix = R.prix(len(nums), len(drs))
                    st.caption(f"Prix : {euros(prix)} ({R.nb_grilles_simples(len(nums), len(drs))} grille(s) simple(s))")
                except ValueError as e:
                    st.error(str(e))
            if st.button("Enregistrer la grille", type="primary", disabled=prix is None, key="ed_gj_ok"):
                try:
                    with cnx() as c:
                        alertes = S.alertes_budget(c, RK, jour, prix)
                        S.ajouter_grille(c, R, jour, nums, drs)
                    U.vider("ed_jouee")
                    st.session_state.pop("dr_jouee", None)
                    for x in alertes:
                        st.warning(x)
                    st.success("Grille enregistrée.")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
    if liste:
        t = S.bilan(liste)[0]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            U.afficher(chiffre("Grilles vérifiées", str(t["grilles"]), f"{t['en_attente']} en attente du tirage"))
        with c2:
            U.afficher(chiffre("Total joué", euros(t["investi"])))
        with c3:
            U.afficher(chiffre("Total gagné", euros(t["gagne"])))
        with c4:
            U.afficher(chiffre("Solde", euros(t["solde"]), "", couleur_solde(t["solde"])))
        par = st.radio("Bilan", ["Par mois", "Par jour"], horizontal=True, key="ed_gj_par")
        b = S.bilan(liste, {"Par mois": "mois", "Par jour": "jour"}[par])
        st.dataframe(pd.DataFrame([{"Période": x["periode"], "Grilles": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]} for x in b]),
                     hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €") for k in ("Joué", "Gagné", "Solde")})
        st.markdown("#### Détail")
        def tires(g):
            return set(h.numeros(h.indice(g.date_tirage))) if g.resultat_connu else set()

        for g in liste:
            if g.resultat_connu:
                rangs = ", ".join(f"rang {r}" + (f" ×{n}" if n > 1 else "") for r, n in sorted(g.rangs.items()))
                etat = f"{g.bons} bon(s){' + N°Dream' if g.dream_tire in g.dreams else ''} · {rangs or 'perdu'} · " \
                       f"gain {euros(g.gain)}"
            else:
                etat = "en attente du tirage"
            c1, c2 = st.columns([8, 1])
            gagne = bool(g.resultat_connu and (g.rangs or (g.gain or 0) > 0))
            c1.markdown(f'<div class="{U.classe_resultat(g.resultat_connu, gagne)}"><div class="date">'
                        f'{g.date_tirage:%d/%m/%Y}<small>{euros(g.mise)}'
                        f'{" · multiple" if g.multiple else ""}</small></div>'
                        f'{boules(g.numeros, dreams=g.dreams, petite=True, style="", trouves=tires(g), dream_tire=g.dream_tire)}'
                        f'<span class="score">{U.marque_resultat(g.resultat_connu, gagne)}{html.escape(etat)}</span>'
                        f'</div>', unsafe_allow_html=True)
            if c2.button("Supprimer", key=f"ed_suppr{g.id}"):
                with cnx() as c:
                    S.supprimer_grille(c, g.id)
                st.rerun()
    else:
        st.caption("Aucune grille EuroDreams enregistrée.")
    st.markdown("#### Tous les jeux")
    with cnx() as c:
        tous = S.bilan_tous_jeux(c, RK, R, h)
    st.dataframe(pd.DataFrame([{"Jeu": x["jeu"], "Grilles vérifiées": x["grilles"], "Joué": x["investi"],
                                "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]} for x in tous]),
                 hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.2f €") for k in ("Joué", "Gagné", "Solde")})
    st.markdown("#### Budget (commun à tous les jeux : Keno, EuroDreams, EuroMillions, Loto)")
    from keno import suivi as SK
    with cnx() as c:
        budget = SK.lire_budget(c, RK)
    with st.container(key="carte_ed_budget"):
        c1, c2, c3 = st.columns([2, 2, 1])
        bj = c1.number_input("Maximum par jour (0 = aucun)", 0.0, 10000.0, float(budget["max_par_jour"] or 0), 1.0,
                             key="ed_bj")
        bm = c2.number_input("Maximum par mois (0 = aucun)", 0.0, 100000.0, float(budget["max_par_mois"] or 0), 5.0,
                             key="ed_bm")
        c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if c3.button("Enregistrer", key="ed_budget_ok", width="stretch"):
            with cnx() as c:
                SK.fixer_budget(c, bj or None, bm or None)
            st.success("Budget enregistré.")
    with cnx() as c:
        for x in S.alertes_budget(c, RK, prochain_tirage()):
            st.warning(x)


def page_stats(h):
    U.bandeau("Statistiques", "Fréquences, retards, paires, triplets et gains réels sur tout l'historique.")
    st.caption(info_historique(h))
    t1, t2, t3, t4, t5, t6 = st.tabs(["Numéros", "N°Dream", "Paires et triplets", "Jamais sortis",
                                      "Répartition d'une grille", "Gains réels par tirage"])
    with t1:
        f, e = A.frequences(h), A.ecarts(h)
        st.bar_chart(pd.DataFrame({"Numéro": list(f), "Sorties": list(f.values())}), x="Numéro", y="Sorties",
                     color=U.BLEU)
        c1, c2, c3 = st.columns(3)
        with c1:
            U.afficher(U.carte("Les plus sortis", U.boules_html(sorted(f, key=lambda n: -f[n])[:6], petite=True)))
        with c2:
            U.afficher(U.carte("Les moins sortis", U.boules_html(sorted(f, key=lambda n: f[n])[:6], style="",
                                                                 petite=True)))
        with c3:
            U.afficher(U.carte("Les plus en retard", U.boules_html(sorted(e, key=lambda n: -(e[n] or 0))[:6], style="",
                                                                   petite=True)))
        st.caption("Ces écarts sont normaux avec le hasard : un numéro « en retard » n'a pas plus de chances de sortir.")
        st.dataframe(pd.DataFrame({"Numéro": list(f), "Sorties": list(f.values()),
                                   "Tirages depuis la dernière sortie": [e[n] for n in f]}),
                     hide_index=True, width="stretch", height=300)
    with t2:
        fd, ed = A.frequences_dream(h), A.ecarts_dream(h)
        st.dataframe(pd.DataFrame({"N°Dream": list(fd), "Sorties": list(fd.values()),
                                   "Part": [pct(v / len(h)) for v in fd.values()],
                                   "Tirages depuis la dernière sortie": [ed[d] for d in fd]}),
                     hide_index=True, width="stretch")
    with t3:
        c1, c2 = st.columns(2)
        c1.markdown("##### Paires les plus fréquentes")
        c1.dataframe(pd.DataFrame(A.paires_frequentes(h, 20), columns=["Numéro", "Avec", "Tirages ensemble"]),
                     hide_index=True, width="stretch")
        c2.markdown("##### Triplets les plus fréquents")
        c2.dataframe(pd.DataFrame(A.triplets_frequents(h, 20), columns=["N°1", "N°2", "N°3", "Tirages ensemble"]),
                     hide_index=True, width="stretch")
    with t4:
        pj = A.paires_jamais_sorties(h)
        tc = A.triplets_compte(h)
        c1, c2 = st.columns(2)
        with c1:
            U.afficher(chiffre("Paires jamais sorties", f"{len(pj)} sur 780",
                               ", ".join(f"{a}-{b}" for a, b in pj[:30])))
        with c2:
            U.afficher(chiffre("Triplets jamais sortis", f"{entier(tc['jamais'])} sur {entier(tc['total'])}",
                               f"{entier(tc['sortis'])} triplets sont déjà sortis au moins une fois"))
        avec = U.choisir_numeros("ed_trip", "Voir des triplets jamais sortis contenant ces numéros", maxi=2,
                                 options=range(1, 41), hasard=False)
        st.dataframe(pd.DataFrame(A.triplets_jamais_sortis(h, avec, 100), columns=["N°1", "N°2", "N°3"]),
                     hide_index=True, width="stretch", height=250)
    with t5:
        g = U.choisir_numeros("ed_stat", "Votre grille (6 numéros)", maxi=6, mini=6, options=range(1, 41))
        d = choisir_dreams("stat", "N°Dream")
        if g and d:
            a = analyser_grille(h, g, d[0], R, tables=tables(h))
            att = E.attendus_par_niveau(len(h), R)
            st.bar_chart(pd.DataFrame({"Bons éléments": [str(k) for k in range(8)],
                                       "Votre grille": a.comptes, "Moyenne au hasard": att}).set_index("Bons éléments"),
                         color=[U.ORANGE, U.BLEU], stack=False)
    with t6:
        page_gains_reels(h)


def page_gains_reels(h):
    """Gains réellement versés par rang à chaque tirage (6.9)."""
    if np.isnan(h.gains["r3"]).all():
        st.warning("Le fichier FDJ importé ne contient pas les gains par tirage : cette rubrique est désactivée "
                   "plutôt que d'inventer des montants.")
        return
    c1, c2, c3 = st.columns(3)
    debut = c1.date_input("Du", max(h.dates[0], h.dates[-1] - timedelta(days=90)), h.dates[0], h.dates[-1],
                          format="DD/MM/YYYY", key="ed_gr_du")
    fin = c2.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key="ed_gr_au")
    rangs = c3.multiselect("Rangs", list(range(1, 7)), list(range(1, 7)), key="ed_gr_rangs",
                           format_func=lambda r: f"Rang {r}")
    lignes = []
    for i in range(len(h) - 1, -1, -1):
        d = h.dates[i]
        if not debut <= d <= fin:
            continue
        l = {"Date": d.strftime("%d/%m/%Y"), "Tirage": " ".join(map(str, h.numeros(i))) + f" + {int(h.dreams[i])}"}
        for r in rangs:
            g_eu, g_fr, rap = h.gain(f"g{r}_eu", i), h.gain(f"g{r}_fr", i), h.gain(f"r{r}", i)
            l[f"R{r} gagnants (Europe)"] = None if g_eu is None else int(g_eu)
            if g_fr is not None:
                l[f"R{r} dont France"] = int(g_fr)
            if r in (1, 2):
                rente = R.rente(r, d)
                l[f"R{r} gain"] = (f"{euros(rap, 0)}/mois pendant {rente['annees']} ans" if rap and rap < 1_000_000
                                   else euros(rap) if rap else "pas de gagnant")
            else:
                l[f"R{r} gain"] = euros(rap) if rap is not None else ""
        lignes.append(l)
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=420)
    st.caption("Les rentes sont affichées en mensualité et durée, pas en capital. Source : fichier historique FDJ.")


def page_quasi(h):
    U.bandeau("Quasi-répétitions", "Les couples de tirages qui partagent beaucoup d'éléments (numéros + N°Dream), "
                                   "et les grilles sorties plusieurs fois à l'identique.")
    mini = st.select_slider("Bons éléments minimum", [4, 5, 6, 7], 5, key="ed_qr_min")
    q = A.quasi_repetitions(h, mini)
    ident = A.grilles_identiques(h)
    c1, c2 = st.columns(2)
    with c1:
        U.afficher(chiffre(f"Couples à {mini} bons éléments ou plus", str(len(q)), info_historique(h)))
    with c2:
        U.afficher(chiffre("Grilles sorties plusieurs fois à l'identique", str(len(ident))))
    for x in ident:
        st.write(f"{' '.join(map(str, x[0]))} + {x[1]} : " + ", ".join(d.strftime("%d/%m/%Y") for d in x[2]))
    st.dataframe(pd.DataFrame([{"Bons éléments": x.elements, "Tirage 1": x.date_1.strftime("%d/%m/%Y"),
                                "Tirage 2": x.date_2.strftime("%d/%m/%Y"), "Écart (jours)": x.ecart_jours,
                                "Numéros communs": " ".join(map(str, x.communs)),
                                "N°Dream identique": "oui" if x.dream_identique else "non"} for x in q[:500]]),
                 hide_index=True, width="stretch", height=420)


def page_regles(h):
    U.bandeau("Règles et avertissements", "Règles d'EuroDreams vérifiées dans le règlement officiel FDJ.")
    for x in S.avertissements(R, len(h)):
        st.info(x)
    st.caption(S.AIDE)
    st.markdown("#### Corrélation avec les tirages précédents")
    st.markdown("- Un élément est corrélé s'il est égal à un numéro du dernier EuroDreams, du dernier EuroMillions "
                "ou du dernier Loto (principal, puis second tirage) publiés **avant** le jour du tirage, ou à ce "
                "numéro ±1 (réglable 0, 1 ou 2). Le N°Dream est comparé au N°Dream, aux étoiles et au numéro Chance.\n"
                "- Les historiques Loto et EuroMillions viennent des fichiers officiels FDJ et se mettent à jour tout "
                "seuls après chaque tirage.\n"
                "- Mesure sur tout l'historique : les vrais tirages ne sont pas plus corrélés que des grilles au hasard, "
                "et le taux de petits gains ne dépend pas du nombre d'éléments corrélés. Ce filtre ne change pas les "
                "chances de gagner (voir Étude des comportements, onglet Corrélation).")
    st.markdown("#### Le jeu")
    st.markdown(f"- Une grille : {R.numeros_tires} numéros parmi {R.numeros_total} et 1 N°Dream parmi "
                f"{R.dreams_total} (tiré à part). Mise : {euros(R.mise)} par grille et par tirage.\n"
                f"- Tirages le lundi et le jeudi (jours fériés compris), vers {heure(R.heure_tirage)}. Prise de jeu "
                f"jusqu'à {heure(R.heure_limite_jeu)}, résultats en ligne vers {heure(R.heure_resultats)}.\n"
                f"- {entier(R.combinaisons)} combinaisons possibles : 1 chance sur {entier(R.combinaisons)} pour le "
                "rang 1, 1 chance sur 4,66 de gagner quelque chose.\n"
                "- Depuis le 2 octobre 2025 : nouveau tableau de lots (rang 3 revalorisé à environ 500 €) et "
                "« Super Tirages » avec une cagnotte qui peut porter le rang 1 au-delà de 20 000 € par mois.")
    st.markdown("#### Rangs de gains")
    b = R.bareme(date.today())
    lignes = []
    for r, d in sorted(R.rangs.items()):
        rente = b.get(f"rente_rang{r}")
        gain = (f"rente de {euros(rente['mensualite'], 0)} par mois pendant {rente['annees']} ans "
                f"(garantie jusqu'à {rente['limite_gagnants']} gagnants)" if rente else
                euros(b['fixe'][r]) if r in (b.get("fixe") or {}) else
                f"variable (environ {euros(b['estimation'][r], 0)} en moyenne)")
        lignes.append({"Rang": r, "Combinaison": d["libelle"], "Gain": gain,
                       "1 chance sur": f"{1 / R.probabilite_rang(r):,.1f}".replace(",", " ").replace(".", ",")})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.markdown("#### Grilles multiples (option)")
    st.dataframe(pd.DataFrame([{"Numéros cochés": n, **{f"{d} N°Dream": euros(R.prix(n, d)) if d in v else "—"
                                                        for d in range(1, 6)}}
                               for n, v in R.multiples_possibles().items()]), hide_index=True, width="stretch")
    st.markdown("#### Méthode de rareté historique")
    s = R.seuils(prochain_tirage())
    js = JOURS_PRESETS
    st.markdown("Une grille est comparée à chaque tirage passé : combien de numéros en commun (0 à 6), et est-ce "
                "le même N°Dream ? Pour chaque cas, une règle : Indifférent, Rejeter, ou accepté seulement si le "
                "tirage date d'au moins T4, T5 ou N jours.\n\n"
                "**Ma méthode** (cahier des charges) : 7 et 6 éléments rejetés, 5 éléments seulement après T5 jours, "
                "4 éléments seulement après T4 jours (éléments = bons numéros + 1 si même N°Dream).\n\n"
                f"**Seuils au choix**, tous modifiables : mes seuils (au {s.reference:%d/%m/%Y} : T4 = {s.t4} jours, "
                f"T5 = {s.t5} jours, un peu plus longs à chaque tirage) ; Souple {js['souple'][0]} / "
                f"{js['souple'][1]} jours ; Moyen {js['moyen'][0]} / {js['moyen'][1]} jours ; Strict "
                f"{js['strict'][0]} / {js['strict'][1]} jours. Souple, Moyen et Strict viennent de l'historique "
                "EuroDreams (durée entre deux tirages ayant eu 4 ou 5 bons éléments).\n\n"
                "Ces règles et le barème sont dans `config/eurodreams.yaml` et peuvent être modifiés.")


# --- point d'entrée ----------------------------------------------------------------------------------

# Palette EuroDreams (violet et rose), posée par-dessus celle du Keno quand on choisit ce jeu
CSS_ED = """
<style>
:root { --bleu-nuit:#2b0a4a; --bleu:#6a1b9a; --orange:#d81b60; --jaune:#ffc629; --gagne:#ff4fa3; --gagne-texte:#fff; }
.stApp { background:#f8f3fc; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#2b0a4a 0%,#5b1580 100%) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(255,154,213,.22) !important; box-shadow:inset 4px 0 0 #ff9ad5 !important; }
.bandeau { background:linear-gradient(110deg,#2b0a4a 0%,#6a1b9a 60%,#c2185b 100%) !important; }
.boule.tiree, .boule.trouve { background:radial-gradient(circle at 35% 30%,#b47cff 0%,#6a1b9a 60%,#2b0a4a 100%) !important;
  color:#fff !important; }
.gagne:has(.dream) { filter:drop-shadow(0 0 4px #6a1b9a) drop-shadow(0 0 1px #6a1b9a); }
.gagne:has(.dream) > .boule { box-shadow:0 0 0 2px #fff, 0 0 0 4px #6a1b9a !important; }
.gagne:has(.dream)::after { background:#6a1b9a; }
.carte { border-top:3px solid #e3b5f0; }
.logo-keno.ed { font-size:1.5rem; white-space:nowrap; }
.bandeau:after { background:radial-gradient(circle,#ff9ad5 0%,rgba(216,27,96,.35) 55%,transparent 72%) !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button {
  background:linear-gradient(90deg,#c2185b,#e91e63) !important; }
.stButton > button[kind="secondary"] { border-color:#e3c8f2 !important; }
.stTabs [aria-selected="true"] { background:#6a1b9a !important; }
div[class*="st-key-grille"] button[kind^="pills"] { border-color:#e3c8f2; }
div[class*="st-key-grille"] button[kind="pills"]:hover { border-color:#6a1b9a; background:#f4ebfb; }
div[class*="st-key-grille"]:not([class*="st-key-grille-dream"]):not([class*="st-key-grille-rouge"]) button[kind="pillsActive"] {
  background:radial-gradient(circle at 35% 30%,#b47cff 0%,#6a1b9a 60%,#2b0a4a 100%) !important;
  color:#fff !important; box-shadow:0 2px 6px rgba(106,27,154,.45) !important; }
div[class*="st-key-grille"]:not([class*="st-key-grille-dream"]):not([class*="st-key-grille-rouge"]) button[kind="pillsActive"] p { color:#fff !important; }
</style>
"""


def afficher():
    st.markdown(CSS_ED, unsafe_allow_html=True)
    derniere = st.session_state.get("ed_maj_heure")
    if derniere is None or datetime.now() - derniere > timedelta(minutes=20):
        # à l'ouverture, puis toutes les 20 minutes : rien n'est téléchargé si aucun tirage n'est attendu
        with st.spinner("Vérification des nouveaux tirages EuroDreams, Loto et EuroMillions..."):
            with cnx() as c:
                r = H.mettre_a_jour(c)
                if r is not None or derniere is None:
                    st.session_state.ed_maj = r
                st.session_state.ed_maj_autres = AJ.mettre_a_jour(c)
        st.session_state.ed_maj_heure = datetime.now()
        st.session_state.ed_maj_faite = True
    st.session_state.setdefault("ed_page", "Accueil")
    garder_reglages(st.session_state["ed_page"])
    h = hist()
    with st.sidebar:
        U.afficher('<div class="logo-keno ed">EURO<span>DREAMS</span></div>')
        page = st.radio("Menu EuroDreams", list(PAGES), format_func=PAGES.get, key="ed_page",
                        label_visibility="collapsed")
        st.set_page_config(page_title=f"{page} · EuroDreams", page_icon="🌙")
        st.divider()
        st.caption(f"Historique : {info_historique(h)}")
        st.caption(f"Tirages lundi et jeudi · jeu jusqu'à {heure(R.heure_limite_jeu)}")
        st.caption(S.AIDE)
    if not len(h):
        st.error("Aucun tirage EuroDreams en base. Importez le fichier historique FDJ depuis l'accueil.")
        page_accueil(h)
        return
    {"Repères du jour J": page_jour_j,
     "Accueil": page_accueil, "Recherche de tirages": page_recherche, "Analyser une grille": page_analyse,
     "Rétro-test d'un tirage passé": page_retro, "Étude des comportements": page_etude,
     "Générateur de grilles": page_generateur, "Mes grilles jouées": page_grilles,
     "Bilan": lambda h_: B.page_bilan("EuroDreams", "ed"), "Statistiques": page_stats,
     "Quasi-répétitions": page_quasi, "Règles et avertissements": page_regles}[page](h)
