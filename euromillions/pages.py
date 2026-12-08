"""Pages Streamlit de la rubrique EuroMillions. Appelée par app.py quand le jeu choisi est EuroMillions.
Même présentation que la rubrique EuroDreams. Tous les filtres et toutes les règles sont facultatifs :
ils sont sur « Indifférent » au départ et chacun peut être ajouté ou retiré."""
from __future__ import annotations

import html
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from keno import bilan as B
from keno import motifs as K
from keno import ui as U
from keno.config import charger_regles as charger_regles_keno

from . import analyses as A
from . import correlation as C
from . import etude as E
from . import export as X
from . import historique as H
from . import moyenne as MY
from . import optimum as O
from . import suivi as S
from .config import COMBOS, charger_regles, nom_combo
from .db import connecter
from .generateur import (zones_motifs, NON_APPLICABLES, THEMES, CriteresEM, compter_restantes, controler_grille, controler_lot, generer,
                         groupes_etoiles, groupes_numeros, retards_etoiles)
from .moteur import (CASES, METHODE_MOYENNE, NIVEAUX, SANS_LIMITE, ReglesRarete, TablesRarete, analyser_grille, charger_historique, gains_historiques,
                     grilles_valides, montant, montant_etoile_plus, nom_case, prereglages, retro_test,
                     variantes_proches, zones_niveaux, ma_methode_moyenne)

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
METHODE_1ER_DEC = "Ma méthode du 1er décembre 2026"
AUCUNE_REGLE = "Indifférent (aucune règle)"
PERSO = "Personnalisé (mes propres réglages)"
VERT, OR = "#0b6b4c", "#d4a017"      # couleurs des graphiques EuroMillions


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


def txt(nums) -> str:
    return " ".join(str(int(n)) for n in nums)


def prochain_tirage(maintenant: Optional[datetime] = None) -> date:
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


def cle_hist() -> str:
    with cnx() as c:
        n, d = c.execute("SELECT COUNT(*), MAX(date_tirage) FROM em_tirages").fetchone()
        g = c.execute("SELECT COUNT(r21) FROM em_tirages").fetchone()[0]
    return f"{n}-{d}-{g}"


def hist():
    return _historique(cle_hist())


@st.cache_resource(show_spinner=False, max_entries=16)
def _tables(cle: str, _h):
    return TablesRarete.depuis(_h)


def tables(h):
    """Paires et triplets déjà sortis, calculés sur l'historique donné (éventuellement coupé à une date)."""
    return _tables(f"{len(h)}-{h.dates[0] if len(h) else ''}-{h.dates[-1] if len(h) else ''}", h)


@st.cache_resource(show_spinner=False)
def _autres(cle: str):
    with cnx() as c:
        return C.charger_autres(c)


def autres() -> C.AutresTirages:
    """Historiques EuroDreams et Loto (pour le filtre de corrélation)."""
    with cnx() as c:
        try:
            cle = "-".join(str(x) for x in c.execute(
                "SELECT (SELECT COUNT(*) FROM ed_tirages), (SELECT MAX(date_tirage) FROM ed_tirages), "
                "(SELECT COUNT(*) FROM ed_loto), (SELECT MAX(date_tirage) FROM ed_loto)").fetchone())
        except Exception:      # tables EuroDreams pas encore créées
            cle = "vide"
        try:                   # historique complet de la rubrique Loto
            cle += "-loto-" + "-".join(str(x) for x in c.execute(
                "SELECT COUNT(*), MAX(date_tirage) FROM loto_tirages").fetchone())
        except Exception:
            pass
    return _autres(cle)


@st.cache_data(show_spinner=False)
def _prereglages(cle: str):
    return prereglages(hist(), R)


def presets(h) -> Dict[str, dict]:
    return _prereglages(f"{len(h)}-{h.dates[-1] if len(h) else ''}")


@st.cache_data(show_spinner=False)
def _zones(cle: str, T: date, cle_autres: str):
    return MY.calculer_zones(hist(), T, autres())


def zones(T: date) -> MY.ZonesTirages:
    """Zones habituelles des vrais tirages d'avant T (préréglage « Moyenne des tirages »)."""
    a = autres()
    return _zones(cle_hist(), T, f"{len(a.ed)}-{len(a.loto)}")


@st.cache_data(show_spinner=False)
def _zones_opt(cle: str, T: date):
    return O.calculer_zones(hist(), T)


def zones_opt(T: date) -> O.ZonesOptimum:
    """Zones de la méthode optimum (délais de retour des groupes, limites par mois) pour le tirage visé T."""
    return _zones_opt(cle_hist(), T)


def boules(numeros, etoiles=(), trouves=(), etoiles_trouvees=(), petite: bool = False, style: str = "tiree") -> str:
    t, te = set(trouves), set(etoiles_trouvees)
    cls = " petite" if petite else ""
    out = '<div class="boules">' + "".join(
        U.boule_span(n, ("tiree" if n in t else style) + cls, n in t) for n in sorted(numeros))
    if len(etoiles):
        out += '<span class="sep-etoile">★</span>'
        out += "".join(U.boule_span(e, "etoile" + cls, e in te) for e in sorted(etoiles))
    return out + "</div>"


def ligne_tirage(d: date, numeros, etoiles, trouves=(), etoiles_trouvees=(), score: str = "", extra: str = "") -> str:
    return (f'<div class="tirage"><div class="date">{d:%d/%m/%Y}<small>{JOURS[d.weekday()]}</small></div>'
            f'{boules(numeros, etoiles, trouves, etoiles_trouvees, petite=True)}'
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
    return f"{entier(len(h))} tirages utilisés, du {h.dates[0]:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y}"


def rappel_independance(h):
    st.caption("ℹ️ " + S.avertissements(R, len(h))[0])


def choisir_etoiles(cle: str, titre: str = "Étoiles", maxi: int = 2, mini: int = 0) -> List[int]:
    """Étoiles à cliquer (1 à 12). Renvoie la liste triée, vide si le nombre ne convient pas."""
    with st.container(key=f"grille-etoile-{cle}"):
        v = st.pills(titre, list(range(1, R.etoiles_max + 1)), selection_mode="multi", key=f"et_{cle}")
    v = sorted(int(x) for x in (v or []))
    if len(v) > maxi:
        st.error(f"{len(v)} étoiles choisies : {maxi} au maximum.")
        return []
    if mini and 0 < len(v) < mini:
        st.caption(f"{len(v)} étoile(s) : il en faut au moins {mini}.")
        return []
    return v


def vider_etoiles(cle: str):
    st.session_state.pop(f"et_{cle}", None)


def telechargements(feuilles: dict, nom: str, cle: str):
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Exporter en Excel", X.vers_excel(feuilles), f"{nom}.xlsx", key=f"{cle}_xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c2.download_button("Exporter en CSV", X.vers_csv(feuilles), f"{nom}.csv", key=f"{cle}_csv", mime="text/csv",
                       width="stretch")


# --- réglages de la méthode de rareté -------------------------------------------------------------
#
# Deux jeux de réglages indépendants, gardés quand on change de rubrique :
#   « em_c »  critères d'Analyser une grille et du Générateur (aucune règle au départ) ;
#   « em_m »  méthode testée par le Rétro-test et l'Étude (ma méthode du 1er décembre au départ).
# Choisir un préréglage remplit T4, T5 et le tableau des cas ; changer ensuite un jour ou une case fait
# passer le préréglage sur « Personnalisé ». Rien n'est imposé : « Tout sur Indifférent » retire tout.

CHOIX_CASE = ["indifferent", "rejeter", "T4", "T5", "jours"]
NOMS_CHOIX = {"indifferent": INDIF, "rejeter": "Rejeter", "T4": "Accepté si ≥ T4 jours",
              "T5": "Accepté si ≥ T5 jours", "jours": "Accepté si ≥ N jours"}
PREFIXES_PAGES = {"em_c_": ("Analyser une grille", "Générateur de grilles"),
                  "sel_em_c_": ("Analyser une grille", "Générateur de grilles"),
                  "et_c_": ("Analyser une grille", "Générateur de grilles"),
                  "em_g_": ("Générateur de grilles",),
                  "em_jj_": ("Repères du jour J",),
                  "em_m_": ("Rétro-test d'un tirage passé", "Étude des comportements")}


def garder_reglages(page: str):
    """Streamlit oublie la valeur d'un widget qui n'est pas affiché : on recopie les réglages des
    rubriques qui ne sont pas à l'écran pour les retrouver au retour."""
    for k in list(st.session_state):
        for pref, pages in PREFIXES_PAGES.items():
            if str(k).startswith(pref) and page not in pages:
                st.session_state[k] = st.session_state[k]


def appliquer_preset(p: str, nom: str):
    pr = presets(hist()).get(nom)
    if pr is None:
        return
    st.session_state[f"{p}_preset"] = nom
    st.session_state[f"{p}_t4"], st.session_state[f"{p}_t5"] = int(pr["t4"]), int(pr["t5"])
    for k, s in CASES:
        v = pr["cases"].get((k, s), "indifferent")
        if isinstance(v, int):
            st.session_state[f"{p}_casej_{k}_{s}"] = v
            v = "jours"
        st.session_state[f"{p}_case_{k}_{s}"] = v
    st.session_state[f"{p}_niv"] = bool(pr.get("niveaux"))


def _cinq_moyenne(p: str):
    """Case « Comparer aussi 5 éléments » : les 3 cases de 5 éléments passent sur Indifférent, ou reviennent au rejet."""
    v = "indifferent" if st.session_state[f"{p}_niv5"] else "rejeter"
    for k, s in NIVEAUX[5]:
        st.session_state[f"{p}_case_{k}_{s}"] = v
    _perso(p)


def niveaux_compares(cases: dict) -> tuple:
    """Niveaux comparés à la moyenne des vrais tirages : tous ceux de 6 à 0 qui ne sont pas rejetés d'office."""
    return tuple(k for k in range(6, -1, -1)
                 if not (k in NIVEAUX and all(cases.get(c) == "rejeter" for c in NIVEAUX[k])))


def _liste_niv(n) -> str:
    n = [str(x) for x in n]
    return ", ".join(n[:-1]) + " et " + n[-1] if len(n) > 1 else (n[0] if n else "aucun")


def resume_rarete(p: str) -> str:
    """Une phrase simple : la règle de rareté en service."""
    ss = st.session_state
    cases = {c: ss.get(f"{p}_case_{c[0]}_{c[1]}", "indifferent") for c in CASES}
    if all(v == "indifferent" for v in cases.values()):
        return "**En service : aucune règle de rareté.** Le passé de la grille n'est pas pris en compte."
    if ss.get(f"{p}_niv"):
        rej = [k for k in sorted(NIVEAUX, reverse=True) if all(cases.get(c) == "rejeter" for c in NIVEAUX[k])]
        txt = (f"**En service : Ma méthode.** {_liste_niv(rej)} éléments communs avec un tirage passé : grille "
               f"rejetée. {_liste_niv(niveaux_compares(cases))} éléments : comparés à la moyenne des vrais tirages.")
        if any(v not in ("indifferent", "rejeter") for v in cases.values()):
            txt += " Quelques cases ont été retouchées à la main (voir le détail)."
        return txt
    r6 = ma_methode_moyenne(O.REJETS_OPTIMUM)
    if all(cases[c] == r6.get(c, "indifferent") for c in cases):
        return ("**En service : rejet à 6 éléments (Méthode optimum).** 7 et 6 éléments communs avec un tirage passé "
                "(5 numéros + 2 étoiles, 5 + 1, 4 + 2) : grille rejetée. 5 éléments n'est pas rejeté : il passe par "
                "le délai de retour des groupes de 5 éléments.")
    nom = ss.get(f"{p}_preset")
    if nom in (METHODE_1ER_DEC, "Ma méthode de novembre 2026"):
        return f"**En service : {nom}** (ancienne méthode, voir le détail)."
    return "**En service : règles personnalisées** (voir le détail)."


def initialiser_rarete(p: str, defaut: str):
    if f"{p}_preset" not in st.session_state:
        appliquer_preset(p, defaut)
    for k, s in CASES:
        st.session_state.setdefault(f"{p}_case_{k}_{s}", "indifferent")
        st.session_state.setdefault(f"{p}_casej_{k}_{s}", 365)
    st.session_state.setdefault(f"{p}_t4", int(R.brut["rarete"]["t4"]))
    st.session_state.setdefault(f"{p}_t5", int(R.brut["rarete"]["t5"]))
    st.session_state.setdefault(f"{p}_niv", False)


def _preset_change(p: str):
    nom = st.session_state[f"{p}_preset"]
    if nom != PERSO:
        appliquer_preset(p, nom)


def _perso(p: str):
    st.session_state[f"{p}_preset"] = PERSO


def bloc_rarete(h, p: str, defaut: str = AUCUNE_REGLE, avec_reference: bool = True,
                ouvert: bool = False, plat: bool = False,
                reference_fixe: Optional[date] = None) -> Tuple[ReglesRarete, date, dict]:
    """Seuils T4 / T5 et tableau des règles case par case. Renvoie (règles, date de référence, options
    pour le rétro-test et l'étude)."""
    initialiser_rarete(p, defaut)
    auto = reference_fixe or prochain_tirage()
    reference = auto
    titre = "⚙️  Méthode de rareté (comparaison avec les tirages passés)"
    if plat:
        st.markdown(f"**{titre}**")
    pr = presets(h)
    noms = list(pr) + [PERSO]
    if st.session_state[f"{p}_preset"] not in noms:
        st.session_state[f"{p}_preset"] = PERSO
    with (st.container() if plat else st.expander(titre, expanded=ouvert)):
        st.markdown(resume_rarete(p))
        if p in ("em_c", "ed_c"):
            st.caption("Pour changer de méthode, utilise les boutons en haut de la page : « Ma méthode », « Moyenne "
                       "des tirages », « Méthode optimum » ou « Tout sur Indifférent ». Ici, tu n'as rien à régler.")
        else:
            bh0, bh1, _ = st.columns([1, 1, 2])
            bh0.button("Ma méthode", key=f"btn_{p}_moy", on_click=appliquer_preset, args=(p, METHODE_MOYENNE),
                       width="stretch", type="primary" if st.session_state.get(f"{p}_preset") == METHODE_MOYENNE
                       else "secondary", help="7, 6 et 5 éléments rejetés ; 4, 3, 2, 1 et 0 comparés à la moyenne.")
            bh1.button("Tout sur Indifférent", key=f"btn_{p}_indif", on_click=appliquer_preset,
                       args=(p, AUCUNE_REGLE), width="stretch", help="Retire toutes les règles de rareté.",
                       type="primary" if st.session_state.get(f"{p}_preset") == AUCUNE_REGLE else "secondary")
        detail = st.toggle("Voir le détail et les méthodes avancées", key=f"{p}_avance",
                           help="Le tableau case par case, les seuils T4 / T5 et les anciennes méthodes. "
                                "Facultatif : la méthode fonctionne sans y toucher.")
        if not detail:
            st.markdown(f"<style>div.st-key-{p}_detail {{ display:none !important; }}</style>", unsafe_allow_html=True)
        with st.container(key=f"{p}_detail"):
            st.info("**Comment ça marche.** On compare la grille à chaque tirage passé : combien de **bons numéros** "
                    "(0 à 5) et de **bonnes étoiles** (0 à 2) en commun ? Pour chacun des 18 cas, vous choisissez :\n"
                    "- **Indifférent** : ce cas ne compte pas (c'est le réglage de départ) ;\n"
                    "- **Rejeter** : un seul tirage passé dans ce cas suffit à écarter la grille ;\n"
                    "- **Accepté si ≥ T4 / T5 / N jours** : ce cas est accepté seulement si le tirage date d'au "
                    "moins ce nombre de jours (un tirage plus récent écarte la grille).\n\n"
                    "**T4** et **T5** sont deux durées en jours (T4 sert d'habitude pour 4 bons éléments, T5 pour 5). "
                    "Un **bon élément** = un bon numéro ou une bonne étoile : 3 bons numéros + 1 bonne étoile = "
                    "4 bons éléments. Ces règles sont **facultatives** : vous pouvez les ajouter ou les retirer à "
                    "tout moment.\n\n"
                    "**Ma méthode** : 7, 6 et 5 éléments communs font rejeter la grille. Pour 4, 3, 2, 1 et 0 "
                    "éléments, on compte les tirages passés de la grille à chaque niveau, et on compare à ce "
                    "qu'ont eu les vrais tirages : la grille est gardée si elle est dans la normale (la zone où "
                    "sont 80 % des vrais tirages). Les méthodes du 1er décembre et de novembre restent en option.")
            st.markdown("**Méthodes avancées (anciennes versions)**")
            b1, b2, _ = st.columns([1, 1, 2])
            b1.button("Méthode du 1er décembre", key=f"btn_{p}_methode", on_click=appliquer_preset,
                      args=(p, METHODE_1ER_DEC), width="stretch",
                      help="Ancienne règle : 7, 6 et 5 éléments rejetés ; 4 éléments seulement après T4 jours "
                           "(365 jours).")
            b2.button("Méthode de novembre", key=f"btn_{p}_nov", on_click=appliquer_preset,
                      args=(p, "Ma méthode de novembre 2026"), width="stretch",
                      help="7 et 6 éléments rejetés ; 5 éléments seulement après 18 ans ; 4 éléments seulement "
                           "après 10 ans.")
            if reference_fixe is not None:
                st.caption(f"Date de référence : {date_longue(reference_fixe)} (le tirage visé, choisi en haut de la page). "
                           "L'âge d'un tirage est compté en jours jusqu'à cette date.")
            elif avec_reference:
                c1, c2 = st.columns(2)
                mode_ref = c1.radio("Date de référence", ["Prochain tirage", "Choisir une date"], horizontal=True,
                                    key=f"{p}_ref_mode", help="L'âge d'un tirage est compté en jours jusqu'à cette date.")
                if mode_ref == "Choisir une date":
                    reference = c2.date_input("Date de référence choisie", auto, format="DD/MM/YYYY", key=f"{p}_ref")
                else:
                    c2.markdown(f"<div style='padding-top:1.9rem'>{date_longue(auto)} (défaut)</div>",
                                unsafe_allow_html=True)
            st.markdown("**Préréglage et seuils T4 / T5**")
            c1, c2, c3 = st.columns([2.4, 1, 1])

            def libelle(nom):
                if nom == PERSO or nom not in pr:
                    return nom
                x = pr[nom]
                return f"{nom} : T4 = {entier(x['t4'])} j, T5 = {entier(x['t5'])} j" if x["cases"] else nom

            c1.selectbox("Préréglage", noms, key=f"{p}_preset", on_change=_preset_change, args=(p,),
                         format_func=libelle,
                         help="Choisir un préréglage remplit T4, T5 et le tableau des cas ci-dessous. Les seuils "
                              "« tirés de l'historique » viennent des durées réellement observées entre deux tirages "
                              "EuroMillions qui ont eu 4 (pour T4) ou 5 et plus (pour T5) bons éléments en commun : le "
                              "plus petit écart, le plus grand, le milieu des deux (arrondi en bas ou en haut), et deux "
                              "seuils intermédiaires. Changez un jour ou une case : le réglage passe en « Personnalisé ».")
            t4 = int(c2.number_input("T4 (jours)", 0, 20000, key=f"{p}_t4", on_change=_perso, args=(p,),
                                     help="Durée minimum, en jours, pour accepter un cas réglé sur « T4 »."))
            t5 = int(c3.number_input("T5 (jours)", 0, 20000, key=f"{p}_t5", on_change=_perso, args=(p,),
                                     help="Durée minimum, en jours, pour accepter un cas réglé sur « T5 »."))
            nom = st.session_state[f"{p}_preset"]
            if nom in pr:
                st.caption(pr[nom]["aide"])
            st.markdown("**Règles par cas** (une ligne par nombre de bons numéros, une colonne par nombre de bonnes "
                        "étoiles)")
            larg = [1.5, 2.1, 0.8, 2.1, 0.8, 2.1, 0.8]
            entete = st.columns(larg)
            for j, s in ((1, 2), (3, 1), (5, 0)):
                entete[j].caption("+ 2 bonnes étoiles" if s == 2 else "+ 1 bonne étoile" if s == 1 else "+ aucune étoile")
            cases: dict = {}
            for k in range(5, -1, -1):
                cols = st.columns(larg)
                cols[0].markdown(f"<div style='padding-top:.45rem;font-weight:700'>{k} bon{'s' if k > 1 else ''} "
                                 f"numéro{'s' if k > 1 else ''}</div>", unsafe_allow_html=True)
                for j, s in ((1, 2), (3, 1), (5, 0)):
                    cle = f"{p}_case_{k}_{s}"
                    v = cols[j].selectbox(nom_case(k, s), CHOIX_CASE, key=cle, format_func=NOMS_CHOIX.get,
                                          label_visibility="collapsed", on_change=_perso, args=(p,),
                                          help=f"{nom_case(k, s)} = {k + s} bon(s) élément(s)")
                    if v == "jours":
                        n = int(cols[j + 1].number_input(f"N jours ({k}+{s})", 0, 20000, key=f"{p}_casej_{k}_{s}",
                                                         label_visibility="collapsed", on_change=_perso, args=(p,)))
                        cases[(k, s)] = n
                    elif v != "indifferent":
                        cases[(k, s)] = v
            st.caption("Exemple de lecture : « 3 bons numéros + 1 bonne étoile : Accepté si ≥ T4 jours » écarte la "
                       "grille si un tirage de moins de T4 jours a 3 de ses numéros et 1 de ses étoiles.")
            cand = niveaux_compares(cases)
            st.markdown("**Comparaison avec la moyenne des vrais tirages**")
            avec_niv = st.checkbox(f"Comparer {_liste(cand)} éléments communs à la moyenne des vrais tirages",
                                   key=f"{p}_niv", on_change=_perso, args=(p,),
                                   help="Pour chaque niveau, la grille doit avoir un nombre de tirages passés dans la "
                                        "zone où sont 80 % des vrais tirages (chaque vrai tirage d'avant la date est "
                                        "comparé à tous les autres). Les niveaux rejetés d'office dans le tableau ne "
                                        "sont pas comparés : pour comparer aussi 5 éléments, mettez ses 3 cases sur "
                                        "« Indifférent ».")
            if avec_niv:
                st.session_state[f"{p}_niv5"] = all(cases.get(c) is None for c in NIVEAUX[5])
                st.checkbox("Comparer aussi 5 éléments à la moyenne (au lieu de le rejeter d'office)", key=f"{p}_niv5",
                            on_change=_cinq_moyenne, args=(p,),
                            help="Décoché (réglage de départ) : 7, 6 et 5 éléments communs rejettent la grille. Coché : "
                                 "seuls 7 et 6 la rejettent ; 5 éléments est comparé à la normale des vrais tirages, "
                                 "comme 4, 3, 2, 1 et 0 (en général 0 ou 1 tirage).")
            niveaux = cand if avec_niv else ()
            if niveaux and len(h):
                zn = zones_niveaux(h)
                fin = h.avant(reference)
                lignes = []
                for n in niveaux:
                    b, ht, m = zn.zone(fin, n)
                    lignes.append({"Éléments communs": n, "Moyenne des vrais tirages": f"{m:.1f}".replace(".", ","),
                                   "Zone habituelle (80 %)": f"{b} à {ht}" if ht < SANS_LIMITE else "pas assez de tirages"})
                st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    nom = st.session_state[f"{p}_preset"]
    s_ = R.seuils(reference, t4, t5, nom if nom != PERSO else "Personnalisé")
    rr = ReglesRarete(s_, cases, niveaux)
    return rr, reference, {"seuils": {"t4": t4, "t5": t5}, "cases": cases, "niveaux": list(niveaux)}


def _liste(n) -> str:
    n = [str(x) for x in n]
    return ", ".join(n[:-1]) + " et " + n[-1] if len(n) > 1 else (n[0] if n else "aucun")


# --- affichage d'une analyse -----------------------------------------------------------------------

def bandeau_verdict(a, h, controle=None):
    s = a.regles_rarete.seuils
    actives = a.regles_rarete.actives
    raison = a.raison().capitalize() if actives else ("Aucune règle de rareté activée : la grille est valide "
                                                     "par défaut (réglez-les dans la carte « 2. Passé de la grille »).")
    cls, titre = ("ok", "✅  Grille valide") if a.valide else ("ko", "⛔  Grille rejetée")
    U.afficher(f'<div class="verdict {cls}"><h2>{titre} (méthode de rareté)</h2><p>{html.escape(raison)}</p>'
               f'<p style="font-size:.9rem">{info_historique(h)} · référence {a.reference:%d/%m/%Y}'
               + (f' · T4 = {entier(s.t4)} jours · T5 = {entier(s.t5)} jours' if actives else "") + '</p></div>')
    if controle is not None:
        actifs = [l for l in controle if l.ok is not None]
        rates = [l for l in actifs if l.ok is False]
        if not actifs:
            st.info("Autres critères : aucun n'est activé (tous sur « Indifférent »). Réglez-les avec "
                    "« ⚙️ Régler ce bloc » dans les cartes ci-dessous : ils comptent alors dans ce résumé.")
        else:
            t = f"**{len(actifs) - len(rates)} critère(s) respecté(s) sur {len(actifs)}** (les critères sur " \
                "« Indifférent » ne comptent pas)."
            if rates:
                t += " Non respectés : " + " ; ".join(l.critere for l in rates[:5]) + ("…" if len(rates) > 5 else "") + "."
            (st.success if not rates else st.warning)(t)


def afficher_correlation(d: C.DetailCorrel, titre: bool = True):
    if titre:
        st.markdown(f"##### Corrélation avec les tirages précédents : {d.total} élément(s) corrélé(s) sur 7")
    st.dataframe(pd.DataFrame([{"": "🔗" if e.correle else "·", "Élément": e.element,
                                "Corrélé avec": " et ".join(e.liens) if e.liens else "aucune corrélation"}
                               for e in d.elements]), hide_index=True, width="stretch",
                 column_config={"": st.column_config.TextColumn(width=30),
                                "Élément": st.column_config.TextColumn(width=110)})
    st.caption(f"{d.nb_numeros} numéro(s) corrélé(s) sur 5 · {d.nb_etoiles} étoile(s) corrélée(s) sur 2 · "
               f"réglages : {d.regles.resume()}.")


def afficher_analyse(a, h, cle: str, montrer_variante: bool = True, entete: bool = True, etoile_plus: bool = False):
    if entete:
        bandeau_verdict(a, h)
        U.afficher(U.carte("Grille analysée", boules(a.numeros, a.etoiles)))
        st.caption("Règles de rareté appliquées : " + " ; ".join(a.regles_rarete.resume()))
    att = E.attendus_par_niveau(h, R)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        U.afficher(chiffre("Maximum de bons éléments", f"{a.max_communs} / 7"))
    with c2:
        p = a.plus_recent_3
        U.afficher(chiffre("Dernier tirage à 3 bons éléments ou plus", f"{p.date_tirage:%d/%m/%Y}" if p else "aucun",
                           f"il y a {entier(p.age)} jours · {p.elements} bons éléments" if p else ""))
    with c3:
        U.afficher(chiffre("Triplets déjà sortis", str(a.triplets),
                           f"cumul des 10 paires : {a.paires} · paire d'étoiles sortie {a.paire_etoiles} fois"))
    with c4:
        pop = int(A.popularite(np.array([a.numeros]), h.numeros(len(h) - 1) if len(h) else None,
                               np.array([a.etoiles]))[0])
        U.afficher(chiffre("Popularité estimée", f"{pop} / 100", f"{A.classe_popularite(pop)} (estimation)"))
    st.markdown("##### Tirages par nombre de bons éléments, détaillés en numéros + étoiles")
    st.caption("Bon élément = un numéro de votre grille sorti dans ce tirage (bon numéro) ou une de vos étoiles "
               "sortie (bonne étoile). Chaque niveau est découpé en ses combinaisons : par exemple 6 bons éléments "
               "= 5 numéros + 1 étoile ou 4 numéros + 2 étoiles.")
    att_c = E.attendus_par_combo(h, R)
    par_combo = {}
    for k in range(7, -1, -1):
        for c in a.par_niveau.get(k, []):
            par_combo.setdefault(tuple(c.combo), []).append(c)
    rangs_ = []
    for k, combos in E.COMBOS_PAR_NIVEAU.items():
        lk = a.par_niveau.get(k, [])
        rangs_.append({"Bons éléments": f"{k} (total)", "Combinaison": "toutes", "Tirages": len(lk),
                       "Grille au hasard (moyenne)": round(att[k], 2),
                       "Dont bloquants": sum(1 for c in lk if c.bloquant)})
        if len(combos) > 1:
            for kn, s in combos:
                l = par_combo.get((kn, s), [])
                rangs_.append({"Bons éléments": f"   {k}", "Combinaison": f"{kn} numéro(s) + {s} étoile(s)",
                               "Tirages": len(l), "Grille au hasard (moyenne)": round(att_c[(kn, s)], 2),
                               "Dont bloquants": sum(1 for c in l if c.bloquant)})
    st.dataframe(pd.DataFrame(rangs_), hide_index=True, width="stretch", height=35 * (len(rangs_) + 1) + 3)
    st.markdown("##### Détail des tirages passés, par nombre de bons éléments")
    for k, combos in E.COMBOS_PAR_NIVEAU.items():
        lignes = a.par_niveau[k]
        nb_b = sum(1 for c in lignes if c.bloquant)
        decoupe = " · ".join(f"{kn}+{s} : {len(par_combo.get((kn, s), []))}" for kn, s in combos)
        titre = (f"{k} {'bons éléments' if k > 1 else 'bon élément'} : {len(lignes)} tirage(s) ({decoupe})"
                 + (f" · {nb_b} bloquant(s)" if nb_b else ""))
        with st.expander(titre, expanded=bool(nb_b)):
            for kn, s in combos:
                l = par_combo.get((kn, s), [])
                nb_bc = sum(1 for c in l if c.bloquant)
                st.markdown(f"**{nom_combo(kn, s)}** : {len(l)} tirage(s)"
                            + (f" · {nb_bc} bloquant(s)" if nb_bc else "")
                            + f" · grille au hasard : {att_c[(kn, s)]:.2f}".replace(".", ","))
                if not l:
                    st.caption("Aucun tirage.")
                    continue
                df = pd.DataFrame([{"Date": c.date_tirage.strftime("%d/%m/%Y"), "Âge (jours)": c.age,
                                    "Bons numéros": txt(c.communs), "Bonnes étoiles": txt(c.etoiles_communes),
                                    "Statut": "bloquant" if c.bloquant else "accepté"} for c in l])
                total = pd.DataFrame([{"Date": "TOTAL", "Âge (jours)": None, "Bons numéros": f"{len(l)} tirage(s)",
                                       "Bonnes étoiles": "", "Statut": f"{nb_bc} bloquant(s)"}])
                st.dataframe(pd.concat([df, total], ignore_index=True), hide_index=True, width="stretch")
    afficher_bilan(gains_historiques(h, a.numeros, a.etoiles, R, etoile_plus) if etoile_plus else a.bilan, h,
                   f"{cle}_bilan")
    if montrer_variante and a.regles_rarete.actives and not a.valide:
        with st.spinner("Recherche d'une variante valide..."):
            v = variantes_proches(h, a.numeros, a.etoiles, R, a.regles_rarete, a.reference, 3, tables(h))
        st.markdown("##### Variantes valides les plus proches")
        if not v:
            st.info("Aucune variante valide en changeant un ou deux éléments (numéros ou étoiles).")
        for x in v:
            quoi = []
            if x["retires"]:
                quoi.append("numéros " + ", ".join(map(str, x["retires"])) + " → " + ", ".join(map(str, x["ajoutes"])))
            if x["etoiles_retirees"]:
                quoi.append("étoiles " + ", ".join(map(str, x["etoiles_retirees"])) + " → "
                            + ", ".join(map(str, x["etoiles_ajoutees"])))
            U.afficher(f'<div class="tirage">{boules(x["numeros"], x["etoiles"], petite=True)}'
                       f'<span class="legende">{html.escape(" ; ".join(quoi))} · {x["triplets"]} triplet(s) déjà '
                       f'sorti(s) · cumul des paires {x["paires"]}</span></div>')
    telechargements(X.feuilles_analyse(a, R), "analyse_" + "-".join(map(str, a.numeros)) + "_E"
                    + "-".join(map(str, a.etoiles)), cle)


def combinaisons_gagnantes():
    """Les 15 combinaisons gagnantes dans l'ordre du tableau FDJ : 13 rangs EuroMillions, plus 0+2 et 0+1 qui ne
    gagnent qu'avec Étoile+. Renvoie (ordre, rang EuroMillions par combinaison, rang Étoile+ par combinaison)."""
    rg, rg_ep = R.rangs(), R.rangs_etoile_plus()
    inv, inv_ep = {c: r for r, c in rg.items()}, {c: r for r, c in rg_ep.items()}
    ordre = list(rg.values())
    liste_ep = list(rg_ep.values())
    for n, c in enumerate(liste_ep):
        if c not in inv:
            # avant la combinaison Étoile+ suivante qui a un rang EuroMillions, sinon à la fin
            suiv = [x for x in liste_ep[n + 1:] if x in inv]
            ordre.insert(ordre.index(suiv[0]) if suiv else len(ordre), c)
    return ordre, inv, inv_ep


def afficher_bilan(b, h, cle: str):
    """Bilan des gains sur l'historique : gains réellement versés à chaque tirage, Étoile+ compris si choisi."""
    st.markdown("##### Gains que cette grille aurait obtenus sur l'historique")
    combos = sorted({c for d in (R.rangs(R.date_debut), R.rangs(), R.rangs_etoile_plus()) for c in d.values()},
                    key=lambda c: (-c[0], -c[1]))
    with st.expander("Filtres du bilan (période, rangs)"):
        c1, c2, c3 = st.columns(3)
        debut = c1.date_input("Du", h.dates[0], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key=f"{cle}_du")
        fin = c2.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key=f"{cle}_au")
        choisis = c3.multiselect("Combinaisons comptées", combos, combos, key=f"{cle}_rangs",
                                 format_func=lambda c: f"{c[0]} numéro(s) + {c[1]} étoile(s)")
    idx = [i for i, d in enumerate(h.dates) if debut <= d <= fin]
    lignes = [l for l in b.lignes if debut <= l.date_tirage <= fin]
    tab = {}         # EuroMillions : (k, s) -> fois, montant
    tab_ep = {}      # Étoile+ : (k, s) -> fois, montant
    total = total_ep = 0.0
    indicatif = False
    for l in lignes:
        i = h.indice(l.date_tirage)
        for (k, s), n in l.combos.items():
            if (k, s) not in choisis:
                continue
            if R.rang(k, s, l.date_tirage) is not None:
                m, reel = montant(h, i, k, s, R)
                indicatif = indicatif or (not reel and m > 0)
                t = tab.setdefault((k, s), {"fois": 0, "montant": 0.0})
                t["fois"] += n
                t["montant"] += n * m
                total += n * m
            if b.etoile_plus and l.date_tirage >= R.debut_etoile_plus and R.rang_etoile_plus(k, s):
                m_ep = montant_etoile_plus(h, i, k, s, R)[0]
                t = tab_ep.setdefault((k, s), {"fois": 0, "montant": 0.0})
                t["fois"] += n
                t["montant"] += n * m_ep
                total_ep += n * m_ep
    investi = len(idx) * b.prix
    gagne = total + total_ep
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Mises", euros(investi), f"{entier(len(idx))} tirages × {euros(b.prix)} (prix actuel)"))
    with c2:
        U.afficher(chiffre("Gains", euros(gagne), "EuroMillions" + (f" {euros(total)} + Étoile+ {euros(total_ep)}"
                                                                    if b.etoile_plus else "")))
    with c3:
        U.afficher(chiffre("Solde net", euros(gagne - investi), "", couleur_solde(gagne - investi)))
    fmt = {"Montant": st.column_config.NumberColumn(format="%.2f €")}
    if b.etoile_plus:
        # 15 combinaisons gagnantes, comme le tableau FDJ : 13 rangs EuroMillions + 0+2 et 0+1 (Étoile+ seulement)
        ordre, inv, inv_ep = combinaisons_gagnantes()
        st.markdown(f"**Les {len(ordre)} combinaisons gagnantes** (13 rangs EuroMillions ; 0+2 et 0+1 ne "
                    "gagnent qu'avec Étoile+, depuis le 27/09/2016)")
        st.dataframe(pd.DataFrame([{"Combinaison": nom_combo(k, s),
                                    "Rang EuroMillions": str(inv[(k, s)]) if (k, s) in inv else "/",
                                    "Fois": tab.get((k, s), {}).get("fois", 0),
                                    "Montant": tab.get((k, s), {}).get("montant", 0.0),
                                    "Rang Étoile+": str(inv_ep[(k, s)]) if (k, s) in inv_ep else "/",
                                    "Fois Étoile+": tab_ep.get((k, s), {}).get("fois", 0),
                                    "Montant Étoile+": tab_ep.get((k, s), {}).get("montant", 0.0)}
                                   for k, s in ordre]), hide_index=True, width="stretch",
                     height=35 * (len(ordre) + 1) + 3,
                     column_config={**fmt, "Montant Étoile+": st.column_config.NumberColumn(format="%.2f €")})
    else:
        st.markdown("**Les 13 rangs EuroMillions** (cochez Étoile+ pour voir aussi 0+2 et 0+1, qui ne gagnent "
                    "qu'avec cette option)")
        st.dataframe(pd.DataFrame([{"Rang": r, "Combinaison": nom_combo(k, s),
                                    "Fois": tab.get((k, s), {}).get("fois", 0),
                                    "Montant": tab.get((k, s), {}).get("montant", 0.0)}
                                   for r, (k, s) in R.rangs().items()]), hide_index=True, width="stretch",
                     column_config=fmt)
    if indicatif:
        st.caption("Pour quelques tirages, le fichier FDJ ne donne pas le montant (rang sans gagnant, tirage saisi à "
                   "la main) : un montant indicatif moyen est alors utilisé.")
    st.caption("Le rang dépend de la combinaison (bons numéros + bonnes étoiles), avec les règles en vigueur à la date "
               "de chaque tirage (avant le 10/05/2011, 2 numéros + 0 étoile ne gagnait rien). Numéros des rangs : "
               "ordre actuel.")


# --- pages ---------------------------------------------------------------------------------------

def afficher_rapports(rapports, succes: bool = False):
    for r in rapports or []:
        if r.statut == "erreur":
            st.error(r.resume().replace("\n", "  \n"))
        elif r.statut != "ok":
            st.warning(r.resume().replace("\n", "  \n"))
        elif succes:
            st.success(r.resume().replace("\n", "  \n"))


def page_accueil(h):
    U.bandeau("EuroMillions FDJ · analyse et suivi",
              "Tout l'historique depuis le premier tirage du 13 février 2004 : recherche, analyse de grilles, "
              "méthode de rareté facultative, générateur et suivi de vos jeux.")
    afficher_rapports(st.session_state.get("em_maj"))
    c1, c2 = st.columns([3, 2])
    if len(h):
        i = len(h) - 1
        with c1:
            U.afficher(U.carte(f"Dernier tirage · {date_longue(h.dates[i])}", boules(h.numeros(i), h.etoiles_de(i))))
            lignes = []
            rg_jour = R.rangs(h.dates[i])
            ordre, _, inv_ep = combinaisons_gagnantes()
            inv_jour = {c: r for r, c in rg_jour.items()}
            avec_ep = h.dates[i] >= R.debut_etoile_plus
            for k, s in (ordre if avec_ep else list(rg_jour.values())):
                r = inv_jour.get((k, s))
                g_eu, g_fr, rap = ((h.gain(f"g{k}{s}_eu", i), h.gain(f"g{k}{s}_fr", i), h.gain(f"r{k}{s}", i))
                                   if r else (None, None, None))
                ligne = {"Rang": str(r) if r else "/", "Combinaison": f"{k} numéro(s) + {s} étoile(s)",
                         "Gagnants (Europe)": None if g_eu is None else int(g_eu),
                         "Dont France": None if g_fr is None else int(g_fr),
                         "Gain par grille": ((euros(rap) if rap else "pas de gagnant") if rap is not None else "—")
                         if r else "/"}
                if avec_ep:
                    rep = h.gain(f"e{k}{s}_r", i) if (k, s) in inv_ep else None
                    ligne["En plus avec Étoile+"] = (euros(rep) if rep is not None else "—") if (k, s) in inv_ep else "/"
                lignes.append(ligne)
            with st.expander(f"Gains de ce tirage ({len(lignes)} combinaisons gagnantes"
                             + (", dont 0+2 et 0+1 avec Étoile+ seulement)" if avec_ep else ")")):
                st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch",
                             height=35 * (len(lignes) + 1) + 3)
                if all(l["Gagnants (Europe)"] is None for l in lignes):
                    st.caption("Gains pas encore disponibles pour ce tirage (ils arrivent avec le fichier FDJ).")
    p = prochain_tirage()
    with c2:
        U.afficher(chiffre("Prochain tirage", date_longue(p).capitalize(),
                           f"Tirage vers {heure(R.heure_tirage)} · grilles à valider avant {heure(R.heure_limite_jeu)}"))
        if len(h):
            U.afficher(chiffre("Historique", f"{entier(len(h))} tirages",
                               f"du {h.dates[0]:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y}"))
    st.markdown("#### Accès rapide")
    raccourcis = [("🎯", "Analyser une grille"), ("🎲", "Générateur de grilles"), ("⏪", "Rétro-test d'un tirage passé"),
                  ("🎫", "Mes grilles jouées")]
    for col, (icone, nom) in zip(st.columns(4), raccourcis):
        col.button(f"{icone}  {nom}", key=f"em_go_{nom}", on_click=lambda n=nom: st.session_state.update(em_page=n),
                   width="stretch")
    rappel_independance(h)

    st.markdown("#### Historique des tirages")
    with cnx() as c:
        nb_gains = H.gains_importes(c)
    st.caption(f"EuroMillions : {info_historique(h)} · gains FDJ pour {entier(nb_gains)} tirages · "
               f"{autres().info()} (pour le filtre de corrélation). Mise à jour toute seule après chaque tirage "
               f"(mardi et vendredi après {heure(R.heure_resultats)}).")
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Mettre à jour maintenant", type="primary", key="em_maj_btn", width="stretch"):
        with st.spinner("Téléchargement du fichier FDJ..."), cnx() as c:
            afficher_rapports(H.mettre_a_jour(c, forcer=True), succes=True)
        st.cache_data.clear()
    if c2.button("Tout recharger (6 fichiers FDJ)", key="em_maj_complet", width="stretch",
                 help="Relit les 6 fichiers officiels de 2004 à aujourd'hui (gains de chaque tirage, recoupement)."):
        with st.spinner("Téléchargement des 6 fichiers FDJ..."), cnx() as c:
            afficher_rapports(H.mettre_a_jour(c, complet=True), succes=True)
        st.cache_data.clear()
    with st.expander("Importer un fichier FDJ téléchargé à la main"):
        st.markdown(f"Fichier zip ou CSV de la page [historique EuroMillions de la FDJ]({R.brut['historique']['page']}), "
                    "ou fichier texte « AAAA-MM-JJ n1 n2 n3 n4 n5 e1 e2 ». Si un contrôle échoue, rien n'est importé.")
        f = st.file_uploader("Fichier", type=["zip", "csv", "txt"], key="em_import")
        if f is not None and st.button("Importer ce fichier", key="em_import_btn"):
            with cnx() as c:
                r = H.importer_contenu(c, f.getvalue(), f"fichier {f.name}", R)
            afficher_rapports([r], succes=True)
            st.cache_data.clear()
    with st.expander("Comparer un fichier avec l'historique FDJ (recoupement)"):
        st.caption("Compare ligne à ligne un fichier avec les tirages en base. En cas de différence, le fichier "
                   "FDJ l'emporte : rien n'est modifié ici.")
        f = st.file_uploader("Fichier à comparer", type=["txt", "csv", "zip"], key="em_comp")
        if f is not None:
            with cnx() as c:
                r = H.comparer(c, f.getvalue(), f.name)
            msg = (f"{r['lus']} tirages lus : {r['identiques']} identiques, {len(r['differences'])} différent(s), "
                   f"{len(r['absents_base'])} absent(s) de la base, {len(r['absents_fichier'])} tirage(s) en base "
                   f"absent(s) du fichier.")
            (st.success if not r["differences"] and not r["absents_base"] else st.warning)(msg)
            for d, base, fich in r["differences"][:30]:
                st.write(f"{d:%d/%m/%Y} : FDJ {base} · fichier {fich}")
    with st.expander("Saisir un tirage à la main"):
        jour = st.date_input("Date du tirage", R.prochain_jour_de_tirage(h.dates[-1], False) if len(h) else date.today(),
                             format="DD/MM/YYYY", key="em_saisie_date")
        nums = U.choisir_numeros("em_saisie", "Les 5 numéros sortis", maxi=5, mini=5, options=range(1, 51),
                                 hasard=False)
        ets = choisir_etoiles("saisie", "Les 2 étoiles sorties", maxi=2, mini=2)
        if st.button("Enregistrer le tirage", disabled=len(nums) != 5 or len(ets) != 2, key="em_saisie_btn"):
            with cnx() as c:
                r = H.saisir_tirage(c, jour, nums, ets, R)
            afficher_rapports([r], succes=True)
            st.cache_data.clear()
    with st.expander("Journal des mises à jour"):
        with cnx() as c:
            j = pd.read_sql("SELECT * FROM em_imports ORDER BY id DESC LIMIT 30", c)
        st.dataframe(j, hide_index=True, width="stretch")


def page_recherche(h):
    U.bandeau("Recherche de tirages", "Tous les tirages depuis le 13 février 2004, par date, période, jour, "
                                      "numéros ou étoiles.")
    premier, dernier = h.dates[0], h.dates[-1]
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("em_recherche", "Numéros recherchés (cliquez pour choisir)", maxi=5,
                                 options=range(1, 51), hasard=False)
        ets = choisir_etoiles("recherche", "Étoiles (une ou deux)", maxi=2)
    with droite:
        mode = st.radio("Les tirages doivent contenir", ["Tous les numéros choisis", "Au moins une partie"],
                        horizontal=True, disabled=len(nums) < 2, key="em_rech_mode")
        au_moins = None
        if mode == "Au moins une partie" and len(nums) >= 2:
            au_moins = st.slider("Nombre minimum de numéros présents", 1, len(nums), max(1, len(nums) - 1),
                                 key="em_rech_min")
        toutes = st.radio("Étoiles", ["Les deux étoiles choisies", "Au moins une des étoiles"], horizontal=True,
                          disabled=len(ets) < 2, key="em_rech_et") == "Les deux étoiles choisies"
        jour_sem = st.selectbox("Jour du tirage", [INDIF, "Mardi", "Vendredi"], key="em_rech_js")
        periode = st.selectbox("Période", ["Tout l'historique", "Un jour précis", "30 derniers jours",
                                           "3 derniers mois", "Cette année", "Choisir les dates"], key="em_rech_per")
        debut, fin = premier, dernier
        if periode == "Un jour précis":
            debut = fin = st.date_input("Date", dernier, premier, dernier, format="DD/MM/YYYY", key="em_rech_jour")
        elif periode == "30 derniers jours":
            debut = dernier - timedelta(days=29)
        elif periode == "3 derniers mois":
            debut = dernier - timedelta(days=91)
        elif periode == "Cette année":
            debut = max(premier, date(dernier.year, 1, 1))
        elif periode == "Choisir les dates":
            c1, c2 = st.columns(2)
            debut = c1.date_input("Du", premier, premier, dernier, format="DD/MM/YYYY", key="em_rech_du")
            fin = c2.date_input("Au", dernier, premier, dernier, format="DD/MM/YYYY", key="em_rech_au")
        tri = st.radio("Trier par", ["Plus récents", "Plus anciens", "Plus de numéros trouvés"], horizontal=True,
                       disabled=not nums, key="em_rech_tri")
    jours = {"Mardi": (1,), "Vendredi": (4,)}.get(jour_sem, ())
    idx = A.rechercher(h, debut, fin, nums, ets, au_moins, jours, toutes)
    nb_periode = len(A.rechercher(h, debut, fin, jours=jours))
    choisis = set(nums)
    trouves = {i: len(choisis & set(h.numeros(i))) for i in idx}
    ordre = (idx if tri == "Plus anciens" else sorted(idx, key=lambda i: (-trouves[i], -i))
             if tri == "Plus de numéros trouvés" and nums else list(reversed(idx)))
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Tirages trouvés", entier(len(idx)), f"sur {entier(nb_periode)} tirages de la période"))
    with c2:
        U.afficher(chiffre("Fréquence", pct(len(idx) / nb_periode if nb_periode else 0), "des tirages de la période"))
    with c3:
        der = h.dates[max(idx)] if idx else None
        U.afficher(chiffre("Dernière fois", f"{der:%d/%m/%Y}" if der else "jamais",
                           f"il y a {entier((dernier - der).days)} jour(s)" if der else ""))
    if ordre:
        par_page = 25
        pages = (len(ordre) - 1) // par_page + 1
        num = st.select_slider("Page", list(range(1, pages + 1)), 1, format_func=lambda x: f"{x} / {pages}",
                               key="em_rech_page") if pages > 1 else 1
        U.afficher("".join(ligne_tirage(h.dates[i], h.numeros(i), h.etoiles_de(i), choisis, ets,
                                        f"{trouves[i]}/{len(nums)} trouvés" if nums else "")
                           for i in ordre[(num - 1) * par_page: num * par_page]))
        df = pd.DataFrame([{"Date": h.dates[i].strftime("%d/%m/%Y"), "Numéros": txt(h.numeros(i)),
                            "Étoiles": txt(h.etoiles_de(i))} for i in ordre])
        st.download_button("Télécharger ces tirages (CSV)", df.to_csv(sep=";", index=False).encode("utf-8-sig"),
                           "recherche_euromillions.csv", "text/csv", key="em_rech_csv")
    else:
        st.info("Aucun tirage ne correspond à ces critères.")


@st.cache_resource(show_spinner=False)
def _hasard_fiche(n: int):
    from .generateur import grilles_hasard
    return grilles_hasard(n, R)


# nom du filtre (générateur) -> thème, pour la grille multiple
THEME_FILTRE = {
    "Popularité de la combinaison": "popularite", "Popularité des étoiles": "popularite",
    "Numéros de 1 à 31": "popularite", "Multiples de 5": "popularite", "Suite régulière": "popularite",
    "Pairs / impairs": "forme", "Numéros qui se suivent": "forme", "Numéros bas / hauts": "forme",
    "Dizaines couvertes": "forme", "Somme des numéros": "forme", "Numéros par dizaine": "forme",
    "Même dernier chiffre": "forme", "Écart plus petit / plus grand": "forme", "Étoiles paires / impaires": "forme",
    "Étoiles basses / hautes": "forme", "Somme des étoiles": "forme", "Étoiles qui se suivent": "forme",
    "Corrélation : numéros corrélés": "correl", "Corrélation : étoiles corrélées": "correl",
    "Corrélation : éléments corrélés": "correl", "Numéros imposés": "numeros", "Numéros exclus": "numeros",
    "Étoiles imposées": "numeros", "Étoiles exclues": "numeros"}


def choisir_date_visee(h, nums, ets, p: str = "em_ag") -> date:
    """Date du tirage visé par l'analyse : le prochain tirage, ou un tirage passé. Si la grille saisie est un
    tirage déjà sorti, sa date est proposée toute seule. Seuls les tirages d'avant cette date sont utilisés."""
    auto = prochain_tirage()
    g = (tuple(nums), tuple(ets))
    if len(nums) == 5 and len(ets) == 2 and st.session_state.get(f"{p}_derniere_grille") != g:
        st.session_state[f"{p}_derniere_grille"] = g
        idx = [i for i in range(1, len(h)) if h.numeros(i) == list(nums) and h.etoiles_de(i) == list(ets)]
        if idx:
            st.session_state[f"{p}_date_mode"] = "Un tirage passé"
            st.session_state[f"{p}_date"] = h.dates[idx[-1]]
            st.session_state[f"{p}_auto"] = h.dates[idx[-1]]
        else:
            st.session_state.pop(f"{p}_auto", None)
    with st.container(key=f"carte_{p}_date"):
        c1, c2 = st.columns([1.3, 2])
        mode = c1.radio("Date du tirage visé", ["Prochain tirage", "Un tirage passé"], key=f"{p}_date_mode",
                        horizontal=True,
                        help="Prochain tirage : la grille est analysée comme une grille à jouer. Un tirage passé : "
                             "l'analyse se place à la date de ce tirage. Seuls les tirages d'AVANT cette date sont "
                             "utilisés (rareté, corrélation, derniers tirages, chauds et froids, gains...), comme "
                             "si on était juste avant ce tirage.")
        if mode == "Prochain tirage":
            c2.markdown(f"<div style='padding-top:1.9rem'>{date_longue(auto).capitalize()} · tout l'historique "
                        f"({entier(len(h))} tirages) est utilisé</div>", unsafe_allow_html=True)
            return auto
        d = c2.selectbox("Tirage passé", list(reversed(h.dates[1:])), key=f"{p}_date",
                         format_func=lambda x: date_longue(x).capitalize())
        if st.session_state.get(f"{p}_auto") == d:
            st.caption(f"Votre grille est le tirage du {d:%d/%m/%Y} : l'analyse se place juste avant ce tirage. "
                       "Choisissez « Prochain tirage » pour l'analyser comme une grille à jouer.")
        else:
            st.caption(f"Seuls les {entier(h.avant(d))} tirages d'avant le {d:%d/%m/%Y} sont utilisés.")
        return d


def resultat_reel(h, jour: date, nums, ets, etoile_plus: bool):
    """Pour un tirage passé : le vrai tirage du jour et ce que la grille y a gagné."""
    i = h.indice(jour)
    bons, bonnes = sorted(set(nums) & set(h.numeros(i))), sorted(set(ets) & set(h.etoiles_de(i)))
    b = gains_historiques(h, nums, ets, R, etoile_plus, [i])
    gains = ", ".join(R.libelle_rang(k, s, jour) + (f" ×{n}" if n > 1 else "")
                      for (k, s), n in sorted(b.lignes[0].combos.items(), key=lambda kv: (-kv[0][0], -kv[0][1]))
                      ) if b.lignes else "aucun rang"
    U.afficher(U.carte(f"Tirage réel du {date_longue(jour)}",
                       boules(h.numeros(i), h.etoiles_de(i), bons, bonnes)
                       + f'<div class="legende">Votre grille : {len(bons)} bon(s) numéro(s) et {len(bonnes)} bonne(s) '
                         f'étoile(s) · {html.escape(gains)} · gain {euros(b.gagne)}</div>'))


def page_analyse(h):
    U.bandeau("Analyser une grille", "Votre grille décrite critère par critère, comparée à des grilles tirées au "
                                     "hasard, avec le verdict de la méthode de rareté (si vous en choisissez une) "
                                     "et les gains sur l'historique.")
    c0 = st.columns([2, 2, 1])
    multiple = c0[0].toggle("Grille multiple (6 à 10 numéros et/ou 3 à 12 étoiles)", key="em_ag_multiple",
                            help="Option : la grille simple (5 numéros + 2 étoiles) reste le mode par défaut.")
    etoile_plus = c0[1].toggle("Avec l'option Étoile+ (+1 € par grille)", key="em_ag_ep",
                               help="Étoile+ fait gagner dès 1 bonne étoile ; les gains s'ajoutent à ceux "
                                    "d'EuroMillions. Elle existe depuis le 27/09/2016.")
    if c0[2].button("Effacer la grille", key="em_ag_reset", width="stretch"):
        U.vider("em_ag")
        vider_etoiles("ag")
        st.rerun()
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("em_ag", "Vos numéros" + (" (5 à 10)" if multiple else " (5)"),
                                 maxi=10 if multiple else 5, mini=5, options=range(1, 51))
    with droite:
        ets = choisir_etoiles("ag", "Vos étoiles" + (" (2 à 12)" if multiple else " (2)"),
                              maxi=12 if multiple else 2, mini=2)
        if nums and ets:
            try:
                st.markdown(f"**{R.nb_grilles_simples(len(nums), len(ets))} grille(s) simple(s) · "
                            f"{euros(R.prix(len(nums), len(ets), etoile_plus))} par tirage**")
            except ValueError as e:
                st.error(str(e))
    pret = len(nums) >= 5 and len(ets) >= 2
    ref_visee = choisir_date_visee(h, nums, ets)
    boutons_reglages(st.columns(4), ref_visee, "em_ag")
    note_moyenne(ref_visee)
    h_complet, h = h, h.tranche(0, h.avant(ref_visee))      # seuls les tirages d'avant la date visée comptent
    est_multiple = pret and (len(nums) > 5 or len(ets) > 2)
    if est_multiple:
        try:
            R.verifier_multiple(len(nums), len(ets))
        except ValueError:
            pret = est_multiple = False
    zone_verdict = st.container()
    zone_compte = st.container()
    tableaux, cibles = {}, {}
    for cle, titre in THEMES.items():
        with st.container(key=f"carte_em_fiche_{cle}"):
            st.markdown(f"#### {titre}")
            tableaux[cle] = st.container()
            cibles[cle] = st.expander("⚙️  Régler ce bloc (mêmes réglages que le générateur, tous facultatifs)")
    zone_suite = st.container()
    c, ref, rr = formulaire_criteres(h, ouvrir_rarete=True, cibles=cibles, reference=ref_visee)
    with zone_compte:
        bloc_restantes(c, ref, "em_ag")
    if pret and ref_visee in h_complet.dates:
        with zone_verdict:
            resultat_reel(h_complet, ref_visee, nums, ets, etoile_plus)
    if not pret:
        with zone_verdict:
            st.info("Choisissez vos 5 numéros et vos 2 étoiles : chaque carte ci-dessous décrira votre grille. "
                    "Les réglages de chaque carte sont facultatifs (tout est sur « Indifférent » au départ).")
        return
    if est_multiple:
        combis = [(list(x), list(e)) for x in combinations(sorted(nums), 5) for e in combinations(sorted(ets), 2)]
        g = np.array([x for x, _ in combis])
        et = np.array([e for _, e in combis])
        lot = controler_lot(h, c, R, g, et, ref, tables(h))
        ok = grilles_valides(h, g, et, rr, ref)
        with zone_verdict:
            U.afficher(f'<div class="verdict {"ok" if ok.all() else "ko"}"><h2>Grille multiple : '
                       f'{int(ok.sum())} grille(s) simple(s) valide(s) sur {len(combis)} (méthode de rareté)</h2>'
                       f'<p style="font-size:.9rem">{info_historique(h)} · référence {ref:%d/%m/%Y} · '
                       f'{euros(R.prix(len(nums), len(ets), etoile_plus))} par tirage · règles : '
                       f'{html.escape(" ; ".join(rr.resume()))}</p></div>')
            if lot:
                tous = sum(1 for v in lot.values() if v[0] == v[1])
                st.markdown(f"**{tous} critère(s) réglé(s) sur {len(lot)} respecté(s) par toutes les grilles simples.**")
            U.afficher(U.carte("Grille multiple", boules(nums, ets)))
        for cle in THEMES:
            with tableaux[cle]:
                lignes = [(nom, v) for nom, v in lot.items() if THEME_FILTRE.get(nom, "passe") == cle]
                if lignes:
                    st.dataframe(pd.DataFrame([{"": "✅" if a == b else ("❌" if a == 0 else "≈"), "Critère réglé": nom,
                                                "Grilles simples qui le respectent": f"{a} sur {b}"}
                                               for nom, (a, b) in lignes]), hide_index=True, width="stretch",
                                 column_config={"": st.column_config.TextColumn(width="small")})
                else:
                    st.caption("Aucun critère réglé dans ce bloc. Pour le détail critère par critère d'une grille "
                               "simple, désactivez « Grille multiple ».")
        with zone_suite:
            afficher_bilan(gains_historiques(h, nums, ets, R, etoile_plus), h, "em_agm")
            with st.expander(f"Les {len(combis)} grilles simples contenues"):
                st.dataframe(pd.DataFrame([{"Numéros": txt(x), "Étoiles": txt(e),
                                            "Rareté": "valide" if v else "rejetée"} for (x, e), v in zip(combis, ok)]),
                             hide_index=True, width="stretch", height=300)
            rappel_independance(h)
        return
    a = analyser_grille(h, nums, ets, R, ref, rr, tables(h), etoile_plus)
    controle = controler_grille(h, c, R, nums, ets, ref, tables(h), hasard=_hasard_fiche(20000))
    with zone_verdict:
        bandeau_verdict(a, h, controle)
        U.afficher(U.carte("Grille analysée", boules(a.numeros, a.etoiles)))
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
            if cle == "correl":
                s = c.correl_sources or C.sources_pour(h, autres(), ref)
                afficher_correlation(C.detailler(nums, ets, s, c.correl or C.ReglesCorrel(
                    tolerance=int(R.brut["correlation"]["tolerance"]))), titre=False)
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
        afficher_analyse(a, h, "em_ag", entete=False, etoile_plus=etoile_plus)
        rappel_independance(h)


@st.cache_data(show_spinner=False)
def _hasard_retro(cle: str, indices: tuple, options_txt: str, par_date: int):
    import json
    o = json.loads(options_txt)
    o["cases"] = {tuple(int(x) for x in k.split("+")): v for k, v in o["cases"].items()}
    return E.hasard_aux_dates(hist(), R, list(indices), o, par_date)


def _options_txt(options: dict) -> str:
    import json
    return json.dumps({"seuils": options["seuils"], "niveaux": list(options.get("niveaux") or []),
                       "cases": {f"{k}+{s}": v for (k, s), v in options["cases"].items()}}, sort_keys=True)


@st.cache_data(show_spinner=False)
def _etude_rarete(cle: str, debut, fin, options_txt: str, n: int, graine: int):
    import json
    o = json.loads(options_txt)
    o["cases"] = {tuple(int(x) for x in k.split("+")): v for k, v in o["cases"].items()}
    return E.etude_rarete(hist(), R, debut, fin, o, n, graine)


def reinitialiser_methode():
    for k in list(st.session_state):
        if str(k).startswith("em_m_"):
            del st.session_state[k]


def page_retro(h):
    U.bandeau("Rétro-test d'un tirage passé", "Il n'y a qu'une combinaison gagnante par tirage. Pour chacune, la "
                                              "méthode choisie est appliquée avec uniquement les tirages qui la "
                                              "précèdent, et comparée à des grilles au hasard placées à la même date.")
    c1, c2 = st.columns([1, 2])
    choix = c1.radio("Tester", ["Un mois entier", "Un tirage", "Une période"], key="em_rt_mode")
    dernier = h.dates[-1]
    if choix == "Un tirage":
        d = c2.selectbox("Tirage", list(reversed(h.dates)), format_func=lambda x: date_longue(x).capitalize(),
                         key="em_rt_tirage")
        debut = fin = d
    elif choix == "Un mois entier":
        mois = sorted({(d.year, d.month) for d in h.dates}, reverse=True)
        y, m = c2.selectbox("Mois", mois, format_func=lambda x: f"{MOIS[x[1] - 1]} {x[0]}", key="em_rt_mois")
        debut = date(y, m, 1)
        fin = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    else:
        a, b = c2.columns(2)
        debut = a.date_input("Du", dernier - timedelta(days=60), h.dates[0], dernier, format="DD/MM/YYYY",
                             key="em_rt_du")
        fin = b.date_input("Au", dernier, h.dates[0], dernier, format="DD/MM/YYYY", key="em_rt_au")
    st.button("Revenir au réglage de départ", key="em_rt_reset", on_click=reinitialiser_methode,
              help="Revient à ma méthode (7, 6 et 5 éléments rejetés ; 4, 3, 2, 1 et 0 éléments comparés à la "
                   "moyenne des vrais tirages).")
    rr, _, options = bloc_rarete(h, "em_m", METHODE_MOYENNE, avec_reference=False)
    lignes = retro_test(h, R, debut, fin, options)
    if not lignes:
        st.info("Aucun tirage sur cette période.")
        return
    ok = sum(1 for l in lignes if l.valide)
    st.caption("Règles appliquées : " + " ; ".join(ReglesRarete(lignes[-1].seuils, options["cases"],
                                                                 tuple(options["niveaux"])).resume()))
    otxt = _options_txt(options)
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Tirages réels valides", f"{ok} / {len(lignes)}", pct(ok / len(lignes))))
    er = _etude_rarete(cle_hist(), debut, fin, otxt, 20000, 12345)
    comp = er.comparaison()
    with c2:
        U.afficher(chiffre("Grilles au hasard valides", pct(comp["part_hasard"]),
                           "mêmes dates, mêmes règles (20 000 grilles)"))
    with c3:
        U.afficher(chiffre("Conclusion", "hasard" if comp["p_valeur"] >= 0.05 else "écart à surveiller",
                           comp["conclusion"]))
    hasard = {}
    if len(lignes) <= 12:
        indices = tuple(h.indice(l.date_tirage) for l in lignes)
        with st.spinner("Grilles au hasard à la date de chaque tirage..."):
            parts = _hasard_retro(cle_hist(), indices, otxt, 5000)
        hasard = {h.dates[i]: v for i, v in parts.items()}
    for l in reversed(lignes):
        extra = (f"{entier(l.nb_avant)} tirages avant · maximum {l.max_communs} bons éléments · {l.nb_3} tirage(s) "
                 f"à 3 bons éléments")
        if l.date_tirage in hasard:
            extra += f" · grilles au hasard valides à cette date : {pct(hasard[l.date_tirage])}"
        if l.bloquants:
            extra += "<br>Bloquants : " + " ; ".join(f"{d:%d/%m/%Y} ({k} éléments, {entier(a)} jours)"
                                                       for d, k, a in l.bloquants[:10])
            if len(l.bloquants) > 10:
                extra += f" et {len(l.bloquants) - 10} autre(s)"
        U.afficher(ligne_tirage(l.date_tirage, l.numeros, l.etoiles, score="valide" if l.valide else "rejeté",
                                extra=extra))
    telechargements(X.feuilles_retro(lignes, hasard), f"retro_test_em_{debut:%Y%m%d}_{fin:%Y%m%d}", "em_rt")
    with st.expander("🔗  Corrélation de ces tirages avec leurs tirages précédents"):
        tol = int(R.brut["correlation"]["tolerance"])
        rc = C.ReglesCorrel(tolerance=tol)
        rows = []
        for l in reversed(lignes):
            d = C.detailler(l.numeros, l.etoiles, C.sources_pour(h, autres(), l.date_tirage), rc)
            rows.append({"Date": l.date_tirage.strftime("%d/%m/%Y"),
                         "Tirage": txt(l.numeros) + " ★ " + txt(l.etoiles), "Éléments corrélés": d.total,
                         "Détail": d.texte().rsplit(" — ", 1)[0]})
        st.caption(f"Toutes les sources, tolérance ±{tol}.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    rappel_independance(h)


# --- étude des comportements --------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _structure(cle: str, n: int, graine: int):
    return E.comparer_structure(hist(), n, graine)


@st.cache_data(show_spinner=False)
def _etoiles(cle: str, n: int, graine: int):
    return E.comparer_etoiles(hist(), n, graine, simulations=5000)


@st.cache_data(show_spinner=False)
def _popularite(cle: str, n: int, graine: int):
    return E.popularite_vs_hasard(hist(), n, graine)


@st.cache_data(show_spinner=False)
def _petite_etoile(cle: str):
    return E.etude_petite_etoile(hist(), R)


@st.cache_data(show_spinner=False)
def _etude_correl(cle: str, sources: tuple, tol: int, nb: int, graine: int):
    return C.etude(hist(), autres(), C.ReglesCorrel(sources, tol, True), nb, graine)


@st.cache_data(show_spinner=False)
def _calibrage(cle: str, par_tirage: int, graine: int):
    return E.calibrage(hist(), R, par_tirage=par_tirage, graine=graine)


def tableau_comparaison(lignes, cle: str):
    st.dataframe(pd.DataFrame([{
        "Caractéristique": l["nom"],
        "Moyenne observée": round(l["moyenne_observee"], 2), "Moyenne au hasard": round(l["moyenne_hasard"], 2),
        "Plage normale (95 %)": f"{l['plage_hasard_95'][0]:.2f} – {l['plage_hasard_95'][1]:.2f}",
        "Conclusion": l["conclusion"]} for l in lignes]), hide_index=True, width="stretch")
    choix = st.selectbox("Répartition", [l["caracteristique"] for l in lignes],
                         format_func=lambda k: next(l["nom"] for l in lignes if l["caracteristique"] == k), key=cle)
    rep = next(l for l in lignes if l["caracteristique"] == choix)["repartition"]
    st.bar_chart(pd.DataFrame({"Valeur": [r["valeur"] for r in rep], "Tirages réels": [r["observe"] for r in rep],
                               "Hasard": [r["hasard"] for r in rep]}).set_index("Valeur"),
                 color=[VERT, OR], stack=False)


def page_etude(h):
    U.bandeau("Étude des comportements", "Chaque régularité est comparée à un grand échantillon de grilles tirées "
                                         "au hasard : l'écart est-il réel ou dû à la chance ?")
    c1, c2, c3 = st.columns([2, 2, 1])
    n = int(c1.number_input("Grilles au hasard pour la comparaison (20 000)", 1000, 200000,
                            int(R.brut["etude"]["grilles_hasard"]), 1000, key="em_et_n"))
    graine = int(c2.number_input("Graine aléatoire (12345)", 0, 10 ** 9, int(R.brut["etude"]["graine"]),
                                 key="em_et_graine",
                                 help="Numéro de départ du hasard qui fabrique les grilles de comparaison. La même "
                                      "graine redonne exactement les mêmes résultats ; en changer permet de vérifier "
                                      "qu'une conclusion ne dépend pas d'un tirage au sort particulier."))
    if c3.button("Réinitialiser", key="em_et_reset", width="stretch"):
        reinitialiser_methode()
        for k in ("em_et_n", "em_et_graine"):
            st.session_state.pop(k, None)
        st.rerun()
    st.caption(info_historique(h))
    cle = cle_hist()
    t1, t7, t6, t2, t3, t4, t5, t8 = st.tabs(["Filtre de rareté", "Plus petite étoile", "Corrélation",
                                              "Structure des tirages", "Étoiles", "Popularité",
                                              "Calibrage des seuils T4 / T5", "Grilles rares contre hasard"])
    with t8:
        B.page_rares(cle, lambda: E.jeu_rares(hist(), R), "em", graine)
    with t1:
        _, _, options = bloc_rarete(h, "em_m", METHODE_MOYENNE, avec_reference=False)
        with st.spinner("Calcul sur tous les tirages..."):
            er = _etude_rarete(cle, None, None, _options_txt(options), n, graine)
        comp = er.comparaison()
        c1, c2 = st.columns(2)
        with c1:
            U.afficher(chiffre("Tirages réels qui passent le filtre", pct(comp["part_reels"]),
                               f"{entier(comp['valides_reels'])} sur {entier(comp['nb_reels'])} (avec seulement les "
                               "tirages qui précèdent chacun)"))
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
    with t7:
        page_petite_etoile(h, cle)
    with t6:
        page_correlation(h, graine)
    with t2:
        with st.spinner("Comparaison..."):
            tableau_comparaison(_structure(cle, n, graine), "em_et_rep")
        st.caption("Sur beaucoup de caractéristiques testées, il est normal qu'une sur vingt sorte de la plage "
                   "normale par pure chance.")
    with t3:
        with st.spinner("Comparaison des étoiles (simulation)..."):
            d = _etoiles(cle, n, graine)
        st.markdown("Chaque étoile est comparée au nombre de sorties attendu **sur les tirages où elle existait** "
                    "(9 étoiles jusqu'en mai 2011, 11 jusqu'en septembre 2016, 12 depuis).")
        st.dataframe(pd.DataFrame([{"Étoile": x["etoile"], "Sorties": x["sorties"], "Tirages où elle existait": x["tirages"],
                                    "Attendu au hasard": round(x["attendu"], 1),
                                    "Écart": round(x["sorties"] - x["attendu"], 1)} for x in d["par_etoile"]]),
                     hide_index=True, width="stretch")
        (st.success if d["p_valeur"] >= 0.05 else st.warning)(f"Conclusion : {d['conclusion']} "
                                                              f"(p-valeur {d['p_valeur']:.3f}).")
        st.markdown("##### Forme de la paire d'étoiles")
        tableau_comparaison(d["forme"], "em_et_rep_e")
    with t4:
        p = _popularite(cle, n, graine)
        st.markdown("L'indice de popularité estime à quel point une combinaison ressemble à ce que beaucoup de "
                    "joueurs cochent : dates de naissance (1 à 31), suites, motifs réguliers, étoiles « fétiches ». "
                    "**C'est une estimation** : la FDJ ne publie pas les combinaisons jouées.")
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
                                        "Gagnants 3 numéros + 1 étoile pour 1 000 gagnants 2 + 1":
                                            round(l["gagnants_31_pour_1000_a_21"], 1)}
                                       for l in p["lien_gagnants"]]), hide_index=True, width="stretch")
            st.caption("Si les tirages « populaires » ont plus de gagnants, leurs gains sont plus partagés. Une "
                       "combinaison populaire a les mêmes chances de sortir.")
    with t5:
        page_calibrage(h, graine, cle)


def page_petite_etoile(h, cle: str):
    st.markdown("**Votre idée** : la plus petite des deux étoiles du tirage précédent ressort-elle plus souvent "
                "que le hasard ? Au hasard, une étoile donnée ressort avec une chance de 2 sur 12 (16,7 %) depuis "
                "2016, 2 sur 11 entre 2011 et 2016, 2 sur 9 avant.")
    e = _petite_etoile(cle)
    b = e.bilan()
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("La plus petite étoile est ressortie", pct(b["part_petite"]),
                           f"{entier(b['petite'])} fois sur {entier(b['tirages'])} tirages"))
    with c2:
        U.afficher(chiffre("Attendu au hasard", pct(b["part_attendue"]), f"{b['attendu']:.0f} fois".replace(".", ",")))
    with c3:
        U.afficher(chiffre("La plus grande est ressortie", pct(b["part_grande"]), "pour comparer"))
    (st.success if b["p_valeur"] >= 0.05 else st.warning)(f"Conclusion sur tout l'historique : {b['conclusion']} "
                                                          f"(p-valeur {b['p_valeur']:.3f}).")
    st.markdown("##### Par période (nombre d'étoiles en jeu)")
    st.dataframe(pd.DataFrame([{"Période": x["periode"], "Tirages": x["tirages"], "Ressortie": x["petite"],
                                "Part": pct(x["part_petite"]), "Attendu": pct(x["part_attendue"]),
                                "p-valeur": round(x["p_valeur"], 3)} for x in e.par_periode(R)]),
                 hide_index=True, width="stretch")
    st.markdown("##### Par année")
    pa = e.par_annee()
    st.bar_chart(pd.DataFrame({"Année": [str(x["annee"]) for x in pa],
                               "Plus petite étoile ressortie": [100 * x["part_petite"] for x in pa],
                               "Attendu au hasard": [100 * x["part_attendue"] for x in pa]}).set_index("Année"),
                 color=[OR, VERT], stack=False, y_label="% des tirages")
    f = e.fenetre(50)
    if f:
        st.markdown("##### Sur 50 tirages glissants")
        st.line_chart(pd.DataFrame({"Date": [x["date"] for x in f], "Part sur 50 tirages": [100 * x["part"] for x in f],
                                    "Attendu": [100 * x["attendu"] for x in f]}), x="Date",
                      y=["Part sur 50 tirages", "Attendu"], color=[OR, VERT], y_label="%")
        haut = max(f, key=lambda x: x["part"])
        st.caption(f"Plus forte série : {pct(haut['part'])} sur les 50 tirages finissant le {haut['date']:%d/%m/%Y}. "
                   "Des séries hautes ou basses arrivent par simple chance quand on regarde de nombreuses fenêtres.")
    st.markdown(f"##### Suivi depuis le {e.debut_suivi:%d/%m/%Y}")
    suivi = e.suivi
    if not suivi:
        st.info(f"Le suivi commence avec le premier tirage à partir du {e.debut_suivi:%d/%m/%Y} : il se remplit tout "
                "seul après chaque tirage.")
    else:
        bs = e.bilan(suivi)
        st.markdown(f"**{bs['petite']} fois sur {bs['tirages']} tirage(s)** ({pct(bs['part_petite'])}, attendu "
                    f"{pct(bs['part_attendue'])}).")
        st.dataframe(pd.DataFrame([{"Date": x.date_tirage.strftime("%d/%m/%Y"),
                                    "Plus petite étoile du tirage précédent": x.petite_precedente,
                                    "Ressortie": "oui" if x.revient_petite else "non"} for x in reversed(suivi)]),
                     hide_index=True, width="stretch")
    st.caption("Le filtre « Plus petite étoile du tirage précédent » (Indifférent / oui / non) est dans le générateur "
               "et dans Analyser une grille, carte « 2. Passé de la grille ».")


def page_correlation(h, graine: int = 12345, cle: str = "em_et"):
    """Test de mesure : les vrais tirages sont-ils plus corrélés avec les tirages précédents que le hasard ?"""
    st.markdown("Pour chaque tirage EuroMillions, on compte ses éléments corrélés avec les **tirages précédents** "
                "(dernier EuroMillions, dernier EuroDreams et dernier Loto publiés avant son jour, jamais ceux du même "
                "jour). On fait le même compte pour des grilles tirées au hasard, placées aux mêmes dates.")
    c1, c2, c3 = st.columns([3, 1, 1])
    choisies = c1.multiselect("Sources", list(C.SOURCES), list(C.SOURCES), format_func=C.SOURCES.get,
                              key=f"{cle}_cor_src")
    sources = tuple(k for k in C.SOURCES if k in choisies)
    tol = c2.selectbox("Tolérance", [0, 1, 2], index=int(R.brut["correlation"]["tolerance"]), key=f"{cle}_cor_tol",
                       format_func=lambda t: f"±{t}")
    nb = int(c3.selectbox("Grilles au hasard", [20000, 100000], key=f"{cle}_cor_nb", format_func=entier))
    if not sources:
        st.info("Choisissez au moins une source.")
        return
    with st.spinner("Comparaison sur tout l'historique..."):
        e = _etude_correl(f"{cle_hist()}-{autres().info()}", sources, int(tol), nb, int(graine))
    if not e.nb_reels:
        st.warning("Pas assez de tirages pour cette étude.")
        return
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Vrais tirages : moyenne", f"{e.reels.mean():.2f} / 7".replace(".", ","),
                           f"{entier(e.nb_reels)} tirages depuis le {e.premiere_date:%d/%m/%Y}"))
    with c2:
        U.afficher(chiffre("Grilles au hasard : moyenne", f"{e.hasard.mean():.2f} / 7".replace(".", ","),
                           f"{entier(len(e.hasard))} grilles aux mêmes dates"))
    with c3:
        U.afficher(chiffre("Numéros couverts par les sources", pct(e.couverture_moy, 0),
                           "part moyenne des numéros 1 à 50 corrélés d'office"))
    st.caption(f"EuroDreams existe depuis le 06/11/2023 ({entier(e.avec_ed)} tirages EuroMillions avec un EuroDreams "
               f"avant) ; Loto disponible pour {entier(e.avec_loto)} tirages.")
    (st.success if e.p_valeur >= 0.05 else st.warning)(f"Verdict : {e.conclusion} (p-valeur {e.p_valeur:.3f}).")
    rep = e.repartition()
    st.bar_chart(pd.DataFrame({"Éléments corrélés": [r["total"] for r in rep],
                               "Vrais tirages": [100 * r["part_reels"] for r in rep],
                               "Grilles au hasard": [100 * r["part_hasard"] for r in rep]}).set_index("Éléments corrélés"),
                 color=[VERT, OR], stack=False, y_label="% des tirages ou des grilles")
    if len(e.gain_hasard) == len(e.hasard) and len(e.hasard):
        st.markdown("##### Bons numéros des grilles au hasard selon leur nombre d'éléments corrélés")
        st.caption("Chaque grille au hasard est comparée au vrai tirage de sa date. Si le filtre aidait, les grilles "
                   "très corrélées auraient plus souvent 2 ou 3 bons numéros.")
        rows = []
        for t in range(8):
            m = e.hasard == t
            if m.sum() >= 50:
                rows.append({"Éléments corrélés": t, "Grilles": entier(m.sum()),
                             "Au moins 2 bons numéros": pct(float((e.gain_hasard[m] >= 2).mean())),
                             "Au moins 3 bons numéros": pct(float((e.gain_hasard[m] >= 3).mean()), 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def page_calibrage(h, graine: int, cle: str):
    st.markdown("Pour chaque réglage de T4 et T5, on regarde combien de **vrais tirages** auraient passé la méthode "
                "(avec seulement les tirages qui les précèdent), et combien de **grilles au hasard** placées aux "
                "mêmes dates. 6 et 7 éléments sont toujours rejetés ; « rejet » pour T5 veut dire 5 éléments rejetés "
                "quelle que soit la date (méthode du 1er décembre).")
    par = int(st.select_slider("Grilles au hasard par tirage", [100, 300, 1000], 300, key="em_cal_n"))
    with st.spinner("Calcul sur tout l'historique (10 à 40 secondes la première fois)..."):
        res = _calibrage(cle, par, graine)
    if not res:
        st.info("Pas assez de tirages.")
        return
    st.caption(f"{entier(res[0]['nb_reels'])} tirages étudiés, du {res[0]['debut']:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y} "
               "(les 100 premiers sont ignorés : trop peu d'historique avant eux).")
    meilleur = max(res, key=lambda r: r["ecart"])
    significatifs = [r for r in res if r["ecart"] > 0 and r["p_corrigee"] < 0.05]
    U.afficher(chiffre("Meilleur réglage trouvé", f"T4 = {meilleur['t4']} · T5 = {meilleur['t5']}",
                       f"vrais tirages {pct(meilleur['part_reels'])} contre hasard {pct(meilleur['part_hasard'])} · "
                       f"p-valeur corrigée {meilleur['p_corrigee']:.3f}"))
    if significatifs:
        st.warning("Au moins un réglage fait passer les vrais tirages nettement plus souvent que le hasard, même en "
                   "tenant compte du nombre de réglages essayés. À confirmer sur les prochains tirages.")
    else:
        st.success(f"Aucun réglage ne fait passer les vrais tirages plus souvent que le hasard au-delà de ce que la "
                   f"chance explique (en tenant compte des {len(res)} réglages essayés). La méthode reste un critère "
                   "de goût, sans effet sur vos chances.")
    t5s = sorted({str(r["t5"]) for r in res}, key=lambda x: (x != "rejet", int(x) if x.isdigit() else 0))
    t5_choisi = st.selectbox("T5 pour le graphique", t5s, key="em_cal_t5")
    graph = pd.DataFrame([{"T4 (jours)": r["t4"], "Vrais tirages": 100 * r["part_reels"],
                           "Grilles au hasard": 100 * r["part_hasard"]} for r in res if str(r["t5"]) == t5_choisi])
    st.line_chart(graph, x="T4 (jours)", y=["Vrais tirages", "Grilles au hasard"], color=[VERT, OR],
                  y_label="% qui passent")
    st.dataframe(pd.DataFrame([{"T4 (jours)": r["t4"], "T5 (jours)": str(r["t5"]),
                                "Vrais tirages qui passent": pct(r["part_reels"]),
                                "Grilles au hasard qui passent": pct(r["part_hasard"]),
                                "Écart (points)": round(100 * r["ecart"], 1), "p-valeur": round(r["p_valeur"], 3),
                                "p-valeur corrigée": round(r["p_corrigee"], 3)} for r in res]),
                 hide_index=True, width="stretch")
    st.caption("Lecture : plus T4 et T5 sont grands, plus la méthode élimine de grilles. Un écart positif veut dire "
               "que les vrais tirages passent plus souvent que le hasard. La p-valeur corrigée tient compte du "
               "nombre de réglages essayés.")


# --- critères communs au générateur et à Analyser une grille --------------------------------------

def plage(col, titre: str, cle: str, mini: int, maxi: int, defaut: Tuple[int, int], aide: str = ""):
    """Filtre « Indifférent » ou une plage de valeurs : renvoie None ou (min, max)."""
    m = col.selectbox(titre, [INDIF, "Choisir"], key=f"em_c_{cle}_m", help=aide or None)
    if m == INDIF:
        return None
    st.session_state.setdefault(f"em_c_{cle}", tuple(defaut))
    return col.slider(f"{titre} (de... à...)", mini, maxi, key=f"em_c_{cle}", label_visibility="collapsed")


def choix_nombre(col, titre: str, cle: str, maxi: int, defaut: int, aide: str = ""):
    """Indifférent / Exactement / Au moins / Au plus / Entre : renvoie None ou (min, max)."""
    m = col.selectbox(titre, [INDIF, "Exactement", "Au moins", "Au plus", "Entre"], key=f"em_c_{cle}_m",
                      help=aide or None)
    if m == INDIF:
        return None
    if m == "Entre":
        a, b = col.columns(2)
        st.session_state.setdefault(f"em_c_{cle}_de", max(defaut - 1, 0))
        st.session_state.setdefault(f"em_c_{cle}_a", min(defaut + 1, maxi))
        v1 = int(a.number_input(f"De ({titre})", 0, maxi, key=f"em_c_{cle}_de",
                                label_visibility="collapsed", help="Minimum (compris)"))
        v2 = int(b.number_input(f"À ({titre})", 0, maxi, key=f"em_c_{cle}_a",
                                label_visibility="collapsed", help="Maximum (compris)"))
        return (min(v1, v2), max(v1, v2))
    st.session_state.setdefault(f"em_c_{cle}_v", defaut)
    v = int(col.number_input(f"Valeur ({titre})", 0, maxi, key=f"em_c_{cle}_v", label_visibility="collapsed"))
    return {"Exactement": (v, v), "Au moins": (v, None), "Au plus": (None, v)}[m]


def trois_choix(col, titre: str, cle: str, oui: str, non: str, aide: str = "") -> str:
    """Indifférent / oui / non."""
    return col.selectbox(titre, ["indifferent", "oui", "non"], key=f"em_c_{cle}", help=aide or None,
                         format_func={"indifferent": INDIF, "oui": oui, "non": non}.get)


def _carte(cle: str, cibles: Optional[dict]):
    return cibles[cle] if cibles else st.container(key=f"carte_em_{cle}")


def _titre(t: str, cibles: Optional[dict]):
    if not cibles:
        st.markdown(f"#### {t}")


NOMS_SOURCES = {"em": "EuroMillions précédent (numéros)", "et": "Étoiles EuroMillions précédentes",
                "ed": "EuroDreams précédent", "dr": "N°Dream", "lp": "Loto principal", "ls": "Loto second tirage",
                "ch": "Numéro Chance"}


def bloc_correlation(h, ref: date, cibles: Optional[dict] = None):
    """Filtre facultatif « corrélation avec les tirages précédents ». Tolérance « Indifférent » = pas de filtre."""
    with _carte("correl", cibles):
        _titre("2 bis. Corrélation avec les tirages précédents (EuroMillions, EuroDreams, Loto)", cibles)
        st.caption("Un élément de la grille est « corrélé » s'il est égal à un numéro du dernier tirage publié "
                   "avant le tirage visé, ou à ce numéro ± la tolérance. On ne prend jamais un tirage du même jour. "
                   "Les numéros (1 à 50) sont comparés aux numéros des sources ; les étoiles aux étoiles, au "
                   "N°Dream et au numéro Chance.")
        s = C.sources_pour(h, autres(), ref)
        st.markdown(f"**Tirages précédents utilisés pour le tirage du {ref:%d/%m/%Y}**  \n" + "  \n".join(s.lignes()))
        c1, c2 = st.columns(2)
        tol = c1.selectbox("Tolérance (Indifférent = filtre non utilisé)", [INDIF, 0, 1, 2], key="em_c_cor_tol",
                           format_func=lambda t: t if t == INDIF else
                           ("même numéro seulement (±0)" if t == 0 else f"même numéro ou ±{t}"),
                           help="Avec ±1, le 27 est corrélé à un 26, un 27 ou un 28 des tirages précédents. "
                                "Laissez « Indifférent » pour ne pas utiliser ce filtre.")
        if tol == INDIF:
            st.caption("Filtre non utilisé. Choisissez une tolérance (0, 1 ou 2) pour régler les sources et le "
                       "nombre d'éléments corrélés.")
            return None, s, None, None, None
        prio = c2.selectbox("Priorité du Loto", ["oui", "non"], key="em_c_cor_prio",
                            format_func={"oui": "Appliquée : le second tirage seulement si rien au principal",
                                         "non": "Non appliquée : les deux tirages du Loto sont listés"}.get,
                            help="Cela change seulement le détail affiché.")
        cols = st.columns(4)
        sources = tuple(k for i, k in enumerate(C.SOURCES)
                        if cols[i % 4].checkbox(NOMS_SOURCES[k], True, key=f"em_c_cor_src_{k}", help=C.SOURCES[k]))
        c1, c2, c3 = st.columns(3)
        nums = choix_nombre(c1, "Numéros corrélés (sur 5)", "cor_nums", 5, 3)
        ets = choix_nombre(c2, "Étoiles corrélées (sur 2)", "cor_ets", 2, 1)
        total = choix_nombre(c3, "Éléments corrélés au total (sur 7)", "cor_total", 7, 4)
        st.caption("⚠️ Voir Étude des comportements, onglet Corrélation : ce filtre décrit la grille, il ne change "
                   "pas les chances de gagner.")
    return C.ReglesCorrel(sources, int(tol), prio == "oui"), s, nums, ets, total


AIDE_MOYENNE = ("Chaque critère est réglé sur la zone où tombent 80 % des vrais tirages publiés avant le tirage "
                "visé (depuis 2004 ; pour les étoiles, seulement les tirages à 12 étoiles). La méthode de rareté et "
                "la popularité restent sur Indifférent ; tu peux ensuite tout modifier. Option (case sous le bouton) : "
                "les délais de retour des groupes de 5 éléments et de 4, 3 et 2 numéros autour de la moyenne.")


def moyenne_avec_delais() -> bool:
    return bool(st.session_state.get("em_moy_delais", True))


def choix_delais_moyenne(cle: str, T: Optional[date] = None):
    """Case « délais de retour autour de la moyenne » sous le bouton Moyenne des tirages (gardée d'une rubrique à
    l'autre). Si Moyenne des tirages est en service, elle est réappliquée tout de suite."""
    ss = st.session_state
    w = f"{cle}_moydel"
    ss[w] = moyenne_avec_delais()

    def change():
        ss["em_moy_delais"] = bool(ss[w])
        if T is not None and ss.get("em_c_moy_T") is not None and ss.get("em_c_opt_T") is None:
            poser_moyenne(T)
    st.checkbox("Avec les délais de retour (groupes de 5 éléments, de 4, 3 et 2 numéros) autour de la moyenne",
                key=w, on_change=change,
                help="Coché (par défaut) : Moyenne des tirages règle aussi le délai moyen de retour des groupes de 5 "
                     "éléments (numéros + étoiles) et de 4, 3 et 2 numéros sur la zone de 80 % des vrais tirages. "
                     "Décoché : Moyenne des tirages reste comme avant, sans ces délais.")


def vider_criteres():
    """Tous les critères sur « Indifférent » (les réglages de génération ne bougent pas)."""
    for k in list(st.session_state):
        if str(k).startswith(("em_c_", "sel_em_c_", "et_c_")):
            del st.session_state[k]
    U.vider("em_c_imposes")
    U.vider("em_c_exclus")


def poser_moyenne(T: date):
    """Tout sur Indifférent, puis chaque critère sur la zone habituelle des vrais tirages d'avant T."""
    vider_criteres()
    ss = st.session_state
    zt = zones(T)
    for k, (_, cle, sorte, (mini, maxi)) in MY.CRITERES.items():
        z = zt.zones.get(k)
        if z is None:
            continue
        a, b = max(mini, min(maxi, z.bas)), max(mini, min(maxi, z.haut))
        if sorte == "plage":
            ss[f"em_c_{cle}_m"], ss[f"em_c_{cle}"] = "Choisir", (a, b)
        elif sorte == "nombre":
            ss[f"em_c_{cle}_m"], ss[f"em_c_{cle}_de"], ss[f"em_c_{cle}_a"] = "Entre", a, b
        else:
            ss[f"em_c_mode_{cle}"], ss[f"em_c_nmin_{cle}"], ss[f"em_c_nmax_{cle}"] = "Entre", a, b
    if "consecutifs" in zt.zones:
        ss["em_c_consec"] = "exactement"
    if "correl" in zt.zones:
        ss["em_c_cor_tol"], ss["em_c_cor_prio"] = 1, "oui"
    ss["em_g_tri_ordre"] = "indifferent"
    poser_reglages_optimum(O.regles_moyenne(zones_opt(T), moyenne_avec_delais()), T)
    ss["em_c_moy_T"] = T


def poser_reglages_optimum(ro: O.ReglesOptimum, T: date):
    """Recopie des règles « optimum » dans les réglages à l'écran (délais de retour, limites par mois)."""
    ss = st.session_state
    zo = zones_opt(T)
    for k in O.TAILLES:
        choix, iv = ro.delais.get(k, ("indifferent", None))
        ss[f"em_c_opt_d{k}"] = choix
        zd = zo.delais.get(k)
        if zd is not None:
            de, a = iv or (zd.bas, zd.haut)
            ss[f"em_c_opt_d{k}_de"], ss[f"em_c_opt_d{k}_a"], ss[f"em_c_opt_d{k}_T"] = int(de), int(a), T
    for k in O.LIMITES_MOIS:
        v = ro.mois.get(k)
        ss[f"em_c_opt_m{k}"] = INDIF if v is None else "Au plus"
        if v is not None:
            ss[f"em_c_opt_m{k}_v"] = int(v)


def poser_rejet_optimum():
    """Rejet direct de la Méthode optimum : 6 éléments communs ou plus (5+1, 4+2, 5+2), rien d'autre."""
    ss = st.session_state
    cases = ma_methode_moyenne(O.REJETS_OPTIMUM)
    for k, s_ in CASES:
        ss[f"em_c_case_{k}_{s_}"] = cases.get((k, s_), "indifferent")
    ss["em_c_niv"] = False
    ss["em_c_preset"] = PERSO


BASES_OPTIMUM = {"moyenne": "Moyenne des tirages", "indifferent": "Indifférent (feuille vierge)"}


def base_optimum() -> str:
    return st.session_state.get("em_opt_base", "moyenne")


FORMES_OPT = (K.SUITE4, K.DIZ45, K.FIN45, K.FIN3, K.DIZ3)


def poser_motifs_optimum():
    """Formes éliminées d'office par la Méthode optimum ; les autres lignes restent sur Indifférent."""
    for m in K.elimines_optimum(False):
        st.session_state[f"em_c_mot_{m}"] = "eliminer"


def poser_optimum(T: date, base: Optional[str] = None):
    """Bouton « Méthode optimum ». Base « Moyenne des tirages » (par défaut) : tous les critères de la moyenne des
    tirages, puis les critères optimum. Base « Indifférent » : feuille vierge, puis seulement les critères optimum.
    Critères optimum : rejet à 6 éléments ou plus, tranche la plus chargée pour les délais de retour des groupes de
    5 éléments et de 4, 3 et 2 numéros, limites par mois (au plus 1 tirage à 3 numéros, 4 à 2 numéros)."""
    base = base or base_optimum()
    if base == "indifferent":
        vider_criteres()
    else:
        poser_moyenne(T)
    poser_rejet_optimum()
    poser_reglages_optimum(O.regles_optimum(zones_opt(T)), T)
    poser_motifs_optimum()
    st.session_state["em_c_opt_T"] = T
    st.session_state["em_c_opt_base"] = base


def nom_optimum(base: Optional[str] = None) -> str:
    base = base or st.session_state.get("em_c_opt_base") or base_optimum()
    return "Méthode optimum, base " + ("Indifférent" if base == "indifferent" else "Moyenne des tirages")


def choix_base_optimum(cle: str, T: Optional[date] = None):
    """Choix de la base de la Méthode optimum (gardé d'une rubrique à l'autre). Si la Méthode optimum est en
    service, elle est réappliquée tout de suite avec la nouvelle base."""
    ss = st.session_state
    w = f"{cle}_optbase"
    ss[w] = base_optimum()

    def change():
        ss["em_opt_base"] = ss[w]
        if T is not None and ss.get("em_c_opt_T") is not None:
            poser_optimum(T, ss[w])
    st.radio("Base de la Méthode optimum", list(BASES_OPTIMUM), key=w, format_func=BASES_OPTIMUM.get,
             on_change=change,
             help="Moyenne des tirages (par défaut) : la Méthode optimum part de tous les critères réglés sur la "
                  "moyenne des vrais tirages, puis ajoute ses propres critères. Indifférent : elle part d'une feuille "
                  "vierge (tout sur Indifférent) et n'ajoute que ses propres critères : rejet à 6 éléments ou plus, "
                  "délais de retour des groupes de 5 éléments et de 4, 3 et 2 numéros sur leur tranche la plus "
                  "chargée, limites par mois. Il reste alors bien plus de combinaisons.")


AIDE_MA_METHODE = ("Ma méthode : 7, 6 et 5 éléments communs avec un tirage passé rejetés, 4, 3, 2, 1 et 0 comparés à "
                   "la moyenne des vrais tirages. Les autres critères repassent sur « Indifférent ».")
AIDE_OPTIMUM = ("Méthode optimum : le rejet direct à 6 éléments communs ou plus (5+2, 5+1, 4+2), les délais de retour "
                "des groupes de 5 éléments (numéros + étoiles) et de 4, 3 et 2 numéros (par défaut sur leur tranche la "
                "plus chargée ; tu peux choisir un autre réglage pour chaque groupe dans « 2. Passé de la grille »), "
                "et les limites par mois (au plus 1 tirage à 3 numéros communs, au plus 4 à 2 numéros). Choisis sa "
                "base juste en dessous du bouton : « Moyenne des tirages » (par défaut, tous les autres critères sur "
                "la moyenne des vrais tirages) ou « Indifférent » (feuille vierge, seulement les critères optimum). "
                "Tout reste modifiable."
                " Elle élimine aussi d'office les grilles avec 4 numéros ou plus qui se suivent, 4 ou 5 numéros dans une même dizaine, et 4 ou 5 numéros avec la même finale ; « 3 dans une même dizaine » et « 3 avec la même finale » restent au choix (Indifférent par défaut).")
AIDE_INDIF = "Remet tous les critères sur « Indifférent » (ils sont partagés entre Analyser une grille et le générateur)."


def poser_ma_methode():
    """Bouton « Ma méthode » : critères sur Indifférent, puis la méthode de rareté « Ma méthode »."""
    vider_criteres()
    appliquer_preset("em_c", METHODE_MOYENNE)


def reglage_actif() -> Tuple[bool, bool, bool]:
    """(Ma méthode, Moyenne des tirages, Tout sur Indifférent) : quel bouton est en service."""
    ss = st.session_state
    meth = ss.get("em_c_preset") == METHODE_MOYENNE or (ss.get("em_c_preset") == PERSO and bool(ss.get("em_c_niv")))
    moy = ss.get("em_c_moy_T") is not None and ss.get("em_c_opt_T") is None
    vide = all(ss.get(f"em_c_case_{k}_{s}", "indifferent") == "indifferent" for k, s in CASES)
    return meth, moy, vide and ss.get("em_c_moy_T") is None and ss.get("em_c_opt_T") is None


def optimum_actif() -> bool:
    return st.session_state.get("em_c_opt_T") is not None


def boutons_reglages(cols, T: date, cle: str):
    """Les 4 boutons des réglages ; celui (ou ceux) en service est en couleur."""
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
        ss[f"{cle}_cinq"] = all(ss.get(f"em_c_case_{k}_{s}", "indifferent") == "indifferent" for k, s in NIVEAUX[5])

        def cinq():
            ss["em_c_niv5"] = bool(ss[f"{cle}_cinq"])
            _cinq_moyenne("em_c")
        st.checkbox("Ma méthode : comparer aussi 5 éléments à la moyenne (au lieu de le rejeter d'office)",
                    key=f"{cle}_cinq", on_change=cinq,
                    help="Décoché : 7, 6 et 5 éléments communs rejettent la grille. Coché : seuls 7 et 6 la "
                         "rejettent ; 5 éléments est comparé à la normale des vrais tirages, comme 4, 3, 2, 1 et 0.")
    actifs = [n for n, a in (("Ma méthode", meth), ("Moyenne des tirages", moy), (nom_optimum() if opt else "", opt),
                             ("Tout sur Indifférent", indif)) if a] or ["une méthode avancée (voir « Méthode de rareté » plus bas)"]
    st.caption("En service : **" + " + ".join(actifs) + "** (le bouton en couleur). Tu peux ensuite ajuster chaque "
               "critère.")


def note_moyenne(T: date):
    """Rappel sous les boutons quand « Moyenne des tirages » ou « Méthode optimum » a été appliqué."""
    t1 = st.session_state.get("em_c_opt_T")
    if t1 is not None:
        if t1 == T:
            st.caption(f"« {nom_optimum()} » appliquée pour le tirage du {T:%d/%m/%Y}. " + AIDE_OPTIMUM)
        else:
            st.warning(f"« Méthode optimum » a été calculée pour le tirage du {t1:%d/%m/%Y}, et la date visée est "
                       f"maintenant le {T:%d/%m/%Y}. Clique de nouveau sur « Méthode optimum » pour recalculer.")
        return
    t0 = st.session_state.get("em_c_moy_T")
    if t0 is None:
        return
    zt = zones(t0)
    if t0 == T:
        st.caption(f"« Moyenne des tirages » appliquée pour le tirage du {T:%d/%m/%Y} : calculée sur "
                   f"{entier(zt.nb_tirages)} tirages (dont {entier(zt.nb_12_etoiles)} à 12 étoiles pour les "
                   "étoiles). " + AIDE_MOYENNE)
    else:
        st.warning(f"« Moyenne des tirages » a été calculée pour le tirage du {t0:%d/%m/%Y}, et la date visée est "
                   f"maintenant le {T:%d/%m/%Y}. Clique de nouveau sur « Moyenne des tirages » pour recalculer.")


def _j(x) -> str:
    """Durée en jours, avec l'équivalent en mois ou en années."""
    x = int(round(x))
    if x >= 730:
        return f"{x} j (≈ {x / 365.25:.1f} ans)".replace(".", ",")
    if x >= 60:
        return f"{x} j (≈ {x / 30.44:.0f} mois)"
    return f"{x} j"


AIDE_DELAIS = (
    "**Pourquoi ce critère ?** Une grille contient des groupes de numéros (5 groupes de 4 numéros, 10 groupes de 3, "
    "10 paires) et des groupes de 5 éléments (les 21 façons de prendre 5 des 7 éléments : les 5 numéros, 4 numéros "
    "+ 1 étoile, 3 numéros + 2 étoiles). Certains sont déjà sortis ensemble dans un tirage passé. Si ta grille "
    "sortait au tirage visé, chacun de ces groupes « reviendrait » après un certain délai : le nombre de jours depuis "
    "sa dernière sortie. On prend le **délai moyen** des groupes déjà sortis. Une grille dont aucun groupe de cette "
    "taille n'est jamais sorti n'est pas concernée (elle passe) : c'est le cas d'environ 4 grilles sur 5 pour les "
    "groupes de 5 éléments et de 4 numéros.\n\n"
    "**Ce que l'étude du 3 décembre 2026 a montré** (2 003 tirages depuis 2004) : un même groupe de 5 éléments est "
    "ressorti 259 fois (écart moyen ≈ 6 ans et demi, de 63 jours à 22 ans) ; un groupe de 4 numéros, 218 fois "
    "(≈ 7 ans) ; un groupe de 3, 7 502 fois (≈ 6 ans) ; une paire, 18 805 fois (≈ 15 mois). Les grilles au hasard "
    "donnent les mêmes chiffres : ce critère aide à choisir une grille « dans la normale », il ne change pas les "
    "chances.\n\n"
    "**Pondération** : un tirage de 2005 avait peu d'historique derrière lui, une grille d'aujourd'hui en a 22 ans. "
    "Chaque vrai tirage est donc classé parmi les grilles possibles de son propre jour (avec les étoiles en jeu ce "
    "jour-là), puis ce classement est reporté au tirage visé. Tout est recalculé automatiquement après chaque "
    "nouveau tirage.\n\n"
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
    "numéros en commun avec la grille, et on regarde le mois le plus chargé. L'étude du 3 décembre 2026 (7 tirages "
    "par mois en moyenne) : pour une grille, le mois le plus chargé compte en général 1 tirage à 3 numéros (2 ou "
    "plus : 13 % des vrais tirages) et 3 ou 4 tirages à 2 numéros (5 ou plus : 2 %). D'où les règles de départ : au "
    "plus 1 et au plus 4. Les grilles au hasard donnent les mêmes chiffres : c'est un repère, pas un avantage.")


def bloc_optimum(h, ref: date) -> Optional[O.ReglesOptimum]:
    """Délais de retour des groupes de 5 éléments et de 4, 3 et 2 numéros, limites par mois (Méthode optimum)."""
    ss = st.session_state
    st.markdown("**Délais de retour des groupes et limites par mois (Méthode optimum)**")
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
        ss.setdefault(f"em_c_opt_d{k}", "indifferent")
        if ss.get(f"em_c_opt_d{k}_T") != ref:          # moyenne recalculée automatiquement à chaque tirage
            ss[f"em_c_opt_d{k}_de"], ss[f"em_c_opt_d{k}_a"], ss[f"em_c_opt_d{k}_T"] = zd.bas, zd.haut, ref
        c1, c2, c3, c4 = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Délai moyen de retour des {O.nom_groupe(k)}"
                    "</div>", unsafe_allow_html=True)
        choix = c2.selectbox(f"Délai {k}", O.CHOIX_DELAI, key=f"em_c_opt_d{k}", format_func=O.NOMS_CHOIX_DELAI.get,
                             label_visibility="collapsed")
        iv = None
        if choix == "moyenne":
            a = int(c3.number_input(f"De ({k}, jours)", 0, 20000, key=f"em_c_opt_d{k}_de", label_visibility="collapsed",
                                    help="Minimum en jours (compris). Pré-rempli avec la zone de 80 % des vrais tirages."))
            b = int(c4.number_input(f"À ({k}, jours)", 0, 20000, key=f"em_c_opt_d{k}_a", label_visibility="collapsed",
                                    help="Maximum en jours (compris)."))
            iv = (min(a, b), max(a, b))
        elif choix != "indifferent":
            iv = zd.plage(choix)
            c3.markdown(f"<div style='padding-top:.55rem'>{iv[0]} à {iv[1]} j</div>", unsafe_allow_html=True)
        delais[k] = (choix, iv)
        r = zd.retours
        st.caption(AIDE_CHOIX_DELAI[choix])
        sans = (f" · {zd.sans} vrais tirages n'avaient aucun groupe déjà sorti, et {100 * zd.part_sans:.0f} % des "
                "grilles au hasard n'en ont aucun aujourd'hui (elles passent)" if zd.sans else "")
        st.caption(f"Aujourd'hui (pondéré, {zd.nb} vrais tirages) : moyenne {_j(zd.moyenne)} · plus court "
                   f"{_j(zd.plus_court)} · plus long {_j(zd.plus_long)} · 80 % entre {zd.bas} et {zd.haut} j · tranche "
                   f"la plus chargée {zd.tranche[0]} à {zd.tranche[1]} j" + sans
                   + (f". Retours d'un même groupe observés : {entier(r['nb'])}, écart moyen {_j(r['moyenne'])}, "
                      f"de {r['min']} j à {_j(r['max'])}." if r else "."))
    for k, defaut in O.LIMITES_MOIS.items():
        zm = zo.mois.get(k)
        c1, c2, c3, _ = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Tirages à {k} numéros communs dans un même "
                    "mois (le plus chargé)</div>", unsafe_allow_html=True)
        m = c2.selectbox(f"Mois {k}", [INDIF, "Au plus"], key=f"em_c_opt_m{k}", label_visibility="collapsed")
        v = None
        if m == "Au plus":
            ss.setdefault(f"em_c_opt_m{k}_v", defaut)
            v = int(c3.number_input(f"Au plus ({k})", 0, 30, key=f"em_c_opt_m{k}_v", label_visibility="collapsed"))
        mois[k] = v
        if zm is not None:
            rep_ = " · ".join(f"{x} : {100 * p:.0f} %" for x, p in sorted(zm.repartition.items()))
            st.caption(f"Vrais tirages, mois le plus chargé : moyenne {zm.moyenne:.1f} · 80 % entre {zm.bas} et "
                       f"{zm.haut} · répartition {rep_}. Règle de départ : au plus {defaut}.".replace(".", ",", 1))
    ro = O.ReglesOptimum(delais, mois)
    return ro if ro.actives else None


# --- nombre exact de combinaisons restantes ----------------------------------------------------------

TOTAL_COMBIS = 2118760 * 66
AIDE_RESTANTES = ("Il existe 139 838 160 combinaisons EuroMillions (2 118 760 façons de choisir 5 numéros sur 50, "
                  "fois 66 paires d'étoiles). Le compteur les passe TOUTES au crible des critères activés, sans tirage "
                  "au sort : le chiffre est exact. Le générateur tire ses grilles uniquement dans ce reste. Chaque "
                  "combinaison restante a exactement la même chance de sortir qu'une autre : réduire l'espace sert à "
                  "choisir plus vite une grille « dans la normale », pas à augmenter les chances. Le compte est refait "
                  "après chaque nouveau tirage.")


def _cle_criteres(c: CriteresEM) -> str:
    sans = replace(c, nombre=0, candidates=0, max_communs_entre=None, max_etoiles_communes_entre=None,
                   paires_etoiles_differentes=False, max_utilisations=None, tri="", graine=None)
    return repr(sans)


@st.cache_data(show_spinner=False, max_entries=64)
def _restantes(cle_hist_: str, cle_crit: str, T: date, _c: CriteresEM):
    h = hist()
    h = h.tranche(0, h.avant(T))        # seuls les tirages d'avant le tirage visé comptent
    return compter_restantes(h, _c, R, T, tables(h))


def restantes(c: CriteresEM, T: date):
    return _restantes(cle_hist(), _cle_criteres(c), T, c)


def texte_restantes(r) -> str:
    return (f"**{entier(r.restantes)} combinaisons restantes** sur {entier(r.total)} "
            f"({100 * r.part:.2f} %)".replace(".", ",") + ".")


def bloc_restantes(c: CriteresEM, T: date, cle: str):
    """Compteur exact des combinaisons qui respectent tous les critères activés (sur les 139 838 160)."""
    ss = st.session_state
    vues = ss.setdefault("em_restantes_vues", set())
    marque = (_cle_criteres(c), T, len(hist()))
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown("**🔢 Combinaisons restantes avec ces réglages**")
        clic = c2.button("Compter", key=f"{cle}_compter", width="stretch",
                         type="primary" if marque not in vues else "secondary",
                         help="Compte exactement, sur toutes les combinaisons possibles. Prend de quelques secondes à "
                              "une minute ; le résultat est gardé tant que les réglages et l'historique ne changent pas.")
        if clic:
            with st.spinner("Comptage sur les 139 838 160 combinaisons..."):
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
                       "critères activés (sur 139 838 160).")
        st.caption(AIDE_RESTANTES)


CORRES_MOYENNE = {"dates": "nb_dates", "mult5": "nb_multiples_5", "pairs": "pairs", "bas": "bas", "dizaines": "dizaines",
                  "somme": "somme", "max_dizaine": "max_par_dizaine", "max_unite": "max_meme_finale",
                  "ecart": "amplitude", "et_paires": "etoiles_paires", "et_basses": "etoiles_basses",
                  "et_somme": "somme_etoiles", "tri": "max_triplets", "pai": "max_paires", "pe": "max_paire_etoiles"}


def criteres_methode(methode: str, T: date) -> CriteresEM:
    """Critères d'une méthode, construits directement (sans passer par l'écran) pour le tableau des Repères du
    jour J. methode : indifferent, moyenne, ma_methode, optimum_moyenne, optimum_indifferent."""
    kw: dict = {}
    if methode in ("moyenne", "optimum_moyenne"):
        zt = zones(T)
        z = {k: (max(cr[3][0], min(cr[3][1], zt.zones[k].bas)), max(cr[3][0], min(cr[3][1], zt.zones[k].haut)))
             for k, cr in MY.CRITERES.items() if k in zt.zones}
        kw = {CORRES_MOYENNE[k]: v for k, v in z.items() if k in CORRES_MOYENNE}
        if "consecutifs" in z:
            kw["consecutifs"], kw["nb_consecutifs"] = "exactement", z["consecutifs"]
        kw["nb_niveau"] = {int(k[3:]): v for k, v in z.items() if k.startswith("niv")}
        if "correl" in z:
            kw.update(correl=C.ReglesCorrel(tolerance=1), correl_sources=C.sources_pour(hist(), autres(), T),
                      correl_total=z["correl"])
    if methode == "moyenne":
        kw["optimum"] = O.regles_moyenne(zones_opt(T), moyenne_avec_delais())
    if methode == "ma_methode":
        pr = presets(hist())[METHODE_MOYENNE]
        kw["rarete"] = ReglesRarete(R.seuils(T, int(pr["t4"]), int(pr["t5"])), pr["cases"],
                                    tuple(pr.get("niveaux") or ()))
    if methode.startswith("optimum"):
        kw["rarete"] = ReglesRarete(R.seuils(T), ma_methode_moyenne(O.REJETS_OPTIMUM), ())
        kw["optimum"] = O.regles_optimum(zones_opt(T))
        kw["motifs"] = K.regles_optimum(False)
    return CriteresEM(**kw)


NOMS_METHODES = {"indifferent": "Tout sur Indifférent", "moyenne": "Moyenne des tirages", "ma_methode": "Ma méthode",
                 "optimum_moyenne": "Méthode optimum, base Moyenne des tirages",
                 "optimum_indifferent": "Méthode optimum, base Indifférent"}


def tableau_restantes_methodes(T: date):
    """Repères du jour J : combinaisons restantes pour chaque méthode, réglages de départ."""
    ss = st.session_state
    st.markdown("##### Combinaisons restantes pour chaque méthode (réglages de départ)")
    marque = ("methodes", T, len(hist()), moyenne_avec_delais())
    vues = ss.setdefault("em_restantes_vues", set())
    if st.button("Compter pour chaque méthode", key="em_jj_compter", type="secondary" if marque in vues else "primary",
                 help="Compte exactement, sur les 139 838 160 combinaisons, ce qui reste avec chaque méthode. Peut "
                      "prendre quelques minutes la première fois après un tirage."):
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
                           "Part des 139 838 160": f"{100 * r.part:.2f} %".replace(".", ",")})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption(AIDE_RESTANTES)


def formulaire_criteres(h, ouvrir_rarete: bool = False, cibles: Optional[dict] = None,
                        reference: Optional[date] = None) -> Tuple[CriteresEM, date, ReglesRarete]:
    """Tous les critères d'une grille, communs au Générateur et à Analyser une grille.
    Tout est sur « Indifférent » au départ ; chaque critère peut être ajouté ou retiré."""
    if not cibles:
        T = reference or prochain_tirage()
        boutons_reglages(st.columns(4), T, "em_c_btn")
        note_moyenne(T)
    with _carte("popularite", cibles):
        _titre("Popularité : le seul réglage qui peut changer ce que vous gagnez", cibles)
        st.caption("Toutes les grilles ont la même chance de sortir. Mais les gains sont partagés entre les gagnants "
                   "d'un même rang : une grille que peu de gens jouent rapporte davantage si elle gagne. Les joueurs "
                   "choisissent souvent des dates (1 à 31), des multiples de 5, des suites et des dessins.")
        c1, c2, c3 = st.columns(3)
        pop_mode = c1.selectbox("Popularité de la combinaison", [INDIF, "Éviter les grilles populaires"],
                                key="em_c_pop", help="Indice estimé de 0 (peu jouée) à 100 (très jouée).")
        pop_max = (tuple(c1.slider("Indice de popularité (de... à...)", 0, 100, (0, 30), key="em_c_popmax2"))
                   if pop_mode != INDIF else None)
        pope_mode = c1.selectbox("Popularité des étoiles", [INDIF, "Éviter les étoiles très jouées"],
                                 key="em_c_pope", help="Certaines paires d'étoiles (dates, 7, petits numéros) sont "
                                                       "plus jouées que d'autres.")
        pope_max = (tuple(c1.slider("Indice des étoiles (de... à...)", 0, 100, (0, 40), key="em_c_popemax2"))
                    if pope_mode != INDIF else None)
        nb_dates = plage(c2, "Numéros de 1 à 31 (les dates)", "dates", 0, 5, (1, 3),
                         "Une grille au hasard en a 3 en moyenne : en mettre moins la rend moins populaire.")
        nb_m5 = plage(c2, "Multiples de 5", "mult5", 0, 5, (0, 1))
        suite = c3.selectbox("Suite régulière de 4 numéros (ex. 5-10-15-20 ou 7-8-9-10)",
                             ["indifferent", "sans", "avec"], key="em_c_suite",
                             format_func={"indifferent": INDIF, "sans": "Sans suite régulière",
                                          "avec": "Avec au moins une suite"}.get,
                             help="Beaucoup de joueurs jouent des suites : les éviter rend la grille moins populaire.")
    with _carte("forme", cibles):
        _titre("1. Forme de la grille et des étoiles", cibles)
        c1, c2, c3 = st.columns(3)
        with c1:
            pm = choix_nombre(st, "Numéros pairs (sur 5, le reste est impair)", "pairs", 5, 2,
                              "Exemple : « Entre 2 et 3 » accepte 2 ou 3 numéros pairs.")
            consec = st.selectbox("Numéros qui se suivent (ex. 12-13)", ["indifferent", "aucun", "au_moins_un",
                                                                       "exactement"], key="em_c_consec",
                                  format_func={"indifferent": INDIF, "aucun": "Aucun", "au_moins_un": "Au moins une paire",
                                               "exactement": "Choisir un nombre de paires (exact, au moins, entre...)"}.get)
            nb_consec = (choix_nombre(st, "Paires de numéros qui se suivent", "nbconsec", 4, 1)
                         if consec == "exactement" else None)
            if consec == "exactement" and nb_consec is None:
                consec = "indifferent"
        with c2:
            bas = choix_nombre(st, "Numéros bas (1 à 25) sur 5, le reste est haut (26 à 50)", "bas", 5, 2)
            diz = plage(st, "Dizaines couvertes (1-9, 10-19, 20-29, 30-39, 40-50)", "diz", 1, 5, (3, 5))
        with c3:
            somme = plage(st, "Somme des 5 numéros", "somme", 15, 240, (100, 155),
                          "Une grille au hasard a une somme moyenne de 127,5.")
        c1, c2, c3 = st.columns(3)
        mpd = choix_nombre(c1, "Plus grand groupe de numéros dans une même dizaine", "maxdiz", 5, 2)
        mfi = choix_nombre(c2, "Plus grand groupe de numéros avec le même dernier chiffre", "finale", 5, 2,
                           "Par exemple 3, 13 et 23 finissent tous par 3 : groupe de 3.")
        ampl = plage(c3, "Écart entre le plus petit et le plus grand numéro", "ampl", 4, 49, (25, 49),
                     "Une grille au hasard a un écart moyen d'environ 34.")
        st.markdown("**Étoiles**")
        c1, c2, c3, c4 = st.columns(4)
        ep = choix_nombre(c1, "Étoiles paires (sur 2)", "etp", 2, 1)
        eb = choix_nombre(c2, "Étoiles basses (1 à 6) sur 2", "etb", 2, 1)
        se = plage(c3, "Somme des 2 étoiles", "etsomme", 3, 23, (9, 17), "Moyenne au hasard : 13.")
        ec = trois_choix(c4, "Étoiles qui se suivent (ex. 4-5)", "etcons", "Oui, elles se suivent", "Non")
    with _carte("passe", cibles):
        _titre("2. Passé de la grille (tous les tirages depuis le 13/02/2004)", cibles)
        rr, ref, _ = bloc_rarete(h, "em_c", AUCUNE_REGLE, ouvert=ouvrir_rarete, plat=bool(cibles),
                                 reference_fixe=reference)
        st.caption("Règles de rareté : " + " ; ".join(rr.resume()))
        ro = bloc_optimum(h, ref)
        zmo = zones_motifs(h, ref)
        st.markdown("**5 éléments communs avec un tirage passé** (ligne à part, en plus du rejet à 6 éléments ou plus "
                    "et du délai de retour des groupes de 5 éléments)")
        mot = K.bloc_plusieurs("em_c_mot_", (K.CINQ,), zmo, ref)
        st.markdown("**Numéros qui se suivent : 2 paires, triplet** (délai depuis le dernier vrai tirage qui en "
                    "avait)")
        mot.update(K.bloc_plusieurs("em_c_mot_", (K.PAIRES2, K.TRIPLET), zmo, ref))
        st.markdown("**Suites, dizaines, finales** (la Méthode optimum élimine d'office les 3 premières ; « 3 avec "
                    "la même finale » et « 3 dans une même dizaine » restent au choix)")
        mot.update(K.bloc_plusieurs("em_c_mot_", FORMES_OPT, zmo, ref))
        st.markdown("**Nombre de tirages où la grille a eu exactement k bons éléments** (facultatif)")
        st.caption(f"Pour une grille, on regarde les {entier(len(h))} tirages passés et on compte combien ont 7, 6, "
                   "5... bons éléments avec elle (bons numéros + bonnes étoiles). La colonne de droite donne ce "
                   "qu'une grille au hasard obtient en moyenne. Laissez « Indifférent » si vous ne voulez pas de "
                   "règle à ce niveau.")
        att = E.attendus_par_niveau(h, R)
        MODES = [INDIF, "Exactement", "Au moins", "Au plus", "Entre"]
        niveaux = {}
        for k in range(7, -1, -1):
            c1, c2, c3, c3b, c4 = st.columns([1.3, 1.6, 1, 1, 1.8])
            c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>{k} élément{'s' if k > 1 else ''}</div>",
                        unsafe_allow_html=True)
            m = c2.selectbox(f"Règle {k}", MODES, key=f"em_c_mode_{k}", label_visibility="collapsed")
            base = int(round(att[k]))
            if m == "Entre":
                st.session_state.setdefault(f"em_c_nmin_{k}", max(base - 1, 0))
                st.session_state.setdefault(f"em_c_nmax_{k}", base + 1)
                vmin = int(c3.number_input(f"De ({k})", 0, 5000, key=f"em_c_nmin_{k}",
                                           label_visibility="collapsed", help="Minimum (compris)"))
                vmax = int(c3b.number_input(f"À ({k})", 0, 5000, key=f"em_c_nmax_{k}",
                                            label_visibility="collapsed", help="Maximum (compris)"))
                niveaux[k] = (min(vmin, vmax), max(vmin, vmax))
            elif m != INDIF:
                st.session_state.setdefault(f"em_c_n_{k}", base)
                v = int(c3.number_input(f"N ({k})", 0, 5000, key=f"em_c_n_{k}", label_visibility="collapsed"))
                niveaux[k] = {"Exactement": (v, v), "Au moins": (v, None), "Au plus": (None, v)}[m]
            c4.markdown(f"<div style='padding-top:.55rem' class='legende'>hasard : en moyenne "
                        f"{att[k]:.2f}".replace(".", ",") + " tirage(s)</div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        tm = choix_nombre(c1, "Triplets déjà sortis ensemble", "tri2", 100, 3,
                          "Sur les 10 groupes de 3 numéros de la grille, combien sont déjà sortis ensemble "
                          "(compté avec répétitions).")
        pmax = choix_nombre(c2, "Cumul des 10 paires", "pai2", 2000, 150,
                            "Somme, pour les 10 paires de numéros de la grille, du nombre de tirages où la paire "
                            "est sortie.")
        pe_max = choix_nombre(c3, "Paire d'étoiles déjà sortie (fois)", "pe2", 500, 15)
        st.markdown("**Derniers tirages, numéros chauds, froids et en retard**")
        c1, c2, c3 = st.columns(3)
        nb_der = int(c1.number_input("Derniers tirages pris en compte", 1, 20, 1, key="em_c_nbder"))
        repris = plage(c1, "Numéros déjà sortis dans ces tirages", "repris", 0, 5, (0, 1))
        taille = int(c2.selectbox("Taille des groupes chauds / froids / en retard", [5, 10, 15], index=1,
                                  key="em_c_taille"))
        per = c2.selectbox("Calculés sur", [INDIF, 50, 100, 200, 500], key="em_c_perstats",
                           format_func=lambda x: "tout l'historique" if x == INDIF else f"les {x} derniers tirages")
        derniers_stats = None if per == INDIF else int(per)
        groupes = groupes_numeros(h, R, taille, derniers_stats)
        chauds = plage(c2, "Numéros chauds", "chauds", 0, 5, (1, 2), "Les plus sortis : " + txt(sorted(groupes["chauds"])))
        froids = plage(c3, "Numéros froids", "froids", 0, 5, (1, 2), "Les moins sortis : " + txt(sorted(groupes["froids"])))
        retard = plage(c3, "Numéros en retard", "retard", 0, 5, (1, 2),
                       "Absents depuis le plus longtemps : " + txt(sorted(groupes["en_retard"])))
        st.caption("Chauds : " + txt(sorted(groupes["chauds"])) + " · froids : " + txt(sorted(groupes["froids"]))
                   + " · en retard : " + txt(sorted(groupes["en_retard"])))
        ge = groupes_etoiles(h, R, 3, derniers_stats)
        retd = retards_etoiles(h, R)
        dernieres = h.etoiles_de(len(h) - 1)
        st.markdown("**Étoiles et tirage précédent**")
        c1, c2, c3 = st.columns(3)
        echa = plage(c1, "Étoiles chaudes", "etch", 0, 2, (1, 2), "Les 3 plus sorties : " + txt(ge["chaudes"]))
        efr = plage(c1, "Étoiles froides", "etfr", 0, 2, (1, 2), "Les 3 moins sorties : " + txt(ge["froides"]))
        edern = plage(c2, f"Étoiles du dernier tirage ({txt(dernieres)}) reprises", "etder", 0, 2, (0, 0))
        erm = choix_nombre(c2, "Retard de chaque étoile (tirages depuis sa dernière sortie)", "etret2", 500, 5,
                           "Retards actuels : " + ", ".join(f"{e} → {retd[e]}" for e in range(1, R.etoiles_max + 1)))
        petite = trois_choix(c3, f"Plus petite étoile du tirage précédent ({min(dernieres)})", "petite",
                             f"Oui, la grille contient le {min(dernieres)}", f"Non, sans le {min(dernieres)}",
                             "Votre idée du 1er décembre : la plus petite étoile du dernier tirage revient-elle ? "
                             "Résultat sur tout l'historique dans Étude des comportements, onglet Plus petite étoile.")
    regles_cor, sources_cor, cor_nums, cor_ets, cor_total = bloc_correlation(h, ref, cibles)
    with _carte("numeros", cibles):
        _titre("3. Numéros et étoiles imposés ou exclus", cibles)
        t1, t2, t3, t4 = st.tabs(["Numéros à imposer", "Numéros à exclure", "Étoiles à imposer", "Étoiles à exclure"])
        with t1:
            imposes = U.choisir_numeros("em_c_imposes", "Numéros qui doivent être dans la grille", maxi=5,
                                        options=range(1, 51), hasard=False)
        with t2:
            exclus = U.choisir_numeros("em_c_exclus", "Numéros interdits", maxi=45, options=range(1, 51), rouge=True,
                                       hasard=False)
        with t3:
            et_imp = choisir_etoiles("c_imp", "Étoiles qui doivent être dans la grille", maxi=2)
        with t4:
            et_exc = choisir_etoiles("c_exc", "Étoiles interdites", maxi=10)
    c = CriteresEM(
        popularite_max=pop_max, popularite_etoiles_max=pope_max, nb_dates=nb_dates, nb_multiples_5=nb_m5,
        suite_reguliere=suite, pairs=pm, consecutifs=consec,
        nb_consecutifs=nb_consec or (1, 1), bas=bas, dizaines=diz, somme=somme,
        max_par_dizaine=mpd, max_meme_finale=mfi,
        amplitude=ampl, etoiles_paires=ep,
        etoiles_basses=eb, somme_etoiles=se,
        etoiles_consecutives=ec, rarete=rr if rr.actives else None, nb_niveau=niveaux,
        max_triplets=tm, max_paires=pmax, max_paire_etoiles=pe_max,
        repris_derniers=repris, nb_derniers=nb_der, nb_chauds=chauds, nb_froids=froids, nb_en_retard=retard,
        taille_groupes=taille, nb_derniers_stats=derniers_stats, etoiles_chaudes=echa, etoiles_froides=efr,
        etoiles_dernier=edern, etoile_retard_min=erm, petite_etoile=petite,
        correl=regles_cor, correl_sources=sources_cor if regles_cor else None, correl_nums=cor_nums,
        correl_etoiles=cor_ets, correl_total=cor_total, imposes=imposes, exclus=exclus,
        etoiles_imposees=et_imp, etoiles_exclues=et_exc, optimum=ro, motifs=mot)
    return c, ref, rr


def reinitialiser_criteres():
    for k in list(st.session_state):
        if str(k).startswith(("em_c_", "sel_em_c_", "et_c_", "em_g_")):
            del st.session_state[k]
    U.vider("em_c_imposes")
    U.vider("em_c_exclus")
    st.session_state.pop("em_generees", None)


# --- Repères du jour J ------------------------------------------------------------------------------

def _moy_txt(m: float) -> str:
    return f"{m:.1f}".replace(".", ",")


def envoyer_generateur(T: date, methode, cinq: bool):
    """« Envoyer au générateur » : critères sur la moyenne des vrais tirages d'avant T ; « Ma méthode » en plus
    si demandé (avec 5 éléments comparé à la moyenne si la case est cochée) ; methode == "optimum" : Méthode optimum."""
    if methode == "optimum":
        poser_optimum(T)
        st.session_state["em_page"] = "Générateur de grilles"
        return
    poser_moyenne(T)
    if methode:
        appliquer_preset("em_c", METHODE_MOYENNE)
        if cinq:
            st.session_state["em_c_niv5"] = True
            _cinq_moyenne("em_c")
    st.session_state["em_page"] = "Générateur de grilles"


def page_jour_j(h):
    U.bandeau("Repères du jour J", "Pour la date choisie, chaque critère calculé sur les vrais tirages publiés avant "
                                   "elle, sans saisir de grille. Ces repères décrivent le passé ; ils ne prédisent pas "
                                   "le tirage.")
    if not len(h):
        return
    prochain = prochain_tirage()
    st.session_state.setdefault("em_jj_T", prochain)
    c1, c2 = st.columns([1, 2])
    T = c1.date_input("Tirage visé (jour J)", min_value=h.dates[1], format="DD/MM/YYYY", key="em_jj_T",
                      help="Seuls les tirages publiés avant cette date comptent.")
    c2.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
    cinq = c2.checkbox("Ma méthode : comparer aussi 5 éléments à la moyenne (au lieu de le rejeter d'office)",
                       key="em_jj_cinq")
    with st.spinner("Calcul des repères..."):
        zt = zones(T)
        zn = zones_niveaux(h)
        fin = h.avant(T)
    rejets = (7, 6) if cinq else (7, 6, 5)
    st.caption(f"Tirage du {date_longue(T)} : {entier(zt.nb_tirages)} tirages publiés avant cette date "
               f"(dont {entier(zt.nb_12_etoiles)} à 12 étoiles pour les étoiles).")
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
        rej_o = "rejet direct (aucun tirage accepté)" if k >= 6 else None
        lignes.append({"Critère": MY.libelle_niveau(k), "Moyenne des vrais tirages": _moy_txt(z.moyenne) if z else "",
                       "Moyenne des tirages (80 %)": moy80, "Ma méthode": meth,
                       "Méthode optimum, base Moyenne": rej_o or moy80,
                       "Méthode optimum, base Indifférent": rej_o or ind, "Indifférent": ind})
    for k, cr in MY.CRITERES.items():
        z = zt.zones.get(k)
        if k.startswith("niv") or z is None:
            continue
        lignes.append({"Critère": cr[0], "Moyenne des vrais tirages": _moy_txt(z.moyenne),
                       "Moyenne des tirages (80 %)": f"entre {z.bas} et {z.haut}", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": f"entre {z.bas} et {z.haut}",
                       "Méthode optimum, base Indifférent": ind, "Indifférent": ind})
    zo = zones_opt(T)
    moy_del = moyenne_avec_delais()
    for k, zd in zo.delais.items():
        tr = f"entre {zd.tranche[0]} et {zd.tranche[1]} (tranche la plus chargée)"
        lignes.append({"Critère": f"Délai moyen de retour des {O.nom_groupe(k)} (jours)",
                       "Moyenne des vrais tirages": f"{zd.moyenne:.0f}",
                       "Moyenne des tirages (80 %)": f"entre {zd.bas} et {zd.haut}" if moy_del else
                       "pas utilisé (case décochée)", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": tr, "Méthode optimum, base Indifférent": tr,
                       "Indifférent": ind})
    for k, zm in zo.mois.items():
        lignes.append({"Critère": f"Tirages à {k} numéros communs dans un même mois (le plus chargé)",
                       "Moyenne des vrais tirages": _moy_txt(zm.moyenne),
                       "Moyenne des tirages (80 %)": "pas utilisé", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": f"au plus {O.LIMITES_MOIS[k]}",
                       "Méthode optimum, base Indifférent": f"au plus {O.LIMITES_MOIS[k]}", "Indifférent": ind})
    zmo = zones_motifs(h, T)
    elim = {m: "éliminé d'office" for m in K.elimines_optimum(False)}
    couv = K.COUVERT_MOYENNE
    lignes += K.lignes_jour_j((K.CINQ, K.PAIRES2, K.TRIPLET, *FORMES_OPT), zmo,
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
               "aucune grille. Méthode optimum : le rejet direct à 6 éléments ou plus (5+2, 5+1, 4+2), les délais de "
               "retour des groupes de 5 éléments et de 4, 3 et 2 numéros sur leur tranche la plus chargée (la moitié "
               "des vrais tirages, pondérés par la longueur de leur historique) et les limites par mois. Base "
               "Moyenne : en plus de tous les critères de la moyenne des tirages. Base Indifférent : en partant "
               "d'une feuille vierge, seulement ces critères.")
    K.tableau_jour_j((K.CINQ, K.PAIRES2, K.TRIPLET, *FORMES_OPT), zmo, T)
    tableau_restantes_methodes(T)
    ok = T == prochain
    c1, c2, c3 = st.columns([1, 1, 1])
    c1.button("Envoyer au générateur", key="em_jj_go", type="primary", width="stretch", disabled=not ok,
              on_click=envoyer_generateur, args=(T, False, cinq),
              help="Ouvre le générateur, chaque critère réglé sur la moyenne des tirages. Vous pouvez ensuite tout "
                   "ajuster.")
    c2.button("Envoyer avec Ma méthode en plus", key="em_jj_go_m", width="stretch", disabled=not ok,
              on_click=envoyer_generateur, args=(T, True, cinq),
              help="Même chose, et la méthode de rareté (Ma méthode) est activée en plus.")
    with c1:
        choix_delais_moyenne("em_jj")
    c3.button("Envoyer avec la Méthode optimum", key="em_jj_go_o", width="stretch", disabled=not ok,
              on_click=envoyer_generateur, args=(T, "optimum", cinq), help=AIDE_OPTIMUM)
    with c3:
        choix_base_optimum("em_jj")
    if not ok:
        st.caption(f"Le générateur prépare toujours le prochain tirage (le {prochain:%d/%m/%Y}). Pour envoyer les "
                   "repères, choisissez cette date.")


def reglages_utilises() -> str:
    """Réglages du générateur, notés avec chaque grille enregistrée (onglet « Bilan »)."""
    ss = st.session_state
    if ss.get("em_c_opt_T"):
        return nom_optimum()
    parts = ["Moyenne des tirages"] if ss.get("em_c_moy_T") else []
    pr = ss.get("em_c_preset")
    if pr == METHODE_MOYENNE:
        parts.append("Ma méthode")
    elif pr == PERSO and ss.get("em_c_niv"):
        parts.append("Ma méthode (ajustée)")
    elif pr == PERSO:
        parts.append("méthode personnalisée")
    elif pr and pr != AUCUNE_REGLE:
        parts.append(pr)
    return " + ".join(parts) or "critères personnels, sans méthode de rareté"


def page_generateur(h):
    U.bandeau("Générateur de grilles", f"Grilles pour le tirage du {prochain_tirage():%d/%m/%Y} (à valider avant "
                                       f"{heure(R.heure_limite_jeu)}). Tous les filtres sont sur « Indifférent » au "
                                       "départ : activez seulement ceux que vous voulez. Les mêmes critères servent "
                                       "dans « Analyser une grille ».")
    st.button("Réinitialiser tous les réglages", key="em_gen_reset", on_click=reinitialiser_criteres,
              help="Remet tous les critères sur « Indifférent » (ils sont aussi utilisés par Analyser une grille).")
    st.caption(info_historique(h))
    gen = R.brut["generateur"]
    c_crit, ref, rr = formulaire_criteres(h)
    bloc_restantes(c_crit, ref, "em_gen")
    with st.container(key="carte_em_reglages"):
        st.markdown("#### 4. Réglages de la génération")
        c1, c2, c3, c4 = st.columns(4)
        nombre = int(c1.number_input(f"Grilles à générer ({gen['nb_grilles']})", 1, 30, int(gen["nb_grilles"]),
                                     key="em_g_nombre"))
        cand = int(c2.number_input(f"Candidates tirées ({entier(gen['candidates'])})", 10000, 1000000,
                                   int(gen["candidates"]), 10000, key="em_g_cand",
                                   help="Nombre de grilles tirées au hasard avant d'appliquer les filtres. Plus il y "
                                        "en a, plus on a de chances d'en trouver qui passent des filtres stricts."))
        maxc = c3.selectbox(f"Numéros communs max. entre deux grilles ({gen['max_communs_entre_grilles']})",
                            [INDIF] + list(range(5)), index=1 + int(gen["max_communs_entre_grilles"]), key="em_g_maxc")
        maxe = c4.selectbox("Étoiles communes max. entre deux grilles", [INDIF, 0, 1], key="em_g_maxe")
        c1, c2 = st.columns(2)
        pdiff = c1.checkbox("Paires d'étoiles toutes différentes", True, key="em_g_pdiff",
                            help="Coché : deux grilles proposées n'ont jamais exactement la même paire d'étoiles.")
        ep = c2.checkbox("Enregistrer avec l'option Étoile+ (+1 € par grille)", False, key="em_g_ep")
        tri = st.radio("Ordre de choix parmi les grilles qui passent tous les filtres",
                       ["indifferent", "rarete", "popularite", "mixte"], key="em_g_tri_ordre", horizontal=True,
                       format_func={"indifferent": "Indifférent (au hasard)", "rarete": "Les plus rares d'abord",
                                    "popularite": "Les moins jouées d'abord", "mixte": "Mélange des deux"}.get,
                       help="Souvent, des milliers de grilles passent les filtres : il faut en choisir quelques-unes. "
                            "Les plus rares : groupes de 3 et de 2 numéros (et paire d'étoiles) le moins souvent "
                            "sortis ensemble. Les moins jouées : celles que les autres joueurs choisissent le moins. "
                            "Les chances de gagner sont les mêmes dans tous les cas.")
        mu = st.selectbox("Chaque numéro utilisé au plus... fois dans l'ensemble des grilles (couverture)",
                          [INDIF] + list(range(1, 6)), key="em_g_maxutil",
                          help="Avec 1, les grilles ne partagent aucun numéro : 10 grilles couvrent les 50 numéros.")
        c1, c2 = st.columns(2)
        fixe = c1.checkbox("Fixer la graine aléatoire (pour refaire exactement le même tirage)", key="em_g_fixe",
                           help="Avec la même graine et les mêmes réglages, vous retrouvez exactement les mêmes "
                                "grilles. Laissez décoché pour avoir de nouvelles grilles à chaque fois.")
        graine = int(c2.number_input("Graine", 0, 10 ** 9, 2026, key="em_g_graine")) if fixe else None
    if st.button("🎲  Générer les grilles", type="primary", key="em_btn_generer"):
        c = replace(c_crit, nombre=nombre, candidates=cand, max_communs_entre=None if maxc == INDIF else int(maxc),
                    max_etoiles_communes_entre=None if maxe == INDIF else int(maxe), paires_etoiles_differentes=pdiff,
                    graine=graine, max_utilisations=None if mu == INDIF else int(mu), tri=tri)
        try:
            with st.spinner(f"Tirage de {entier(cand)} candidates et vérification sur tout l'historique..."):
                st.session_state.em_generees = (generer(h, c, R, ref, tables(h)), ref, rr, c)
        except ValueError as e:
            st.error(str(e))
    res = st.session_state.get("em_generees")
    if not res:
        return
    r, ref, rr_utilisees, c_corr = res
    st.markdown("#### Résultat")
    st.info(f"Filtres appliqués : {' ; '.join(r.filtres)}. Référence {ref:%d/%m/%Y}. {entier(r.candidates)} "
            f"candidates tirées, {entier(r.valides)} respectent tous les filtres.")
    if r.message:
        (st.error if not r.grilles else st.warning)(r.message)
    export = []
    prix = R.prix(5, 2, ep)
    for n, g in enumerate(r.grilles, 1):
        a = analyser_grille(h, g.numeros, g.etoiles, R, ref, rr_utilisees, tables(h))
        proches = [x for k in range(7, 2, -1) for x in a.par_niveau[k]][:3]
        txt_proches = " ; ".join(f"{x.date_tirage:%d/%m/%Y} ({x.elements} éléments, {x.age} j)" for x in proches)
        export.append({"numeros": g.numeros, "etoiles": g.etoiles, "verdict": "valide" if a.valide else "rejetée",
                       "triplets": g.triplets, "paires": g.paires, "paire_etoiles": g.paire_etoiles,
                       "popularite": g.popularite, "max_communs": a.max_communs, "proche": txt_proches})
        with st.container(key=f"carte_em_grille_{n}"):
            st.markdown(f"#### Grille {n}")
            U.afficher(boules(g.numeros, g.etoiles))
            s = A.structure(g.numeros)
            st.markdown(f"**Popularité {g.popularite}/100 : {A.classe_popularite(g.popularite)}** "
                        f"({', '.join(A.raisons_popularite(g.numeros, g.etoiles)) or 'aucun motif très joué'})")
            st.caption(f"{'Valide' if a.valide else 'Rejetée'} · {g.triplets} triplet(s) déjà sorti(s) · cumul des "
                       f"paires {g.paires} · paire d'étoiles sortie {g.paire_etoiles} fois · {s['pairs']} pairs · "
                       f"{s['bas']} bas · somme {s['somme']} · plus proches : "
                       f"{txt_proches or 'aucun tirage à 3 bons éléments ou plus'}")
            if st.button(f"Enregistrer comme grille jouée ({euros(prix)})", key=f"em_jouer{n}"):
                with cnx() as cc:
                    alertes = S.alertes_budget(cc, RK, prochain_tirage(), prix)
                    S.ajouter_grille(cc, R, prochain_tirage(), g.numeros, g.etoiles, ep,
                                     note=B.note_generateur(reglages_utilises()))
                st.success(f"Grille enregistrée pour le tirage du {prochain_tirage():%d/%m/%Y}.")
                for x in alertes:
                    st.warning(x)
            if c_corr is not None and c_corr.correl is not None and c_corr.correl_sources is not None:
                dc = C.detailler(g.numeros, g.etoiles, c_corr.correl_sources, c_corr.correl)
                st.caption(f"Corrélation avec les tirages précédents : **{dc.total} élément(s) sur 7** · "
                           + dc.texte().rsplit(" — ", 1)[0])
            with st.expander("Analyse complète de cette grille"):
                afficher_analyse(a, h, f"em_gen{n}", montrer_variante=False, etoile_plus=ep)
    if export:
        telechargements(X.feuilles_grilles(export), f"grilles_euromillions_{ref:%Y%m%d}", "em_gen_exp")
    rappel_independance(h)


# --- mes grilles jouées ----------------------------------------------------------------------------

def page_grilles(h):
    U.bandeau("Mes grilles jouées", "Enregistrez vos grilles : elles sont vérifiées toutes seules après chaque "
                                    "tirage (13 rangs, et Étoile+ si vous l'avez prise). Le budget est commun au "
                                    "Keno, à EuroDreams et à EuroMillions.")
    with cnx() as c:
        liste = S.grilles(c, R, h)
    with st.expander("➕  Ajouter une grille", expanded=not liste):
        c0 = st.columns(2)
        multiple = c0[0].toggle("Grille multiple", key="em_gj_multiple")
        ep = c0[1].toggle("Option Étoile+ (+1 € par grille simple)", key="em_gj_ep")
        gauche, droite = st.columns([3, 2], gap="large")
        with gauche:
            nums = U.choisir_numeros("em_jouee", "Numéros joués" + (" (5 à 10)" if multiple else " (5)"),
                                     maxi=10 if multiple else 5, mini=5, options=range(1, 51))
        with droite:
            ets = choisir_etoiles("jouee", "Étoiles" + (" (2 à 12)" if multiple else " (2)"),
                                  maxi=12 if multiple else 2, mini=2)
            jour = st.date_input("Date du tirage (mardi ou vendredi)", prochain_tirage(), format="DD/MM/YYYY",
                                 key="em_gj_date")
            prix = None
            if nums and ets:
                try:
                    prix = R.prix(len(nums), len(ets), ep)
                    st.caption(f"Prix : {euros(prix)} ({R.nb_grilles_simples(len(nums), len(ets))} grille(s) simple(s))")
                except ValueError as e:
                    st.error(str(e))
            if st.button("Enregistrer la grille", type="primary", disabled=prix is None, key="em_gj_ok"):
                try:
                    with cnx() as c:
                        alertes = S.alertes_budget(c, RK, jour, prix)
                        S.ajouter_grille(c, R, jour, nums, ets, ep)
                    U.vider("em_jouee")
                    vider_etoiles("jouee")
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
        par = st.radio("Bilan", ["Par mois", "Par jour"], horizontal=True, key="em_gj_par")
        b = S.bilan(liste, {"Par mois": "mois", "Par jour": "jour"}[par])
        st.dataframe(pd.DataFrame([{"Période": x["periode"], "Grilles": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]} for x in b]),
                     hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €") for k in ("Joué", "Gagné", "Solde")})
        st.markdown("#### Détail")
        for g in liste:
            tn, te = set(), set()
            if g.resultat_connu:
                i = h.indice(g.date_tirage)
                tn, te = set(h.numeros(i)), set(h.etoiles_de(i))
                rangs = ", ".join(R.libelle_rang(k, s, g.date_tirage) + (f" ×{n}" if n > 1 else "")
                                  for (k, s), n in sorted(g.combos.items(), key=lambda kv: (-kv[0][0], -kv[0][1])))
                etat = (f"{g.bons} bon(s) numéro(s) + {g.bonnes_etoiles} bonne(s) étoile(s) · {rangs or 'perdu'} · "
                        f"gain {euros(g.gain_total)}" + (f" (dont Étoile+ {euros(g.gain_ep)})" if g.etoile_plus else ""))
            else:
                etat = "en attente du tirage"
            c1, c2 = st.columns([8, 1])
            gagne = bool(g.resultat_connu and (g.combos or (g.gain_total or 0) > 0))
            c1.markdown(f'<div class="{U.classe_resultat(g.resultat_connu, gagne)}"><div class="date">'
                        f'{g.date_tirage:%d/%m/%Y}<small>{euros(g.mise)}'
                        f'{" · multiple" if g.multiple else ""}{" · Étoile+" if g.etoile_plus else ""}</small></div>'
                        f'{boules(g.numeros, g.etoiles, tn, te, petite=True, style="")}'
                        f'<span class="score">{U.marque_resultat(g.resultat_connu, gagne)}{html.escape(etat)}</span>'
                        f'</div>', unsafe_allow_html=True)
            if c2.button("Supprimer", key=f"em_suppr{g.id}"):
                with cnx() as c:
                    S.supprimer_grille(c, g.id)
                st.rerun()
    else:
        st.caption("Aucune grille EuroMillions enregistrée.")
    st.markdown("#### Tous les jeux")
    try:
        with cnx() as c:
            tous = S.bilan_tous_jeux(c, RK)
        st.dataframe(pd.DataFrame([{"Jeu": x["jeu"], "Grilles vérifiées": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]}
                                   for x in tous]), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €") for k in ("Joué", "Gagné", "Solde")})
    except Exception as err:      # la rubrique doit rester utilisable même si un autre jeu a un souci
        st.caption(f"Bilan commun indisponible : {err}")
    st.markdown("#### Budget (commun au Keno, à EuroDreams, à EuroMillions et au Loto)")
    from keno import suivi as SK
    with cnx() as c:
        budget = SK.lire_budget(c, RK)
    with st.container(key="carte_em_budget"):
        c1, c2, c3 = st.columns([2, 2, 1])
        bj = c1.number_input("Maximum par jour (0 = aucun)", 0.0, 10000.0, float(budget["max_par_jour"] or 0), 1.0,
                             key="em_bj")
        bm = c2.number_input("Maximum par mois (0 = aucun)", 0.0, 100000.0, float(budget["max_par_mois"] or 0), 5.0,
                             key="em_bm")
        c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if c3.button("Enregistrer", key="em_budget_ok", width="stretch"):
            with cnx() as c:
                SK.fixer_budget(c, bj or None, bm or None)
            st.success("Budget enregistré.")
    with cnx() as c:
        for x in S.alertes_budget(c, RK, prochain_tirage()):
            st.warning(x)


# --- statistiques ----------------------------------------------------------------------------------

def page_stats(h):
    U.bandeau("Statistiques", "Fréquences, retards, paires, triplets et gains réels sur tout l'historique.")
    st.caption(info_historique(h))
    t1, t2, t3, t4, t5, t6 = st.tabs(["Numéros", "Étoiles", "Paires et triplets", "Jamais sortis",
                                      "Répartition d'une grille", "Gains réels par tirage"])
    with t1:
        f, e = A.frequences(h), A.ecarts(h)
        st.bar_chart(pd.DataFrame({"Numéro": list(f), "Sorties": list(f.values())}), x="Numéro", y="Sorties",
                     color=VERT)
        c1, c2, c3 = st.columns(3)
        with c1:
            U.afficher(U.carte("Les plus sortis", U.boules_html(sorted(f, key=lambda n: -f[n])[:5], petite=True)))
        with c2:
            U.afficher(U.carte("Les moins sortis", U.boules_html(sorted(f, key=lambda n: f[n])[:5], style="",
                                                                 petite=True)))
        with c3:
            U.afficher(U.carte("Les plus en retard", U.boules_html(sorted(e, key=lambda n: -(e[n] or 0))[:5], style="",
                                                                   petite=True)))
        st.caption("Ces écarts sont normaux avec le hasard : un numéro « en retard » n'a pas plus de chances de sortir.")
        st.dataframe(pd.DataFrame({"Numéro": list(f), "Sorties": list(f.values()),
                                   "Tirages depuis la dernière sortie": [e[n] for n in f]}),
                     hide_index=True, width="stretch", height=300)
    with t2:
        fe, ee = A.frequences_etoiles(h), A.ecarts_etoiles(h)
        st.dataframe(pd.DataFrame([{"Étoile": k, "Sorties": v["sorties"], "Tirages où elle existait": v["tirages"],
                                    "Part": pct(v["part"]), "Attendu au hasard": round(v["attendu"], 1),
                                    "Tirages depuis la dernière sortie": ee[k]} for k, v in fe.items()]),
                     hide_index=True, width="stretch")
        st.caption("Les étoiles 10 et 11 existent depuis le 10/05/2011, la 12 depuis le 27/09/2016 : on les compare "
                   "donc au nombre de tirages où elles pouvaient sortir.")
        st.markdown("##### Paires d'étoiles les plus fréquentes")
        st.dataframe(pd.DataFrame(A.paires_etoiles(h)[:20], columns=["Étoile", "Avec", "Tirages ensemble"]),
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
            U.afficher(chiffre("Paires jamais sorties", f"{len(pj)} sur 1 225", ", ".join(f"{a}-{b}" for a, b in pj[:30])))
        with c2:
            U.afficher(chiffre("Triplets jamais sortis", f"{entier(tc['jamais'])} sur {entier(tc['total'])}",
                               f"{entier(tc['sortis'])} triplets sont déjà sortis au moins une fois"))
        avec = U.choisir_numeros("em_trip", "Voir des triplets jamais sortis contenant ces numéros", maxi=2,
                                 options=range(1, 51), hasard=False)
        st.dataframe(pd.DataFrame(A.triplets_jamais_sortis(h, avec, 100), columns=["N°1", "N°2", "N°3"]),
                     hide_index=True, width="stretch", height=250)
    with t5:
        g = U.choisir_numeros("em_stat", "Votre grille (5 numéros)", maxi=5, mini=5, options=range(1, 51))
        ets = choisir_etoiles("stat", "Vos 2 étoiles", maxi=2, mini=2)
        if len(g) == 5 and len(ets) == 2:
            a = analyser_grille(h, g, ets, R, tables=tables(h))
            att = E.attendus_par_niveau(h, R)
            st.bar_chart(pd.DataFrame({"Bons éléments": [str(k) for k in range(8)],
                                       "Votre grille": a.comptes, "Moyenne au hasard": att}).set_index("Bons éléments"),
                         color=[OR, VERT], stack=False)
    with t6:
        page_gains_reels(h)


def page_gains_reels(h):
    """Gains réellement versés par rang à chaque tirage (fichiers FDJ)."""
    if "r21" not in h.gains or np.isnan(h.gains["r21"]).all():
        st.warning("Les gains par tirage ne sont pas encore importés (ils arrivent avec les fichiers FDJ, à la "
                   "première mise à jour) : rien n'est inventé en attendant.")
        return
    c1, c2, c3 = st.columns(3)
    debut = c1.date_input("Du", max(h.dates[0], h.dates[-1] - timedelta(days=90)), h.dates[0], h.dates[-1],
                          format="DD/MM/YYYY", key="em_gr_du")
    fin = c2.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key="em_gr_au")
    combos = list(R.rangs().values())
    choisis = c3.multiselect("Combinaisons", combos, combos[:6], key="em_gr_rangs",
                             format_func=lambda c: f"{c[0]} + {c[1]} étoile(s)")
    lignes = []
    for i in range(len(h) - 1, -1, -1):
        d = h.dates[i]
        if not debut <= d <= fin:
            continue
        l = {"Date": d.strftime("%d/%m/%Y"), "Tirage": txt(h.numeros(i)) + " ★ " + txt(h.etoiles_de(i))}
        for k, s in choisis:
            g_eu, rap = h.gain(f"g{k}{s}_eu", i), h.gain(f"r{k}{s}", i)
            l[f"{k}+{s} gagnants"] = None if g_eu is None else int(g_eu)
            l[f"{k}+{s} gain"] = (euros(rap) if rap else "pas de gagnant") if rap is not None else ""
        lignes.append(l)
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=420)
    st.caption("Source : fichiers historiques FDJ. « k + s » = k bons numéros et s bonnes étoiles.")


def page_quasi(h):
    U.bandeau("Quasi-répétitions", "Les couples de tirages qui partagent beaucoup d'éléments (numéros + étoiles), "
                                   "et les grilles sorties plusieurs fois à l'identique.")
    mini = st.select_slider("Bons éléments minimum", [4, 5, 6, 7], 5, key="em_qr_min")
    q = A.quasi_repetitions(h, mini)
    ident = A.grilles_identiques(h)
    c1, c2 = st.columns(2)
    with c1:
        U.afficher(chiffre(f"Couples à {mini} bons éléments ou plus", entier(len(q)), info_historique(h)))
    with c2:
        U.afficher(chiffre("Grilles sorties plusieurs fois à l'identique", str(len(ident))))
    for x in ident:
        st.write(f"{txt(x[0])} ★ {txt(x[1])} : " + ", ".join(d.strftime("%d/%m/%Y") for d in x[2]))
    st.dataframe(pd.DataFrame([{"Bons éléments": x.elements, "Tirage 1": x.date_1.strftime("%d/%m/%Y"),
                                "Tirage 2": x.date_2.strftime("%d/%m/%Y"), "Écart (jours)": x.ecart_jours,
                                "Numéros communs": txt(x.communs), "Étoiles communes": txt(x.etoiles_communes)}
                               for x in q[:500]]), hide_index=True, width="stretch", height=420)


def page_regles(h):
    U.bandeau("Règles et avertissements", "Règles d'EuroMillions vérifiées sur le site et les fichiers officiels FDJ.")
    for x in S.avertissements(R, len(h)):
        st.info(x)
    st.caption(S.AIDE)
    st.markdown("#### Le jeu")
    st.markdown(f"- Une grille : {R.numeros_tires} numéros parmi {R.numeros_total} et {R.etoiles_tirees} étoiles "
                f"parmi {R.etoiles_max}. Mise : {euros(R.mise)} par grille (code My Million compris).\n"
                f"- Option **Étoile+** : {euros(R.prix_etoile_plus)} de plus par grille, gagnante dès 1 bonne étoile, "
                "gains cumulables avec EuroMillions (sauf le jackpot). Depuis le 27/09/2016.\n"
                f"- Tirages le mardi et le vendredi vers {heure(R.heure_tirage)}. Prise de jeu jusqu'à "
                f"{heure(R.heure_limite_jeu)}, résultats vers {heure(R.heure_resultats)}.\n"
                f"- {entier(R.combinaisons())} combinaisons possibles : 1 chance sur {entier(R.combinaisons())} pour "
                "le rang 1.\n"
                "- Historique : 9 étoiles jusqu'au 06/05/2011 (vendredi seulement), 11 étoiles et deux tirages par "
                "semaine depuis le 10/05/2011, 12 étoiles depuis le 27/09/2016.")
    st.markdown("#### Rangs de gains (aujourd'hui)")
    st.dataframe(pd.DataFrame([{"Rang": r, "Combinaison": nom_combo(k, s),
                                "Gain moyen indicatif": euros(R.gain_indicatif(k, s), 0) if r > 1 else "jackpot variable",
                                "1 chance sur": f"{1 / R.probabilite(k, s):,.0f}".replace(",", " ")}
                               for r, (k, s) in R.rangs().items()]), hide_index=True, width="stretch")
    st.markdown("#### Rangs Étoile+")
    st.dataframe(pd.DataFrame([{"Rang Étoile+": r, "Combinaison": nom_combo(k, s)}
                               for r, (k, s) in R.rangs_etoile_plus().items()]), hide_index=True, width="stretch")
    st.markdown("#### Grilles multiples (option)")
    st.dataframe(pd.DataFrame([{"Numéros cochés": n, **{f"{e} étoiles": euros(R.prix(n, e)) if e in v else "—"
                                                        for e in range(2, 13)}}
                               for n, v in R.multiples_possibles().items()]), hide_index=True, width="stretch")
    st.markdown("#### Méthode de rareté historique (facultative)")
    st.markdown("Une grille est comparée à chaque tirage passé : combien de bons numéros (0 à 5) et de bonnes "
                "étoiles (0 à 2) ? Pour chacun des 18 cas, une règle : Indifférent, Rejeter, ou accepté seulement "
                "si le tirage date d'au moins T4, T5 ou N jours. **Tout est sur Indifférent au départ**, dans "
                "Analyser une grille et dans le Générateur.")
    st.dataframe(pd.DataFrame([{"Préréglage": nom, "T4 (jours)": entier(x["t4"]) if x["cases"] else "—",
                                "T5 (jours)": entier(x["t5"]) if x["cases"] else "—", "Explication": x["aide"]}
                               for nom, x in presets(h).items()]), hide_index=True, width="stretch")
    st.caption("Les seuils « tirés de l'historique » sont recalculés à chaque nouveau tirage. Les règles et le "
               "barème sont dans config/euromillions.yaml et peuvent être modifiés.")


# --- point d'entrée ----------------------------------------------------------------------------------

# Palette EuroMillions (vert émeraude et or), posée par-dessus celle du Keno
CSS_EM = """
<style>
:root { --bleu-nuit:#04291f; --bleu:#0b6b4c; --orange:#c98a00; --jaune:#f2c230; --gagne:#f2c230; --gagne-texte:#3d2a00; }
.stApp { background:#f4f8f5; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#04291f 0%,#0b6b4c 100%) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(242,194,48,.20) !important; box-shadow:inset 4px 0 0 #f2c230 !important; }
.bandeau { background:linear-gradient(110deg,#04291f 0%,#0b6b4c 55%,#b8860b 100%) !important; }
.bandeau:after { background:radial-gradient(circle,#f2c230 0%,rgba(201,138,0,.35) 55%,transparent 72%) !important; }
.boule.tiree { background:radial-gradient(circle at 35% 30%,#4fd1a0 0%,#0b6b4c 60%,#04291f 100%) !important; }
.boule.trouve { background:radial-gradient(circle at 35% 30%,#4fd1a0 0%,#0b6b4c 60%,#04291f 100%) !important; color:#fff !important; }
.boule.etoile { background:radial-gradient(circle at 35% 30%,#fff3b0 0%,#f2c230 45%,#c98a00 100%);
  color:#3d2a00; font-weight:800; clip-path:polygon(50% 0%,61% 35%,98% 35%,68% 57%,79% 91%,50% 70%,21% 91%,32% 57%,2% 35%,39% 35%);
  border-radius:0; width:42px; height:42px; }
.boule.etoile.petite { width:34px; height:34px; font-size:.8rem; }
.boule.etoile.trouve { background:radial-gradient(circle at 35% 30%,#fff3b0 0%,#f2c230 45%,#c98a00 100%) !important; color:#3d2a00 !important; }
.gagne:has(.etoile) { filter:drop-shadow(0 0 3px #0b6b4c) drop-shadow(0 0 2px #0b6b4c); }
.gagne:has(.etoile)::after { background:#0b6b4c; color:#fff; }
.sep-etoile { color:#c98a00; font-weight:800; margin:0 4px; }
.carte { border-top:3px solid #f2c230; }
.logo-keno.em { font-size:1.45rem; white-space:nowrap; }
.logo-keno.em span { color:#f2c230 !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button {
  background:linear-gradient(90deg,#0b6b4c,#c98a00) !important; color:#fff !important; border:none !important; }
.stButton > button[kind="secondary"] { border-color:#cfe3d8 !important; }
.stTabs [aria-selected="true"] { background:#0b6b4c !important; color:#fff !important; }
div[class*="st-key-grille"] button[kind="pills"]:hover { border-color:#0b6b4c; background:#eaf5ef; }
div[class*="st-key-grille"]:not([class*="st-key-grille-etoile"]):not([class*="st-key-grille-rouge"]) button[kind="pillsActive"] {
  background:radial-gradient(circle at 35% 30%,#4fd1a0 0%,#0b6b4c 60%,#04291f 100%) !important;
  color:#fff !important; border-color:#04291f !important; box-shadow:0 2px 6px rgba(11,107,76,.45) !important; }
div[class*="st-key-grille"]:not([class*="st-key-grille-etoile"]):not([class*="st-key-grille-rouge"]) button[kind="pillsActive"] p { color:#fff !important; }
div[class*="st-key-grille-etoile"] button[kind="pills"] { border-color:#ecd28a; color:#8a6000; }
div[class*="st-key-grille-etoile"] button[kind="pillsActive"] {
  background:radial-gradient(circle at 35% 30%,#fff3b0 0%,#f2c230 45%,#c98a00 100%) !important;
  color:#3d2a00 !important; border-color:#c98a00 !important; box-shadow:0 2px 6px rgba(201,138,0,.5) !important; }
div[class*="st-key-grille-etoile"] button[kind="pillsActive"] p { color:#3d2a00 !important; font-weight:800; }
</style>
"""


def mise_a_jour_auto():
    """À l'ouverture, puis toutes les 20 minutes : rien n'est téléchargé si aucun tirage n'est attendu.
    La première fois, l'historique 2004-2026 fourni avec l'application est chargé, puis les 6 fichiers FDJ."""
    derniere = st.session_state.get("em_maj_heure")
    if derniere is not None and datetime.now() - derniere <= timedelta(minutes=20):
        return
    with cnx() as c:
        premiere = H.gains_importes(c) == 0
    msg = ("Premier lancement EuroMillions : chargement de l'historique 2004-2026 et des gains FDJ (une minute "
           "environ)..." if premiere else "Vérification des nouveaux tirages EuroMillions...")
    with st.spinner(msg):
        try:
            with cnx() as c:
                rapports = H.mettre_a_jour(c)
        except Exception as err:      # pas de réseau, site FDJ indisponible : l'appli reste utilisable
            rapports = []
            st.session_state.em_maj_erreur = str(err)
        if rapports or derniere is None:
            st.session_state.em_maj = rapports
        try:      # historiques EuroDreams et Loto pour le filtre de corrélation (même base)
            from eurodreams import autres_jeux as AJ
            from eurodreams import historique as HED
            from eurodreams.db import connecter as connecter_ed
            with connecter_ed() as c:
                HED.mettre_a_jour(c)
                AJ.mettre_a_jour(c)
        except Exception:
            pass
    st.session_state.em_maj_heure = datetime.now()


def afficher():
    st.markdown(CSS_EM, unsafe_allow_html=True)
    mise_a_jour_auto()
    st.session_state.setdefault("em_page", "Accueil")
    garder_reglages(st.session_state["em_page"])
    h = hist()
    with st.sidebar:
        U.afficher('<div class="logo-keno em">EURO<span>MILLIONS</span></div>')
        page = st.radio("Menu EuroMillions", list(PAGES), format_func=PAGES.get, key="em_page",
                        label_visibility="collapsed")
        st.set_page_config(page_title=f"{page} · EuroMillions", page_icon="⭐")
        st.divider()
        st.caption(f"Historique : {info_historique(h)}")
        st.caption(f"Tirages mardi et vendredi · jeu jusqu'à {heure(R.heure_limite_jeu)}")
        st.caption(S.AIDE)
    if not len(h):
        st.error("Aucun tirage EuroMillions en base. Utilisez « Mettre à jour maintenant » ou importez le fichier FDJ.")
        if st.session_state.get("em_maj_erreur"):
            st.caption(f"Détail : {st.session_state.em_maj_erreur}")
        page_accueil(h)
        return
    {"Repères du jour J": page_jour_j,
     "Accueil": page_accueil, "Recherche de tirages": page_recherche, "Analyser une grille": page_analyse,
     "Rétro-test d'un tirage passé": page_retro, "Étude des comportements": page_etude,
     "Générateur de grilles": page_generateur, "Mes grilles jouées": page_grilles,
     "Bilan": lambda h_: B.page_bilan("EuroMillions", "em"), "Statistiques": page_stats,
     "Quasi-répétitions": page_quasi, "Règles et avertissements": page_regles}[page](h)
