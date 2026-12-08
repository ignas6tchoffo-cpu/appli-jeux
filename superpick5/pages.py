"""Pages Streamlit de la rubrique « Super Pick5 ». Appelée par app.py quand le jeu choisi est « Super Pick5 ».

Même esprit que le Quinté+ : carte de la prochaine course, générateur avec les 3 méthodes et toutes les formules,
mes tickets (vérifiés tout seuls), bilan, suivi à blanc, rétro-test avec options. Textes en français simple."""
from __future__ import annotations

import html
import pickle
from datetime import date, datetime, timedelta
from typing import List, Optional

import json
import numpy as np
import pandas as pd
import streamlit as st

from keno import ui as U
from quinte import donnees as D
from quinte import maj as MJ
from quinte import melange as ML
from quinte import rupture as RU
from quinte import suivi as S
from quinte.config import RACINE, charger_regles
from quinte.db import parametre
from quinte.importeur import etat_import
from quinte.tickets import FORMULES, Ticket

from . import calibrage as SC
from . import maj as SMJ
from . import methodes as SM
from . import retro as SR
from .db import FICHIER_PICK5, connecter, connecter_pick5
from .importeur import import_pick5_en_cours, lancer_pick5_en_arriere_plan

R = charger_regles()
PARI = "SUPER_PICK5"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]
PAGES = {
    "Aujourd'hui": "🏁  Aujourd'hui",
    "Générateur": "🎟️  Générateur de tickets",
    "Mes tickets": "🎫  Mes tickets",
    "Bilan": "📒  Bilan et suivi à blanc",
    "Rétro-test": "⏪  Rétro-test",
    "Données": "🗄️  Données et règles",
}
CANAUX = {"pdv": "Point de vente", "internet": "En ligne (Internet)"}
AUTRE = "Autre (favoris, à la main)"
MELANGE = "Mélange (2 méthodes ou plus)"
CHOIX_METHODES = SM.METHODES + [SM.PRONO, "Favoris (cote)", MELANGE, "Mon choix"]
METHODES_TICKET = SM.METHODES + [SM.PRONO]          # méthodes qu'on peut noter sur un ticket (en plus des mélanges)
PAS_DE_PRONO = ("Pas de pronostic PMU publié pour cette course (ou trop court) : la méthode « Pronostic PMU » ne peut "
                "pas être utilisée ici.")


# --- outils ----------------------------------------------------------------------------------------------------

def cnx():
    return connecter()


def euros(x: float, dec: int = 2) -> str:
    return f"{x:,.{dec}f} €".replace(",", " ").replace(".", ",")


def nb(x, d: int = 1) -> str:
    return "–" if x is None or x != x else f"{x:.{d}f}".replace(".", ",")


def date_longue(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def evenements(co) -> dict:
    try:
        return json.loads(co["evenements"] or "{}")
    except (ValueError, TypeError, KeyError, IndexError):
        return {}


def pactole(co) -> dict:
    """Pactole (cagnotte) du Super Pick5 annoncé sur la course : {canal: montant €}."""
    out = {}
    for x in evenements(co).get("cagnottes") or []:
        tp = str(x.get("typePari") or "")
        if tp in ("SUPER_PICK5", "E_SUPER_PICK5") and x.get("montant"):
            out["internet" if tp.startswith("E_") or x.get("cagnotteInternet") else "pdv"] = x["montant"] / 100
    return out


def paris_course(co) -> dict:
    """{canal: {mise, flexi}} du Super Pick5 d'après paris[] de la course (sinon config)."""
    out = {}
    for p in evenements(co).get("paris_offerts") or []:
        if p.get("pari") == PARI:
            out[p.get("canal", "pdv")] = p
    return out


def flexis(co, canal: str) -> List[int]:
    o = paris_course(co).get(canal)
    fl = o.get("flexi") if o else (R.paris.get(PARI, {}).get("flexi") or [])
    return sorted({100} | {int(x) for x in fl}, reverse=True)


def partants(course_id: int) -> pd.DataFrame:
    with cnx() as c:
        return pd.read_sql_query("SELECT * FROM partants WHERE course_id=? ORDER BY num", c, params=(course_id,))


def tableau_direct() -> pd.DataFrame:
    with cnx() as c:
        return SM.tableau(c, R, cote_ref=False)


def course_g(course_id: int) -> pd.DataFrame:
    t = tableau_direct()
    return SM.course_du_tableau(t, course_id).reset_index(drop=True) if len(t) else t


def calibrage() -> dict:
    with cnx() as c:
        t, rap, _, _, _ = SR.donnees_retro(c, None, R)
    return SC.calibrer(SC.lignes_calibrage(t, rap)) if len(t) else {}


def etat_texte(e: dict) -> str:
    if not e.get("maj"):
        return "Mise à jour PMU en cours..."
    m = datetime.fromisoformat(e["maj"])
    txt = f"Données PMU mises à jour à {m:%Hh%M}" + ("" if m.date() == date.today() else f" le {m:%d/%m}")
    if e.get("en_cours"):
        txt += " · mise à jour en cours..."
    if e.get("erreur"):
        txt += f" · dernier souci : {e['erreur'][:80]}"
    return txt


def prono_course(course_id: int) -> Optional[List[int]]:
    """Pronostic PMU de la course (numéros dans l'ordre du PMU), None s'il n'est pas publié."""
    with cnx() as c:
        try:
            r = c.execute("SELECT num FROM pronostics WHERE course_id=? AND source='PMU' ORDER BY rang",
                          (course_id,)).fetchall()
        except Exception:
            return None
    return [int(x[0]) for x in r] or None


def classements_course(g: pd.DataFrame, course_id: int, ok: List[int]) -> dict:
    """Tous les classements de la course (méthodes, pronostic PMU s'il existe, favoris, hasard), non-partants exclus."""
    cl = SM.classements(g, R, prono_course(course_id)) if len(g) else {}
    cl = {k: [n for n in v if n in ok] for k, v in cl.items()}
    cl[ML.HASARD] = [n for n in ML.hasard(course_id + SM.DECALAGE["sp5"], ok)]
    return cl


def classement_source(g: pd.DataFrame, source: str, course_id: Optional[int] = None,
                      ok: Optional[List[int]] = None) -> List[int]:
    if course_id is not None:
        cl = classements_course(g, course_id, ok if ok is not None else [int(x) for x in g["num"]])
    else:
        cl = SM.classements(g, R) if len(g) else {}
    if source in cl:
        return cl[source]
    return cl.get("Favoris (cote)", [])


# --- carte de la prochaine course --------------------------------------------------------------------------------

def carte_prochaine(cle: str):
    with cnx() as c:
        co = SMJ.prochaine_course(c)
    if co is None:
        st.info("Aucune course Super Pick5 en base pour l'instant : la mise à jour va la chercher.")
        return None
    dep = MJ.depart(co)
    jour = date.fromisoformat(co["date_course"])
    quand = "aujourd'hui" if jour == date.today() else ("demain" if jour == date.today() + timedelta(days=1) else "")
    pt = partants(co["id"])
    nps = [f"{int(r.num)} {r.nom}" for r in pt.itertuples() if r.non_partant]
    pa = pactole(co)
    with st.container(key=cle):
        fini = bool(co["arrivee"])
        st.markdown(f"#### 🏁 {'Dernier' if fini else 'Prochain'} Super Pick5 : {date_longue(jour)}"
                    f"{f' ({quand})' if quand else ''}{f' à {dep:%Hh%M}' if dep else ''}")
        st.markdown(f"**R{co['reunion']}C{co['course']} · {co['hippodrome'] or ''}** · {co['libelle'] or ''} · "
                    f"{D.nom_discipline(co['discipline'])} · {co['distance'] or '?'} m · "
                    f"**{co['nb_partants'] or co['nb_declares'] or '?'} partants**"
                    + (f" · non-partants : {', '.join(nps)}" if nps else ""))
        lignes = []
        if pa:
            lignes.append("💰 Pactole du Super Pick5 : " + " · ".join(f"**{euros(v, 0)}** {CANAUX[k].lower()}"
                                                                       for k, v in pa.items()))
        else:
            lignes.append("💰 Pactole : pas annoncé sur cette course.")
        pc = paris_course(co)
        mise = (pc.get("pdv") or {}).get("mise") or R.mise_base(PARI, "pdv")
        lignes.append(f"Mise de base {euros(mise)} par combinaison · Flexi possible : "
                      + ", ".join(f"{f} %" for f in flexis(co, "pdv") if f != 100)
                      + " · payé seulement avec les 5 premiers (Ordre, Super Désordre ou Désordre).")
        st.markdown("  \n".join(lignes))
    return co


def afficher_rapports(course_id: int):
    with cnx() as c:
        rap = pd.read_sql_query("SELECT * FROM rapports WHERE course_id=? AND type_pari=? ORDER BY canal, dividende_base DESC",
                                c, params=(course_id, PARI))
    if not len(rap):
        st.caption("Rapports du Super Pick5 pas encore publiés.")
        return
    t = rap.copy()
    t["Rang"] = t["libelle"].str.replace("Super Pick5 ", "", regex=False)
    t["montant"] = [("pas de gagnant (va au pactole)" if not (v or 0) else f"{euros(v)} pour 2 €")
                    for v in t["dividende_base"]]
    piv = t.pivot_table(index=["Rang", "combinaison"], columns="canal", values="montant", aggfunc="first").reset_index()
    ordre = {"Ordre": 0, "Super Désordre": 1, "Désordre": 2, "1NP": 3}
    piv = piv.assign(_o=piv["Rang"].map(lambda x: ordre.get(x, 9))).sort_values(["_o", "combinaison"]).drop(columns="_o")
    piv = piv.rename(columns={"combinaison": "Combinaison", "pdv": "Point de vente", "internet": "En ligne"})
    st.dataframe(piv, hide_index=True, width="stretch")
    st.caption("Super Désordre = les 5 premiers avec 2 chevaux inversés (10 ordres possibles). 1NP = 4 des 5 premiers "
               "+ un non-partant. Un ticket ne touche que son meilleur rang.")


# --- encadré « Conseillé » (audacieuse) ----------------------------------------------------------------------------

def ligne_prix(t: Ticket) -> str:
    """« 24 combinaisons × 2 € = 48 € sans Flexi → 12 € avec Flexi 25 % (à choisir sur la borne ou l'appli) »."""
    nbc = t.nb_combinaisons()
    sans = Ticket(t.pari, t.formule, t.chevaux, bases=t.bases, canal=t.canal, flexi=100).cout(R)
    txt = f"{nbc} combinaison(s) × {euros(R.mise_base(t.pari, t.canal))} = {euros(sans)} sans Flexi"
    if t.flexi != 100:
        txt += f" → **{euros(t.cout(R))} avec Flexi {t.flexi} %** (choisis bien Flexi {t.flexi} % sur la borne ou l'appli)"
    else:
        txt = f"**{txt}**"
    if t.formule in ("champ_reduit", "champ_total") and t.bases:
        txt += (f"  \nÀ écrire : **{texte_grille(t)}** — les bases gardent leur place, les associés tournent sur "
                "les X dans tous les ordres (règle du PMU).")
    if t.complement is not None:
        txt += f"  \nCheval de complément : **{t.complement}** (gratuit : il remplace un non-partant, en dernière place)."
    return txt


def texte_grille(t: Ticket) -> str:
    """« 9-15-X-11-X / 1,3,4,5 » comme sur le terminal du PMU."""
    return f"{t.grille()} / {','.join(map(str, t.chevaux))}"


def alerte_prix(prix: float):
    if prix > 50:
        st.error(f"⚠️ Ticket à {euros(prix)} : très cher. Le Super Pick5 se gagne rarement ; ne joue que ce que tu "
                 "acceptes de perdre.")
    elif prix > 15:
        st.warning(f"Ticket à {euros(prix)} : plus de 15 €. Vérifie que c'est bien le prix que tu veux mettre.")


def grille_bases(pref: str, ok: List[int], defaut: List[int], fmt) -> tuple:
    """Grille de 5 places : un numéro (base) ou X sur chaque place. Renvoie (bases, places)."""
    st.caption("Grille du ticket : mets une base sur la place que tu veux, X sur les places des associés "
               "(1 à 4 bases).")
    cols = st.columns(5)
    bases, places = [], []
    for i in range(5):
        d = defaut[i] if i < len(defaut) and defaut[i] in ok else None
        v = cols[i].selectbox(f"{i + 1}{'re' if i == 0 else 'e'} place", [None] + ok,
                              index=([None] + ok).index(d), format_func=lambda n: "X" if n is None else fmt(n),
                              key=f"{pref}_p{i}")
        if v is not None and v not in bases:
            bases.append(int(v))
            places.append(i + 1)
    return bases, places


def choix_complement(pref: str, ok: List[int], bases: List[int], fmt, col=None) -> Optional[int]:
    zone = col or st
    v = zone.selectbox("Cheval de complément (gratuit, facultatif)", [None] + [n for n in ok if n not in bases],
                       format_func=lambda n: "aucun" if n is None else fmt(n), key=f"{pref}_compl",
                       help="Si un de tes chevaux ne part pas, il est remplacé par ce cheval, placé en dernière "
                            "position. Il ne coûte rien.")
    return int(v) if v is not None else None


def encadre_conseille(course_id: int, cle: str):
    """Les 2 tickets conseillés (méthode audacieuse) pour la prochaine course, recalculés avec les cotes de cet instant."""
    with cnx() as c:
        co = c.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    if co is None or co["arrivee"]:
        return
    pt = partants(course_id)
    noms = {int(r.num): r.nom for r in pt.itertuples()}
    ok = [int(r.num) for r in pt.itertuples() if not r.non_partant]
    g = course_g(course_id)
    if len(g):
        g = g[g["num"].astype(int).isin(ok)].reset_index(drop=True)
    with st.container(border=True, key=f"conseil_{cle}"):
        st.markdown("#### ⭐ Conseillé : méthode audacieuse")
        if not len(g) or g["cote"].isna().all():
            st.info("Les cotes de cette course ne sont pas encore publiées : les chevaux conseillés apparaîtront ici "
                    "dès qu'elles le seront.")
            return
        cl = [n for n in SM.classements(g, R).get(SM.NOM_AUDACIEUSE, []) if n in ok]
        canal = st.radio("Où joues-tu ?", list(CANAUX), format_func=CANAUX.get, horizontal=True, key=f"{cle}_canal")
        tks = SM.tickets_conseilles(cl, g, canal)
        if not tks:
            st.info("Pas assez de chevaux (ou modèle pas encore prêt) pour les tickets conseillés.")
            return
        st.caption(f"Recalculé à {datetime.now():%Hh%M} avec les cotes de cet instant (elles bougent jusqu'au départ : "
                   "regarde de nouveau 10-15 min avant). Ordre de l'audacieuse : "
                   + " · ".join(f"{n} {noms.get(n, '')}" for n in cl[:6]))
        cols = st.columns(len(tks))
        for col, (k, lib, t) in zip(cols, tks):
            with col:
                st.markdown(f"**{'a' if k == 'c6' else 'b'}) {lib}**  \n" + ligne_prix(t))
                if t.bases:
                    st.markdown("Bases : **" + " - ".join(f"{n} {noms.get(n, '')}" for n in t.bases) + "**  \n"
                                "Avec : " + " - ".join(f"{n} {noms.get(n, '')}" for n in t.chevaux))
                else:
                    st.markdown("Chevaux : **" + " - ".join(f"{n} {noms.get(n, '')}" for n in t.chevaux) + "**")
                st.code(t.texte(R, dict(co)), language=None)
                if st.button("Enregistrer dans « Mes tickets »", key=f"{cle}_save_{k}"):
                    with cnx() as c:
                        S.enregistrer(c, co["date_course"], co["reunion"], co["course"], t, R,
                                      f"Conseillé Super Pick5 ({lib})", methode=SM.NOM_AUDACIEUSE)
                    st.success("Ticket enregistré : il sera vérifié tout seul.")
        st.markdown(SM.PHRASE_CONSEIL)
        st.caption("Les autres méthodes et toutes les formules restent disponibles "
                   + ("juste en dessous." if cle == "gen" else "dans le Générateur."))


# --- pages ---------------------------------------------------------------------------------------------------

def page_aujourdhui():
    U.bandeau("Super Pick5", "Un pari PMU sur une course par jour (vers 17-19 h) : trouver les 5 premiers. Gros "
                             "rapports, mais c'est du « tout ou rien » : pas de Bonus 4sur5.")
    e = SMJ.rafraichir(R)
    st.caption("🔄 " + etat_texte(e))
    co = carte_prochaine("carte_sp_aujourdhui")
    if co is not None and not co["arrivee"]:
        st.fragment(run_every=timedelta(seconds=60))(encadre_conseille)(int(co["id"]), "auj")
        g = course_g(co["id"])
        pt = partants(co["id"])
        if len(g) and g["cote"].notna().any():
            cl = SM.classements(g, R, prono_course(int(co["id"])))
            st.markdown("**Ouverte**" if RU.ouverte(g) else "Course **pas « ouverte »** (favori à 5 contre 1 ou moins)")
            marque = {}
            for m, court in ((SM.NOM_ACTUELLE, "A"), (SM.NOM_AUDACIEUSE, "Au"), (SM.NOM_RUPTURE, "R"), (SM.PRONO, "P")):
                for n in cl.get(m, [])[:6]:
                    marque.setdefault(n, []).append(court)
            tab = pt[pt["non_partant"] == 0][["num", "nom", "cote_direct", "cote_reference", "driver"]].copy()
            tab["Méthodes (6 premiers)"] = tab["num"].map(lambda n: " ".join(marque.get(int(n), [])))
            tab = tab.sort_values("cote_direct")
            st.dataframe(tab.rename(columns={"num": "N°", "nom": "Cheval", "cote_direct": "Cote", "cote_reference":
                                             "Cote de référence", "driver": "Driver / jockey"}), hide_index=True,
                         width="stretch")
            st.caption("A = méthode actuelle, Au = audacieuse, R = rupture, P = pronostic PMU"
                       + ("" if SM.PRONO in cl else " (pas encore publié pour cette course)")
                       + ". Prépare ton ticket dans le Générateur.")
        else:
            st.info("Les cotes de cette course ne sont pas encore publiées.")
    with cnx() as c:
        der = SMJ.derniere_terminee(c)
    if der is not None:
        st.markdown(f"### Dernière arrivée : {date_longue(date.fromisoformat(der['date_course']))} · "
                    f"R{der['reunion']}C{der['course']} {der['hippodrome'] or ''}")
        st.markdown("**Arrivée : " + " - ".join(der["arrivee"].split("-")[:5]) + "**")
        afficher_rapports(der["id"])
        with cnx() as c:
            mes = [t for t in S.tickets(c, R) if t["date"] == der["date_course"]]
        for t in mes:
            st.markdown(f"🎫 {t['resume']} · {t['methode']} : "
                        + (f"**{euros(t['gain'])}** ({', '.join(dict.fromkeys(t['libelles']))})" if t["gain"] > 0
                           else ("perdu" if t["connu"] else "en attente des rapports")))


def page_generateur():
    U.bandeau("Générateur Super Pick5", "Les 3 méthodes du Quinté+ appliquées au Super Pick5, avec toutes les formules.")
    co = carte_prochaine("carte_sp_gen")
    if co is None:
        return
    if co["arrivee"]:
        st.info("La course est finie. Le prochain Super Pick5 apparaîtra dès que le PMU publie le programme.")
        return
    st.fragment(run_every=timedelta(seconds=60))(encadre_conseille)(int(co["id"]), "gen")
    st.markdown("##### Toutes les méthodes et toutes les formules")
    st.fragment(run_every=timedelta(seconds=60))(_generateur)(int(co["id"]))


def _generateur(course_id: int):
    e = SMJ.rafraichir(R, attente=0)
    with cnx() as c:
        co = c.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    pt = partants(course_id)
    noms = {int(r.num): r.nom for r in pt.itertuples()}
    ok = [int(r.num) for r in pt.itertuples() if not r.non_partant]
    g = course_g(course_id)
    st.caption("🔄 " + etat_texte(e) + " · classement recalculé avec les cotes de cet instant.")
    if not len(g) or g["cote"].isna().all():
        st.info("Cotes pas encore publiées : l'ordre des numéros est utilisé en attendant.")
    a, b = st.columns(2)
    source = a.selectbox("Méthode", CHOIX_METHODES, index=CHOIX_METHODES.index(SM.NOM_AUDACIEUSE), key="sg_source",
                         help="Audacieuse (conseillée, choisie par défaut) : des chevaux crédibles mais peu "
                              "joués (paie plus quand ça sort). Actuelle : les chevaux les plus probables. Rupture : 1 favori + les rangs 4 à 7 + le rang 9. "
                              "Pronostic PMU : la sélection publiée par le PMU. Mélange : on mélange 2 méthodes ou plus.")
    canal = b.radio("Où joues-tu ?", list(CANAUX), format_func=CANAUX.get, horizontal=True, key="sg_canal")
    nom_melange = None
    if source == MELANGE:
        cls = classements_course(g, course_id, ok)
        m1, m2 = st.columns([3, 2])
        choisies = m1.multiselect("Méthodes à mélanger (2 ou plus, dans l'ordre où tu les choisis)", ML.SOURCES,
                                  default=[SM.NOM_ACTUELLE, SM.NOM_AUDACIEUSE], format_func=lambda m: ML.COURTS.get(m, m),
                                  key="sg_mel")
        facon = m2.radio("Façon de mélanger", list(ML.FACONS), format_func=ML.FACONS.get, horizontal=True,
                         key="sg_mel_facon",
                         help="Addition : on additionne les rangs de chaque cheval dans les méthodes choisies (le plus "
                              "petit total passe devant). Partage : chaque méthode donne à tour de rôle son meilleur "
                              "cheval pas encore pris.")
        manque = [m for m in choisies if m not in cls]
        if SM.PRONO in manque:
            st.warning(PAS_DE_PRONO + " Le mélange se fait sans lui.")
        choisies_ok = [m for m in choisies if m in cls]
        if len(choisies) < 2:
            st.info("Choisis au moins 2 méthodes à mélanger.")
            cl = cls.get(choisies_ok[0], ok) if choisies_ok else ok
        else:
            cotes = dict(zip(g["num"].astype(int), g["cote"])) if len(g) else {}
            cl = ML.melanger(cls, choisies_ok, facon, cotes, ok) or ok
            nom_melange = ML.nom(choisies, facon)
    elif source == SM.PRONO:
        cl = classement_source(g, source, course_id, ok)
        if SM.PRONO not in classements_course(g, course_id, ok):
            st.warning(PAS_DE_PRONO + " En attendant, ce sont les favoris de la cote.")
    else:
        cl = classement_source(g, source, course_id, ok) if source != "Mon choix" else ok
    cl = [n for n in cl if n in ok] or ok
    if source == "Mon choix":
        cl = st.multiselect("Tes chevaux (dans l'ordre que tu veux écrire)", ok, format_func=lambda n: f"{n} {noms[n]}",
                            key="sg_choix")
    else:
        st.caption("Ordre de la méthode : " + " · ".join(f"{n} {noms.get(n, '')}" for n in cl[:9]))
    x1, x2, x3 = st.columns(3)
    formule = x1.radio("Formule", ["combine", "unitaire", "champ_reduit", "champ_total"], format_func=FORMULES.get,
                       key="sg_formule")
    fl_opts = flexis(co, canal)
    flexi = x3.selectbox("Mise", fl_opts, index=fl_opts.index(25) if 25 in fl_opts and formule != "unitaire" else 0,
                         format_func=lambda f: "Mise de base entière (2 €)" if f == 100 else f"Flexi {f} %",
                         key=f"sg_flexi_{formule}")
    if formule == "unitaire":
        nums = SM.ticket_methode(source, cl, g, 5) if source in SM.METHODES or source == "Favoris (cote)" else (
            SM.ordre_ecrit(cl[:5], g) if source == MELANGE and len(g) else cl[:5])
        nums = x2.multiselect("Les 5 chevaux, dans l'ordre écrit", ok, default=[n for n in nums if n in ok][:5],
                              max_selections=5, format_func=lambda n: f"{n} {noms[n]}", key=f"sg_u_{source}")
        t = Ticket(PARI, "unitaire", nums, canal=canal, flexi=flexi)
    elif formule == "combine":
        n = int(x2.number_input("Nombre de chevaux (6 à 11)", 6, max(6, min(11, len(ok))), min(6, max(6, len(ok))),
                                key="sg_n"))
        nums = SM.ticket_methode(source, cl, g, n) if source in SM.METHODES or source == "Favoris (cote)" else (
            SM.ordre_ecrit(cl[:n], g) if source == MELANGE and len(g) else cl[:n])
        nums = x2.multiselect("Chevaux (ordre écrit)", ok, default=[x for x in nums if x in ok][:n],
                              format_func=lambda k: f"{k} {noms[k]}", key=f"sg_c_{source}_{n}")
        t = Ticket(PARI, "combine", nums, canal=canal, flexi=flexi)
    else:
        nbb = int(x2.radio("Bases proposées par la méthode", [1, 2, 3, 4], index=1, horizontal=True, key="sg_nbb"))
        fmt = lambda k: f"{k} {noms.get(k, '')}"
        cle_g = f"sg_g_{source}_{nbb}_{nom_melange or ''}"
        bases, places = grille_bases(cle_g, ok, [x for x in cl[:nbb] if x in ok], fmt)
        if not 1 <= len(bases) <= 4:
            st.warning("Mets entre 1 et 4 bases sur la grille (5 bases = un ticket unitaire).")
            return
        if formule == "champ_total":
            assoc = [x for x in ok if x not in bases]
            st.caption("Associés : tous les autres partants (" + ", ".join(map(str, assoc)) + ").")
        else:
            nba = int(st.number_input("Nombre d'associés proposés par la méthode", 1, 14,
                                      {1: 6, 2: 5, 3: 6, 4: 4}[nbb], key=f"sg_nba_{nbb}"))
            reste = [x for x in cl if x not in bases]
            defa = reste[:nba] if source in (SM.NOM_RUPTURE, SM.PRONO, "Hasard") or not len(g) else \
                SM.ordre_ecrit(reste[:nba], g)
            assoc = st.multiselect("Associés (joués sur les X, dans tous les ordres)", [x for x in ok if x not in bases],
                                   default=[x for x in defa if x in ok], format_func=fmt,
                                   key=f"sg_a_{cle_g}_{nba}_{'-'.join(map(str, bases))}")
        compl = choix_complement(f"sg_{formule}", ok, bases, fmt)
        t = Ticket(PARI, formule, assoc, bases=bases, canal=canal, flexi=flexi, places=places, complement=compl)
    if formule in ("unitaire", "combine"):
        fmt0 = lambda k: f"{k} {noms.get(k, '')}"
        t.complement = choix_complement(f"sg_{formule}", ok, list(t.chevaux), fmt0)
    nbc = t.nb_combinaisons()
    if nbc == 0:
        st.warning("Ticket incomplet : choisis assez de chevaux.")
        return
    prix = t.cout(R)
    st.markdown(f"### {nbc} combinaison(s) · prix **{euros(prix)}**")
    st.markdown(ligne_prix(t))
    alerte_prix(prix)
    # chances et rapport estimé
    tous = list(dict.fromkeys(t.bases + t.chevaux))
    if len(g) and g["cote"].notna().any() and len(tous) >= 5:
        g2 = g.assign(cote=g["cote"].fillna(g["cote"].max() * 2))
        ch = RU.chances(g2, tous if formule != "champ_reduit" else tous, 5, 0.85)
        if ch:
            cal = calibrage()
            p_ticket = ch["p_desordre"] if formule in ("combine", "champ_total", "unitaire") else None
            msg = []
            if formule in ("combine", "champ_total") and p_ticket:
                msg.append(f"Chances que les 5 premiers soient dans ton ticket : environ **1 sur {RU.un_sur(p_ticket)}**")
            elif formule == "unitaire":
                msg.append(f"Chances d'avoir les 5 premiers (désordre) : environ **1 sur {RU.un_sur(ch['p_desordre'])}**")
            if cal.get("desordre") is not None:
                r = np.array([SC.estime(float(q), cal["desordre"]) or 0 for q in ch["q"]])
                moy = float((r * ch["p"]).sum() / max(ch["p"].sum(), 1e-300)) * flexi / 100
                msg.append(f"si ça sort en désordre : environ **{euros(moy, 0)}**"
                           + (f", en Super Désordre ~{euros(moy * cal.get('ratio_super', 1), 0)}" if cal.get("ratio_super") else ""))
            st.markdown(" · ".join(msg))
            st.caption("Ordres de grandeur : chances selon les cotes (aplaties), rapports estimés d'après les Super Pick5 "
                       f"déjà courus ({cal.get('n', 0)} courses). L'Ordre peut payer beaucoup plus (des dizaines de "
                       "milliers d'euros pour 2 €), mais il est très rare.")
    st.code(t.texte(R, dict(co)), language=None)
    meth = nom_melange or (source if source in METHODES_TICKET else None)
    if st.button("Enregistrer ce ticket dans « Mes tickets »", type="primary", key="sg_save"):
        with cnx() as c:
            S.enregistrer(c, co["date_course"], co["reunion"], co["course"], t, R,
                          f"Générateur Super Pick5 ({nom_melange or source})", methode=meth)
        st.success("Ticket enregistré : il sera vérifié tout seul dès que les rapports seront publiés.")


def ajout_main():
    a, b, c_ = st.columns(3)
    jour = a.date_input("Date de la course", date.today(), format="DD/MM/YYYY", key="st_jour")
    with cnx() as cx:
        co = cx.execute("SELECT * FROM courses WHERE date_course=? LIMIT 1", (jour.isoformat(),)).fetchone()
    if co is None:
        st.caption("Pas de Super Pick5 en base pour cette date.")
        return
    pt = partants(co["id"])
    noms = {int(r.num): r.nom for r in pt.itertuples()}
    ok = [int(r.num) for r in pt.itertuples() if not r.non_partant] or list(noms)
    canal = b.radio("Joué", list(CANAUX), format_func=CANAUX.get, horizontal=True, key="st_canal")
    formule = c_.radio("Formule", ["unitaire", "combine", "champ_reduit", "champ_total"], format_func=FORMULES.get,
                       key="st_formule")
    fmt = lambda n: f"{n} {noms.get(n, '')}"
    bases: List[int] = []
    if formule == "unitaire":
        ch = st.multiselect("Les 5 chevaux dans l'ordre écrit", ok, max_selections=5, format_func=fmt, key="st_u")
    elif formule == "combine":
        ch = st.multiselect("Chevaux (6 ou plus)", ok, format_func=fmt, key="st_c")
    places: List[int] = []
    if formule in ("champ_reduit", "champ_total"):
        bases, places = grille_bases("st_g", ok, [], fmt)
        if len(bases) > 4:
            st.warning("4 bases au plus sur la grille.")
            return
        ch = [n for n in ok if n not in bases] if formule == "champ_total" else \
            st.multiselect("Associés (joués sur les X)", [n for n in ok if n not in bases], format_func=fmt, key="st_a")
    compl = choix_complement("st", ok, list(bases) if formule in ("champ_reduit", "champ_total") else list(ch), fmt)
    y1, y2, y3 = st.columns(3)
    fl = y1.selectbox("Mise", flexis(co, canal), format_func=lambda f: "Mise de base entière" if f == 100 else f"Flexi {f} %",
                      key=f"st_flexi_{canal}")
    mult = int(y2.number_input("Mises de base par combinaison", 1, 100, 1, key="st_mult", disabled=fl != 100))
    meth = y3.selectbox("Méthode", METHODES_TICKET + [AUTRE], index=len(METHODES_TICKET), key="st_meth")
    t = Ticket(PARI, formule, list(ch), bases=list(bases), canal=canal, flexi=fl, multiple=mult if fl == 100 else 1,
               places=places, complement=compl)
    if t.nb_combinaisons() == 0:
        st.caption("Choisis les chevaux : le prix s'affichera ici.")
        return
    st.markdown(f"**{t.nb_combinaisons()} combinaison(s) · prix {euros(t.cout(R))}**  \n" + ligne_prix(t))
    alerte_prix(t.cout(R))
    if st.button("Enregistrer ce ticket", type="primary", key="st_save"):
        with cnx() as cx:
            S.enregistrer(cx, jour.isoformat(), co["reunion"], co["course"], t, R, "Saisie à la main",
                          methode=meth if meth in METHODES_TICKET else None)
        st.success("Ticket enregistré.")


def page_tickets():
    U.bandeau("Mes tickets Super Pick5", "Tes tickets, vérifiés automatiquement avec les rapports du bon canal.")
    SMJ.rafraichir(R, attente=2)
    with st.expander("➕ Ajouter un ticket à la main"):
        ajout_main()
    with cnx() as c:
        lst = S.tickets(c, R)
    if not lst:
        st.info("Aucun ticket pour l'instant. Prépare-en un dans le Générateur, ou ajoute-le à la main.")
        return
    tab = pd.DataFrame([{"N°": t["id"], "Date": t["date"], "Course": t["course"], "Canal": CANAUX[t["canal"]],
                         "Ticket": t["resume"], "Méthode": t["methode"], "Prix": euros(t["cout"]),
                         "Résultat": (euros(t["gain"]) + " · " + ", ".join(dict.fromkeys(t["libelles"]))) if t["gain"] > 0
                         else ("perdu" if t["connu"] else "en attente")} for t in lst])
    st.dataframe(tab, hide_index=True, width="stretch")
    with st.expander("✏️ Corriger la méthode d'un ticket"):
        i = st.selectbox("Ticket", [t["id"] for t in lst], key="st_meth_id",
                         format_func=lambda k: next(f"n°{t['id']} · {t['date']} · {t['resume']}" for t in lst if t["id"] == k))
        m = st.selectbox("Méthode", METHODES_TICKET + [AUTRE], key="st_meth_val")
        if st.button("Enregistrer la méthode", key="st_meth_ok"):
            with cnx() as c:
                S.changer_methode(c, i, m if m in METHODES_TICKET else None)
            st.success("Méthode corrigée.")
            st.rerun()
    with st.expander("🗑️ Supprimer un ticket"):
        i = st.selectbox("Ticket à supprimer", [t["id"] for t in lst], key="st_suppr_id")
        if st.button("Supprimer ce ticket", key="st_suppr"):
            with cnx() as c:
                c.execute("DELETE FROM tickets WHERE id=?", (int(i),))
                c.commit()
            st.rerun()


def page_bilan():
    U.bandeau("Bilan Super Pick5", "Ce que tu as misé et gagné, et le suivi « à blanc » des 3 méthodes.")
    with cnx() as c:
        lst = [t for t in S.tickets(c, R) if t["connu"]]
        sb = SMJ.bilan_suivi(c, R)
    if lst:
        d = pd.DataFrame(lst)
        mise, gain = d["cout"].sum(), d["gain"].sum()
        a, b, c_ = st.columns(3)
        a.metric("Misé", euros(mise))
        b.metric("Gagné", euros(gain))
        c_.metric("Solde", euros(gain - mise))
        par = d.groupby("methode").agg(tickets=("id", "size"), gagnés=("gain", lambda s_: int((s_ > 0).sum())),
                                       misé=("cout", "sum"), gagné=("gain", "sum")).reset_index()
        par.insert(3, "% gagnés", (100 * par["gagnés"] / par["tickets"]).round(0))
        par["% rendu"] = (100 * par["gagné"] / par["misé"]).round(0)
        st.dataframe(par.rename(columns={"methode": "Méthode"}), hide_index=True, width="stretch")
    else:
        st.info("Pas encore de ticket vérifié.")
    suivi_audacieuse(sb, "sba")
    sb = sb[~sb["ticket"].astype(str).str.startswith("Conseillé")].drop(
        columns=[c_ for c_ in ("cotes_notees", "minutes_avant") if c_ in sb], errors="ignore") if len(sb) else sb
    st.markdown("### Suivi à blanc des méthodes (sans jouer)")
    st.caption("10 à 15 minutes avant chaque départ, l'appli note les chevaux de chaque méthode (et du pronostic PMU "
               "quand il est publié) avec les cotes du moment (même appli fermée, grâce aux alertes du Quinté+). Voici "
               "ce qu'auraient rendu ces tickets.")
    if not len(sb):
        st.info("Pas encore de course notée et terminée : le suivi démarre à la prochaine course.")
        return
    canal = st.radio("Canal", list(CANAUX), format_func=CANAUX.get, horizontal=True, key="sb_canal")
    x = sb[sb["canal"] == canal]
    r = resume_suivi(x, ["methode", "ticket"])
    st.dataframe(r.rename(columns={"methode": "Méthode", "ticket": "Ticket"}), hide_index=True, width="stretch")
    with st.expander("Détail course par course"):
        st.dataframe(x, hide_index=True, width="stretch")


def resume_suivi(x: pd.DataFrame, par: List[str]) -> pd.DataFrame:
    """Jours joués, jours gagnés (gain > 0), % jours gagnés, misé, gagné, % rendu."""
    r = x.groupby(par, sort=False).agg(**{"jours joués": ("date", "size"),
                                          "jours gagnés": ("gain", lambda s_: int((s_ > 0).sum())),
                                          "misé": ("mise", "sum"), "gagné": ("gain", "sum")}).reset_index()
    r.insert(len(par) + 2, "% jours gagnés", (100 * r["jours gagnés"] / r["jours joués"]).round(0))
    r["% rendu"] = (100 * r["gagné"] / r["misé"]).round(0)
    return r


def suivi_audacieuse(sb: pd.DataFrame, cle: str):
    st.markdown("### Suivi à blanc audacieuse (les 2 tickets conseillés)")
    st.caption("Chaque jour, 10 à 15 minutes avant le départ, l'appli note tout seule les 2 tickets conseillés (sans "
               "argent) avec les cotes du moment : a) combiné 6 Flexi 25 % (3 €), b) 2 bases + 4 "
               "chevaux Flexi 25 % (12 € : 24 combinaisons, prix corrigé le 07/12/2026, les mises passées sont "
               "recalculées). Après l'arrivée, ils sont vérifiés avec les rapports point de vente et en ligne.")
    cons = sb[sb["ticket"].astype(str).str.startswith("Conseillé")] if len(sb) else sb
    if not len(cons):
        st.info("Pas encore de course notée et terminée : le suivi démarre à la prochaine course.")
    else:
        ca = st.radio("Canal", list(CANAUX), format_func=CANAUX.get, horizontal=True, key=f"{cle}_canal")
        y = cons[cons["canal"] == ca]
        ra = resume_suivi(y, ["ticket"])
        st.dataframe(ra.rename(columns={"ticket": "Ticket"}), hide_index=True, width="stretch")
        st.dataframe(y.drop(columns=["methode", "canal"]).rename(columns={
            "date": "Date", "ticket": "Ticket", "chevaux": "Chevaux", "mise": "Mise", "gain": "Gain", "rang": "Rang payé",
            "cotes_notees": "Cotes notées", "minutes_avant": "Noté (min avant)"}).sort_values("Date", ascending=False),
            hide_index=True, width="stretch")


def _donnees(jeu: str):
    c = connecter()
    c5 = connecter_pick5() if jeu == "pick5" else None
    t, rap, np_, rap5, np5 = SR.donnees_retro(c, c5, R)
    pr = SR.pronos(c, c5)
    if jeu == "pick5":
        return t, rap5, np5, "PICK5", pr
    return t, rap, np_, PARI, pr


@st.cache_resource(show_spinner=False, max_entries=4)
def _retro(jeu: str, cle: str):
    t, rap, np_, pari, pr = _donnees(jeu)
    return SR.jouer(t, rap, np_, pari, jeu, R, n_hasard=3 if jeu == "pick5" else 10, prono=pr)


@st.cache_resource(show_spinner=False, max_entries=12)
def _retro_types(jeu: str, cle: str, types: tuple):
    """Formules des captures (champs 1 à 4 bases, champ total, combinés 9 à 11), calculées à la demande ; gardées en
    mémoire tant que la base ne change pas (donc recalculées au plus une fois par jour, après la mise à jour)."""
    t, rap, np_, pari, pr = _donnees(jeu)
    return SR.jouer(t, rap, np_, pari, jeu, R, n_hasard=3 if jeu == "pick5" else 10, prono=pr, types=list(types))


@st.cache_resource(show_spinner=False, max_entries=8)
def _retro_melanges(jeu: str, cle: str, melanges: tuple, types: tuple):
    """Mélanges choisis (ou tous) pour les types de ticket demandés. Gardé en mémoire tant que la base ne change pas."""
    t, rap, np_, pari, pr = _donnees(jeu)
    return SR.jouer(t, rap, np_, pari, jeu, R, n_hasard=0, prono=pr, melanges=[(list(m), f) for m, f in melanges],
                    seulement_melanges=True, types=list(types))


def _cle_base(c) -> str:
    r = c.execute("SELECT COUNT(*), MAX(date_course), (SELECT COUNT(*) FROM rapports) FROM courses").fetchone()
    return "/".join(map(str, r))


def page_retro():
    U.bandeau("Rétro-test Super Pick5", "Les 3 méthodes rejouées sur les vraies courses, avec les vrais rapports.")
    with cnx() as c:
        n_sp = c.execute("SELECT COUNT(DISTINCT course_id) FROM rapports WHERE type_pari=?", (PARI,)).fetchone()[0]
        cle = _cle_base(c)
    n_p5, cle5, bornes = 0, "", ("", "")
    if FICHIER_PICK5.exists():
        with connecter_pick5() as c5:
            n_p5 = c5.execute("SELECT COUNT(DISTINCT course_id) FROM rapports WHERE type_pari='PICK5'").fetchone()[0]
            bornes = c5.execute("SELECT MIN(date_course), MAX(date_course) FROM courses").fetchone()
            cle5 = _cle_base(c5)
    jeux = {"sp5": f"Super Pick5 réels ({n_sp} courses depuis le 05/11/2026)"}
    if n_p5:
        jeux["pick5"] = f"Ancien Pick5 ({n_p5} courses du {bornes[0]} au {bornes[1]}, désordre seulement, 1 €)"
    a, b, c_ = st.columns(3)
    jeu = a.radio("Courses", list(jeux), format_func=jeux.get, key="sr_jeu")
    typ = b.selectbox("Ticket", list(SR.TYPES), index=1, format_func=lambda k: SR.TYPES[k][0], key="sr_typ",
                      help="Toutes les formules du PMU : combinés 6 à 11, champ réduit 1 à 4 bases + 4 à 12 associés, "
                           "champ total 3 ou 4 bases. Bases = les premiers chevaux de la méthode, à leur place ; "
                           "associés joués dans tous les ordres.")
    flexi = c_.selectbox("Mise", [100, 50, 25], index=2 if typ != "u" else 0,
                         format_func=lambda f: "Mise entière" if f == 100 else f"Flexi {f} %", key="sr_flexi")
    d1, d2 = st.columns(2)
    canal = d1.radio("Canal", list(CANAUX), format_func=CANAUX.get, horizontal=True, key="sr_canal")
    jours = d2.radio("Jours joués", ["tous", "ouvertes", "weekend"], horizontal=True, key="sr_jours",
                     format_func={"tous": "Tous", "ouvertes": "Courses ouvertes", "weekend": "Samedi et dimanche"}.get)
    if import_pick5_en_cours():
        st.caption("⏳ L'ancien Pick5 s'importe en arrière-plan : ce choix se complétera tout seul.")
    with st.spinner("Calcul du rétro-test (la première fois : quelques secondes à quelques minutes)..."):
        res = _retro(jeu, cle + "|" + cle5)
    if typ not in SR.TYPES_DE_BASE:
        with st.spinner(f"Calcul de la formule « {SR.TYPES[typ][0]} » (la première fois : jusqu'à quelques minutes)..."):
            res = dict(res)
            res.update(_retro_types(jeu, cle + "|" + cle5, (typ,)))
    mel = st.multiselect("Mélange : ajouter au tableau les méthodes mélangées (2 ou plus, dans l'ordre choisi ; addition "
                         "et partage s'ajoutent en bas du tableau)", ML.SOURCES, format_func=lambda m: ML.COURTS.get(m, m),
                         key="sr_mel")
    strats = list(SR.STRATS)
    if len(mel) >= 2:
        mels = tuple((tuple(mel), f) for f in ML.FACONS)
        with st.spinner("Calcul du mélange..."):
            res = dict(res)
            res.update(_retro_melanges(jeu, cle + "|" + cle5, mels, (typ,)))
        strats += [ML.nom(m, f) for m, f in mels]
    elif mel:
        st.caption("Choisis au moins 2 méthodes pour voir un mélange.")
    tab = SR.tableau(res, typ, canal, flexi, jours, strats=strats)
    if not len(tab):
        st.info("Pas assez de courses pour ce choix.")
        return
    tableau_retro(tab)
    if jeu == "pick5":
        st.caption("Ancien Pick5 rejoué avec la règle du Super Pick5 : bases à leur place, associés dans tous les "
                   "ordres. Le « Coût moyen/jour » est le prix au Super Pick5 (2 € la combinaison, Flexi compris) ; "
                   "le % rendu ne change pas avec cette règle (le prix et les gains sont multipliés pareil).")
    n_pr = sum(len(v) for (t_, s_, c_, _), v in res.items() if t_ == typ and s_ == SM.PRONO and c_ == canal)
    n_tot = max([len(v) for (t_, s_, c_, _), v in res.items() if t_ == typ and s_ == "Favoris (cote)" and c_ == canal]
                or [0])
    st.caption("% sans top1 / top3 : ce qui reste si on enlève le meilleur jour / les 3 meilleurs jours (pour voir si "
               "tout tient à un coup de chance ; « top3 » = le **chiffre prudent**). Le hasard = moyenne de joueurs qui "
               "choisissent leurs chevaux au hasard. "
               + (f"**Pronostic PMU** : joué sur {n_pr} courses sur {n_tot} ; les courses sans pronostic publié "
                  "(avant le 08/07/2026 pour l'ancien Pick5) sont exclues de sa ligne et des mélanges qui le contiennent."
                  if n_tot else ""))
    det = SR.detail(res, typ, canal, flexi)
    if len(det):
        with st.expander("🔎 Détail course par course (chevaux joués par chaque méthode)"):
            st.dataframe(det, hide_index=True, width="stretch")
            st.caption("Cote utilisée pour choisir les chevaux : le relevé de l'appli vers 15 min avant le départ "
                       "(ou le dernier entre 5 et 15 min avant) quand il existe ; sinon la cote de référence du PMU, "
                       "figée environ 25 min avant le départ. Les cotes bougent beaucoup dans les dernières minutes : "
                       "un ticket fait à un autre moment peut donc avoir d'autres chevaux. "
                       "Champ réduit : le 1er numéro est la base.")
    with st.expander("⭐ Suivi à blanc (les tickets conseillés, notés chaque jour sans jouer)"):
        with cnx() as c:
            suivi_audacieuse(SMJ.bilan_suivi(c, R), "sra")
    with st.expander("🧪 Tous les mélanges de 2 ou 3 méthodes (70 essais) : lesquels auraient le mieux marché ?"):
        tous_les_melanges(jeu, cle + "|" + cle5, typ, canal, flexi, jours, jeux)
    if jeu == "sp5" and n_sp < 100:
        st.warning(f"Seulement {n_sp} courses : un seul bon jour change tout. Regarde aussi l'ancien Pick5 (plus de "
                   "courses, même type de courses) et l'estimation sur 12 ans de Quinté+ ci-dessous.")
    est = RACINE / "essais_pmu" / "superpick5" / "estimation_quinte.pkl"
    if est.exists():
        with st.expander("📚 Estimation sur 12 ans de Quinté+ (2014 → 2026)"):
            try:
                E = pickle.load(open(est, "rb"))
                X = E["X"]
                h = (X.assign(t=X["rang"].notna()).groupby(["periode", "typ", "strat"])
                     .agg(courses=("t", "size"), avec_les_5=("t", "sum")).reset_index())
                h["1 jour sur"] = (h["courses"] / h["avec_les_5"].replace(0, np.nan)).round(0)
                st.markdown("**Combien de fois le ticket aurait eu les 5 premiers** (courses du Quinté+, plus grosses "
                            "qu'au Super Pick5 : c'est donc plus dur ici)")
                st.dataframe(h[h["typ"] == typ].drop(columns="typ"), hide_index=True, width="stretch")
                st.markdown("**En euros : estimation** (rapports Super Pick5 estimés d'après la cote de l'arrivée, "
                            "Flexi 25 %, unitaire à 2 €)")
                st.dataframe(E["E"].reset_index().query("typ == @typ").drop(columns="typ").round(1), hide_index=True,
                             width="stretch")
                st.caption("Hypothèse forte : le rapport du Super Pick5 est estimé d'après la popularité de l'arrivée "
                           "(appris sur les Super Pick5 déjà courus) et plafonné aux plus gros vus. « % prudent » : "
                           "un combiné ne touche que le Désordre. 2014-2023 : le modèle a été appris sur ces années.")
            except Exception as e:
                st.caption(f"Estimation illisible : {e}")


COLS_RETRO = {"stratégie": "Stratégie", "jours": "Jours joués", "jours gagnants": "Jours gagnés",
              "% jours gagnés": "% jours gagnés", "misé": "Misé", "gagné": "Gagné", "% rendu": "% rendu",
              "% sans top1": "% sans top1", "% sans top3": "% sans top3 (prudent)", "ordre": "Ordre",
              "super désordre": "Super désordre", "désordre": "Désordre", "≥50": "≥50", "≥500": "≥500", "≥1000": "≥1000",
              "plus gros": "Plus gros", "pire série": "Pire série", "coût/jour": "Coût moyen/jour (prix Super Pick5)"}


def tableau_retro(tab: pd.DataFrame):
    cols = [x for x in COLS_RETRO if x in tab.columns]
    v = tab[cols].round(1).rename(columns=COLS_RETRO)
    for c_ in ("Jours joués", "Jours gagnés"):
        if c_ in v:
            v[c_] = v[c_].round(0)
    st.dataframe(v, hide_index=True, width="stretch")


def tous_les_melanges(jeu: str, cle: str, typ: str, canal: str, flexi: int, jours: str, jeux: dict):
    st.caption("Chaque méthode seule, puis les 70 mélanges (35 groupes de 2 ou 3 méthodes × addition / partage), sur "
               f"les courses choisies en haut ({jeux.get(jeu, jeu)}), avec le ticket « {SR.TYPES[typ][0]} ». "
               "Chevaux écrits du mieux coté au moins bien coté (une méthode seule garde sa façon d'écrire).")
    if not st.toggle("Calculer (la première fois : jusqu'à quelques minutes pour l'ancien Pick5)", key="sr_tous"):
        return
    with st.spinner("Calcul des 70 mélanges..."):
        res = _retro_melanges(jeu, cle, tuple((tuple(m), f) for m, f in SR.seules_et_melanges()), (typ,))
    a, b = st.columns(2)
    tri = a.radio("Trier par", list(ML.TRIS), format_func=lambda k: ML.TRIS[k].replace(
        "2024-2026 (le vrai test)", "2024-2026" if jeu == "pick5" else "après 2023"), horizontal=True, key="sr_tous_tri")
    if jeu != "pick5" and tri == "2024-2026":
        tri = "rendu"
    ca = b.radio("Canal", list(CANAUX), format_func=CANAUX.get, index=list(CANAUX).index(canal), horizontal=True,
                 key="sr_tous_canal")
    tab = SR.classement_melanges(res, typ, ca, flexi, jours)
    if not len(tab):
        st.info("Pas de données pour ce choix.")
        return
    seules = tab[tab["Mélange"].str.contains(" + ", regex=False) == False]  # noqa: E712
    mel = tab[tab["Mélange"].str.contains(" + ", regex=False)]
    per = ("jusqu'à 2023", "2024-2026")
    v = ML.cote_a_cote(mel, seules, tri, periodes=per)
    if jeu != "pick5":
        v = v.drop(columns=[c_ for c_ in v.columns if c_.split(" · ")[0] in per])
    for c_ in v.columns:
        if c_.startswith("jours gagnés"):
            v[c_] = v[c_].map(lambda x: f"{x:.0f}" if x == x else "–")
        elif "·" in c_:
            v[c_] = v[c_].map(lambda x: f"{x:.0f} %" if x == x else "–")
    st.dataframe(v, hide_index=True, width="stretch")
    st.warning("⚠️ Attention à la chance : au Super Pick5, un seul bon jour (Ordre ou Super Désordre) fait monter le "
               "% rendu très haut. Regarde d'abord le **chiffre prudent** (sans les 3 meilleurs jours) et le nombre de "
               "jours gagnés. Le pronostic PMU n'existe que depuis le 08/07/2026 : ses mélanges ont beaucoup moins de "
               "jours joués. Un bon chiffre passé ne garantit rien pour la suite.")


def page_donnees():
    U.bandeau("Données et règles", "Ce qui est en base, la mise à jour, et les règles du Super Pick5.")
    with cnx() as c:
        e = etat_import(c)
    st.markdown(f"**Super Pick5** : {e['nb_courses']} courses en base"
                + (f" (du {e['premiere']} au {e['derniere']})" if e["premiere"] else "") + ".")
    if FICHIER_PICK5.exists():
        with connecter_pick5() as c5:
            e5 = etat_import(c5)
            prog = parametre(c5, "import_progression")
        st.markdown(f"**Ancien Pick5** (pour le rétro-test) : {e5['nb_courses']} courses"
                    + (f" (du {e5['premiere']} au {e5['derniere']})" if e5["premiere"] else "")
                    + (f" · import en cours : {prog}" if import_pick5_en_cours() else ""))
    a, b = st.columns(2)
    if a.button("Mettre à jour maintenant", key="sd_maj"):
        with cnx() as c:
            SMJ.mettre_a_jour(c, R=R, force=True)
        st.success("Mise à jour faite.")
    if b.button("Reprendre l'import de l'ancien Pick5", key="sd_pick5", disabled=import_pick5_en_cours()):
        lancer_pick5_en_arriere_plan()
        st.success("Import lancé en arrière-plan (plusieurs heures la première fois).")
    st.markdown("### Les règles en bref")
    st.markdown("""
- **Une course par jour**, en général entre 17 h et 19 h (jamais celle du Quinté+).
- **Mise de base 2 €** par combinaison ; **Flexi 50 % ou 25 %** possible (gains réduits d'autant).
- On gagne **seulement avec les 5 premiers** :
  - **Ordre** : les 5 dans l'ordre exact (souvent des dizaines de milliers d'euros pour 2 €) ;
  - **Super Désordre** : l'ordre exact à **2 chevaux inversés près** ;
  - **Désordre** : les 5 dans un autre ordre ;
  - **1NP** : 4 des 5 premiers + un non-partant (environ la moitié du Désordre).
- Pas de Bonus 4sur5. Sans gagnant, la somme va au **pactole** de la course suivante.
- Combiné de n chevaux : C(n, 5) combinaisons (6 → 6, 7 → 21, 8 → 56). Chaque combinaison garde l'ordre où tu as
  écrit les chevaux (c'est lui qui compte pour l'Ordre et le Super Désordre).
- **Champ réduit** : les bases gardent leur place, les associés sont joués **dans tous les ordres** sur les places
  restantes. 2 bases + 4 associés = 4 × 3 × 2 = **24 combinaisons = 48 €** (12 € en Flexi 25 %) ; 1 base + 4 = 24 ;
  3 bases + 4 = 12 ; 4 bases + 4 = 4 (guide e-Super Pick5 du PMU).
""")
    st.caption("À vérifier dans le règlement PMU : le traitement exact d'un non-partant au Super Pick5 (l'appli lit les "
               "rapports « 1NP » publiés tels quels). Jeu responsable : Joueurs Info Service, 09 74 75 13 13.")


CSS = """
<style>
.stApp { background:#f6f3fa; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#2b1145 0%,#5b2a86 100%) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(255,255,255,.18) !important; box-shadow:inset 4px 0 0 #f2c230 !important; }
.bandeau { background:linear-gradient(110deg,#2b1145 0%,#5b2a86 60%,#8e5cc0 100%) !important; }
.carte { border-top:3px solid #5b2a86; }
.chiffre { color:#5b2a86; }
.logo-keno.sp { font-size:1.5rem; white-space:nowrap; }
.logo-keno.sp span { color:#f2c230 !important; }
.stButton > button[kind="primary"] { background:linear-gradient(90deg,#5b2a86,#8e5cc0) !important; color:#fff !important;
  border:none !important; }
div[class*="st-key-carte_sp"] { background:#fff; border:1px solid #e1d5ef; border-top:3px solid #f2c230;
  border-radius:12px; padding:12px 16px; margin-bottom:.8rem; }
</style>
"""


def afficher():
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("sp_page", "Aujourd'hui")
    with st.sidebar:
        U.afficher('<div class="logo-keno sp">SUPER PICK<span>5</span></div>')
        page = st.radio("Menu Super Pick5", list(PAGES), format_func=PAGES.get, key="sp_page",
                        label_visibility="collapsed")
        st.divider()
        with cnx() as c:
            n = c.execute("SELECT COUNT(*) FROM courses").fetchone()[0]
            dm = parametre(c, "direct_derniere_maj")
        st.caption(f"{n} Super Pick5 en base" + (f" · mis à jour à {dm[11:16].replace(':', 'h')}" if dm else ""))
        st.caption("Jeu responsable : fixe un budget. Gagner demande les 5 premiers : c'est rare.")
    {"Aujourd'hui": page_aujourdhui, "Générateur": page_generateur, "Mes tickets": page_tickets, "Bilan": page_bilan,
     "Rétro-test": page_retro, "Données": page_donnees}[page]()
