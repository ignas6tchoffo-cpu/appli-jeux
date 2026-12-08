"""Pages Streamlit de la rubrique PMU Quinté+ (5e jeu). Appelée par app.py quand le jeu choisi est « Quinté+ ».

Thème vert pelouse et jaune casaque. Tous les textes sont en français simple (tutoiement)."""
from __future__ import annotations

import html
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from keno import ui as U

from . import audacieuse as AU
from . import calculs as CA
from . import direct as DI
from . import donnees as D
from . import etude as E
from . import maj as MJ
from . import melange as ML
from . import delaisses as DL
from . import modele as MO
from . import numero_max as NM
from . import retro as RT
from . import retro_audace as RA
from . import retro_formules as RF
from . import rupture as RU
from . import suivi as S
from .config import charger_regles
from .db import connecter, parametre
from .importeur import etat_import, import_en_cours, lancer_import_en_arriere_plan
from .lecture import lire_arrivee
from .tickets import FORMULES, K_PARI, ORDRE_PARIS, TOUS_PARIS, Ticket, gain_ticket, meilleures_formules

R = charger_regles()
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]
PAGES = {
    "Aujourd'hui": "🏇  Aujourd'hui",
    "Générateur de tickets": "🎟️  Générateur de tickets",
    "Mes tickets": "🎫  Mes tickets",
    "Bilan": "📒  Bilan",
    "Étude des favoris": "🧪  Étude des favoris et pronostics",
    "Notre méthode": "🧠  Notre méthode",
    "Rétro-test": "⏪  Rétro-test",
    "Numéro Max": "🎰  Numéro Max (x2, x10)",
    "Historique": "📅  Courses passées",
    "Données": "🗄️  Données et mise à jour",
    "Guide du débutant": "📘  Guide du débutant",
}
VERT, JAUNE = R.couleur, R.valeur("jeu", "couleur_accent", defaut="#f2a900")
CANAUX = {"pdv": "Point de vente", "internet": "En ligne (Internet)"}


# --- outils ----------------------------------------------------------------------------------------------

def cnx():
    return connecter()


def euros(x: float, dec: int = 2) -> str:
    return f"{x:,.{dec}f} €".replace(",", " ").replace(".", ",")


def pct(x: float, d: int = 0) -> str:
    return "–" if x is None or x != x else f"{100 * x:.{d}f} %".replace(".", ",")


def nb(x, d: int = 1) -> str:
    return "–" if x is None or x != x else f"{x:.{d}f}".replace(".", ",")


def date_longue(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def chiffre(titre: str, valeur: str, legende: str = "", couleur: str = "") -> str:
    return (f'<div class="carte"><div class="legende">{html.escape(titre)}</div>'
            f'<div class="chiffre {couleur}">{html.escape(valeur)}</div>'
            + (f'<div class="legende">{html.escape(legende)}</div>' if legende else "") + "</div>")


def cote_txt(c) -> str:
    return "–" if c is None or c != c else nb(c, 1).replace(",0", "")


def calcul(nom: str, fonction):
    """Lance un calcul « historique ». S'il n'est plus à jour (nouvelle course terminée en base), il est refait
    AVANT d'être utilisé, avec un message d'attente : jamais de ticket ni de note sur des calculs périmés."""
    with cnx() as c:
        if CA.a_jour(nom, c):
            return fonction(c)
        with st.spinner("Mise à jour des calculs avec les dernières courses... (une fois par jour, quelques secondes)"):
            return fonction(c)


def tables():
    return calcul("historique", lambda c: CA.historique(c, R))


def modele() -> Optional[MO.Modele]:
    return MO.Modele.charger()


def apprendre_modele(f: pd.DataFrame) -> Optional[MO.Modele]:
    debut, fin = str(R.valeur("modele", "entrainement_debut")), str(R.valeur("modele", "entrainement_fin"))
    try:
        m = MO.entrainer(f, debut, fin, R)
    except ValueError:
        return None
    m.sauver()
    return m


def modele_pret(f: pd.DataFrame) -> Optional[MO.Modele]:
    """Le modèle enregistré ; s'il n'existe pas encore et que l'historique 2016-2023 est là, on l'apprend."""
    m = modele()
    if m is not None:
        return m
    fin = str(R.valeur("modele", "entrainement_fin"))
    debut = str(R.valeur("modele", "entrainement_debut"))
    if len(f) and f["date_course"].min() <= debut and f["date_course"].max() >= fin and not import_en_cours():
        with st.spinner("Apprentissage de notre méthode (une seule fois, quelques secondes)..."):
            return apprendre_modele(f)
    return None


def avertir_import():
    with cnx() as c:
        e = etat_import(c)
    if import_en_cours():
        st.info(f"⏳ L'historique est en cours d'import en arrière-plan ({e.get('progression') or 'démarrage'}). "
                f"Les études et le rétro-test se compléteront tout seuls. Courses déjà en base : {e['nb_courses']}.")


# --- la course du jour --------------------------------------------------------------------------------------

def course_jour(jour: date):
    with cnx() as c:
        return MJ.course_du_jour(c, jour)


def partants_course(course_id: int) -> pd.DataFrame:
    with cnx() as c:
        return pd.read_sql_query("SELECT * FROM partants WHERE course_id=? ORDER BY num", c, params=(course_id,))


def snapshots(course_id: int) -> pd.DataFrame:
    with cnx() as c:
        return pd.read_sql_query("SELECT * FROM cotes_snapshots WHERE course_id=? ORDER BY horodatage", c,
                                 params=(course_id,))


def predictions_course(course_id: int) -> Optional[pd.DataFrame]:
    """Probabilités de notre méthode pour une course, avec l'historique à jour (vérifié à chaque appel)."""
    if modele() is None:
        return None
    calcul("historique", lambda c: CA.historique(c, R))
    with cnx() as c:
        return CA.predictions(course_id, c, R)


def _predire(course_id: int):
    return CA.predictions(course_id, None, R)


def _rechauffer():
    CA.rechauffer(R)


def classement_du_jour(course_id: int, source: str) -> List[int]:
    """Ordre des chevaux partants selon la source choisie."""
    part = partants_course(course_id)
    part = part[part["non_partant"] == 0]
    nums = [int(x) for x in part["num"]]
    if source == RU.NOM:
        return RU.classement(part, R)          # seulement les rangs de cote du moment (pas besoin du modèle)
    if source in ("Notre méthode", AU.NOM_ACTUELLE, AU.NOM):
        g = predictions_course(course_id)
        if g is not None:
            if source == AU.NOM:
                return AU.classement(g, R)
            return [int(x) for x in g.sort_values("p_gagne", ascending=False)["num"]]
        source = "Favoris (cote)"
    if source == "Pronostic PMU":
        with cnx() as c:
            pr = [r[0] for r in c.execute("SELECT num FROM pronostics WHERE course_id=? AND source='PMU' ORDER BY rang",
                                          (course_id,))]
        pr = [n for n in pr if n in nums]
        if pr:
            return pr + [n for n in nums if n not in pr]
        source = "Favoris (cote)"
    if source == "Favoris (cote)":
        part = part.assign(c=part["cote_direct"].fillna(999)).sort_values(["c", "num"])
        return [int(x) for x in part["num"]]
    return nums


def tendance(row, snaps: pd.DataFrame) -> str:
    s = snaps[snaps["num"] == row["num"]]["cote_direct"].dropna()
    ref = s.iloc[0] if len(s) else row["cote_reference"]
    act = row["cote_direct"]
    if act is None or act != act or ref is None or ref != ref:
        return ""
    if act < ref * 0.9:
        return "⬇️ baisse (joué)"
    if act > ref * 1.1:
        return "⬆️ hausse"
    return "➡️ stable"


def moment_valider(dep: datetime, maintenant: datetime) -> str:
    mi = int(R.valeur("moment_de_valider", "minutes_min", defaut=10))
    ma = int(R.valeur("moment_de_valider", "minutes_max", defaut=20))
    marge = int(R.valeur("moment_de_valider", "marge_point_de_vente", defaut=5))
    reste = (dep - maintenant).total_seconds() / 60
    debut_l, fin_l = dep - timedelta(minutes=ma), dep - timedelta(minutes=mi)
    debut_p, fin_p = debut_l - timedelta(minutes=marge), fin_l - timedelta(minutes=marge)
    txt = (f"**En ligne :** entre {debut_l:%Hh%M} et {fin_l:%Hh%M}.  \n"
           f"**Au point de vente :** entre {debut_p:%Hh%M} et {fin_p:%Hh%M} (garde {marge} min de marge pour la file "
           f"d'attente).  \n")
    if reste < 0:
        return "La course est partie : il n'est plus possible de jouer."
    if mi <= reste <= ma:
        txt += "👉 **C'est le bon moment : les cotes sont presque définitives et les non-partants sont connus.**"
    elif reste > ma:
        txt += "Pourquoi attendre ? Plus on s'approche du départ, plus les cotes sont fiables et les non-partants connus."
    else:
        txt += "⚠️ Il reste très peu de temps : valide tout de suite si tu joues."
    return txt


def etat_direct(attente: Optional[float] = None) -> dict:
    """Mise à jour PMU à chaque affichage (au plus toutes les 45 s), sans bloquer plus de quelques secondes."""
    if attente is None:
        with st.spinner("Mise à jour des données PMU..."):
            e = DI.rafraichir(R, predire=_predire, rechauffer=_rechauffer)
    else:
        e = DI.rafraichir(R, attente=attente, predire=_predire, rechauffer=_rechauffer)
    with cnx() as c:
        np_txt = parametre(c, "direct_nouveaux_np")
        if np_txt:
            from .db import poser_parametre
            poser_parametre(c, "direct_nouveaux_np", "")
            c.commit()
    CA.rechauffer_en_fond(R)
    if np_txt:
        import json as _json
        for n, nom in _json.loads(np_txt):
            st.toast(f"Nouveau non-partant : n°{n} {nom or ''}", icon="⚠️")
    return e


def texte_maj(e: dict) -> str:
    t = f"Données à jour : {e['maj']:%H:%M:%S}" if e.get("maj") else "Données pas encore mises à jour"
    if not e.get("fini"):
        t += " · mise à jour en cours..."
    if e.get("erreur"):
        t += f" · PMU injoignable pour l'instant ({str(e['erreur'])[:80]}) : dernières données affichées"
    return t


def bloc_course_du_jour():
    maintenant = datetime.now()
    jour = maintenant.date()
    e = etat_direct(attente=0)
    st.caption("🔄 " + texte_maj(e))
    c = course_jour(jour)
    if c is None:
        with cnx() as cx:
            imp = cx.execute("SELECT statut FROM imports WHERE date_course=?", (jour.isoformat(),)).fetchone()
        if imp and imp[0] == "pas_de_quinte":
            st.warning("Pas de Quinté+ aujourd'hui.")
        else:
            st.info("Programme du jour pas encore disponible.")
        return None
    dep = MJ.depart(c)
    # bandeau de la course
    U.afficher(f'<div class="bandeau"><h1>Quinté+ du {html.escape(date_longue(jour))}</h1>'
               f'<p>R{c["reunion"]}C{c["course"]} · {html.escape(c["hippodrome"] or "")} · '
               f'{html.escape(c["libelle"] or "")} · {html.escape(D.nom_discipline(c["discipline"]))} · '
               f'{c["distance"] or "?"} m{" · autostart" if c["autostart"] else ""} · '
               f'{c["nb_partants"] or "?"} partants · {euros(c["allocation"] or 0, 0)} d\'allocation</p></div>')
    # alertes cagnotte / tirelire / jackpot
    cagn = max(c["cagnotte_quinte"] or 0, c["cagnotte_quinte_internet"] or 0)
    if cagn > 0 or (c["cagnottes"] and "QUINTE" in c["cagnottes"]):
        U.afficher(f'<div class="alerte-q">💰 JOUR DE CAGNOTTE SUR LE QUINTÉ+ : {euros(cagn, 0)} en plus à partager '
                   f'pour l\'ordre ! {html.escape(c["cagnottes"] or "")}</div>')
    elif c["cagnottes"]:
        U.afficher(f'<div class="alerte-q petite">💰 Cagnottes du jour sur cette course : {html.escape(c["cagnottes"])}</div>')
    c1, c2, c3, c4 = st.columns(4)
    if dep:
        reste = dep - maintenant
        if reste.total_seconds() > 0:
            h, m = divmod(int(reste.total_seconds() // 60), 60)
            c1.markdown(chiffre("Départ", f"{dep:%Hh%M}", f"dans {h} h {m:02d} min" if h else f"dans {m} min"),
                        unsafe_allow_html=True)
        else:
            c1.markdown(chiffre("Départ", f"{dep:%Hh%M}", "course partie"), unsafe_allow_html=True)
    np_ = MJ.non_partants(connecter(), c["id"])
    c2.markdown(chiffre("Non-partants", str(len(np_)), ", ".join(f"n°{n}" for n, _ in np_) or "aucun",
                        "rouge" if np_ else ""), unsafe_allow_html=True)
    c3.markdown(chiffre("Météo", c["meteo"] or "–", couleur="petit"), unsafe_allow_html=True)
    c4.markdown(chiffre("Statut", "Arrivée connue" if c["arrivee"] else "À venir" if dep and dep > maintenant
                        else "En cours", c["statut"] or ""), unsafe_allow_html=True)
    if dep and not c["arrivee"]:
        with st.container(key="carte_q_valider"):
            st.markdown("#### ⏱️ Meilleur moment pour valider")
            st.markdown(moment_valider(dep, maintenant))
    # arrivée et rapports
    if c["arrivee"]:
        st.markdown("#### 🏁 Arrivée")
        U.afficher(boules(lire_arrivee(c["arrivee"])[:5]))
        afficher_rapports(c["id"])
    # partants
    st.markdown("#### Les partants")
    part = partants_course(c["id"])
    snaps = snapshots(c["id"])
    g = predictions_course(c["id"])
    pg = {} if g is None else dict(zip(g["num"], g["p_gagne"]))
    p5 = {} if g is None else dict(zip(g["num"], g["p_top5"]))
    sc = set() if g is None else set(g.loc[g["sous_cote"], "num"])
    lignes = []
    for _, r in part.iterrows():
        lignes.append({"N°": int(r["num"]), "Cheval": r["nom"], "Statut": "❌ NON-PARTANT" if r["non_partant"] else "",
                       "Cote matin": cote_txt(r["cote_reference"]), "Cote actuelle": cote_txt(r["cote_direct"]),
                       "Tendance": "" if r["non_partant"] else tendance(r, snaps),
                       "Chances de gagner (notre méthode)": pct(pg.get(r["num"]), 1) if r["num"] in pg else "",
                       "Chances d'être dans les 5": pct(p5.get(r["num"])) if r["num"] in p5 else "",
                       "Sous-coté ?": "⭐ oui" if r["num"] in sc else "",
                       "Driver / jockey": r["driver"], "Entraîneur": r["entraineur"], "Musique": r["musique"],
                       "Âge": r["age"], "Ferrure": (r["deferre"] or "").replace("_", " ").lower(),
                       "Arrivée": r["ordre_arrivee"] if r["ordre_arrivee"] == r["ordre_arrivee"] else None})
    df = pd.DataFrame(lignes)

    def colorer(row):
        if row["Statut"]:
            return ["background-color:#fde2e2; color:#8e0000; text-decoration:line-through"] * len(row)
        if row["Sous-coté ?"]:
            return ["background-color:#fff6d6"] * len(row)
        return [""] * len(row)

    if len(df):
        st.dataframe(df.style.apply(colorer, axis=1), hide_index=True, width="stretch", height=38 * (len(df) + 1))
        st.caption("Cote = ce que rapporte 1 € en Simple gagnant si le cheval gagne (ex. 5 = 5 €). Plus elle est "
                   "petite, plus le public pense qu'il va gagner. « Sous-coté » : notre méthode lui donne nettement "
                   "plus de chances que la cote. Ce n'est pas une garantie.")
    # évolution des cotes
    if len(snaps) and snaps["horodatage"].nunique() > 1:
        st.markdown("#### Évolution des cotes depuis ce matin")
        actifs = part[part["non_partant"] == 0].sort_values("cote_direct")
        choix = st.multiselect("Chevaux affichés", [int(x) for x in part["num"]],
                               default=[int(x) for x in actifs["num"].head(6)], key="q_courbe",
                               format_func=lambda n: f"n°{n} {part.set_index('num').at[n, 'nom']}")
        s = snaps[snaps["num"].isin(choix)].pivot_table(index="horodatage", columns="num", values="cote_direct")
        s.columns = [f"n°{c}" for c in s.columns]
        s.index = pd.to_datetime(s.index)
        st.line_chart(s, height=280)
    return c


def boules(nums: List[int], classe: str = "tiree") -> str:
    return '<div class="boules">' + "".join(f'<span class="boule {classe}">{n}</span>' for n in nums) + "</div>"


ORDRE_RAPPORTS = ["QUINTE_PLUS", "QUARTE_PLUS", "TIERCE", "DEUX_SUR_QUATRE", "MULTI", "MINI_MULTI", "TRIO", "TRIO_ORDRE",
                  "COUPLE_GAGNANT", "COUPLE_PLACE", "COUPLE_ORDRE", "SIMPLE_GAGNANT", "SIMPLE_PLACE"]


def libelle_court(lib: str) -> str:
    """« Quinté+ Désordre » (Internet) et « Désordre » (point de vente) -> « Désordre » : même ligne dans le tableau."""
    import re
    x = re.sub(r"^(Quinté\+|Quarté\+|Tiercé|Couplé|Trio)\s+(?=(Ordre|Désordre|Bonus))", "", str(lib).strip())
    return x.replace("e-Tirelire", "Tirelire")


def _rang_libelle(lib: str) -> int:
    low = lib.lower()
    for i, k in enumerate(("tirelire", "désordre", "ordre", "bonus 4", "bonus 3", "bonus")):
        if k in low:
            return [1, 2, 0, 3, 4, 5][i]
    return 6


def tableau_rapports(rap: pd.DataFrame) -> pd.DataFrame:
    """Tous les paris de la course, point de vente et en ligne côte à côte (montant pour la mise de base)."""
    def montant(r):
        v = r["dividende_base"] if r["dividende_base"] == r["dividende_base"] and r["dividende_base"] is not None \
            else (r["dividende_1e"] or 0) * (r["mise_base"] or 1)
        if not v and not (r["nb_gagnants"] or 0):
            return "pas de gagnant"
        return f"{euros(v)} (pour {euros(r['mise_base'] or 1).replace(',00', '')})"
    t = rap.copy()
    t["montant"] = t.apply(montant, axis=1)
    t["libelle"] = t["libelle"].map(libelle_court)
    piv = t.pivot_table(index=["type_pari", "libelle", "combinaison"], columns="canal", values="montant",
                        aggfunc="first").reset_index()
    rang = {p: i for i, p in enumerate(ORDRE_RAPPORTS)}
    piv["_o"] = piv["type_pari"].map(lambda x: rang.get(x, 99))
    piv["_l"] = piv["libelle"].map(_rang_libelle)
    piv = piv.sort_values(["_o", "type_pari", "_l", "libelle", "combinaison"]).drop(columns=["_o", "_l"])
    piv["type_pari"] = piv["type_pari"].map(R.nom_pari)
    out = pd.DataFrame({"Pari": piv["type_pari"], "Rapport": piv["libelle"], "Combinaison": piv["combinaison"],
                        "Point de vente": piv.get("pdv", pd.Series("–", index=piv.index)).fillna("–"),
                        "En ligne": piv.get("internet", pd.Series("–", index=piv.index)).fillna("–")})
    return out


def afficher_max_course(course) -> None:
    co = NM.coefs(course["option_max"]) if course is not None else {}
    if not co:
        return
    gros = sorted(n for n, v in co.items() if v >= 10)
    x2 = sorted(n for n, v in co.items() if v == 2)
    st.markdown("**🎰 Numéros Max tirés** : "
                + " · ".join(f"**n°{n} × {co[n]:g}**" for n in gros)
                + (" · x2 : " + ", ".join(str(n) for n in x2) if x2 else ""))


def afficher_rapports(course_id: int):
    with cnx() as c:
        rap = pd.read_sql_query("SELECT * FROM rapports WHERE course_id=? ORDER BY type_pari, dividende_1e DESC", c,
                                params=(course_id,))
        co = c.execute("SELECT option_max FROM courses WHERE id=?", (course_id,)).fetchone()
    if not len(rap):
        st.caption("Rapports pas encore publiés.")
        return
    afficher_max_course(co)
    paris = [p for p in ORDRE_RAPPORTS if p in set(rap["type_pari"])] + \
        sorted(set(rap["type_pari"]) - set(ORDRE_RAPPORTS))
    onglets = st.tabs(["Tous les paris"] + [R.nom_pari(p) for p in paris])
    with onglets[0]:
        st.dataframe(tableau_rapports(rap), hide_index=True, width="stretch", height=min(700, 36 * (len(rap) // 2 + 2)))
        st.caption("Montant rapporté pour la mise de base du pari (en ligne, le Simple se joue à partir de 1 €). "
                   "Les rapports du point de vente et d'Internet sont calculés séparément par le PMU.")
    for o, p in zip(onglets[1:], paris):
        with o:
            st.dataframe(tableau_rapports(rap[rap["type_pari"] == p]).drop(columns=["Pari"]), hide_index=True,
                         width="stretch")


def carte_prochain(cle: str = "carte_q_prochain"):
    """Carte « Prochain Quinté+ » : date, heure, lieu, partants, cagnottes, paris du jour, jour spécial."""
    with cnx() as c:
        co = DI.prochaine_course(c)
        dates = DI.dates_publiees(c)
    if co is None:
        st.info("Prochain Quinté+ : programme pas encore publié par le PMU"
                + (f" (dates publiées : {', '.join(date_longue(d) for d in dates)})." if dates else "."))
        return None
    dep = MJ.depart(co)
    jour = date.fromisoformat(co["date_course"])
    quand = "aujourd'hui" if jour == date.today() else ("demain" if jour == date.today() + timedelta(days=1) else "")
    special = DI.jour_special(co, R)
    if special:
        U.afficher(f'<div class="alerte-q">💰 JOUR SPÉCIAL {html.escape(date_longue(jour).upper())} : '
                   f'{html.escape(special)} !</div>')
    cq = DI.cagnottes_quinte(co)
    with st.container(key=cle):
        st.markdown(f"#### 🏇 Prochain Quinté+ : {date_longue(jour)}{f' ({quand})' if quand else ''}"
                    f"{f' à {dep:%Hh%M}' if dep else ''}")
        st.markdown(f"**R{co['reunion']}C{co['course']} · {co['hippodrome'] or ''}** · {co['libelle'] or ''} · "
                    f"{D.nom_discipline(co['discipline'])} · {co['distance'] or '?'} m · "
                    f"{co['nb_partants'] or co['nb_declares'] or '?'} partants · "
                    f"{euros(co['allocation'] or 0, 0)} d'allocation")
        cagn = ("aucune" if not (cq["pdv"] or cq["internet"]) else
                f"**{euros(cq['pdv'], 0)} en point de vente**" + (f" et **{euros(cq['internet'], 0)} en ligne**"
                                                                   if cq["internet"] else ""))
        lignes = [f"💰 Cagnotte du Quinté+ : {cagn}"]
        if cq["autres"]:
            lignes.append("Autres cagnottes de la course : " + " · ".join(
                f"{R.nom_pari(tp)} {euros(m, 0)}" + (" (en ligne)" if net else "")
                + (" garantie" if gar else "") for tp, m, net, gar in cq["autres"]))
        if cq["evenement"]:
            lignes.append("Paris « événement » sur cette course : " +
                          ", ".join(sorted({R.nom_pari(x) for x in cq["evenement"]})))
        if co["option_max"]:
            lignes.append("🎰 Option Max disponible (+1 € par ticket de 2 €) : voir la page « Numéro Max ».")
        lignes.append("La tirelire n'est jamais annoncée à l'avance : on la découvre dans les rapports, après la course.")
        st.markdown("  \n".join(lignes))
    return co


def page_aujourdhui():
    carte_prochain()
    st.fragment(run_every=timedelta(seconds=60))(bloc_course_du_jour)()
    with cnx() as c:
        dj = MJ.course_du_jour(c, date.today())
        der = DI.derniere_course_terminee(c)
    if der is not None and (dj is None or not dj["arrivee"] or dj["id"] != der["id"]):
        st.markdown(f"#### 🏁 Derniers résultats : Quinté+ du {date_longue(date.fromisoformat(der['date_course']))} "
                    f"(R{der['reunion']}C{der['course']} {der['hippodrome'] or ''})")
        U.afficher(boules(lire_arrivee(der["arrivee"])[:5]))
        afficher_rapports(der["id"])
    st.caption("La page se met à jour à chaque clic (au plus une fois toutes les 45 secondes) et toute seule chaque "
               "minute : programme, cotes, non-partants, puis l'arrivée et les rapports.")


# --- générateur de tickets ------------------------------------------------------------------------------

def carte_audacieuse(course_id: int, noms: Dict[int, str]):
    """Le ticket de la méthode audacieuse pour cette course, avec ses chances et ce qu'il paierait."""
    g = predictions_course(course_id)
    if g is None:
        return
    with cnx() as c:
        calib = CA.calibrage(c, R) if CA.a_jour("audace", c) else {}
    pr = AU.proposition(g, R, calib)
    info = pr["info"]
    def ch(nums):
        return " - ".join(f"{n}" for n in nums)
    txt = (f"**🎯 Ticket audacieux : {ch(pr['cinq'])}** (dans cet ordre pour viser l'ordre) · "
           + ", ".join(f"n°{n} {html.escape(str(noms.get(n, '')))}" for n in pr["cinq"]) + "\n\n"
           f"- Chances que ces 5 soient les 5 premiers (selon notre modèle) : environ **1 sur "
           f"{max(1, round(1 / max(info.get('p_desordre', 0), 1e-9))):,}** ".replace(",", " ")
           + f"(le ticket le plus probable : 1 sur {max(1, round(1 / max(info.get('p_desordre_max', 0), 1e-9))):,}).".replace(",", " "))
    if pr.get("gain_desordre"):
        txt += (f"\n- Si ça sort, gain estimé pour 2 € : environ **{euros(pr['gain_desordre'], 0)} en désordre** et "
                f"**{euros(pr['gain_ordre'], 0)} dans l'ordre** (estimation d'après la popularité des chevaux ; "
                "hors tirelire et option Max).")
    txt += f"\n- Quarté+ audacieux (1,50 €) : **{ch(pr['quatre'])}**"
    if pr["simple"] is not None:
        txt += f"\n- Simple gagnant « sous-joué » : **n°{pr['simple']} {html.escape(str(noms.get(pr['simple'], '')))}**"
    st.info(txt)
    st.caption("Méthode audacieuse : elle gagne rarement (environ 1 jour sur 7, souvent un petit bonus) et peut rester "
               "plusieurs semaines sans rien. Elle ne rend pas le jeu rentable : elle cherche des arrivées que peu de "
               "gens jouent. Voir « Rétro-test » pour les vrais chiffres.")


def carte_rupture(course_id: int, noms: Dict[int, str], part: pd.DataFrame, c):
    """Les tickets de la méthode rupture pour cette course : combiné 6 et 7 en Flexi 25 %, unitaire 2 €."""
    p = part[part["non_partant"] == 0].copy()
    p["discipline"] = c["discipline"] if "discipline" in c.keys() else ""
    p["categorie"] = c["categorie"] if "categorie" in c.keys() else ""
    if pd.to_numeric(p["cote_direct"], errors="coerce").gt(0).sum() < 9 and \
            pd.to_numeric(p["cote_reference"], errors="coerce").gt(0).sum() < 9:
        st.info("Méthode rupture : il faut les cotes (au moins 9 partants cotés). Reviens le jour de la course, "
                "idéalement 15 minutes avant le départ.")
        return
    with cnx() as cx:
        calib = CA.calibrage(cx, R) if CA.a_jour("audace", cx) else {}
    pr = RU.proposition(p, R, calib)
    rg = pr["rangs"]
    def ch(nums):
        return " - ".join(f"{n}" for n in nums)
    ouv = ("🔓 **Course « ouverte »** (favori à plus de 5 contre 1, ou handicap au galop) : c'est le jour de la "
           "méthode rupture." if pr["ouverte"] else
           "🔒 Course **pas « ouverte »** : la méthode conseille plutôt de garder ton argent pour une course ouverte "
           "(tu peux jouer quand même).")
    lignes = [f"**💥 Méthode rupture** · {ouv}",
              "Chevaux (dans l'ordre à écrire) : " + " · ".join(
                  f"n°{n} {html.escape(str(noms.get(n, '')))} (rang {rg.get(n)})" for n in pr["classement"][:7])]
    for cle in ("c6", "c7", "unitaire"):
        x = pr["tickets"].get(cle)
        if not x:
            continue
        t = (f"- **{x['libelle']} : {ch(x['nums'])}** · {euros(x['prix'])} · chances que le désordre tombe : environ "
             f"**1 sur {RU.un_sur(x['p_desordre'])}**")
        if x.get("gain_desordre"):
            t += f" · si ça sort : environ **{euros(x['gain_desordre'], 0)}** en désordre"
        if x.get("p_ordre"):
            t += f" (ordre exact : 1 sur {RU.un_sur(x['p_ordre'])}"
            t += f", environ {euros(x['gain_ordre'], 0)})" if x.get("gain_ordre") else ")"
        lignes.append(t)
    if pr["simple"] is not None:
        lignes.append(f"- Simple gagnant de la méthode : **n°{pr['simple']} {html.escape(str(noms.get(pr['simple'], '')))}** "
                      "(rang 4, le premier du « milieu »)")
    st.info("\n".join(lignes))
    st.caption("Chances estimées avec la cote du moment (« 1 sur… ») ; gains estimés d'après la popularité des "
               "chevaux, hors bonus, tirelire et option Max. Sur 2024-2026, le combiné 6 en Flexi 25 % joué sur les "
               "courses ouvertes a rendu environ 54 % de la mise : la méthode joue autrement que la foule, mais elle "
               "ne rend pas le jeu rentable.")
    choix = st.radio("Ticket rupture à recopier", [k for k in ("c6", "c7", "unitaire") if k in pr["tickets"]],
                     horizontal=True, key="qg_rupt_choix",
                     format_func=lambda k: f"{pr['tickets'][k]['libelle']} ({euros(pr['tickets'][k]['prix'])})")
    x = pr["tickets"][choix]
    canal_r = st.session_state.get("qg_canal", "pdv")
    tr = Ticket("QUINTE_PLUS", x["formule"], x["nums"], canal=canal_r, flexi=x["flexi"])
    st.code(tr.texte(R, dict(c)), language=None)
    if st.button("Enregistrer ce ticket rupture dans « Mes tickets »", key="qg_rupt_save"):
        with cnx() as cx:
            S.enregistrer(cx, c["date_course"], c["reunion"], c["course"], tr, R, f"Générateur · {RU.NOM}",
                          methode=RU.NOM)
        st.success("Ticket rupture enregistré. Il sera vérifié automatiquement après la course.")
    st.caption("Plus bas, tu peux aussi construire un autre ticket (autre formule, option Max...) avec l'ordre de la "
               "méthode rupture.")


def page_generateur():
    U.bandeau("Générateur de tickets", "Prépare ton ticket pour le prochain Quinté+ : l'application propose un ticket "
                                       "et te donne le texte à recopier au point de vente ou à saisir en ligne.")
    co = carte_prochain("carte_q_prochain_gen")
    if co is None:
        st.warning("Aucune course Quinté+ à venir n'est encore chargée. Reviens un peu plus tard.")
        return
    st.fragment(run_every=timedelta(seconds=60))(_generateur)(co["id"])


def delaisses_du_jour(course_id: int, part: pd.DataFrame, partants_ok: List[int]) -> List[int]:
    """Délaissés de la course (rang de cote ≥ 9 avec la cote de cet instant), les mieux notés par notre modèle d'abord."""
    g = predictions_course(course_id)
    cotes = {int(r.num): r.cote_direct for r in part.itertuples() if r.cote_direct == r.cote_direct and r.cote_direct}
    if g is None or not len(g) or not cotes:
        return []
    g = g[g["num"].astype(int).isin(set(partants_ok))]
    return DL.delaisses(g.assign(cote=g["num"].astype(int).map(cotes)))


def classements_melange_du_jour(course_id: int, choisies: List[str], partants_ok: List[int]) -> Dict[str, List[int]]:
    """Le classement de chaque méthode cochée, avec les cotes de cet instant. Pronostic PMU absent : pas dans le dict."""
    out = {}
    for m in choisies:
        if m == ML.HASARD:
            out[m] = ML.hasard(course_id, partants_ok)
        elif m in DL.NOMS:
            dels = delaisses_du_jour(course_id, partants_course(course_id), partants_ok)
            act = [n for n in classement_du_jour(course_id, AU.NOM_ACTUELLE) if n in partants_ok]
            out[m] = DL.classement(act, dels, 1 if m == DL.nom(1) else 2, 6)
        elif m == ML.PRONO:
            with cnx() as c:
                pr = [r[0] for r in c.execute("SELECT num FROM pronostics WHERE course_id=? AND source='PMU' "
                                              "ORDER BY rang", (course_id,))]
            pr = [n for n in pr if n in partants_ok]
            if pr:
                out[m] = pr + [n for n in classement_du_jour(course_id, ML.FAV) if n not in pr and n in partants_ok]
        else:
            out[m] = [n for n in classement_du_jour(course_id, m) if n in partants_ok]
    return out


def choix_melange(course_id: int, part: pd.DataFrame, partants_ok: List[int], noms: Dict[int, str]):
    """Cases du mélange dans le générateur. Renvoie (classement mélangé, nom du mélange pour « Mes tickets »)."""
    a, b = st.columns([2, 1])
    choisies = a.multiselect("Méthodes à mélanger (2 ou plus, dans l'ordre où tu les choisis)", ML.SOURCES_PLUS,
                             default=[AU.NOM_ACTUELLE, AU.NOM], key="qg_mel_choix",
                             format_func=lambda m: ML.COURTS.get(m, m).capitalize())
    facon = b.radio("Façon de mélanger", list(ML.FACONS), format_func=ML.FACONS.get, key="qg_mel_facon",
                    help="Addition : on additionne les rangs de chaque cheval dans les méthodes choisies (les chevaux "
                         "sur lesquels elles sont d'accord passent devant ; égalité : la meilleure cote). Partage : "
                         "chaque méthode apporte à tour de rôle son meilleur cheval pas encore pris.")
    if len(choisies) < 2:
        st.info("Choisis au moins 2 méthodes à mélanger. En attendant, c'est l'ordre de la première (ou des cotes).")
    cls = classements_melange_du_jour(course_id, choisies, partants_ok)
    if ML.PRONO in choisies and ML.PRONO not in cls:
        st.warning("⚠️ Pas de pronostic PMU pour cette course (publié seulement depuis le 08/07/2026, et pas "
                   "toujours) : il est retiré du mélange.")
    restantes = [m for m in choisies if m in cls]
    if not restantes:
        return [n for n in classement_du_jour(course_id, ML.FAV) if n in partants_ok], None
    cotes = {int(r.num): r.cote_direct for r in part.itertuples() if r.cote_direct == r.cote_direct}
    cl = ML.melanger(cls, restantes, facon, cotes, partants_ok)
    with st.expander("Voir le classement de chaque méthode et le mélange", expanded=False):
        lignes = {ML.COURTS[m].capitalize(): cls[m][:8] for m in restantes}
        lignes[f"➡️ Mélange ({facon})"] = cl[:8]
        st.dataframe(pd.DataFrame({k: [f"{n} {noms.get(n, '')}" for n in v] + [""] * (8 - len(v))
                                   for k, v in lignes.items()}, index=range(1, 9)), width="stretch")
        st.caption("Le mélange est recalculé à chaque minute avec les cotes de cet instant, comme les autres méthodes. "
                   "Hasard : toujours le même tirage pour une course donnée.")
    return cl, ML.nom(restantes, facon) if len(restantes) >= 2 else None


def _generateur(course_id: int):
    e = etat_direct(attente=0)
    with cnx() as cx:
        c = cx.execute("SELECT * FROM courses WHERE id=?", (course_id,)).fetchone()
    part = partants_course(course_id)
    noms = {int(r["num"]): r["nom"] for _, r in part.iterrows()}
    nps = set(int(x) for x in part.loc[part["non_partant"] == 1, "num"])
    partants_ok = [n for n in noms if n not in nps]
    jour_c = date.fromisoformat(c["date_course"])
    st.markdown(f"### 🎟️ Ticket pour le Quinté+ du {date_longue(jour_c)} · R{c['reunion']}C{c['course']} · "
                f"{c['hippodrome']} · départ {str(c['heure_depart'])[-5:].replace(':', 'h')}"
                + (f" · non-partants : {', '.join(map(str, sorted(nps)))}" if nps else ""))
    st.caption("🔄 " + texte_maj(e) + " · le classement est recalculé avec les cotes de cet instant.")
    if part["cote_direct"].isna().all():
        st.info("Les cotes de cette course ne sont pas encore publiées : le classement des deux méthodes sera prêt le "
                "jour de la course. En attendant, l'ordre de la cote du matin (ou des numéros) est utilisé.")
    a, b, d_ = st.columns(3)
    pari = a.selectbox("Pari", ORDRE_PARIS, format_func=R.nom_pari, key="qg_pari")
    canal = b.radio("Où joues-tu ?", list(CANAUX), format_func=CANAUX.get, key="qg_canal", horizontal=True)
    source = d_.selectbox("Méthode / classement des chevaux", [AU.NOM_ACTUELLE, AU.NOM, RU.NOM, "Favoris (cote)",
                                                                "Pronostic PMU", ML.PREFIXE, "Mon choix"], key="qg_source",
                          help="Méthode actuelle : les chevaux les plus probables (petits gains plus fréquents). Méthode "
                               "audacieuse : des combinaisons crédibles mais peu jouées par le public (gagne plus "
                               "rarement, mais paie plus quand ça sort). Méthode rupture : 1 favori + les chevaux "
                               "« du milieu » de la cote (rangs 4 à 7) + un plus long (rang 9), pour un combiné 6 ou 7 "
                               "en Flexi 25 %. Mélange : tu choisis 2 méthodes ou plus et on mélange leurs "
                               "classements (addition des rangs, ou partage des chevaux à tour de rôle).")
    bmin, bmax = int(R.valeur("generateur", "budget_min", defaut=2)), int(R.valeur("generateur", "budget_plafond", defaut=100))
    budget = st.slider("Budget pour ce ticket (€)", bmin, bmax, int(R.valeur("generateur", "budget_defaut", defaut=4)),
                       step=1, key="qg_budget",
                       help="Conseil : reste entre 2 et 10 €. Aucun système ne garantit de gagner.")
    if budget > int(R.valeur("generateur", "budget_max", defaut=10)):
        st.warning("Budget au-dessus de 10 € : le Quinté+ rend en moyenne moins que ce qu'on mise. Joue seulement ce "
                   "que tu acceptes de perdre.")
    nom_melange = None
    if source == ML.PREFIXE:
        cl, nom_melange = choix_melange(course_id, part, partants_ok, noms)
    else:
        cl = [n for n in (classement_du_jour(course_id, source) if source != "Mon choix" else partants_ok) if n not in nps]
    if part["cote_direct"].isna().all() and source not in ("Mon choix", ML.PREFIXE):
        matin = part[part["non_partant"] == 0].assign(c=part["cote_reference"].fillna(999)).sort_values(["c", "num"])
        cl = [int(x) for x in matin["num"]]
    k = K_PARI[pari]
    if source == "Mon choix":
        choisis = st.multiselect("Tes chevaux (dans l'ordre de préférence)", partants_ok, key="qg_choix",
                                 format_func=lambda n: f"n°{n} {noms.get(n, '')}")
        cl = [n for n in choisis if n not in nps]
    else:
        if source in (AU.NOM_ACTUELLE, AU.NOM) and not part["cote_direct"].isna().all() and predictions_course(course_id) is None:
            st.caption("La méthode n'est pas encore prête (historique en cours d'import) : ordre de la cote utilisé.")
        if source == AU.NOM:
            carte_audacieuse(course_id, noms)
        if source == RU.NOM:
            carte_rupture(course_id, noms, part, c)
        st.caption("Ordre proposé : " + " · ".join(f"{n} {noms.get(n, '')}" for n in cl[:8]))
    kdel, dels = 0, []
    if source == AU.NOM_ACTUELLE:
        kdel = st.radio("➕ Délaissés à ajouter en fin de ticket", DL.CHOIX, horizontal=True, key="qg_delaisses",
                        format_func=lambda x: "aucun" if x == 0 else f"+ {x} délaissé" + ("s" if x > 1 else ""),
                        help="Un délaissé = un cheval à partir du 9e rang de cote. On prend ceux que notre modèle juge les "
                             "plus capables d'être dans les 5, et on les met à la place des derniers chevaux du ticket. "
                             "Étude 2016-2026 : un peu moins de pertes en combiné 6 et en 1 base + 5, mais pas de gain "
                             "assuré.")
        if kdel:
            dels = delaisses_du_jour(course_id, part, partants_ok)
            if dels:
                st.caption(f"Délaissés choisis (dans l'ordre) : " + " · ".join(f"{n} {noms.get(n, '')}" for n in dels[:kdel])
                           + " · recalculés avec les cotes de cet instant.")
            else:
                st.caption("Pas encore de délaissé repérable (cotes ou modèle pas prêts) : ticket de la méthode seule.")
                kdel = 0

    def cl_pour(nb: int) -> List[int]:
        return DL.classement(cl, dels, kdel, nb) if kdel else cl

    formule = st.radio("Formule", ["auto", "unitaire", "combine", "champ_reduit"] + (["multi"] if pari == "MULTI" else []),
                       horizontal=True, key="qg_formule",
                       format_func=lambda f: {"auto": "Proposition automatique", **FORMULES}.get(f, f))
    ticket: Optional[Ticket] = None
    if pari in ("SIMPLE_GAGNANT", "SIMPLE_PLACE"):
        nb_ch = st.number_input("Nombre de chevaux (un pari par cheval)", 1, max(1, len(cl)), 1, key="qg_nbsimple")
        ticket = Ticket(pari, "combine" if nb_ch > 1 else "unitaire", cl[:int(nb_ch)], canal=canal)
        ticket.formule = "unitaire" if nb_ch == 1 else "combine"
    elif formule == "auto":
        props = meilleures_formules(cl_pour(6), budget, R, pari, canal)
        if not props:
            st.error(f"Aucune formule ne tient dans {euros(budget)} avec ces chevaux.")
            return
        labels = [f"{FORMULES[t.formule]} · {len(t.bases) + len(t.chevaux)} chevaux"
                  + (f" dont {len(t.bases)} base(s)" if t.bases else "")
                  + (f" · Flexi {t.flexi} %" if t.flexi != 100 else "") + f" · {euros(cout)}" for t, cout in props]
        i = st.selectbox("Propositions dans ton budget (la première couvre le plus de chevaux)", range(len(props)),
                         format_func=lambda j: labels[j], key="qg_prop")
        ticket = props[min(i, len(props) - 1)][0]
    else:
        flexis = [100] + list(R.paris.get(pari, {}).get("flexi", []) or [])
        x1, x2, x3 = st.columns(3)
        flexi = x3.selectbox("Mise", flexis, format_func=lambda f: "Mise de base entière" if f == 100 else f"Flexi {f} %",
                             key="qg_flexi")
        if formule == "multi":
            taille = x1.selectbox("Multi en", R.valeur("multi_tailles", defaut=[4, 5, 6, 7]), key="qg_multi")
            ch = x2.multiselect("Chevaux", partants_ok, default=[n for n in cl_pour(taille)[:taille]], key="qg_mch")
            ticket = Ticket("MULTI", "multi", ch, canal=canal, flexi=flexi, taille_multi=taille)
        elif formule == "unitaire":
            ch = x1.multiselect(f"{k} chevaux", partants_ok, default=cl_pour(k)[:k], key=f"qg_u_{pari}_{kdel}", max_selections=k)
            ticket = Ticket(pari, "unitaire", ch, canal=canal, flexi=flexi)
        elif formule == "combine":
            n = x1.number_input("Nombre de chevaux", k + 1, max(k + 1, len(partants_ok)), min(k + 1, len(partants_ok)),
                                key=f"qg_cn_{pari}")
            ch = x2.multiselect("Chevaux", partants_ok, default=cl_pour(int(n))[:int(n)], key=f"qg_c_{pari}_{n}_{kdel}")
            ticket = Ticket(pari, "combine", ch, canal=canal, flexi=flexi)
        else:
            nbases = x1.radio("Bases", [1, 2], horizontal=True, key="qg_nb_bases")
            bases = x1.multiselect("Base(s) : présentes dans toutes les combinaisons", partants_ok,
                                   default=cl_pour(k + 1)[:nbases], max_selections=nbases, key=f"qg_b_{nbases}_{kdel}")
            assoc = x2.multiselect("Associés", [n for n in partants_ok if n not in bases],
                                   default=[n for n in cl_pour(k + 1) if n not in bases][:k - nbases + 1], key=f"qg_a_{nbases}_{kdel}")
            ticket = Ticket(pari, "champ_reduit", assoc, bases=bases, canal=canal, flexi=flexi)
    if ticket is None:
        return
    if pari == "QUINTE_PLUS":
        m1, m2 = st.columns([1, 2])
        avec = m1.checkbox(f"Option Max (+{euros(float(R.valeur('option_max', 'prix_pour_2_euros', defaut=1.0)))} "
                           "par ticket de 2 €)", key="qg_max")
        if avec:
            ticket.max_num = int(m2.number_input("Ton numéro Max (1 à 30)", 1, int(R.valeur("option_max", "numeros",
                                                                                           defaut=30)), 7,
                                                 key="qg_max_num"))
            st.caption("Si ton Quinté+ gagne et que ton numéro est tiré (x2 ou x10), ton gain est multiplié. Le tirage "
                       "est au hasard : aucun numéro n'a plus de chances qu'un autre (voir la page « Numéro Max »).")
    bad = [n for n in ticket.chevaux + ticket.bases if n in nps]
    if bad:
        st.error(f"⚠️ Non-partant dans ton ticket : {', '.join(map(str, bad))}. Retire-le (le classement proposé "
                 "a déjà été recalculé sans lui).")
    nbc = ticket.nb_combinaisons()
    cout = ticket.cout(R)
    if nbc == 0:
        st.warning("Le ticket n'est pas complet (pas assez de chevaux pour cette formule).")
        return
    a, b, d_ = st.columns(3)
    a.markdown(chiffre("Combinaisons", str(nbc)), unsafe_allow_html=True)
    b.markdown(chiffre("Prix exact", euros(cout), f"{euros(R.mise_base(pari, canal))} la combinaison"
                       + (f" × {ticket.flexi} %" if ticket.flexi != 100 else "")
                       + (f" + option Max {euros(ticket.cout_max(R))}" if ticket.avec_max() else ""),
                       "rouge" if cout > budget else ""), unsafe_allow_html=True)
    g = predictions_course(course_id)
    if g is not None and pari == "QUINTE_PLUS":
        p5 = dict(zip(g["num"], g["p_top5"]))
        tous = ticket.bases + ticket.chevaux
        d_.markdown(chiffre("Chevaux du ticket souvent dans les 5", nb(sum(p5.get(n, 0) for n in tous), 1),
                            "nombre attendu selon notre méthode"), unsafe_allow_html=True)
    if cout > budget:
        st.warning(f"Ce ticket coûte plus que ton budget ({euros(budget)}).")
    mini = float(R.valeur("formules", "ticket_minimum", defaut=0) or 0)
    if cout < mini:
        st.warning(f"Ce ticket coûte {euros(cout)} : en dessous du minimum d'un ticket ({euros(mini)}, à vérifier). "
                   "Ajoute un cheval ou passe à une mise plus forte.")
    if ticket.formule != "unitaire" and pari in ("QUINTE_PLUS", "QUARTE_PLUS", "TIERCE"):
        st.caption(f"{nbc} combinaisons × {euros(R.mise_base(pari, canal))}"
                   + (f" × Flexi {ticket.flexi} %" if ticket.flexi != 100 else "")
                   + ". Chaque combinaison est payée à part : une peut gagner le désordre (ou l'ordre), d'autres les "
                   "bonus." + (" En Flexi, les gains sont réduits d'autant." if ticket.flexi != 100 else ""))
    st.markdown("##### 📝 Recopier pour le point de vente")
    st.code(ticket.texte(R, dict(c)), language=None)
    note = st.text_input("Note (facultatif)", key="qg_note")
    if st.button("Enregistrer dans « Mes tickets »", type="primary", key="qg_save"):
        with cnx() as cx:
            S.enregistrer(cx, c["date_course"], c["reunion"], c["course"], ticket, R,
                          note or f"Générateur · {nom_melange or (DL.nom(kdel) if kdel else source)}",
                          methode=nom_melange or (DL.nom(kdel) if kdel else (source if source in AU.METHODES else None)))
        st.success("Ticket enregistré. Il sera vérifié automatiquement après la course.")


# --- mes tickets et bilan ------------------------------------------------------------------------------------

def page_tickets():
    U.bandeau("Mes tickets", "Les tickets joués, vérifiés automatiquement avec les vrais rapports (en ligne ou point de vente).")
    with st.expander("➕ Ajouter un ticket à la main (tous les paris de la course)"):
        ajout_ticket_main()
    with cnx() as cx:
        lignes = S.tickets(cx, R)
    if not lignes:
        st.info("Aucun ticket enregistré pour l'instant. Utilise le générateur ou le formulaire ci-dessus.")
        return
    filtre = st.radio("Afficher", ["Tous", "En ligne", "Point de vente"], horizontal=True, key="qt_filtre")
    for l in lignes:
        if filtre == "En ligne" and l["canal"] != "internet" or filtre == "Point de vente" and l["canal"] != "pdv":
            continue
        cls = U.classe_resultat(l["connu"], l["gain"] > 0)
        score = ("en attente du résultat" if not l["connu"] else
                 f"🏆 gagné {euros(l['gain'])} ({', '.join(l['libelles'])})" if l["gain"] > 0 else "perdu")
        jour_t = date.fromisoformat(l["date"])
        U.afficher(f'<div class="{cls}"><div class="date">{html.escape(jour_t.strftime("%d/%m/%Y"))}<small>'
                   f'{html.escape(l.get("course") or "")}<br>{html.escape(CANAUX[l["canal"]])}'
                   f'</small></div><div>{html.escape(l["resume"])}<br><small>{html.escape(nom_methode(l))} · '
                   f'{l["nb_combinaisons"]} combinaison(s) · '
                   f'{euros(l["cout"])}' + (f' dont option Max {euros(l["cout_max"])}' if l.get("cout_max") else "")
                   + (f' · le Max a rapporté {euros(l["gain_max"])} de plus' if l.get("gain_max") else "")
                   + f'</small></div><div class="score">{html.escape(score)}</div></div>')
    with st.expander("✏️ Corriger la méthode d'un ticket"):
        tid = st.selectbox("Ticket", [l["id"] for l in lignes], key="qt_meth_id",
                           format_func=lambda i: next(f"{l['date']} · {l['resume']} · {nom_methode(l)}"
                                                      for l in lignes if l["id"] == i))
        meth = st.selectbox("Méthode qui a proposé ce ticket", AU.METHODES + [AUTRE], key="qt_meth_val")
        if st.button("Enregistrer la méthode", key="qt_meth_ok"):
            with cnx() as cx:
                S.changer_methode(cx, tid, meth if meth in AU.METHODES else None)
            st.rerun()
    with st.expander("Supprimer un ticket"):
        choix = st.selectbox("Ticket", [l["id"] for l in lignes],
                             format_func=lambda i: next(f"{l['date']} · {l['resume']} · {euros(l['cout'])}" for l in lignes if l["id"] == i))
        if st.button("Supprimer ce ticket", key="qt_suppr"):
            with cnx() as cx:
                cx.execute("DELETE FROM tickets WHERE id=?", (choix,))
            st.rerun()


AUTRE = "Autre (favoris, pronostic, à la main)"


def paris_de_la_course(evenements) -> Dict[str, Dict[str, dict]]:
    """{pari: {canal: {mise, flexi}}} d'après la liste des paris vendus sur la course (vide si inconnue)."""
    import json as _json
    try:
        x = _json.loads(evenements or "{}").get("paris_offerts") or []
    except (ValueError, AttributeError):
        x = []
    out: Dict[str, Dict[str, dict]] = {}
    for p in x:
        if p.get("pari") in K_PARI:
            out.setdefault(p["pari"], {})[p.get("canal", "pdv")] = p
    return out


def ajout_ticket_main():
    """Saisie d'un ticket joué ailleurs : tous les paris vendus sur la course du Quinté+ et toutes leurs formules.
    Les champs changent selon le pari choisi (pas de formulaire figé)."""
    a, b, c_ = st.columns(3)
    jour = a.date_input("Date de la course", date.today(), format="DD/MM/YYYY", key="qt_jour")
    with cnx() as cx:
        co = cx.execute("SELECT * FROM courses WHERE date_course=? ORDER BY reunion, course LIMIT 1",
                        (jour.isoformat(),)).fetchone()
        part = [] if co is None else cx.execute("SELECT num, nom, non_partant FROM partants WHERE course_id=? "
                                                 "ORDER BY num", (co["id"],)).fetchall()
    offerts = paris_de_la_course(co["evenements"] if co is not None and "evenements" in co.keys() else None)
    dispo = [p for p in TOUS_PARIS if p in offerts] or list(TOUS_PARIS)
    pari = b.selectbox("Pari", dispo, format_func=R.nom_pari, key="qt_pari")
    canal = c_.radio("Joué", list(CANAUX), format_func=CANAUX.get, key="qt_canal", horizontal=True)
    if co is None:
        st.caption("Pas de Quinté+ en base pour cette date : tous les paris sont proposés, prix de config/quinte.yaml.")
    elif not offerts:
        st.caption("Liste des paris de cette course inconnue (course ancienne) : tous les paris sont proposés.")
    else:
        st.caption(f"Paris vendus sur le Quinté+ du jour (R{co['reunion']}C{co['course']} {co['hippodrome'] or ''}) : "
                   + ", ".join(R.nom_pari(p) for p in dispo) + ".")
    nums = [int(r["num"]) for r in part if not r["non_partant"]] or list(range(1, 21))
    noms = {int(r["num"]): r["nom"] for r in part}
    fmt = lambda n: f"{n} {noms.get(n, '')}".strip()
    k = K_PARI[pari]
    if pari == "MULTI":
        formules = ["multi"]
    elif k == 1:
        formules = ["unitaire", "combine"]
    else:
        formules = ["unitaire", "combine", "champ_reduit", "champ_total"]
    noms_f = {**FORMULES, "combine": "Plusieurs chevaux (un pari par cheval)" if k == 1 else "Combiné"}
    if pari in ("COUPLE_ORDRE", "TRIO_ORDRE"):
        noms_f["combine"] = "Combiné (tous les ordres)"
    formule = st.radio("Formule", formules, format_func=noms_f.get, horizontal=True, key=f"qt_formule_{pari}")
    bases: List[int] = []
    taille = None
    if formule == "unitaire":
        ch = st.multiselect(f"Les {k} chevaux" + (" dans l'ordre écrit sur le ticket" if k > 1 else ""), nums,
                            max_selections=k, format_func=fmt, key=f"qt_u_{pari}")
    elif formule == "combine":
        ch = st.multiselect(f"Chevaux (au moins {k + 1 if k > 1 else 2})", nums, format_func=fmt, key=f"qt_c_{pari}")
    elif formule == "multi":
        x1, x2 = st.columns([1, 3])
        taille = int(x1.selectbox("Multi en", R.valeur("multi_tailles", defaut=[4, 5, 6, 7]), key="qt_multi_n"))
        ch = x2.multiselect(f"Chevaux (au moins {taille} ; plus = Multi combiné)", nums, format_func=fmt, key="qt_multi_ch")
    else:
        x1, x2 = st.columns([1, 3])
        nb_b = int(x1.radio("Bases", list(range(1, k)), horizontal=True, key=f"qt_nb_{pari}")) if k > 2 else 1
        bases = x2.multiselect(f"Base(s) : {nb_b} cheval(aux) présent(s) dans toutes les combinaisons", nums,
                               max_selections=nb_b, format_func=fmt, key=f"qt_b_{pari}_{nb_b}")
        if formule == "champ_total":
            ch = [n for n in nums if n not in bases]
            st.caption("Champ total : la ou les bases avec tous les autres partants (" + ", ".join(map(str, ch)) + ").")
        else:
            ch = st.multiselect("Associés", [n for n in nums if n not in bases], format_func=fmt, key=f"qt_a_{pari}")
    o = offerts.get(pari, {}).get(canal) or {}
    flexis = [100] + [int(f) for f in (o.get("flexi") if o else (R.paris.get(pari, {}).get("flexi") or []))]
    y1, y2, y3, y4 = st.columns(4)
    flexi = y1.selectbox("Mise", sorted(set(flexis), reverse=True), key=f"qt_flexi_{pari}_{canal}",
                         format_func=lambda f: "Mise de base entière" if f == 100 else f"Flexi {f} %")
    mb = R.mise_base(pari, canal)
    multiple = int(y2.number_input(f"Mises de base par combinaison ({euros(mb)} l'une)", 1, 100, 1,
                                   key=f"qt_mult_{pari}", disabled=flexi != 100))
    if flexi != 100:
        multiple = 1
    mx = 0
    if pari == "QUINTE_PLUS":
        mx = int(y3.number_input("Numéro Max (0 = sans)", 0, int(R.valeur("option_max", "numeros", defaut=30)), 0,
                                 key="qt_max"))
    meth = y4.selectbox("Méthode", AU.METHODES + [AUTRE], index=len(AU.METHODES), key="qt_methode")
    if o and abs(float(o.get("mise") or 0) - mb) > 1e-9:
        st.warning(f"Le PMU annonce une mise de base de {euros(float(o['mise']))} pour ce pari ({CANAUX[canal]}), "
                   f"l'application compte {euros(mb)} (config/quinte.yaml) : vérifie le prix de ton ticket.")
    if formule == "unitaire" and k > 1:
        t = Ticket(pari, "unitaire", list(ch), canal=canal, flexi=flexi, multiple=multiple)
    else:
        t = Ticket(pari, formule, list(ch), bases=list(bases), canal=canal, flexi=flexi, taille_multi=taille,
                   multiple=multiple, max_num=mx if mx else None)
    if formule == "unitaire" and k == 1:
        t.formule = "unitaire"
    if pari == "QUINTE_PLUS" and mx:
        t.max_num = mx
    nbc = t.nb_combinaisons()
    if nbc == 0:
        st.caption("Choisis les chevaux : le prix s'affichera ici.")
        return
    st.markdown(f"**{nbc} combinaison(s) · prix {euros(t.cout(R))}**"
                + (f" (dont option Max {euros(t.cout_max(R))})" if t.avec_max() else ""))
    if st.button("Enregistrer ce ticket", type="primary", key="qt_save"):
        with cnx() as cx:
            S.enregistrer(cx, jour.isoformat(), co["reunion"] if co is not None else None,
                          co["course"] if co is not None else None, t, R, "Saisie à la main",
                          methode=meth if meth in AU.METHODES else None)
        st.success(f"Ticket enregistré ({nbc} combinaison(s), {euros(t.cout(R))}). Il est vérifié automatiquement "
                   "dès que les rapports sont publiés.")


def nom_methode(l: dict) -> str:
    m = l.get("methode")
    return m if m in AU.METHODES or ML.est_melange(m) or DL.est_delaisse(m) else AUTRE


def page_bilan():
    U.bandeau("Bilan", "Ce que tu as misé et gagné au Quinté+, séparément en ligne et au point de vente, et pour "
                       "chaque méthode.")
    with cnx() as cx:
        lignes = S.tickets(cx, R)
    if not lignes:
        st.info("Aucun ticket enregistré.")
        return
    melanges = [x for x in DL.NOMS if any(nom_methode(l) == x for l in lignes)] + \
        sorted({nom_methode(l) for l in lignes if ML.est_melange(nom_methode(l))})
    choix = st.radio("Méthode", ["Toutes"] + AU.METHODES + melanges + [AUTRE], horizontal=True, key="qb_methode")
    if choix != "Toutes":
        lignes = [l for l in lignes if nom_methode(l) == choix]
        if not lignes:
            st.info(f"Aucun ticket enregistré avec « {choix} ». Dans le générateur, choisis cette méthode puis "
                    "« Enregistrer dans Mes tickets ».")
            return
    connus_tous = [l for l in lignes if l["connu"]]
    if choix == "Toutes" and connus_tous:
        st.markdown("##### Par méthode")
        lm = []
        for meth in AU.METHODES + melanges + [AUTRE]:
            ls = [l for l in connus_tous if nom_methode(l) == meth]
            if ls:
                mi, ga = sum(l["cout"] for l in ls), sum(l["gain"] for l in ls)
                lm.append({"Méthode": meth, "Tickets": len(ls), "Misé": euros(mi), "Gagné": euros(ga),
                           "Solde": euros(ga - mi), "% rendu": f"{100 * ga / mi:.0f} %" if mi else "–",
                           "Plus gros gain": euros(max(l["gain"] for l in ls))})
        st.dataframe(pd.DataFrame(lm), hide_index=True, width="stretch")
    connus = [l for l in lignes if l["connu"]]
    cols = st.columns(3)
    for col, (titre, filt) in zip(cols, [("Tout", None), ("En ligne", "internet"), ("Point de vente", "pdv")]):
        ls = [l for l in connus if filt is None or l["canal"] == filt]
        mise = sum(l["cout"] for l in ls)
        gain = sum(l["gain"] for l in ls)
        col.markdown(chiffre(titre, euros(gain - mise), f"misé {euros(mise)} · gagné {euros(gain)} · "
                                                        f"{sum(1 for l in ls if l['gain'] > 0)} ticket(s) gagnant(s) sur {len(ls)}",
                             "vert" if gain >= mise else "rouge"), unsafe_allow_html=True)
    avec_max = [l for l in connus if l.get("max_num")]
    if avec_max:
        cm = sum(l["cout_max"] for l in avec_max)
        gm = sum(l["gain_max"] for l in avec_max)
        st.markdown(chiffre("Option Max", euros(gm - cm), f"coûté {euros(cm)} · rapporté {euros(gm)} de plus · "
                            f"{len(avec_max)} ticket(s) avec l'option", "vert" if gm >= cm else "rouge"),
                    unsafe_allow_html=True)
        st.caption("Gains Max calculés par l'application (les rapports du PMU ne contiennent pas le Max) : "
                   "multiplication de l'ordre, du désordre et des bonus ; la tirelire n'est pas multipliée "
                   "(règle à vérifier, réglable dans config/quinte.yaml).")
    df = pd.DataFrame([{"Mois": l["date"][:7], "Canal": CANAUX[l["canal"]], "Pari": R.nom_pari(l["pari"]),
                        "Misé": l["cout"], "Gagné": l["gain"]} for l in connus])
    if len(df):
        for cle in ("Mois", "Canal", "Pari"):
            st.markdown(f"##### Par {cle.lower()}")
            g = df.groupby(cle)[["Misé", "Gagné"]].sum().reset_index()
            g["Solde"] = g["Gagné"] - g["Misé"]
            g["Rendu pour 1 €"] = (g["Gagné"] / g["Misé"]).map(lambda x: nb(x, 2))
            for c_ in ("Misé", "Gagné", "Solde"):
                g[c_] = g[c_].map(euros)
            st.dataframe(g, hide_index=True, width="stretch")
    attente = [l for l in lignes if not l["connu"]]
    if attente:
        st.caption(f"{len(attente)} ticket(s) en attente du résultat ({euros(sum(l['cout'] for l in attente))}).")
    st.caption("Rappel : le Quinté+ rend en moyenne environ 62 à 64 % des mises aux joueurs. Sur la durée, on perd.")


# --- étude -----------------------------------------------------------------------------------------------------

def tableau_groupe(g: pd.DataFrame, cle: str, titre: str):
    if not len(g):
        st.caption("Pas de données.")
        return
    t = pd.DataFrame({titre: g[cle], "Courses": g["courses"], "Favori gagnant": g["fav_gagne"].map(pct),
                      "Favori dans les 5": g["fav_top5"].map(pct),
                      "Favoris de la cote dans l'arrivée (sur 5)": g["top5_moyen"].map(lambda x: nb(x, 2)),
                      "Les 5 favoris = l'arrivée": g["top5_desordre"].map(lambda x: pct(x, 1)),
                      "Au moins un outsider dans les 5": g["avec_outsider"].map(pct),
                      "": np.where(g["peu_de_courses"], "peu de courses", "")})
    st.dataframe(t, hide_index=True, width="stretch")


GENERAL = "Favoris et pronostiqueurs (général)"


COTES_RETRO = {D.COTE_REF: "Cote vue 15 min avant le départ (réaliste)",
               D.COTE_FIN: "Cote finale (irréaliste : connue seulement au départ, pour comparer)"}


def cote_retro() -> str:
    """Cote utilisée par les rétro-tests : celle qu'on voit ~15 min avant (par défaut) ou la cote finale."""
    return st.session_state.get("qr_cote", D.COTE_REF)


def nom_calc(nom: str, cote: str) -> str:
    return nom if cote == D.COTE_REF else f"{nom}_{cote}"


def audace_pret(cote: Optional[str] = None):
    """Rétro-test et profil des deux méthodes (calculé une fois, puis gardé jusqu'à la prochaine course terminée)."""
    if modele() is None:
        return None
    cote = cote or cote_retro()
    return calcul(nom_calc("audace", cote), lambda c: CA.audace(c, R, cote))


def etude_methode(meth: str):
    r = audace_pret()
    if r is None or not len(r["profil"]):
        st.info("L'étude des méthodes sera prête quand l'historique et le modèle seront là.")
        return
    prof = RA.profil_methode(r["profil"])
    x = prof[prof["Méthode"] == meth]
    st.markdown(f"#### Comment choisit la {meth.lower()} ?")
    if meth == RU.NOM:
        cfg = RU.reglages(R)
        pf = r["profil"]
        po = pf[pf["Stratégie"] == RU.NOM]
        st.markdown("Elle ne part ni des pronostics ni de notre modèle : elle prend les chevaux **par rang de cote** "
                    "(cote vue environ 15 minutes avant le départ) : **le favori**, puis le « milieu » que le public "
                    "délaisse (**rangs 4, 5, 6 et 7**), puis un plus long (**rang 9**) ; le rang 8 en plus pour un "
                    "combiné 7. Jamais les 3 favoris ensemble, jamais 3 ou 4 gros outsiders (combinaisons « folles » "
                    "que le public surjoue). Ordre écrit : rangs " + ", ".join(map(str, cfg["ordre"][:7])) + ".")
        if len(po) and "ouverte" in po:
            st.markdown(f"Courses « ouvertes » (le jour conseillé) : **{100 * po['ouverte'].mean():.0f} %** des "
                        f"{len(po)} Quinté+ depuis le {r['debut']}.")
    elif meth == AU.NOM:
        cfg = r.get("reglages") or AU.reglages(R)
        st.markdown(f"Pour chaque course, elle regarde toutes les combinaisons de 5 chevaux parmi les **{cfg['pool']}** "
                    "mieux classés par notre modèle, avec au moins un des **2 premiers** (un « solide »). Elle garde "
                    "celle qui a de bonnes chances selon notre modèle **mais que le public joue peu** (d'après les "
                    f"cotes) : score = chances selon nous ÷ (chances selon le public)^{nb(cfg['alpha'], 2)}. "
                    "Réglages choisis sur 2016-2023 seulement, puis figés.")
    else:
        st.markdown("Elle prend les 5 chevaux qui ont le plus de chances selon notre modèle (cote + forme, driver, "
                    "entraîneur...). Résultat : presque toujours les favoris.")
    if len(x):
        x = x.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(chiffre("Cote moyenne d'un cheval choisi", nb(x["Cote moyenne d'un cheval"], 1),
                            f"médiane {nb(x['Cote médiane'], 1)}"), unsafe_allow_html=True)
        c2.markdown(chiffre("Tickets avec un outsider (> 20/1)", pct(x["Tickets avec au moins un outsider (> 20/1)"] / 100)),
                    unsafe_allow_html=True)
        c3.markdown(chiffre("Favoris de la cote dans le ticket", nb(x["Favoris de la cote dans le ticket (sur 5)"], 1),
                            "sur 5 chevaux"), unsafe_allow_html=True)
        c4.markdown(chiffre("Chevaux du ticket dans l'arrivée", nb(x["Chevaux du ticket dans l'arrivée (sur 5)"], 2),
                            "en moyenne, sur 5"), unsafe_allow_html=True)
    st.markdown(f"##### Comparaison des méthodes (courses depuis le {r['debut']}, jamais vues par le modèle)")
    t = prof.copy()
    for c_ in t.columns:
        if c_.startswith("Chevaux à") or c_.startswith("Chevaux de") or c_.startswith("Tickets"):
            t[c_] = t[c_].map(lambda v: f"{v:.0f} %")
        elif c_ not in ("Méthode", "Courses"):
            t[c_] = t[c_].map(lambda v: nb(v, 2))
    st.dataframe(t, hide_index=True, width="stretch")
    st.markdown("##### Répartition des cotes des chevaux choisis (en % des chevaux)")
    b = RA.bandes_cotes(r["profil"])
    for c_ in b.columns[1:]:
        b[c_] = b[c_].map(lambda v: f"{v:.0f} %")
    st.dataframe(b, hide_index=True, width="stretch")
    st.caption("Plus une méthode prend de chevaux à grosse cote, plus ses arrivées sont rares mais bien payées.")


def page_etude():
    U.bandeau("Étude des favoris, des pronostiqueurs et des méthodes",
              "Sur tout l'historique : quand les favoris et le pronostic du PMU se trompent-ils le plus ? Et comment "
              "choisissent nos méthodes ?")
    avertir_import()
    f, _, _, _ = tables()
    if not len(f):
        st.info("Pas encore de courses en base.")
        return
    quoi = st.radio("Étudier", [GENERAL] + AU.METHODES, horizontal=True, key="qe_methode")
    if quoi != GENERAL:
        etude_methode(quoi)
        return
    pc, pp, nv, bandes, outs = calcul("etude", lambda c: CA.etude(c, R))
    mini = int(R.valeur("etude", "min_courses_groupe", defaut=30))
    st.markdown("#### Ce qu'il faut retenir")
    for x in E.conclusions(pc, pp, nv, mini):
        st.markdown(f"- {x}")
    r = E.resume(pc)
    if r:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(chiffre("Courses étudiées", str(r["courses"]),
                            f"du {pc['date_course'].min()} au {pc['date_course'].max()}"), unsafe_allow_html=True)
        c2.markdown(chiffre("Le favori gagne", pct(r["fav_gagne"])), unsafe_allow_html=True)
        c3.markdown(chiffre("Le favori est dans les 5", pct(r["fav_top5"])), unsafe_allow_html=True)
        c4.markdown(chiffre("Outsider (> 20/1) dans les 5", pct(r["avec_outsider"]), "part des courses"),
                    unsafe_allow_html=True)
    t = st.tabs(["Par discipline", "Par nombre de partants", "Par hippodrome", "Par année", "Par tranche de cote",
                 "Outsiders", "Pronostic PMU", "Stratégies simples (en €)"])
    with t[0]:
        tableau_groupe(E.par_groupe(pc, "discipline", mini), "discipline", "Discipline")
    with t[1]:
        tableau_groupe(E.par_groupe(pc, "bande_partants", mini), "bande_partants", "Partants")
    with t[2]:
        tableau_groupe(E.par_groupe(pc, "hippodrome", mini), "hippodrome", "Hippodrome")
    with t[3]:
        tableau_groupe(E.par_groupe(pc, "annee", mini).sort_values("annee"), "annee", "Année")
    with t[4]:
        if len(bandes):
            st.dataframe(pd.DataFrame({"Cote": bandes["bande"], "Chevaux": bandes["chevaux"],
                                       "Gagne vraiment": bandes["gagne"].map(lambda x: pct(x, 1)),
                                       "Chances selon la cote": bandes["p_marche"].map(lambda x: pct(x, 1)),
                                       "Dans les 5": bandes["top5"].map(pct)}), hide_index=True, width="stretch")
            st.caption("Si « Gagne vraiment » est sous « Chances selon la cote », ces chevaux sont trop joués.")
    with t[5]:
        st.markdown("Profil des outsiders (cote > 20/1) arrivés dans les 5, comparés aux autres outsiders.")
        if len(outs):
            st.dataframe(outs.round(3), hide_index=True, width="stretch")
    with t[6]:
        if len(pp):
            st.markdown(f"{len(pp)} courses avec un pronostic PMU (il n'est disponible que pour les courses récentes).")
            c1, c2, c3 = st.columns(3)
            c1.markdown(chiffre("Son n°1 gagne", pct(pp["prono_n1_gagne"].mean()),
                                f"favori de la cote : {pct(pp['fav_gagne'].mean())}"), unsafe_allow_html=True)
            c2.markdown(chiffre("Ses 5 chevaux dans l'arrivée", nb(pp["prono_dans_5"].mean(), 2),
                                f"5 favoris de la cote : {nb(pp['cote_dans_5'].mean(), 2)}"), unsafe_allow_html=True)
            c3.markdown(chiffre("Quinté+ désordre trouvé", pct(pp["prono_desordre"].mean(), 1)), unsafe_allow_html=True)
            g = pp.groupby("discipline").agg(courses=("course_id", "count"), n1=("prono_n1_gagne", "mean"),
                                             dans5=("prono_dans_5", "mean"), cote5=("cote_dans_5", "mean")).reset_index()
            g.columns = ["Discipline", "Courses", "N°1 gagnant", "Ses 5 dans l'arrivée", "5 favoris dans l'arrivée"]
            g["N°1 gagnant"] = g["N°1 gagnant"].map(pct)
            for c_ in ("Ses 5 dans l'arrivée", "5 favoris dans l'arrivée"):
                g[c_] = g[c_].map(lambda x: nb(x, 2))
            st.dataframe(g, hide_index=True, width="stretch")
        else:
            st.caption("Aucun pronostic PMU en base pour des courses terminées.")
    with t[7]:
        if len(nv):
            v = nv.copy()
            for c_ in ("Misé (€)", "Gagné (€)", "Solde (€)"):
                v[c_] = v[c_].map(euros)
            v["Rendu pour 1 € misé"] = v["Rendu pour 1 € misé"].map(lambda x: nb(x, 2))
            st.dataframe(v, hide_index=True, width="stretch")
            st.caption("Calculé avec les vrais rapports de chaque course. Un rendu sous 1 € = on perd de l'argent.")


# --- notre méthode et rétro-test -----------------------------------------------------------------------------

def page_methode():
    U.bandeau("Notre méthode", "Un modèle qui part de la cote et ajoute la forme du cheval, du driver, de "
                               "l'entraîneur, la ferrure, le recul... pour repérer les chevaux « sous-cotés ».")
    avertir_import()
    f, _, _, _ = tables()
    m = modele_pret(f) if len(f) else None
    if m is None:
        st.info("Le modèle sera appris dès que l'historique 2016-2023 sera importé.")
    else:
        st.markdown(f"Appris sur **{m.nb_courses} courses** du {m.periode[0]} au {m.periode[1]}. Il n'utilise que "
                    "des informations connues AVANT chaque course (la cote est la dernière cote du PMU).")
        st.markdown("#### Ce qui compte le plus")
        imp = m.importance()
        imp["Poids"] = imp["Poids"].map(lambda x: nb(x, 2))
        st.dataframe(imp, hide_index=True, width="stretch")
        st.caption("Le poids est mesuré à information « égale » : un poids positif augmente les chances. La cote reste "
                   "de loin l'information la plus forte : le public a souvent raison.")
    if len(f) and st.button("Réapprendre le modèle maintenant", key="qm_appr"):
        with st.spinner("Apprentissage..."):
            m = apprendre_modele(f)
        st.success("Modèle appris." if m else "Pas assez de courses entre les dates d'apprentissage.")
    st.markdown("#### Comment repérer un « sous-coté »")
    st.markdown(f"- Notre méthode donne au cheval au moins **{nb(100 * float(R.valeur('modele', 'marge_sous_cote')), 0)} "
                f"points** de chances de gagner de plus que la cote, et au moins "
                f"**{nb(float(R.valeur('modele', 'ratio_sous_cote')), 2)} fois** ses chances selon la cote.\n"
                "- Réglages dans `config/quinte.yaml` (rubrique « modele »).")
    c = course_jour(date.today())
    if c is not None and m is not None:
        g = predictions_course(c["id"])
        if g is not None:
            st.markdown("#### Quinté+ du jour selon notre méthode")
            t = g.sort_values("p_gagne", ascending=False)
            st.dataframe(pd.DataFrame({"N°": t["num"], "Cheval": t["nom"], "Cote": t["cote"].map(cote_txt),
                                       "Chances selon la cote": t["p_marche"].map(lambda x: pct(x, 1)),
                                       "Chances selon notre méthode": t["p_gagne"].map(lambda x: pct(x, 1)),
                                       "Dans les 5": t["p_top5"].map(pct),
                                       "Sous-coté ?": np.where(t["sous_cote"], "⭐ oui", "")}),
                         hide_index=True, width="stretch")
            aud = AU.ticket_course(g, R, 5)[0]
            st.markdown(f"**Méthode actuelle** : {' - '.join(map(str, [int(x) for x in t['num'][:5]]))} · "
                        f"**Méthode audacieuse** : {' - '.join(map(str, aud))}")
    st.markdown("#### 🎯 La deuxième méthode : « audacieuse »")
    cfg = AU.reglages(R)
    st.markdown("Elle utilise les mêmes chances que ci-dessus, mais au lieu de prendre les 5 plus probables, elle "
                "cherche une combinaison **encore crédible mais peu jouée par le public** : quand elle sort, elle paie "
                f"beaucoup plus. Réglages (rubrique « audacieuse » de `config/quinte.yaml`) : α = {nb(cfg['alpha'], 2)}, "
                f"5 chevaux parmi les {cfg['pool']} premiers de notre modèle, au moins un des 2 premiers. "
                "Ses résultats sont dans « Rétro-test » et « Étude » (choisis « Méthode audacieuse »).")
    st.markdown("#### 💥 La troisième méthode : « rupture »")
    st.markdown("Elle ne copie ni les pronostics ni les favoris : par rang de cote, **1 favori + les chevaux du "
                "milieu (rangs 4 à 7) + un plus long (rang 9)**, et le rang 8 en plus pour un combiné 7. Pensée pour "
                "un petit budget : **combiné 6 en Flexi 25 % (3 €)**, parfois combiné 7 en Flexi 25 % (10,50 €), ou "
                "un unitaire à 2 €, de préférence sur les courses « ouvertes ». Choisie sur 2014-2021, validée sur "
                "2022-2023, testée une seule fois sur 2024-2026 (rubrique « rupture » de `config/quinte.yaml`).")


def tableau_pourcents(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c_ in t.columns:
        if c_.startswith("Misé") or c_.startswith("Gagné"):
            t[c_] = t[c_].map(lambda x: euros(x, 0) if x == x else "–")
        elif c_.startswith("%"):
            t[c_] = t[c_].map(lambda x: f"{x:.1f} %".replace(".", ",") if x == x else "–")
    return t


COLS_BUDGET = ["Stratégie", "Canal", "Prix d'un ticket (€)", "Jours joués", "Jours gagnés", "% jours gagnants", "Misé (€)",
               "Gagné (€)", "Bilan (€)", "% rendu",
               "Jours ≥ 50 €", "Jours ≥ 500 €", "Jours ≥ 1000 €", "Jours ≥ 5000 €", "Plus gros gain (€)", "Sans Max (€)",
               "Date du plus gros gain", "Rang payé", "Pire série sans gain (jours)", "Pire baisse (€)"]


COLS_FIXES = {"Stratégie": st.column_config.TextColumn("Stratégie", width="medium", pinned=True),
              "Jours gagnés": st.column_config.TextColumn("Jours gagnés", help="Nombre de jours avec un gain (> 0 €)"),
              "Canal": st.column_config.TextColumn("Canal", pinned=True)}


def tableau_budget(t: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par stratégie et par canal (point de vente puis Internet), chiffres lisibles."""
    t = t[[c_ for c_ in COLS_BUDGET if c_ in t.columns]].copy()
    for c_ in t.columns:
        if c_.endswith("(€)"):
            t[c_] = t[c_].map(lambda x: euros(x, 0) if x == x else "–")
        elif c_.startswith("%"):
            t[c_] = t[c_].map(lambda x: f"{x:.1f} %".replace(".", ",") if x == x else "–")
        elif c_.startswith("Jours") or c_.startswith("Pire série"):
            t[c_] = t[c_].map(lambda x: (f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}".replace(".", ","))
                              if x == x else "–")
        elif c_ == "Date du plus gros gain":
            t[c_] = t[c_].map(lambda x: f"{x[8:10]}/{x[5:7]}/{x[:4]}" if isinstance(x, str) and len(x) == 10 else "–")
    return t.rename(columns={"% jours gagnants": "% jours gagnés"})


def retro_budget(meth: str):
    """Rétro-test « avec ton budget » : les deux méthodes, les favoris et le hasard, scénario par scénario."""
    r = audace_pret()
    if r is None:
        st.info("Pas encore assez de courses.")
        return
    tab = r["tableau"]
    st.markdown(f"#### 💶 Quarté+ et Simple gagnant : {r['courses']} courses depuis le {r['debut']} (jamais vues)")
    st.markdown("Le Quinté+ se règle dans le tableau à options juste au-dessus. Ici : un Quarté+ unitaire et un Simple "
                "gagnant par jour, au **point de vente** puis sur **Internet** juste en dessous.")
    for sc in (RA.SC_Q, RA.SC_S):
        t = tab[tab["Scénario"] == sc]
        if not len(t):
            continue
        st.markdown(f"##### {sc}")
        st.dataframe(tableau_budget(t), hide_index=True, width="stretch", column_config=COLS_FIXES)
    st.caption("« Jours ≥ 500 € » = nombre de jours où le ticket a rapporté au moins 500 €. « Pire série sans gain » = "
               "le plus grand nombre de jours d'affilée sans rien gagner. « Pire baisse » = la plus grosse perte "
               "accumulée entre un point haut et un point bas. Hasard = moyenne de 20 joueurs qui jouent au hasard "
               "(très variable : quelques gros coups de chance font la moyenne). Simple gagnant de la méthode "
               "audacieuse : le cheval le plus « sous-joué » entre 6/1 et 30/1 (s'il y en a un). Méthode rupture : Quarté+ = "
               "favori + rangs de cote 4-5-6 ; Simple = le rang 4.")
    g = r["gros_jours"]
    if len(g):
        g = g[g["Stratégie"] == meth]
        st.markdown(f"##### Les plus gros jours de la {meth.lower()}")
        if len(g):
            gg = g.head(15).drop(columns=["Stratégie"]).copy()
            gg["Date"] = gg["Date"].map(lambda x: f"{x[8:10]}/{x[5:7]}/{x[:4]}")
            for c_ in ("Gain (€)", "Sans Max (€)"):
                gg[c_] = gg[c_].map(lambda x: euros(x, 0))
            st.dataframe(gg, hide_index=True, width="stretch")
        else:
            st.caption("Aucun jour à 50 € ou plus.")
    det = r["detail"]
    cols = [c_ for c_ in (AU.NOM_ACTUELLE, AU.NOM, RU.NOM, "Favoris (cote)") if c_ in det]
    if len(det) and cols:
        st.markdown("##### Argent gagné moins argent misé, au fil des jours (Quinté+ 2 € par jour, point de vente)")
        cum = det.sort_values("date_course").set_index(pd.to_datetime(det.sort_values("date_course")["date_course"]))[cols].fillna(0)
        cum = cum.cumsum() - 2 * np.arange(1, len(cum) + 1)[:, None]
        st.line_chart(cum, height=300)


TYPES_COURTS = {"unitaire": "Unitaire", "c6": "Combiné 6", "c7": "Combiné 7", "c8": "Combiné 8",
                "b1a5": "1 base + 5", "b2a4": "2 bases + 4", "b2a5": "2 bases + 5"}


def _choix(fonction, label, options, defaut, key, **kw):
    """st.pills / st.segmented_control : renvoie toujours une valeur (le défaut si l'utilisateur a tout décoché)."""
    v = fonction(label, options, default=defaut, key=key, **kw)
    return defaut if v is None else v


def retro_par_type(meth: str, defauts: Optional[dict] = None):
    """Rétro-test du Quinté+ : on choisit le ticket (type, mise, montant, option Max, jours) et le tableau se met à
    jour tout de suite. Une ligne par stratégie, point de vente puis Internet."""
    if modele() is None:
        return
    cote = cote_retro()
    res = calcul(nom_calc("formules", cote), lambda c: CA.formules(c, R, cote))
    if not res:
        return
    st.markdown(f"#### 🎟️ Quinté+ : choisis ton ticket · {res['courses']} courses depuis le {res['debut']} (jamais vues)")
    with cnx() as c:
        nb_h15 = len({k[0] for k in D.cotes_h15(c)})
    st.caption(f"Cote utilisée : {COTES_RETRO[cote].lower()} ({nb_h15} course(s) avec un relevé automatique à "
               f"H-15, sinon cote de référence du PMU). Les chevaux viennent du classement de chaque stratégie. "
               + (f"Pour la {meth.lower()} : ses 5 chevaux, puis les plus « sous-joués » ; bases = ses chevaux les plus "
                  "solides." if meth == AU.NOM else
                  f"Pour la {meth.lower()} : favori, rangs de cote 4-5-6-7, rang 9, puis rang 8 (combiné 7) ; bases = "
                  "le favori (et le rang 4)." if meth == RU.NOM else
                  f"Pour la {meth.lower()} : les chevaux les plus probables, dans l'ordre ; bases = les 1 ou 2 premiers."))
    k = f"_{meth}"
    dft = {"type": "c6", "flexi": 100, "jours": "tous", "budget": 3.0, **(defauts or {})}
    cle = _choix(st.pills, "Type de ticket", list(TYPES_COURTS), dft["type"], f"qr_type{k}", format_func=TYPES_COURTS.get)
    a, b = st.columns(2)
    flexi = _choix(a.segmented_control, "Mise (Flexi)", RF.FLEXIS, dft["flexi"], f"qr_flexi{k}",
                   format_func=lambda f: "Mise entière" if f == 100 else f"Flexi {f} %")
    a.caption("Le PMU n'autorise que le Flexi 50 % et 25 % au Quinté+ (30 % n'existe pas). En Flexi, le prix ET les "
              "gains sont réduits d'autant.")
    if flexi == 100:
        multiple = b.selectbox("Montant par combinaison", RF.MULTIPLES, key=f"qr_mult{k}",
                               format_func=lambda n: f"{2 * n} € ({n} mise{'s' if n > 1 else ''} de base)")
    else:
        multiple = 1
        b.selectbox("Montant par combinaison", [1], key=f"qr_mult_fl{k}", disabled=True,
                    format_func=lambda n: f"{2 * flexi / 100:.2f} € (Flexi {flexi} %)".replace(".", ","))
    c1, c2 = st.columns(2)
    maxv = _choix(c1.segmented_control, "Option Max", list(RF.MAX_VARIANTES), "sans", f"qr_max{k}",
                  format_func={"sans": "Sans", "num": "Numéro choisi", "m30": "Moyenne des 30 n°"}.get)
    num_max = RF.NUM_MAX
    if maxv == "num":
        num_max = int(c1.number_input("Ton numéro Max", 1, 30, RF.NUM_MAX, key=f"qr_num{k}"))
    jours = _choix(c2.segmented_control, "Jours joués", list(RF.JOURS), dft["jours"], f"qr_jours{k}",
                   format_func={"tous": "Tous les jours", "weekend": "2 jours / semaine",
                                "ouvertes": "Courses ouvertes"}.get)
    c2.caption({"tous": "Un ticket chaque jour de Quinté+.", "weekend": "Seulement le samedi et le dimanche.",
                "ouvertes": "Seulement quand la course est « ouverte » (connu 15 min avant) : favori à plus de 5 contre "
                            "1, ou handicap au galop."}[jours])
    prix = RF.prix_ticket(cle, flexi, multiple, maxv != "sans", R)
    d1, d2 = st.columns([1, 2])
    budget = d1.number_input("Ton budget par jour (€)", 0.0, 10000.0, float(dft["budget"]), 0.5, key=f"qr_budget{k}")
    if budget and prix > budget + 1e-9:
        d2.warning(f"Ce ticket coûte {euros(prix)} par jour : plus que ton budget de {euros(budget)}. "
                   "Essaie le Flexi 25 %, moins de chevaux ou sans Max.")
    else:
        d2.success(f"Ce ticket coûte {euros(prix)} par jour : dans ton budget de {euros(budget)}.")
    if prix < float(R.valeur("formules", "ticket_minimum", defaut=2.0)) - 1e-9:
        d2.caption(f"⚠️ Mise minimale d'un ticket au PMU : environ {euros(float(R.valeur('formules', 'ticket_minimum', defaut=2.0)))} "
                   "(à vérifier) : ce ticket est peut-être trop petit pour être accepté.")
    prudent = st.checkbox("Version prudente : ne pas compter l'« ordre » dans les combinés (seulement le désordre et "
                          "les bonus)", key=f"qr_prudent{k}",
                          help="Par défaut, dans un combiné, l'ordre est compté seulement pour la combinaison rangée "
                               "exactement dans l'ordre de notre classement. La règle exacte du PMU pour l'ordre en "
                               "combiné reste à vérifier : la version prudente ne le compte jamais.")
    kdl = 0
    if meth == AU.NOM_ACTUELLE:
        kdl = _choix(st.segmented_control, "Méthode actuelle : ajouter des délaissés en fin de ticket ?", DL.CHOIX, 0,
                     f"qr_del{k}", format_func=lambda x: "non" if x == 0 else f"+ {x} délaissé" + ("s" if x > 1 else ""),
                     help="Délaissé = cheval à partir du 9e rang de cote ; on prend ceux que notre modèle juge les plus "
                          "capables d'être dans les 5. La ligne « Actuelle + … » s'ajoute sous la méthode actuelle.")
    strats_t = RF.STRATS_F[:1] + ([DL.nom(kdl)] if kdl else []) + RF.STRATS_F[1:]
    t = RF.tableau(res, cle, flexi, maxv, R, prudent, multiple, num_max, jours, strats=strats_t)
    if not len(t):
        st.info("Pas de données pour ce choix.")
        return
    mel = st.multiselect("🔀 Ajouter un mélange de méthodes au tableau (2 ou plus) : ses deux façons, addition et "
                         "partage, s'ajoutent en bas du tableau", ML.SOURCES, key=f"qr_mel{k}",
                         format_func=lambda m_: ML.COURTS.get(m_, m_).capitalize())
    if len(mel) >= 2:
        rm = calcul(nom_calc("melange_" + "|".join(mel), cote), lambda c_: CA.melange(mel, c_, R, cote))
        if rm:
            tm = RF.tableau(rm, cle, flexi, maxv, R, prudent, multiple, num_max, jours,
                            strats=[ML.nom(mel, fa) for fa in ML.FACONS])
            if len(tm):
                t = pd.concat([t, tm], ignore_index=True)
            if ML.PRONO in mel:
                st.caption("Mélange avec le pronostic PMU : seulement les courses où il existe (depuis le 08/07/2026), "
                           "donc beaucoup moins de jours que les autres lignes.")
    elif len(mel) == 1:
        st.caption("Choisis au moins 2 méthodes pour voir un mélange.")
    st.dataframe(tableau_budget(t), hide_index=True, width="stretch", column_config=COLS_FIXES)
    x = t[t["Stratégie"].str.startswith(meth) & (t["Canal"] == "Point de vente")]
    if len(x):
        x = x.iloc[0]
        tp = RF.tableau(res, cle, flexi, maxv, R, not prudent, multiple, num_max, jours)
        y = tp[tp["Stratégie"].str.startswith(meth) & (tp["Canal"] == "Point de vente")]
        autre = (f" En version {'normale' if prudent else 'prudente'} : {y.iloc[0]['% rendu']:.0f} %."
                 if len(y) and abs(y.iloc[0]["% rendu"] - x["% rendu"]) > 0.5 else "")
        st.markdown(f"**{meth}, {RF.NOMS_TYPES[cle].lower()}, point de vente** : {int(x['Jours joués'])} jours joués, "
                    f"ticket à {euros(prix)}, misé {euros(x['Misé (€)'], 0)}, "
                    f"gagné {euros(x['Gagné (€)'], 0)} (rendu {x['% rendu']:.0f} %), {x['% jours gagnants']:.0f} % de "
                    f"jours gagnants, {int(x['Jours ≥ 50 €'])} jours à 50 € ou plus, {int(x['Jours ≥ 500 €'])} à "
                    f"500 € ou plus, plus gros gain {euros(x['Plus gros gain (€)'], 0)}.{autre}")
    st.caption("Règles : chaque combinaison du ticket est payée à part (une peut gagner le désordre, d'autres les "
               "bonus) ; montant × 2 = prix et gains × 2 ; Flexi = prix ET gains × 50 % ou 25 % ; option Max = +1 € "
               "par combinaison de 2 € (seulement les jours où l'option existait, depuis le 04/11/2023) ; tirelire "
               "comptée seulement pour un ticket unitaire. Un seul gros jour peut faire grimper le % rendu : regarde "
               "aussi « jours ≥ 50 € » et la version prudente.")
    tous_les_melanges(cle, k, prudent, jours)
    with st.expander(f"Vue d'ensemble : tous les types de ticket pour la {meth.lower()} (point de vente, sans Max)"):
        v = RF.resume_types(res, meth, "pdv", R, prudent, jours)
        for c3 in v.columns:
            if c3.endswith("(€)"):
                v[c3] = v[c3].map(lambda z: euros(z, 0))
            elif c3.startswith("%"):
                v[c3] = v[c3].map(lambda z: f"{z:.0f} %")
            elif c3.startswith("Jours"):
                v[c3] = v[c3].map(lambda z: f"{z:.0f}")
        st.dataframe(v, hide_index=True, width="stretch")


def tous_les_melanges(cle: str, k: str, prudent: bool, jours: str):
    """Bloc « Tous les mélanges » : les 35 mélanges de 2 et 3 méthodes, addition et partage côte à côte, pour le type
    de ticket choisi, sur 2016-2026, avec les méthodes seules pour comparer."""
    with st.expander(f"🔀 Tous les mélanges (2 et 3 méthodes, addition et partage) · {RF.NOMS_TYPES[cle].lower()}"):
        st.caption("Calcul sur toutes les courses depuis 2016 (sans option Max ; le Flexi ne change pas le % rendu). "
                   "La première fois : environ une minute par type de ticket, puis gardé jusqu'à la prochaine course "
                   "terminée.")
        if not st.toggle("Calculer / afficher tous les mélanges", key=f"qr_tous{k}"):
            return
        cote = cote_retro()
        r = calcul(nom_calc("tous_melanges_" + cle, cote), lambda c_: CA.tous_melanges(cle, c_, R, cote))
        if not r:
            st.info("Pas encore assez de courses.")
            return
        a, b = st.columns(2)
        canal = a.radio("Canal", list(CANAUX), format_func=CANAUX.get, horizontal=True, key=f"qr_tous_canal{k}")
        tri = b.radio("Trier par", list(ML.TRIS), format_func=ML.TRIS.get, key=f"qr_tous_tri{k}")
        tab = ML.classement_melanges(r["melanges"], cle, canal, prudent=prudent, jours=jours)
        se = ML.classement_melanges(r["seules"], cle, canal, prudent=prudent, jours=jours)
        v = ML.cote_a_cote(tab, se, tri)
        if not len(v):
            st.info("Pas de données pour ce choix.")
            return
        for c_ in v.columns:
            if c_.startswith("jours gagnés"):
                v[c_] = v[c_].map(lambda x: f"{x:.0f}" if x == x else "–")
            elif "·" in c_:
                v[c_] = v[c_].map(lambda x: f"{x:.0f} %" if x == x else "–")
        st.dataframe(v, hide_index=True, width="stretch",
                     column_config={"Méthodes mélangées": st.column_config.TextColumn(width="medium", pinned=True)})
        st.caption("« rendu » = toute la période ; « prudent » = sans les 3 meilleurs jours ; « 2016-2023 » et "
                   "« 2024-2026 » = les deux périodes séparées. En haut : chaque méthode seule, pour comparer "
                   "(les deux colonnes addition/partage sont alors identiques). Mélanges avec le pronostic PMU : "
                   "seulement depuis le 08/07/2026 (peu de jours, pas de chiffre 2016-2023). Un « % rendu » énorme vient souvent d'un seul jour (une "
                   "tirelire du Quinté+ en unitaire) : regarde le chiffre prudent.")
        st.warning("⚠️ Beaucoup d'essais (70 mélanges) : un bon chiffre peut venir de la chance. Seul un mélange qui "
                   "reste bon sur les DEUX périodes (2016-2023 et 2024-2026) et dans le chiffre prudent compte. "
                   "Attention aussi : la méthode actuelle et l'audacieuse ont appris sur 2016-2023, leurs chiffres de "
                   "cette période sont donc trop beaux ; 2024-2026 est le vrai test.")


LIMITE_COTE = ("- **Cote** : par défaut, les rétro-tests utilisent la cote qu'on voit **environ 15 minutes avant le "
               "départ** (relevé automatique de l'appli quand il existe, sinon la cote de référence du PMU, figée juste "
               "avant le départ). La cote **finale** bouge encore beaucoup au dernier moment (05/12/2026 : n°1 de 45 à "
               "69, n°13 de 4,4 à 3,3) et l'argent de la dernière minute est bien informé : avec la cote finale, toutes "
               "les méthodes paraissent bien meilleures qu'elles ne le sont. Le choix « cote finale » en haut de page "
               "sert seulement à comparer.\n")


def page_retro():
    U.bandeau("Rétro-test honnête", "Nos méthodes sont jouées sur des courses qu'elles n'ont jamais vues "
                                    "(depuis 2024), avec les vrais rapports, contre les favoris, le pronostic PMU et le hasard.")
    avertir_import()
    f, _, _, _ = tables()
    m = modele_pret(f) if len(f) else None
    if m is None:
        st.info("Le rétro-test sera possible quand l'historique 2016-2023 sera importé (le modèle doit d'abord apprendre).")
        return
    a, b = st.columns([1, 1])
    meth = a.radio("Méthode", AU.METHODES, horizontal=True, key="qr_methode")
    cote = b.radio("Cote utilisée pour choisir les chevaux", list(COTES_RETRO), format_func=COTES_RETRO.get,
                   key="qr_cote")
    if cote == D.COTE_FIN:
        st.warning("Cote finale : elle n'est connue qu'au départ, personne ne peut jouer avec. Les chiffres sont donc "
                   "trop beaux. À utiliser seulement pour comparer.")
    if meth == AU.NOM:
        page_retro_audacieuse()
        return
    if meth == RU.NOM:
        page_retro_rupture()
        return
    retro_par_type(AU.NOM_ACTUELLE)
    r = calcul(nom_calc("retro", cote), lambda c: CA.retro(c, R, cote))
    if r is None:
        st.info("Pas encore assez de courses.")
        return
    tab = r["tableau"]
    st.markdown(f"**{r['courses']} courses** testées depuis le {R.valeur('modele', 'test_debut')} · "
                f"{r['sous_cotes']} chevaux « sous-cotés » repérés.")
    st.markdown("#### Verdict")
    for x in RT.verdict(tab):
        st.markdown(f"- {x}")
    jeux = [j for j in tab["Jeu"].unique() if not str(j).startswith("Quinté")] if len(tab) else []
    if jeux:
        st.markdown("#### Simples : comparer en pourcentages")
        st.caption("« % rendu » = ce qu'on récupère pour 100 € misés (sous 100 % on perd). « % jours gagnants » = part "
                   "des paris où le ticket a rapporté quelque chose. Pour chaque stratégie : point de vente, puis "
                   "Internet sur la ligne en dessous. (Le Quinté+ se règle dans le tableau à options au-dessus.)")
        for jeu in jeux:
            st.markdown(f"##### {jeu}")
            st.dataframe(tableau_pourcents(RT.comparatif(tab, jeu)), hide_index=True, width="stretch",
                         column_config=COLS_FIXES)
        st.caption("Simple gagnant / placé : « sous-cotés seulement » = un pari par cheval sous-coté (souvent très peu "
                   "de paris : prudence) ; « son n°1 » = le cheval préféré de notre méthode ; « favori de la cote » = le "
                   "cheval à la plus petite cote ; « hasard » = un cheval tiré au sort.")
    det = r["detail"]
    if len(det):
        st.markdown("#### Gains cumulés du Quinté+ unitaire (point de vente, 2 € par course)")
        cols = [c_ for c_ in RT.STRATEGIES if c_ in det]
        cum = det.sort_values("date_course").set_index(pd.to_datetime(det.sort_values("date_course")["date_course"]))[cols].fillna(0)
        cum = cum.cumsum() - 2 * np.arange(1, len(cum) + 1)[:, None]
        st.line_chart(cum, height=300)
        st.caption("Pronostic PMU : seulement les courses où il existe (sinon 0 €). Hasard : moyenne de 20 tickets au "
                   "hasard. La ligne qui descend = l'argent perdu.")
    retro_budget(AU.NOM_ACTUELLE)
    st.markdown("#### Limites honnêtes")
    st.markdown(LIMITE_COTE +
                "- La ligne « Ordre + Tirelire » est comptée comme un ordre normal, et en combiné l'ordre est compté si "
                "nos chevaux arrivent dans l'ordre de notre classement : règles à vérifier auprès du PMU (version "
                "prudente : jamais compté).\n"
                "- Un pourcentage calculé sur peu de paris (moins de 200) ne veut presque rien dire.")
    suivi_blanc()


def page_retro_audacieuse():
    r = audace_pret()
    if r is None:
        st.info("Pas encore assez de courses.")
        return
    cfg = r.get("reglages") or AU.reglages(R)
    st.markdown("#### 🎯 La méthode audacieuse en bref")
    st.markdown("- **Idée** : au pari mutuel, une arrivée que peu de gens ont jouée paie beaucoup plus. On cherche "
                "donc des combinaisons **crédibles selon notre modèle** mais **délaissées par le public** (d'après les "
                "cotes), au lieu de copier les favoris.\n"
                f"- **Réglages** (choisis sur 2016-2023 seulement, puis figés) : 5 chevaux pris parmi les "
                f"{cfg['pool']} mieux classés par notre modèle, dont au moins un des 2 premiers ; audace "
                f"α = {nb(cfg['alpha'], 2)} (0 = on joue le plus probable, 1 = très risqué).\n"
                "- **Ce qu'on espère** : plus de chances de beaux jours (50 €, 500 €, 1 000 € et plus), en acceptant "
                "de gagner moins souvent. **Ce qu'on ne peut pas promettre** : gagner de l'argent sur la durée (le "
                "PMU garde environ 36 % des mises).")
    retro_par_type(AU.NOM)
    retro_budget(AU.NOM)
    st.markdown("#### Limites honnêtes")
    st.markdown(LIMITE_COTE +
                "- La ligne « Ordre + Tirelire » est comptée telle quelle pour un ticket unitaire (c'est bien le ticket "
                "qui gagne la tirelire), mais les montants de tirelire varient beaucoup.\n"
                "- Option Max : on multiplie l'ordre, le désordre et les bonus (règle à vérifier, réglable).\n"
                "- Les gros gains sont rares : 3 ans de courses ne suffisent pas pour être sûr qu'une méthode fait "
                "mieux qu'une autre. Un seul jour chanceux peut tout changer.")


def page_retro_rupture():
    cfg = RU.reglages(R)
    st.markdown("#### 💥 La méthode rupture en bref")
    st.markdown("- **Idée** : ne pas jouer comme la foule. Le public du Quinté+ surjoue les favoris **et** les "
                "combinaisons « folles » (3 ou 4 gros outsiders : elles paient 3 fois moins que leurs chances ne le "
                "voudraient). Il délaisse les chevaux **du milieu** (rangs de cote 4 à 8).\n"
                "- **Ticket** : le favori + les rangs 4, 5, 6, 7 + le rang 9 (combiné 6), + le rang 8 pour un combiné "
                "7 ; unitaire = favori + rangs 4 à 7. Ordre écrit : rangs " + ", ".join(map(str, cfg["ordre"][:7]))
                + ".\n"
                "- **Jours** : de préférence les courses « ouvertes » (favori à plus de 5 contre 1, ou handicap au "
                "galop), connues 15 minutes avant le départ.\n"
                "- **Choisie honnêtement** : 16 variantes comparées sur 2014-2021, 3 finalistes vérifiés sur "
                "2022-2023, puis un seul test sur 2024-2026, sans rien retoucher. **Ce qu'on ne peut pas promettre** : "
                "gagner sur la durée (le PMU garde environ 36 % des mises).")
    retro_par_type(RU.NOM, {"type": "c6", "flexi": 25, "jours": cfg["jours"] if cfg["jours"] in RF.JOURS else "ouvertes"})
    retro_budget(RU.NOM)
    st.markdown("#### Limites honnêtes")
    st.markdown(LIMITE_COTE +
                "- L'ordre : l'étude des gros rapports de 2014-2023 a trouvé un « meilleur ordre » à écrire, mais il "
                "s'est effondré sur 2024-2026 (6 fois juste en 3 ans, 110e sur 120 ordres possibles). L'ordre gardé "
                "(du mieux coté au moins bien coté) est simplement celui qui a le mieux tenu partout.\n"
                "- Les gros gains sont rares : en 2024-2026, aucun jour à 500 € avec le combiné 6 en Flexi 25 %.")
    suivi_blanc()


def suivi_blanc():
    st.markdown("#### 🧪 Suivi à blanc du Simple gagnant (sans argent)")
    st.markdown("Chaque jour de Quinté+, 10 à 15 minutes avant le départ, l'application note (sans jouer) le Simple "
                "gagnant du **n°1 de la méthode actuelle**, du **favori de la cote** et du cheval **« sous-joué » de la méthode audacieuse** (s'il y en a un) et du **rang 4 de la méthode rupture**, avec la cote de ce moment-là. Il note aussi le **ticket entier de la méthode rupture** et celui de la **méthode actuelle + 1 ou 2 délaissés** (combiné 6 et 1 base + 5, Flexi 25 %, tableau plus bas). Après la "
                "course, on compte ce qu'on aurait gagné avec les vrais rapports. C'est le seul vrai test, sans triche "
                "sur la cote.")
    with cnx() as c:
        b = DI.bilan_suivi_blanc(c, R)
        bt = DI.bilan_suivi_tickets(c, R)
    if len(bt):
        st.markdown("##### Tickets notés 15 minutes avant (sans argent) : méthode rupture, et méthode actuelle + 1 ou 2 "
                    "délaissés")
        lt = []
        for (strat, tk, canal), g in bt.groupby(["strategie", "ticket", "canal"], sort=False):
            for quoi, gg in (("Toutes les courses", g), ("Courses ouvertes", g[g["ouverte"]])):
                if not len(gg) or (quoi != "Toutes les courses" and DL.est_delaisse(strat)):
                    continue
                mi, ga = gg["mise"].sum(), gg["gain"].sum()
                ng = int((gg["gain"] > 0).sum())
                lt.append({"Méthode": strat, "Ticket": tk, "Canal": CANAUX[canal], "Jours": quoi, "Jours joués": len(gg),
                           "Jours gagnés": ng, "% jours gagnés": f"{100 * ng / len(gg):.0f} %", "Misé": euros(mi),
                           "Gagné": euros(ga), "% rendu": f"{100 * ga / mi:.1f} %".replace(".", ",") if mi else "–",
                           "Plus gros gain": euros(gg["gain"].max())})
        st.dataframe(pd.DataFrame(lt), hide_index=True, width="stretch")
    if not len(b):
        st.info("Pas encore de course suivie : le premier choix sera noté au prochain Quinté+ (l'application doit être "
                "ouverte 10 à 15 min avant le départ, ou les alertes installées).")
        return
    lignes = []
    for (strat, canal), g in b.groupby(["strategie", "canal"]):
        mi, ga = g["mise"].sum(), g["gain"].sum()
        lignes.append({"Stratégie": strat, "Canal": CANAUX[canal], "Jours joués": len(g),
                       "Jours gagnés": int((g["gain"] > 0).sum()), "% jours gagnés": f"{100 * (g['gain'] > 0).mean():.0f} %",
                       "Misé": euros(mi), "Gagné": euros(ga),
                       "% rendu": f"{100 * ga / mi:.1f} %".replace(".", ",") if mi else "–"})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption("Suivi sans argent : il faut plusieurs mois (au moins 200 courses) avant de pouvoir dire si un pari "
               "rapporte plus qu'il ne coûte.")
    with st.expander("Détail des courses suivies"):
        t = b.copy()
        t["canal"] = t["canal"].map(CANAUX)
        st.dataframe(t.rename(columns={"date": "Date", "strategie": "Stratégie", "canal": "Canal", "num": "N°",
                                       "cote": "Cote au moment du choix", "minutes_avant": "Minutes avant le départ",
                                       "mise": "Mise", "gain": "Gain"}), hide_index=True, width="stretch")


# --- numéro Max ----------------------------------------------------------------------------------------------

def pcts(x) -> str:
    return "–" if x is None or x != x else f"{100 * x:.1f} %".replace(".", ",")


def page_max():
    U.bandeau("Numéro Max (x2, x10)", "L'option Max du Quinté+ : tous les numéros tirés depuis novembre 2023, leurs "
                                      "fréquences, leurs retards, et ce que valent les méthodes pour le choisir.")
    om = calcul("option_max", lambda c: CA.option_max(c, R))
    t = om["tirages"]
    if not len(t):
        st.info("Aucun tirage Max en base pour l'instant.")
        return
    st.markdown("#### Comment ça marche")
    st.markdown(f"- Tu ajoutes l'option à ton ticket Quinté+ : **{euros(float(R.valeur('option_max', 'prix_pour_2_euros', defaut=1)))} "
                "de plus par ticket de 2 €**, et tu choisis un **numéro de 1 à 30** (ou la machine le choisit).\n"
                "- Pendant la course, le PMU tire au sort des numéros : **x2** (6 numéros, 5 depuis le 20/05/2026, 12 "
                "certaines semaines) et **x10** (1 numéro ; x20 certains jours).\n"
                "- Si ton ticket Quinté+ gagne **et** que ton numéro est tiré, ton gain est multiplié par 2 ou par 10. "
                "Si ton Quinté+ ne gagne rien, le Max ne rapporte rien.")
    der = t.iloc[-1]
    st.markdown(f"**Dernier tirage ({date_longue(date.fromisoformat(der['date_course']))})** : x10 → "
                + ", ".join(f"**{n}**" for n in der["gros"]) + " · x2 → " + ", ".join(str(n) for n in der["x2"]))
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(chiffre("Tirages en base", str(len(t)), f"du {t['date_course'].iloc[0]} au {t['date_course'].iloc[-1]}"),
                unsafe_allow_html=True)
    c2.markdown(chiffre("Chance d'avoir le x10", pcts(t["nb_gros"].mean() / NM.N), "1 numéro sur 30"),
                unsafe_allow_html=True)
    c3.markdown(chiffre("Chance d'avoir un multiplicateur", pcts((t["nb_x2"] + t["nb_gros"]).mean() / NM.N),
                        "x2 ou x10, en moyenne"), unsafe_allow_html=True)
    c4.markdown(chiffre("Multiplicateur moyen gagné", f"+{nb(t['bonus_moyen'].mean(), 2)}",
                        "en plus du gain, en moyenne"), unsafe_allow_html=True)
    st.markdown("#### Les règles ont changé dans le temps")
    st.dataframe(NM.periodes(t), hide_index=True, width="stretch", height=300)
    st.caption("Le 20/05/2026, le nombre de numéros x2 est passé de 6 à 5 (baisse des chances autorisée par l'ANJ, "
               "décision 2026-110).")
    onglets = st.tabs(["Numéro x10", "Numéros x2", "Tous (x2 + x10)", "Méthodes testées", "Côté argent",
                       "Tous les tirages"])
    for o, quoi in zip(onglets[:3], ["x10", "x2", "tous"]):
        with o:
            fr = NM.frequences(t, quoi)
            tab = fr["tableau"]
            st.markdown(f"Sur **{fr['tirages']} tirages**, chaque numéro devrait sortir environ **{nb(fr['attendu'], 1)} "
                        f"fois**. Le plus sorti : n°{int(tab.loc[tab['Sorties'].idxmax(), 'Numéro'])} "
                        f"({int(tab['Sorties'].max())} fois), le moins sorti : n°{int(tab.loc[tab['Sorties'].idxmin(), 'Numéro'])} "
                        f"({int(tab['Sorties'].min())} fois).")
            verdict = ("des écarts normaux pour du hasard" if fr["p"] >= 0.05 else
                       "des écarts un peu plus grands que d'habitude (à surveiller, souvent une coïncidence)")
            st.markdown(f"Test d'équité (khi-deux) : probabilité {nb(fr['p'], 2)} → **{verdict}**.")
            st.bar_chart(tab.set_index("Numéro")[["Sorties"]], height=240)
            ec = NM.ecarts(t, quoi)
            st.markdown(f"**Retards** : un numéro revient en moyenne après **{nb(ec.attrs['moyen'], 1)} tirages** "
                        f"(pur hasard : {nb(ec.attrs['theorie'], 1)}), au plus après {ec.attrs['maximum']} tirages.")
            e2 = ec.copy()
            e2["Observé"] = e2["Observé"].map(pcts)
            e2["Pur hasard"] = e2["Pur hasard"].map(pcts)
            a, b = st.columns([2, 3])
            a.dataframe(e2, hide_index=True, width="stretch")
            b.dataframe(tab.sort_values("Retard actuel (tirages)", ascending=False), hide_index=True, width="stretch",
                        height=300)
    with onglets[3]:
        st.markdown("Chaque jour, on choisit le numéro avec ce qu'on savait **la veille** (pas de triche), puis on "
                    "regarde le tirage du jour.")
        mt = NM.tester_methodes(t)
        mt2 = mt.copy()
        for c_ in ("x10 trouvé", "Un multiplicateur (x2 ou x10)"):
            mt2[c_] = mt2[c_].map(pcts)
        mt2["Multiplicateur moyen gagné"] = mt2["Multiplicateur moyen gagné"].map(lambda x: "+" + nb(x, 3))
        st.dataframe(mt2, hide_index=True, width="stretch")
        st.markdown("**Conclusion** : toutes les méthodes (numéro en retard, numéro le plus sorti, rejouer celui de la "
                    "veille...) tombent sur les chiffres du pur hasard, aux variations de chance près. Le numéro Max est "
                    "un tirage au sort équitable, sans lien avec les chevaux : **aucune méthode ne permet de le "
                    "trouver**. Choisis le numéro qui te plaît.")
    with onglets[4]:
        g = om.get("gains")
        if g is None or not len(g):
            st.info("Pas encore assez de courses avec un tirage Max.")
        else:
            lignes = []
            for col, nom in (("methode", "Ticket unitaire de notre méthode"), ("favoris", "Ticket unitaire des 5 favoris")):
                if col not in g:
                    continue
                gg = g[["course_id", col]].rename(columns={col: "gain"})
                if col == "methode":
                    gg = gg[g["date_course"] >= str(R.valeur("modele", "test_debut"))]
                x = NM.rendement_option(gg, t, 2.0, float(R.valeur("option_max", "prix_pour_2_euros", defaut=1)))
                if x:
                    lignes.append({"Ticket": nom, "Jours": x["jours"], "% rendu du Quinté+ seul": pcts(x["rendu_quinte"]),
                                   "% rendu de l'option Max": pcts(x["rendu_option"]),
                                   "% rendu du ticket avec Max": pcts(x["rendu_ticket"])})
            st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
            st.markdown("En moyenne, l'option ajoute environ **la moitié du gain** du Quinté+ et coûte **la moitié de la "
                        "mise** : elle rend donc à peu près **le même pourcentage que ton ticket**. Elle ne rend pas le "
                        "jeu plus rentable ; elle rend les gains (et les pertes) plus gros. Les semaines « 12 numéros "
                        "x2 », elle rend un peu plus ; depuis le passage à 5 numéros x2, un peu moins.")
            st.caption("Calcul fait par l'application (les rapports du PMU ne contiennent pas le Max), sans la tirelire, "
                       "point de vente, numéro choisi au hasard. Règle exacte à vérifier : le Max s'applique-t-il aux "
                       "bonus et à la tirelire ? (réglable dans config/quinte.yaml, rubrique option_max).")
    with onglets[5]:
        h = t.iloc[::-1]
        st.dataframe(pd.DataFrame({"Date": h["date_course"],
                                   "x10 / x20": [", ".join(f"{n} (x{h_c[n]:g})" for n in gr) for gr, h_c in
                                                 zip(h["gros"], h["coefs"])],
                                   "x2": [", ".join(map(str, x)) for x in h["x2"]], "Nombre de x2": h["nb_x2"]}),
                     hide_index=True, width="stretch", height=420)


# --- historique et données -----------------------------------------------------------------------------------

def page_historique():
    U.bandeau("Courses passées", "Retrouve un Quinté+ : partants, cotes, arrivée et rapports.")
    with cnx() as c:
        jours = [r[0] for r in c.execute("SELECT date_course FROM courses ORDER BY date_course DESC")]
    if not jours:
        st.info("Pas encore de courses en base.")
        return
    j = st.selectbox("Date", jours, format_func=lambda x: date_longue(date.fromisoformat(x)).capitalize(), key="qh_jour")
    with cnx() as c:
        co = c.execute("SELECT * FROM courses WHERE date_course=? ORDER BY reunion LIMIT 1", (j,)).fetchone()
    st.markdown(f"**R{co['reunion']}C{co['course']} · {co['hippodrome']} · {co['libelle']} · "
                f"{D.nom_discipline(co['discipline'])} · {co['distance']} m · {co['nb_partants']} partants**")
    if co["arrivee"]:
        U.afficher(boules(lire_arrivee(co["arrivee"])[:5]))
    part = partants_course(co["id"])
    st.dataframe(pd.DataFrame({"N°": part["num"], "Cheval": part["nom"],
                               "Statut": np.where(part["non_partant"] == 1, "non-partant", ""),
                               "Cote": part["cote_direct"].map(cote_txt), "Cote matin": part["cote_reference"].map(cote_txt),
                               "Arrivée": part["ordre_arrivee"], "Driver / jockey": part["driver"],
                               "Entraîneur": part["entraineur"], "Musique": part["musique"]}),
                 hide_index=True, width="stretch")
    afficher_rapports(co["id"])


def page_donnees():
    U.bandeau("Données et mise à jour", "D'où viennent les chiffres et où en est l'import.")
    with cnx() as c:
        e = etat_import(c)
        journal = pd.read_sql_query("SELECT le, niveau, message FROM journal ORDER BY id DESC LIMIT 50", c)
        agent = parametre(c, "agent_dernier_passage")
        prono = parametre(c, "pronostics_plus_ancien")
    c1, c2, c3 = st.columns(3)
    c1.markdown(chiffre("Courses Quinté+ en base", str(e["nb_courses"]),
                        f"du {e['premiere'] or '–'} au {e['derniere'] or '–'}"), unsafe_allow_html=True)
    c2.markdown(chiffre("Import de l'historique", "en cours" if import_en_cours() else (e["etat"] or "pas lancé"),
                        e.get("progression") or ""), unsafe_allow_html=True)
    c3.markdown(chiffre("Premier programme PMU", e.get("premiere_date") or "–",
                        f"pronostics PMU depuis le {prono}" if prono else ""), unsafe_allow_html=True)
    st.write({k: v for k, v in e["par_statut"].items()})
    if not import_en_cours() and st.button("Lancer / reprendre l'import de l'historique (en arrière-plan)", key="qd_imp"):
        lancer_import_en_arriere_plan()
        st.success("Import lancé. Tu peux continuer à utiliser l'application.")
    if st.button("Mettre à jour la course du jour maintenant", key="qd_maj"):
        with cnx() as c:
            st.write(DI.rafraichir(R, attente=15, forcer=True, predire=_predire))
    st.markdown("#### Alertes quand l'application est fermée")
    st.markdown("Double-clique sur **installer_alertes_quinte.command** (dans le dossier de l'application) : macOS "
                "vérifiera toutes les 5 minutes s'il y a une cagnotte, un non-partant ou s'il est temps de valider, et "
                "t'enverra une notification. Pour arrêter : **desinstaller_alertes_quinte.command**.")
    st.caption(f"Dernier passage des alertes : {agent or 'jamais (pas installées)'}")
    st.markdown("#### Source")
    st.markdown("API publique du PMU (non documentée) : programme, partants, cotes, rapports définitifs (point de vente "
                "et Internet séparés) et pronostics. Les réponses des jours passés sont gardées dans "
                "`donnees/cache_pmu` pour ne jamais les retélécharger.")
    if len(journal):
        with st.expander("Journal (champs manquants, erreurs)"):
            st.dataframe(journal, hide_index=True, width="stretch")


# --- guide -----------------------------------------------------------------------------------------------------

LEXIQUE = [
    ("Partant", "Cheval qui prend le départ de la course."),
    ("Non-partant (NP)", "Cheval retiré avant la course. Au Quinté+ et au Quarté+, il est remplacé dans ton ticket "
                         "par le favori (le cheval le plus joué) ; au Tiercé il existe des rapports spéciaux « NP » ; "
                         "en Simple, la mise est remboursée."),
    ("Cote", "Ce que rapporte 1 € joué en Simple gagnant si le cheval gagne (cote 5 = 5 €). Petite cote = favori. "
             "Elle bouge jusqu'au départ selon l'argent joué."),
    ("Favori / outsider", "Le favori a la plus petite cote. Un outsider a une grosse cote (ici : plus de 20)."),
    ("Ordre", "Tes 5 chevaux arrivent exactement dans l'ordre que tu as donné : le plus gros rapport."),
    ("Désordre", "Tes 5 chevaux sont les 5 premiers, mais pas dans l'ordre."),
    ("Bonus", "Petit gain si 4 de tes chevaux sont dans les 5 premiers (Bonus 4sur5) ou si tu as les 3 premiers "
              "(Bonus 3)."),
    ("Unitaire", "Un ticket avec exactement 5 chevaux (Quinté+) : 1 combinaison, 2 €."),
    ("Combiné", "Tu choisis plus de 5 chevaux ; toutes les combinaisons de 5 sont jouées (6 chevaux = 6 combinaisons "
                "= 12 €)."),
    ("Base", "Cheval que tu es sûr de voir dans les 5 : il est mis dans toutes les combinaisons."),
    ("Champ réduit", "Une ou deux bases + des « associés » ; toutes les combinaisons base + associés sont jouées."),
    ("Flexi", "Tu joues seulement 50 % ou 25 % de la mise : le ticket coûte moins cher et rapporte d'autant moins."),
    ("Tirelire", "Somme mise de côté par le PMU qui s'ajoute au rapport de l'ordre certains jours (souvent annoncée). "
                 "Les vieux rapports montrent une ligne « Ordre + Tirelire »."),
    ("Cagnotte", "Argent non gagné d'une course précédente ajouté au rapport d'un pari (ex. Quarté+). "
                 "L'application l'annonce avec un bandeau."),
    ("Option Max", "Option du Quinté+ (+1 € par ticket de 2 €) : tu choisis un numéro de 1 à 30. Si ton ticket gagne "
                   "et que ton numéro est tiré (x2 ou x10), ton gain est multiplié. Tirage au hasard : voir la page "
                   "« Numéro Max »."),
    ("Jackpot", "Autre option payante du PMU (tirage au sort) : non suivie par l'application."),
    ("Musique", "Les dernières places du cheval, de la plus récente à la plus ancienne. Ex. « 1a3a0a » : 1er, 3e, "
                "puis non placé ; a = attelé, m = monté, p = plat, h = haies, s = steeple. D = disqualifié."),
    ("Point de vente / en ligne", "Les rapports sont un peu différents : le PMU les calcule séparément. L'application "
                                  "vérifie tes tickets avec les bons rapports."),
]


def page_guide():
    U.bandeau("Guide du débutant", "Tout ce qu'il faut savoir pour jouer au Quinté+ sans se ruiner.")
    st.markdown("#### Le Quinté+ en deux phrases")
    st.markdown("Chaque jour, une grande course (souvent 14 à 18 chevaux) est choisie pour le Quinté+. Tu choisis "
                "5 chevaux : tu gagnes s'ils sont les 5 premiers (dans l'ordre ou pas) ou, plus petit gain, si 4 d'entre "
                "eux sont dans les 5 premiers.")
    st.markdown("#### Petit lexique")
    for mot, defi in LEXIQUE:
        st.markdown(f"- **{mot}** : {defi}")
    st.markdown("#### Comment remplir un ticket")
    st.markdown("1. Note la course : réunion et course (ex. **R1C1**), l'hippodrome et l'heure.\n"
                "2. Choisis le pari (**Quinté+**) et la formule (unitaire, combiné ou champ réduit).\n"
                "3. Coche les numéros des chevaux (et les bases pour un champ réduit).\n"
                "4. Choisis la mise (entière ou Flexi) et vérifie le prix.\n"
                "5. En point de vente : donne le bulletin ou dicte le texte du générateur (« Recopier pour le point de "
                "vente »). En ligne : saisis la même chose dans l'appli du PMU.\n"
                "6. Garde ton reçu, et enregistre le ticket dans « Mes tickets » pour le suivi.")
    st.markdown("#### Les meilleurs moments")
    st.markdown(f"- **Entre 20 et 10 minutes avant le départ** : les non-partants sont connus et les cotes presque "
                f"définitives.\n- **Au point de vente**, prévois {R.valeur('moment_de_valider', 'marge_point_de_vente')} "
                "minutes de plus pour la file d'attente.\n- Les jours de **cagnotte ou de tirelire**, les gains possibles "
                "sont plus gros (mais pas tes chances).")
    st.markdown("#### Rappel honnête")
    U.afficher(f'<div class="alerte-q petite">Le Quinté+ rend aux joueurs environ {html.escape(str(R.valeur("taux_retour_quinte")))} '
               "des mises : en moyenne, sur 10 € joués, on en récupère 6. <b>Aucun système, aucune méthode "
               "(y compris celle de cette application) ne garantit de gagner.</b> Fixe-toi un budget et ne cherche "
               "jamais à « te refaire ». En cas de difficulté : Joueurs Info Service, 09 74 75 13 13 (appel non surtaxé).</div>")
    st.caption("Règles à vérifier auprès du PMU : remplacement exact d'un non-partant (article 12 du règlement), conditions de la tirelire, "
               "options Max et Jackpot. Les mises de base viennent de l'API du PMU (config/quinte.yaml).")


# --- habillage -------------------------------------------------------------------------------------------------

CSS_QUINTE = """
<style>
:root { --bleu-nuit:#06392b; --bleu:#0b7a5e; --orange:#f2a900; --jaune:#f2c230; --gagne:#f2a900; --gagne-texte:#06392b; }
.stApp { background:#f2f8f5; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#06392b 0%,#0b7a5e 100%) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(255,255,255,.18) !important; box-shadow:inset 4px 0 0 #f2a900 !important; }
.bandeau { background:linear-gradient(110deg,#06392b 0%,#0b7a5e 60%,#2fa37f 100%) !important; }
.bandeau:after { background:radial-gradient(circle,#f2c230 0%,rgba(242,169,0,.4) 55%,transparent 72%) !important; }
.boule.tiree { background:radial-gradient(circle at 35% 30%,#7fe0bf 0%,#0b7a5e 55%,#06392b 100%) !important; color:#fff; border-color:transparent; }
.carte { border-top:3px solid #0b7a5e; }
.chiffre { color:#0b7a5e; }
.chiffre.petit { font-size:1.15rem; }
.logo-keno.qp { font-size:1.6rem; white-space:nowrap; }
.logo-keno.qp span { color:#f2c230 !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button {
  background:linear-gradient(90deg,#0b7a5e,#13a37c) !important; color:#fff !important; border:none !important; }
.stTabs [aria-selected="true"] { background:#0b7a5e !important; color:#fff !important; }
div[class*="st-key-carte_q"] { background:#fff; border:1px solid #cfe8de; border-top:3px solid #f2a900;
  border-radius:12px; padding:12px 16px; margin-bottom:.8rem; }
.alerte-q { background:linear-gradient(90deg,#f2a900,#ffcf4d); color:#3d2a00; font-weight:800; font-size:1.25rem;
  border-radius:14px; padding:1rem 1.3rem; margin-bottom:1rem; box-shadow:0 2px 10px rgba(242,169,0,.35); }
.alerte-q.petite { font-size:1rem; font-weight:600; background:#fff6d6; box-shadow:none; border:1px solid #f2d27a; }
</style>
"""


def afficher():
    st.markdown(CSS_QUINTE, unsafe_allow_html=True)
    st.session_state.setdefault("qp_page", "Aujourd'hui")
    with st.sidebar:
        U.afficher('<div class="logo-keno qp">QUINTÉ<span>+</span></div>')
        page = st.radio("Menu Quinté+", list(PAGES), format_func=PAGES.get, key="qp_page", label_visibility="collapsed")
        st.set_page_config(page_title=f"{page} · Quinté+", page_icon="🏇")
        st.divider()
        with cnx() as c:
            e = etat_import(c)
        st.caption(f"Historique : {e['nb_courses']} Quinté+ en base"
                   + (f" (du {e['premiere']} au {e['derniere']})" if e["premiere"] else ""))
        if import_en_cours():
            st.caption(f"Import en cours : {e.get('progression') or '...'}")
        etat = etat_direct()
        st.caption("🔄 " + texte_maj(etat))
        st.caption("Jeu responsable : fixe un budget. Le Quinté+ rend environ 62 à 64 % des mises.")
    {"Aujourd'hui": page_aujourdhui, "Générateur de tickets": page_generateur, "Mes tickets": page_tickets,
     "Bilan": page_bilan, "Étude des favoris": page_etude, "Notre méthode": page_methode, "Rétro-test": page_retro,
     "Numéro Max": page_max,
     "Historique": page_historique, "Données": page_donnees, "Guide du débutant": page_guide}[page]()
