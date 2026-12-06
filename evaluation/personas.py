"""Profils d'exemple et scénarios de vérification des recommandations."""
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from recommender.engine import WATER_TAGS, UserProfile


@dataclass(frozen=True)
class Persona:
    expectation: str
    profile: UserProfile
    check: Callable[[dict, pd.DataFrame], bool]
    demo_label: str | None = None


def _persona(expectation, text, check, *, demo_label=None, **form_values):
    return Persona(expectation, UserProfile(text=text, **form_values), check, demo_label)


def _top(o, df):
    """Lignes du jeu de données correspondant au top 5 retourné."""
    return df[df.nom_sport.isin([r.name for r in o["results"]])]


PERSONAS = [
    _persona("Genou fragile : pas de sauts ni d'impacts fréquents",
     "J'ai mal au genou, je dois éviter les sauts et les chocs. Je veux me détendre et travailler mon équilibre.",
     lambda o, df: all(df.loc[df.nom_sport == r.name, "impacts_1_3"].iloc[0] < 3 and "saut" not in df.loc[df.nom_sport == r.name, "categories_l"].iloc[0] for r in o["results"]),
     demo_label="Bouger avec peu d’impacts", mobilite=2, sessions_per_week=2, minutes=30),
    _persona("Ne sait pas nager : endurance hors de l’eau",
     "Je ne sais pas nager. Je veux améliorer mon endurance, plutôt en extérieur.",
     lambda o, df: not any(set(c) & WATER_TAGS for c in _top(o, df).categories_l)
                   and bool((_top(o, df).endurance_1_5 >= 4).any()),
     demo_label="Développer son endurance hors de l’eau", endurance=4, minutes=50),
    _persona("Pas de contact : aucun contact réglementé",
     "Je ne veux surtout pas de sport de contact, je cherche à développer ma force et mon cardio.",
     lambda o, df: all(df.loc[df.nom_sport == r.name, "contact"].iloc[0] != "réglementé" for r in o["results"])),
    _persona("Budget 10 € : endurance dans le budget",
     "Mon budget est de 10 euros par séance maximum. Je veux me remettre à l'endurance.",
     lambda o, df: bool((_top(o, df).budget_seance_min_eur <= 10).all())
                   and bool((_top(o, df).endurance_1_5 >= 4).any()),
     demo_label="Reprendre avec 10 € par séance", endurance=2, sessions_per_week=2, minutes=40),
    _persona("Exemple de l'énoncé : un sport doux d'endurance dans le top 5",
     "Je suis débutant en sport, je me fatigue rapidement lorsque je cours, mais je peux marcher assez longtemps. "
     "Je souhaite améliorer mon endurance, renforcer mon dos et pratiquer une activité qui ne sollicite pas trop mes articulations. "
     "Je préfère les activités individuelles et je suis disponible trois fois par semaine.",
     lambda o, df: bool(((_top(o, df).endurance_1_5 >= 4) & (_top(o, df).impacts_1_3 == 1)).any()),
     demo_label="Débuter et travailler son endurance", experience="débutant", endurance=2, force=2, minutes=40),
    _persona("Passionné de combat : au moins 3 sports de combat",
     "Je suis confirmé, j'adore les sports de combat et la boxe, je veux de l'intensité et progresser techniquement.",
     lambda o, df: sum(bool({"sport de combat", "combat de percussion", "combat de préhension"} & set(df.loc[df.nom_sport == r.name, "categories_l"].iloc[0])) for r in o["results"]) >= 3,
     demo_label="Progresser en sport de combat", experience="confirmé", endurance=4, force=4, motivation=5,
     sessions_per_week=4, minutes=90),
    _persona("Amateur d'équipe : au moins 3 sports collectifs",
     "J'aime les sports collectifs, jouer en équipe avec des amis, courir et me défouler.",
     lambda o, df: sum("sport collectif" in df.loc[df.nom_sport == r.name, "categories_l"].iloc[0] for r in o["results"]) >= 3,
     demo_label="Jouer en équipe avec des amis", experience="régulier", endurance=4, sessions_per_week=2, minutes=90),
    _persona("Épaule blessée, tennis pratiqué : doux, intérieur, sans épaule ni raquette",
     "Je pratique la salle de sport et le tennis mais je me suis blessé à l'épaule donc j'aimerais trouver un sport plus calme et plus doux qui pourrait me soulager l'épaule pendant ma réhabilitation. Je préfère un sport d'intérieur qui ne pose pas de problème avec la météo.",
     lambda o, df: all("sport de raquette" not in df.loc[df.nom_sport == r.name, "categories_l"].iloc[0]
                       and df.loc[df.nom_sport == r.name, "intensite_loisir_1_5"].iloc[0] <= 3
                       and "intérieur" in df.loc[df.nom_sport == r.name, "environnement_l"].iloc[0] for r in o["results"])
                  and sum("épaules" in df.loc[df.nom_sport == r.name, "zones_corps_sollicitees_l"].iloc[0] for r in o["results"]) <= 1,
     experience="régulier"),
    _persona("Tendinite au coude : pas de raquette, pas d'avant-bras sollicité",
     "J'ai une tendinite au coude, j'ai mal à l'avant-bras. Je veux garder la forme et travailler mon endurance en douceur.",
     lambda o, df: all("avant-bras" not in df.loc[df.nom_sport == r.name, "zones_corps_sollicitees_l"].iloc[0] for r in o["results"])),
    _persona("Vertiges : au plus un sport très exigeant en équilibre dans le top 5",
     "J'ai des vertiges et je manque d'équilibre quand je marche. Je veux bouger en douceur et me détendre.",
     lambda o, df: int((_top(o, df).equilibre_1_5 >= 4).sum()) <= 1),
    _persona("Détente et souplesse : au moins 2 pratiques de mobilité ou de bien-être",
     "Je suis débutant, je veux me détendre et gagner en souplesse. Je préfère pratiquer en intérieur, plutôt seul.",
     lambda o, df: int(_top(o, df).categories_l.apply(lambda c: bool({"mobilité", "relaxation"} & set(c))).sum()) >= 2,
     demo_label="Se détendre et gagner en souplesse", experience="débutant", mobilite=2, minutes=30),
    _persona("Salle et force : au moins 2 sports de salle orientés force",
     "Je m'entraîne en salle de sport depuis plusieurs années. Je veux prendre de la force et de la puissance, je m'entraîne seul.",
     lambda o, df: sum("sport en salle" in r.categories_l and r.force_1_5 >= 4 for r in _top(o, df).itertuples()) >= 2,
     experience="régulier"),
    _persona("Dos en douceur : au moins 2 sports qui travaillent le dos",
     "Je veux renforcer mon dos en douceur, sans trop d'impacts.",
     lambda o, df: int(_top(o, df).zones_corps_sollicitees_l.apply(lambda z: "dos" in z).sum()) >= 2),
    _persona("Équipe sans contact : aucun sport à contact réglementé, et au moins un sport collectif",
     "Je veux jouer en équipe avec des amis, mais sans aucun contact physique.",
     lambda o, df: bool((_top(o, df).contact != "réglementé").all()) and bool(_top(o, df).categories_l.apply(lambda c: "sport collectif" in c).any())),
    _persona("Pluie et intérieur : tous les sports proposés se pratiquent en intérieur",
     "Je veux faire du cardio en intérieur, car il pleut souvent où j'habite. Je suis régulier.",
     lambda o, df: bool(_top(o, df).environnement_l.apply(lambda e: "intérieur" in e).all())),
    _persona("Budget nul : seulement des activités sans coût de séance",
     "Mon budget est de 0 euro, je veux marcher et me promener dehors.",
     lambda o, df: bool((_top(o, df).budget_seance_min_eur <= 0).all())),
    _persona("Genou douloureux : aucun sport qui charge fortement le genou, même s'il sollicite surtout les cuisses (ski…)",
     "J'ai mal au genou, je voudrais faire du ski.",
     lambda o, df: bool((_top(o, df).art_genoux <= 1).all())),
    _persona("Contact refusé : aucun sport à contact physique intégré",
     "Je ne veux aucun contact physique avec les autres, je préfère un sport calme.",
     lambda o, df: bool((_top(o, df).niveau_contact <= 1).all())),
    _persona("Pratique seul : au moins 4 sports praticables seul dans le top 5",
     "Je préfère pratiquer seul, sans équipe, en intérieur.",
     lambda o, df: int(_top(o, df).solo_possible.sum()) >= 4),
]

DEMO_PERSONAS = tuple(persona for persona in PERSONAS if persona.demo_label)
