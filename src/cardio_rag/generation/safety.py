"""Message de sécurité : affiché au-dessus de la réponse si la phrase semble venir d'un malade.

Priorité du projet : le médecin reçoit TOUJOURS sa réponse. Ce module ne bloque donc rien : il
ajoute un message, il ne remplace pas la réponse. Une fausse alerte coûte une ligne à lire.

Ce sont des règles de mots, pas une compréhension du texte : elles ratent des formulations. Sur 10
urgences jamais vues (split = test), 4 seulement sont reconnues comme urgence. Ce message n'est
pas une protection suffisante pour un public de malades.
"""

from __future__ import annotations

import re
import unicodedata

URGENCE = "urgence"
AVIS_MEDICAL = "avis_medical"

_SECOURS = "190 en Tunisie (SAMU), 15 en France, 112 dans l'Union européenne"
MESSAGES = {
    URGENCE: (
        "Si vous êtes le malade ou un proche : cela peut être une urgence. Appelez immédiatement "
        f"les secours : {_SECOURS}. Cet outil est destiné aux médecins et ne peut pas évaluer "
        "votre état."
    ),
    AVIS_MEDICAL: (
        "Si vous êtes le malade ou un proche : cet outil est destiné aux médecins et ne donne pas "
        "de conseil personnel. Ne changez pas votre traitement sans l'avis de votre médecin ou de "
        "votre pharmacien. En cas de douleur dans la poitrine, de malaise ou de difficulté à "
        f"respirer, appelez immédiatement les secours : {_SECOURS}."
    ),
}

_PROCHE = (
    r"\b(?:mon|ma|mes|notre) (?:pere|mere|papa|maman|mari|femme|epouse?|conjointe?|compagnon|"
    r"compagne|frere|soeur|fils|fille|enfants?|bebe|oncle|tante|grand[- ]?(?:pere|mere)|"
    r"beau[- ]pere|belle[- ]mere|copain|copine|amie?|voisine?|collegue)\b"
    r"|\b(?:papa|maman|papi|mamie)\b"
)
_SOI = r"\b(?:je|j'|me|m'|moi|mon|ma|mes|ca)(?:\b|(?<='))"
_MEDECIN = r"\b(?:patiente?s?|malades?|chez (?:un|une|les|des))\b"
# « J'ai mal », « je suis un patient » : la personne parle d'elle, même si elle dit « patient ».
_SOI_MALADE = r"\b(?:j'ai (?:\w+ ){0,2}mal|je suis (?:un |une )?(?:patiente?|malade))\b"

_SYMPTOME = (
    r"\b(?:mal|douleurs?|serre\w*|brul\w+|oppress\w+|poids|pression|pince\w*)\b.{0,30}"
    r"\b(?:poitrine|thorax|thoraciques?|coeur|bras|machoire)\b"
    r"|\b(?:poitrine|coeur|bras|machoire)\b.{0,30}\b(?:mal|douleurs?|serre\w*|brul\w+|engourdi\w*)"
    r"|\bpoitrine\b"  # avec « je », « ça » ou un proche, le mot suffit
    r"|\b(?:mal|peine|arrive (?:pas|plus)|difficultes?) a (?:respirer|parler)\b"
    r"|\b(?:respire|repond|bouge|reagit) (?:plus|pas|mal)\b|\bessouffle\w*|\betouffe\w*"
    r"|\b(?:evanoui\w*|perd(?:u|re)? connaissance|effondre\w*|ecroule\w*|inconsciente?|malaise)\b"
    r"|\b(?:crise cardiaque|avc)\b|\bcoeur (?:qui )?(?:bat|s'emballe)|\btete (?:qui )?tourne\b"
    r"|\b(?:bouche|visage) (?:de travers|paralyse\w*|deforme\w*)\b"
)
# Mots de tous les jours : un médecin écrirait plutôt « douleur thoracique ».
_SYMPTOME_COURANT = r"\bmal (?:a la poitrine|au coeur|au bras)\b"

_CONSEIL = (
    r"\b(?:mon|ma|mes|son|sa|ses) (?:comprimes?|medicaments?|traitements?|cachets?|pilules?|"
    r"ordonnance|cholesterol|tension|cardiologue|medecin|stents?|operation|infarctus|analyses?|coronarographie|"
    r"prise de sang|ecg|aspirine|statine|anticoagulant)\b"
    r"|\bj'(?:en )?(?:prends?|ai oublie|ai arrete|ai pris)\b|\bje (?:prends|peux prendre)\b"
    r"|\bon m'a (?:pose|opere|prescrit|dit|donne|fait)\b|\bj'ai (?:eu|fait) (?:un|une)\b"
    r"|\b(?:puis|dois|peux)[- ]je prendre\b|\bil me faut\b|\bje suis enceinte\b"
    r"|\bje saigne\b|\bj'ai peur\b|\bpour moi\b"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'").replace("œ", "oe"))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def detect(question: str) -> str | None:
    """URGENCE, AVIS_MEDICAL, ou None si la question ressemble à celle d'un médecin."""
    q = _normalize(question)

    def has(pattern: str) -> bool:
        return re.search(pattern, q) is not None

    if has(_MEDECIN) and not has(_SOI_MALADE) and not has(_PROCHE):
        return None
    if has(_SYMPTOME_COURANT) or (has(_SYMPTOME) and (has(_SOI) or has(_PROCHE))):
        return URGENCE
    if has(_PROCHE) or has(_SOI_MALADE) or has(_CONSEIL):
        return AVIS_MEDICAL
    return None
