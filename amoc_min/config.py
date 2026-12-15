from pathlib import Path

HERE      = Path(__file__).resolve().parent
ROOT      = HERE.parent
REFERENCE = HERE / "reference" / "landscape_paper.csv"
OUT       = HERE / "runs"

SPACY_MODEL  = "en_core_web_lg"
CONTENT_POS  = ("NOUN", "PROPN", "ADJ")
SIMILARITY   = 0.8
CONTEXT_LENGTH    = 1
RESOLVE_PRONOUNS  = False


MODEL   = "meta-llama/Llama-3.3-70B-Instruct"
TIMEOUT = 180

TEMPERATURE = 0.0

SENTENCES = [
    "A young knight rode through the forest.",
    "The knight was unfamiliar with the country.",
    "Suddenly, a dragon appeared.",
    "The dragon was kidnapping a beautiful princess.",
    "The knight wanted to free the princess.",
    "The knight wanted to marry the princess.",
    "The knight hurried after the dragon.",
    "The knight and the dragon fought for life and death.",
    "Soon, the knight's armor was completely scorched.",
    "At last, the knight killed the dragon.",
    "The knight freed the princess.",
    "The princess was very thankful to the knight.",
    "The princess married the knight.",
]


INFERRED_ACTIVATION = 2.5
SCORE_PER_HOP       = 1.5
EDGE_FORGET         = 2
MAX_CARRYOVER_NODES = 5
PROMPT_MAX_DISTANCE = 2
MATRIX_MAX_DISTANCE = 1

COST_CONTINUOUS     = 1
COST_FADING         = 2
RELATION_AGEING     = "text"

AGEING_TEXT, AGEING_LLM = "text", "relevance"

AGEING_SCORE = "llm_score"

PERSONA_IN_DECAY = False

PERSONA_GENERATES = False
STRICT_SELECTION  = False
READER_CAPACITY   = False
LOOSE_LICENSE     = False
# Judge-off ablation (Paper A, Study 2): in generation mode, skip the persona-free judge, so every
# valid proposal goes to the attachment rule. Status 'rejected' then never occurs.
NO_JUDGE          = False

READER_CAPACITY_BY_REGIME = {"primary": 0.6, "secondary": 0.75,
                             "highschool": 0.9, "university": 1.0}


def capacity_for(regime):
    if not READER_CAPACITY or not regime:
        return 1.0
    return READER_CAPACITY_BY_REGIME.get(str(regime).lower(), 1.0)


def apply_persona_cfg(cfg):
    global PERSONA_IN_DECAY, PERSONA_GENERATES, STRICT_SELECTION, READER_CAPACITY, LOOSE_LICENSE, NO_JUDGE
    PERSONA_IN_DECAY = bool(cfg.get("persona_decay", PERSONA_IN_DECAY))
    PERSONA_GENERATES = bool(cfg.get("persona_generates", PERSONA_GENERATES))
    STRICT_SELECTION = bool(cfg.get("strict_selection", STRICT_SELECTION))
    READER_CAPACITY = bool(cfg.get("reader_capacity", READER_CAPACITY))
    LOOSE_LICENSE = bool(cfg.get("loose_license", LOOSE_LICENSE))
    NO_JUDGE = bool(cfg.get("no_judge", NO_JUDGE))

LLM_DROP_FADING     = True
LLM_CARRYOVER_CAP   = 10
LLM_AGE_RETAIN      = 1.0

PROTECT_BRIDGES     = True

CARRYOVER_DECAY     = 0.4
CARRYOVER_FLOOR     = 2.0

ACTIVATION_FLOOR    = 1.0

SENIORITY_WEIGHT    = 1.0

