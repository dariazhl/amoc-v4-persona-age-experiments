"""Robustness check: reworded relevant personas vs NON-EDUCATIONAL generic personas.

Relevant (R): the 12 knight-relevant control personas (screen_controls.py, SELECTED), each
    reworded 3 ways. A rewording keeps the persona's content and age and
    changes its wording: the mirror of the placebo, which keeps the words and
    destroys the meaning (Beck et al., EACL 2024).
Generic (G): the SAME 12 non-educational generic personas as control set 2
    (build_controls_noedu.py: wording 1 of NONEDU, same tags <regime>_N<n>),
    one per pair, NOT reworded. Only R changes wording, so any change in R-G
    against control set 2 comes from the rewording of R alone.
    Decision (28 Nov 2026): generic arm non-educational; same G as set 2.
    NONEDU still holds 3 wordings per pair; wordings 2-3 are kept for a
    possible later check of G's wording and are not written out.
Placebos are not used here.

Writes
    chunks_reworded/<regime>_reworded.csv   idx, persona_text, age_refined
                                            (9 rows per regime + 3 generic = 12)
    reworded_key.csv                        tag, arm, pair, regime, age,
                                            rewording, source_tag, overlap,
                                            persona_text

Tags: relevant  <regime>_<source idx>w<k>   e.g. primary_R114691w2
      generic   <regime>_N<pair no.>        e.g. primary_N1 (rewording 0 in
                                            the key: shared by all 3 rewordings)

Checks (the script stops if one fails)
    - every relevant persona (screen_controls.py, SELECTED) has exactly 3 rewordings,
      every pair has exactly 3 generic wordings
    - a relevant rewording adds no knight-story stem its original lacks
    - a generic persona contains no knight-story stem and no school word
    - every text states an age (number or word), so the reader frame keeps one
    - prints the content-word overlap (relevant: with the original;
      generic: identical to control set 2, overlap 1)

    python personas_dfs/personas_refined_age/build_reworded.py
"""
import csv
import os
import re

from screen_controls import relevant_personas

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "chunks_reworded")
OUT_KEY = os.path.join(HERE, "reworded_key.csv")

# Same stems as mdpi_draft2/specificity_test.py (kept in sync by hand).
STEMS = ("castl king queen sword shield hors quest honor honour brav courag fire flam "
         "magic legend battl rescu hero villain treasur tower").split()
SCHOOL = ("school schooler student pupil class classroom classmate grade grader kindergarten "
          "kindergartener college university freshman campus course teacher homework "
          "lesson semester academic study studying studies").split()
STOP = set("""a an the who and or of to in on with for is are be at as about from that this
    by into their his her its they them it can not""".split())

REWORDINGS = {
    # ---- primary ----
    "primary_R114691": [
        "A five-year-old in kindergarten who loves hearing tales of knights and castles",
        "A kindergarten child whose favorite tales are about knights living in castles",
        "A little kindergarten pupil who is happiest listening to tales of knights and their castles",
    ],
    "primary_R188617": [
        "An eleven-year-old who is hooked on the 'Phoebe and Her Unicorn' books",
        "A child of 11 who reads every 'Phoebe and Her Unicorn' book they can find",
        "An 11-year-old who never tires of the 'Phoebe and Her Unicorn' comic series",
    ],
    "primary_R183033": [
        "An inquisitive fifth-grade pupil who enjoys tales about famous people from history",
        "A fifth grader, eager and attentive, who likes listening to stories of people from the past",
        "A keen, curious fifth grader who loves learning about historical figures through stories",
    ],
    # ---- secondary ----
    "secondary_R134631": [
        "An inquisitive middle schooler who is captivated by the King Arthur tales",
        "A middle school pupil with a deep curiosity about the stories of King Arthur",
        "A young middle-school reader who can't get enough of stories about King Arthur",
    ],
    "secondary_R69806": [
        "A middle school student who enjoys discovering local history by geocaching and learning the town's legends",
        "A middle schooler keen on uncovering their hometown's past through geocaching and old local legends",
        "A young teen in middle school who explores the history of their town using geocaching and its legends",
    ],
    "secondary_R111683": [
        "A driven eighth-grade student who loves making documentaries and is very interested in local legends",
        "An ambitious 8th-grade pupil who enjoys shooting documentary films and digging into legends from their area",
        "A motivated eighth grader drawn to documentary filmmaking and fascinated by the legends of their area",
    ],
    # ---- high school ----
    "highschool_R40356": [
        "A high schooler who devours fantasy novels and enjoys spending time in peaceful places",
        "A teenager in high school who reads fantasy books constantly and likes quiet corners to relax in",
        "A high school student, a keen reader of fantasy fiction, who loves calm and quiet places",
    ],
    "highschool_R9781": [
        "A high schooler who uses their grandmother's books for a school project and has a fondness for mythology",
        "A teenager in high school who depends on their grandma's materials for a school assignment and loves myths",
        "A high school student drawing on their grandmother's resources for a project, with a special liking for mythology",
    ],
    "highschool_R26780": [
        "A timid high schooler who finds courage by cosplaying as his favorite comic book heroes",
        "A shy teenager in high school who gains courage dressing up as the comic heroes he loves",
        "A reserved high school student who draws his courage from cosplaying his favorite comic-book heroes",
    ],
    # ---- university ----
    "university_R72382": [
        "A first-year university student who loves fencing and hopes to compete in a future World Fencing Championship",
        "A university freshman devoted to fencing who aims to take part in an upcoming World Fencing Championship",
        "A first-year college student with a passion for fencing, planning to enter the World Fencing Championship one day",
    ],
    "university_R29065": [
        "A first-year college student taking an archaeology class and moved by tales of ancient civilizations",
        "A college freshman studying archaeology who is inspired by the history of long-gone civilizations",
        "A first-year university student in an archaeology course, captivated by stories of earlier civilizations",
    ],
    "university_R161077": [
        "A first-year student at Southern Illinois University Carbondale who cares deeply about preserving heritage",
        "A freshman at SIU Carbondale with a strong passion for conserving historic heritage",
        "A first-year Southern Illinois University Carbondale student devoted to protecting cultural heritage",
    ],
}

# Non-educational generic personas, one per pair, 3 wordings each. Same age as
# the relevant partner; no school; interests unrelated to the knight story.
NONEDU = {
    "primary_1": [      # age 5
        "A 5-year-old who loves helping in the garden and watering the flowers",
        "A five-year-old child who enjoys planting seeds and watering flowers with their family",
        "A young child of five whose favorite thing is digging in the garden and caring for flowers",
    ],
    "primary_2": [      # age 11
        "An 11-year-old who loves baking cookies at home with their dad",
        "An eleven-year-old who enjoys making cookies in the kitchen with their father",
        "A child of 11 whose favorite weekend activity is baking with their dad",
    ],
    "primary_3": [      # age 11
        "An 11-year-old who spends every weekend skateboarding at the local park",
        "An eleven-year-old who rides a skateboard at the neighborhood park all weekend",
        "A child of 11 who loves practicing skateboard tricks in the park on weekends",
    ],
    "secondary_1": [    # age 12
        "A 12-year-old who is obsessed with collecting and trading sneakers",
        "A twelve-year-old who loves buying, swapping and collecting sneakers",
        "A 12-year-old whose hobby is building a collection of sneakers to trade",
    ],
    "secondary_2": [    # age 12
        "A 12-year-old who walks dogs for the neighbors to earn pocket money",
        "A twelve-year-old who earns pocket money by walking the neighbors' dogs",
        "A 12-year-old with a small dog-walking job for people on their street",
    ],
    "secondary_3": [    # age 13
        "A 13-year-old who loves cycling long distances with their cousins",
        "A thirteen-year-old who enjoys long bike rides with their cousins",
        "A 13-year-old whose favorite pastime is riding bikes for miles with cousins",
    ],
    "highschool_1": [   # age 16
        "A 16-year-old who works part-time at a coffee shop and loves making latte art",
        "A sixteen-year-old with a part-time barista job who enjoys decorating lattes",
        "A 16-year-old who makes coffee at a cafe on weekends and takes pride in latte art",
    ],
    "highschool_2": [   # age 16
        "A 16-year-old who is learning to repair cars with their uncle",
        "A sixteen-year-old who likes working on car engines alongside their uncle",
        "A 16-year-old whose favorite thing is helping their uncle fix cars in his garage",
    ],
    "highschool_3": [   # age 16
        "A 16-year-old who trains every morning for local swimming competitions",
        "A sixteen-year-old who swims laps each morning to prepare for local races",
        "A 16-year-old competitive swimmer who practices every morning for local meets",
    ],
    "university_1": [   # age 18
        "An 18-year-old who works at a supermarket and is saving up to buy a car",
        "An eighteen-year-old supermarket worker saving money for their first car",
        "An 18-year-old with a grocery store job who is putting money aside for a car",
    ],
    "university_2": [   # age 18
        "An 18-year-old who loves hiking and camping in the mountains with friends",
        "An eighteen-year-old who enjoys mountain hikes and camping trips with friends",
        "An 18-year-old whose favorite weekends are spent hiking and camping in the mountains",
    ],
    "university_3": [   # age 18
        "An 18-year-old who volunteers at an animal shelter and plans to adopt a cat",
        "An eighteen-year-old who helps at an animal shelter and hopes to adopt a cat",
        "An 18-year-old animal-shelter volunteer who wants to give a cat a home",
    ],
}

AGE_WORDS = {5: "five", 11: "eleven", 12: "twelve", 13: "thirteen", 16: "sixteen", 18: "eighteen"}


def words(s):
    return re.findall(r"[a-z]+", s.lower())


def stems_in(s):
    return {st for w in words(s) for st in STEMS if w.startswith(st)}


def school_in(s):
    return {w for w in words(s) if w in SCHOOL}


def content(s):
    return {w for w in words(s) if len(w) > 2 and w not in STOP}


def overlap(a, b):
    a, b = content(a), content(b)
    return round(len(a & b) / len(a | b), 2) if a | b else 0.0


def states_age(text, age):
    return str(age) in text or AGE_WORDS.get(age, "@") in text.lower()


def main():
    key = {r["tag"]: r for r in relevant_personas()}
    rel = {t for t, r in key.items() if r["arm"] == "relevant"}
    assert set(REWORDINGS) == rel, f"relevant missing/extra: {rel ^ set(REWORDINGS)}"
    pairs = {r["pair"]: r for r in key.values() if r["arm"] == "relevant"}
    assert set(NONEDU) == set(pairs), f"generic missing/extra: {set(pairs) ^ set(NONEDU)}"
    os.makedirs(OUT_DIR, exist_ok=True)
    by_regime, rows, problems = {}, [], []

    def add(tag, idx, arm, src, k, text, ov, extra=""):
        rows.append({"tag": tag, "arm": arm, "pair": src["pair"], "regime": src["regime"],
                     "age": src["age"], "rewording": k, "source_tag": src["tag"] if arm == "relevant"
                     else f"new:{src['pair']}", "overlap": ov, "added_story_stems": extra,
                     "persona_text": text})
        by_regime.setdefault(src["regime"], []).append(
            {"idx": idx, "persona_text": text, "age_refined": int(float(src["age"]))})

    for tag, texts in REWORDINGS.items():
        src = key[tag]
        assert len(texts) == 3, f"{tag}: {len(texts)} rewordings"
        idx = tag.split("_", 1)[1]
        for k, text in enumerate(texts, 1):
            new = stems_in(text) - stems_in(src["persona_text"])
            if new:
                problems.append(f"{tag} w{k} adds story stems {sorted(new)}")
            add(f"{src['regime']}_{idx}w{k}", f"{idx}w{k}", "relevant", src, k, text,
                overlap(text, src["persona_text"]), " ".join(sorted(new)))
    for pair, texts in NONEDU.items():
        src = pairs[pair]
        age = int(float(src["age"]))
        assert len(texts) == 3, f"{pair}: {len(texts)} generic wordings"
        n = pair.rsplit("_", 1)[1]
        for k, text in enumerate(texts[:1], 1):
            if stems_in(text):
                problems.append(f"generic {pair} w{k} has story stems {sorted(stems_in(text))}")
            if school_in(text):
                problems.append(f"generic {pair} w{k} mentions school: {sorted(school_in(text))}")
            if not states_age(text, age):
                problems.append(f"generic {pair} w{k} does not state age {age}")
            add(f"{src['regime']}_N{n}", f"N{n}", "generic", src, 0, text, 1.0)
    if problems:
        raise SystemExit("persona check failed:\n  " + "\n  ".join(problems))

    for regime, rs in by_regime.items():
        with open(os.path.join(OUT_DIR, f"{regime}_reworded.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["idx", "persona_text", "age_refined"])
            w.writeheader()
            w.writerows(rs)
    with open(OUT_KEY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ov = [r["overlap"] for r in rows if r["arm"] == "relevant"]
    print(f"relevant: content-word overlap with the original: mean {sum(ov) / len(ov):.2f}, "
          f"min {min(ov):.2f}, max {max(ov):.2f}")
    s2 = {r["tag"]: r["persona_text"] for r in csv.DictReader(open(os.path.join(HERE, "controls_noedu_key.csv")))}
    gen = [r for r in rows if r["arm"] == "generic"]
    assert all(s2.get(r["tag"]) == r["persona_text"] for r in gen), "generic differs from control set 2"
    print(f"generic: all {len(gen)} identical to control set 2 (controls_noedu_key.csv)")
    print(f"{len(rows)} personas ({sum(r['arm'] == 'relevant' for r in rows)} relevant, "
          f"{sum(r['arm'] == 'generic' for r in rows)} non-educational generic) in "
          f"{len(by_regime)} files -> {OUT_DIR}")
    print(f"key -> {OUT_KEY}")


if __name__ == "__main__":
    main()
