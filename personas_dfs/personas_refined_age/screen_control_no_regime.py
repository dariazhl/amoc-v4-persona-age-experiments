"""Story-word screen over every persona file, ignoring educational regime (Paper A, Study 2), 13 Dec 2026.

Companion to screen_controls.py. Both screen the same pool: the 331 distinct personas of the Study 1
persona files (chunks_balanced/ and chunks_p80/; 366 rows, 331 distinct texts), which is the pool
Study 2's personas are drawn from. This one ignores regime and asks which personas mention a noun of
the Knight story (STORY_NOUNS) or of the knight world (WORLD_NOUNS).

Keywords: the nouns of the Knight story (STORY_NOUNS below: knight, forest, country, dragon,
          princess, armor), each matched with its plural and British spelling, plus
          WORLD_NOUNS: words for the story's world that are not used in the text (castle, sword,
          horse, myth/mythology, legend, fantasy, fairy tale, king/queen, Arthur, unicorn,
          adventure stories, ...). A persona whose only match is 'country' is not relevant.
          They were read off the 13 sentences (SENTENCES below, the text in amoc_min/config.py). With --story-words, every
          content word of the story is used instead (stop words removed); that list is broad
          ("young", "free", "life" ...) and is meant only as a comparison.
Files:    every *.csv with a persona_text column in chunks_balanced/ and chunks_p80/ (POOL_DIRS),
          the Study 1 persona files: 331 distinct personas.
          Personas are deduplicated by text; each match lists every file it appears in.

    python3 personas_dfs/personas_refined_age/screen_control_no_regime.py [--story-words]
Writes
    story_word_matches.csv   (or story_word_matches_all_words.csv with --story-words)
                             one row per distinct matching persona: idx, age, words matched,
                             regime(s), files, in_331_pool, in_study2 (R/G/-), persona_text
Prints
    the keywords used, then every match with the words it hit.
"""
import csv
import glob
import os
import re
import sys

from screen_controls import SELECTED

H = os.path.dirname(os.path.abspath(__file__))
ROOT = H                                      # personas_refined_age/ (amoc-v4 layout)
SKIP = re.compile(r"control|reworded|_key|candidate|story_word_matches", re.I)

# The Knight story, as in amoc_min/config.py (SENTENCES).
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
STORY = " ".join(SENTENCES).lower()
STOP = set("""a an the and to of for with was were at after through very soon suddenly last s
              wanted completely""".split())


# Every noun in the 13 sentences, with the forms a persona text may use (plural, British spelling).
STORY_NOUNS = {"knight": r"knights?", "forest": r"forests?", "country": r"country|countries",
               "dragon": r"dragons?", "princess": r"princess(?:es)?", "armor": r"armou?rs?"}
# Nouns from the broader knight-world keyword list that are NOT in the text; reported separately.
# Keep these out of STORY_NOUNS so the latter remains an exact inventory of the 13 sentences.
WORLD_NOUNS = {
    "castle": r"castles?",
    "sword": r"swords?",
    "archer": r"archers?",
    "chivalry": r"chivalry",
    "fantasy": r"fantasy|fantasies",
    "fairy tale": r"fairy\s+tales?",
    "folklore": r"folklore",
    "myth, mythology": r"myth(?:s|ology|ological|ical)?",
    "legend": r"legends?",
    "horse": r"horses?",
    "equestrian": r"equestrians?",
    "rider": r"riders?",
    "jousting": r"jousting",
    "dungeon": r"dungeons?",
    "quest": r"quests?",
    "hero": r"heroes?",
    "renaissance": r"renaissances?",
    "epic": r"epics?",
    "firefight": r"firefights?",
    "battle": r"battles?",
    # The story's world beyond its nouns: royalty and the Arthurian legend, fantasy creatures,
    # and adventure fiction (13 Dec 2026). "King" inside the name "King's College" is not matched.
    "king, queen, kingdom": r"kings?(?!'s\s+college)|queens?|kingdoms?",
    "arthur": r"arthur(?:ian)?",
    "unicorn": r"unicorns?",
    "wizard": r"wizards?",
    "adventure stories": r"adventure\s+(?:stor(?:y|ies)|novels?|books?)",
}
# A match only on "country" means a nation (e.g. international students), not the story's setting:
# such personas are listed but not counted as relevant.
NATION_ONLY = {"country", "countries"}


def story_keywords(all_words):
    if all_words:
        words = sorted({w for w in re.findall(r"[a-z]+", STORY) if w not in STOP})
        return words, re.compile(r"\b(" + "|".join(words) + r")\b", re.I)
    for noun, form in STORY_NOUNS.items():          # guard: each noun really occurs in the story
        assert re.search(r"\b(?:" + form + r")\b", STORY), noun
    nouns = {**STORY_NOUNS, **WORLD_NOUNS}
    return ([*STORY_NOUNS, *(f"{w} (not in text)" for w in WORLD_NOUNS)],
            re.compile(r"\b(?:" + "|".join(nouns.values()) + r")\b", re.I))


POOL_DIRS = ("chunks_balanced", "chunks_p80")   # the Study 1 persona files: 331 distinct personas


def persona_files():
    out = []
    for f in sorted(f for d in POOL_DIRS for f in glob.glob(os.path.join(ROOT, d, "*.csv"))):
        if SKIP.search(os.path.relpath(f, ROOT)):
            continue
        with open(f, newline="") as fh:
            if "persona_text" in (next(csv.reader(fh), []) or []):
                out.append(f)
    return out


def regime_of(path):
    name = os.path.basename(path).lower()
    return next((r for r in ("primary", "secondary", "highschool", "university") if r in name), "?")


def main():
    all_words = "--story-words" in sys.argv
    kept, pat = story_keywords(all_words)
    study2 = {i: arm for v in SELECTED.values() for r, g in v for i, arm in ((r, "R"), (g, "G"))}
    pool331 = {(r.get("persona_text") or "").strip()
               for f in glob.glob(os.path.join(ROOT, "chunks_balanced", "*.csv"))
               for r in csv.DictReader(open(f, newline=""))}

    files, personas = persona_files(), {}
    for f in files:
        for r in csv.DictReader(open(f, newline="")):
            text = (r.get("persona_text") or "").strip()
            if not text:
                continue
            p = personas.setdefault(text, {"idx": r.get("idx", ""), "age": r.get("age_refined") or r.get("age") or "",
                                           "regimes": set(), "files": set()})
            p["regimes"].add(regime_of(f))
            p["files"].add(os.path.relpath(f, ROOT))

    rows = []
    for text, p in personas.items():
        hits = sorted({m.group(0).lower() for m in pat.finditer(text)})
        if hits:
            rows.append({"idx": p["idx"], "age": p["age"], "matched": " ".join(hits),
                         "relevant": bool(set(hits) - NATION_ONLY),
                         "regimes": " ".join(sorted(p["regimes"])), "files": " ".join(sorted(p["files"])),
                         "in_331_pool": text in pool331, "in_study2": study2.get(p["idx"], "-"),
                         "persona_text": text})
    rows.sort(key=lambda r: (r["matched"], r["regimes"], r["idx"]))

    out = os.path.join(H, "story_word_matches_all_words.csv" if all_words else "story_word_matches.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["idx", "age", "matched", "relevant", "regimes", "files", "in_331_pool", "in_study2", "persona_text"])
        w.writeheader()
        w.writerows(rows)

    print(f"Keywords ({'all story content words' if all_words else 'the nouns of the Knight story'}): "
          f"{', '.join(kept)}")
    print(f"Screened {len(personas)} distinct personas from {len(files)} files:")
    for f in files:
        print(f"   {os.path.relpath(f, ROOT)}")
    rel = [r for r in rows if r["relevant"]]
    print(f"\n{len(rows)} matches, {len(rel)} relevant (matches only on 'country' excluded) -> {out}")
    for reg in ("primary", "secondary", "highschool", "university"):
        print(f"   {reg:<11} {sum(reg in r['regimes'].split() for r in rel)}")
    print()
    for r in rows:
        print(f"  {'REL' if r['relevant'] else '---'} [{r['in_study2']}] {r['idx']:>7} age {r['age']:>4} {r['regimes']:<11} "
              f"pool331={'y' if r['in_331_pool'] else 'n'}  ({r['matched']})  {r['persona_text'][:100]}")


if __name__ == "__main__":
    main()
