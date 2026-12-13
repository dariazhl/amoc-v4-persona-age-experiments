"""Keyword screen behind the Study 2 control personas (Paper A), written 13 Dec 2026.

Documents how the 12 relevant personas and their 12 generic partners of Study 2 were found.
Runs on its own: it needs only the persona pool, not build_controls.py. It re-runs the keyword
screen used on 25 Nov 2026 and writes out the full pool the selection was made from. It does NOT
make the final choice: that step was manual (see below).

Pool:      chunks_balanced/*.csv, the persona pool the Knight run script reads (366 rows,
           331 distinct texts; the 80 Study 1 personas are the first 10 rows of each file).
Screen:    the story-keyword pattern KEYWORDS below (case-insensitive), the one used on 25 Nov.
Selection (manual, 25 Nov 2026; the result is SELECTED below, the same IDs as PAIRS in build_controls.py):
  relevant (R): 3 per educational regime, taken from the keyword hits that clearly concern the
                story's world, completed by reading the whole pool where a regime had fewer than
                three (the keyword screen misses e.g. "King Arthur", "Unicorn", "historical figures").
  generic  (G): one per relevant persona, from the same regime, same or near age, with no keyword
                hit and interests unrelated to the story, of similar length.

    python3 personas_dfs/personas_refined_age/screen_controls.py
Writes
    controls_candidate_pool.csv   every distinct persona in the pool: regime, file, row, idx, age,
                                  words, in_80, keyword_hit, keywords, selected (R/G/-), pair
Prints
    per regime: the keyword hits (marking those chosen), the relevant personas chosen by reading
    the pool, and for each chosen generic persona how many eligible candidates it was chosen from.
"""
import csv
import glob
import os
import re

H = os.path.dirname(os.path.abspath(__file__))
REGIMES = ["primary", "secondary", "highschool", "university"]
KEYWORDS = (r"knight|medieval|dragon|castle|chival|armou?r|sword|fenc|archer|fantasy|fairy ?tale|folklore|"
            r"myth|legend|princess|horse|equest|rider|blacksmith|jousting|arthurian|tolkien|dungeon|feudal|"
            r"renaissance|quest|hero|epic|firefight|battle")
KW = re.compile(KEYWORDS, re.I)


# The final, manual choice (25 Nov 2026): per regime, three (relevant_id, generic_id) pairs, using the
# persona IDs (column idx) of chunks_balanced. Identical to PAIRS in build_controls.py.
SELECTED = {"primary":    [("114691", "170391"), ("188617", "137880"), ("183033", "37956")],
            "secondary":  [("134631", "17374"),  ("69806", "90719"),   ("111683", "26653")],
            "highschool": [("40356", "22234"),   ("9781", "23635"),    ("26780", "28768")],
            "university": [("72382", "41919"),   ("29065", "29158"),   ("161077", "64610")]}


def load_pool():
    seen, pool = set(), []
    for f in sorted(glob.glob(os.path.join(H, "chunks_balanced", "*.csv"))):
        regime = os.path.basename(f).split("_")[0]
        for i, r in enumerate(csv.DictReader(open(f, newline=""))):
            text = (r.get("persona_text") or "").strip()
            if text in seen:
                continue
            seen.add(text)
            hits = sorted({m.group(0).lower() for m in KW.finditer(text)})
            pool.append({"regime": regime, "file": os.path.basename(f), "row": i, "idx": r["idx"],
                         "age": r.get("age_refined") or r.get("age"), "words": len(text.split()),
                         "in_80": i < 10, "keyword_hit": bool(hits), "keywords": " ".join(hits),
                         "selected": "-", "pair": "", "persona_text": text})
    return pool


def relevant_personas():
    """The 12 relevant personas, one dict per pair, in the order of SELECTED and in the same form as the
    relevant rows of controls_key.csv (tag, arm, pair, regime, age, persona_text). Used by
    build_controls_noedu.py and build_reworded.py, so both start from this screen."""
    pool = {(p["regime"], p["idx"]): p for p in load_pool()}
    out = []
    for reg, plist in SELECTED.items():
        for n, (rel, _gen) in enumerate(plist, 1):
            p = pool.get((reg, rel))
            if p is None:
                raise SystemExit(f"{reg} {rel} not in the pool")
            out.append({"tag": f"{reg}_R{rel}", "arm": "relevant", "pair": f"{reg}_{n}", "regime": reg,
                        "age": p["age"], "persona_text": p["persona_text"]})
    return out


def main():
    pairs, pool = SELECTED, load_pool()
    by_id = {(p["regime"], p["idx"]): p for p in pool}
    for reg, plist in pairs.items():
        for n, (rel, gen) in enumerate(plist, 1):
            for arm, pid in (("R", rel), ("G", gen)):
                p = by_id.get((reg, pid))
                if p is None:
                    raise SystemExit(f"{reg} {pid} not in the pool")
                p["selected"], p["pair"] = arm, f"{reg}_{n}"
    out = os.path.join(H, "controls_candidate_pool.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(pool[0]))
        w.writeheader()
        w.writerows(pool)

    print(f"Pool: {len(pool)} distinct personas in chunks_balanced "
          f"({sum(p['keyword_hit'] for p in pool)} keyword hits) -> {out}\n")
    for reg in REGIMES:
        rp = [p for p in pool if p["regime"] == reg]
        hits = [p for p in rp if p["keyword_hit"]]
        rel = [p for p in rp if p["selected"] == "R"]
        print(f"== {reg}: {len(rp)} personas, {len(hits)} keyword hits, {len(rel)} relevant chosen")
        for p in hits:
            mark = "R" if p["selected"] == "R" else " "
            print(f"  [{mark}] hit  {p['idx']:>7} age {p['age']:>4}  ({p['keywords']})  {p['persona_text'][:90]}")
        for p in rel:
            if not p["keyword_hit"]:
                print(f"  [R] read {p['idx']:>7} age {p['age']:>4}  (no keyword; found by reading the pool)  {p['persona_text'][:70]}")
        for p in sorted((q for q in rp if q["selected"] == "G"), key=lambda q: q["pair"]):
            partner = next(q for q in rp if q["pair"] == p["pair"] and q["selected"] == "R")
            elig = [q for q in rp if not q["keyword_hit"] and q["selected"] != "R"
                    and abs(float(q["age"]) - float(partner["age"])) <= 1]
            print(f"  [G] {p['pair']}: {p['idx']:>7} age {p['age']:>4}  chosen from {len(elig)} eligible "
                  f"(same regime, age within 1 year of {partner['age']}, no keyword hit)  {p['persona_text'][:60]}")
        print()


if __name__ == "__main__":
    main()
