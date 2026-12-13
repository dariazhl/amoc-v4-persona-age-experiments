"""Study 2 (Paper A): relevant personas and their generic partners, both from the 331-persona pool.

Pool: the 331 distinct personas of the Study 1 persona files (chunks_balanced/, chunks_p80/), as read
by screen_control_no_regime.py.

Relevant persona: a persona that matches the word list of screen_control_no_regime.py (the nouns of
the Knight story and words for the story's world), other than personas whose only match is "country".

Generic persona, one per relevant persona, chosen by these rules:
  1. same regime and same age as the relevant persona;
  2. no match on the word list and no story stem (build_reworded.STEMS);
  3. among those candidates, the one closest in word count to the relevant persona;
     ties are broken at random with a fixed seed (random.Random(0));
  4. without replacement: a persona is used as a generic at most once. Relevant personas are
     processed in a fixed order (regime, then fewest candidates first, then idx), so that the
     most constrained ones choose first.

    python3 personas_dfs/personas_refined_age/select_generics.py
Writes personas_dfs/personas_refined_age/generics_key.csv: one row per pair, with both personas, their word
counts, the number of candidates, and the word-count difference. make_placebos.py reads it.
"""
import csv
import os
import random

import screen_control_no_regime as S
from build_reworded import stems_in

REGIMES = ["primary", "secondary", "highschool", "university"]
OUT = os.path.join(S.ROOT, "generics_key.csv")
SEED = 0


def pool():
    """The 331 distinct personas: text -> idx, regime, age, words."""
    out = {}
    for f in S.persona_files():
        for r in csv.DictReader(open(f, newline="")):
            text = (r.get("persona_text") or "").strip()
            if text and text not in out:
                out[text] = {"idx": r.get("idx", ""), "regime": S.regime_of(f),
                             "age": int(float(r.get("age_refined") or r.get("age"))),
                             "words": len(text.split())}
    return out


def main():
    _, pat = S.story_keywords(False)
    P = pool()

    def hits(t):
        return {m.group(0).lower() for m in pat.finditer(t)}

    relevant = [t for t in P if hits(t) - S.NATION_ONLY]
    clean = [t for t in P if not hits(t) and not stems_in(t)]
    cands = {t: sorted((c for c in clean if P[c]["regime"] == P[t]["regime"] and P[c]["age"] == P[t]["age"]),
                       key=lambda c: P[c]["idx"]) for t in relevant}
    order = sorted(relevant, key=lambda t: (REGIMES.index(P[t]["regime"]), len(cands[t]), P[t]["idx"]))

    rng, used, rows = random.Random(SEED), set(), []
    for t in order:
        free = [c for c in cands[t] if c not in used]
        if not free:
            raise SystemExit(f"no generic candidate left for {P[t]['idx']}")
        rng.shuffle(free)
        g = min(free, key=lambda c: abs(P[c]["words"] - P[t]["words"]))   # first closest after the shuffle
        used.add(g)
        rows.append({"regime": P[t]["regime"], "age": P[t]["age"],
                     "relevant_idx": P[t]["idx"], "relevant_words": P[t]["words"], "matched": " ".join(sorted(hits(t))),
                     "generic_idx": P[g]["idx"], "generic_words": P[g]["words"],
                     "candidates": len(cands[t]), "word_diff": P[g]["words"] - P[t]["words"],
                     "relevant_text": t, "generic_text": g})
    rows.sort(key=lambda r: (REGIMES.index(r["regime"]), r["relevant_idx"]))
    for n, r in enumerate(rows, 1):
        r["pair"] = f"{r['regime']}_{n}"
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["pair"] + [k for k in rows[0] if k != "pair"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(P)} personas in the pool, {len(relevant)} relevant, {len(clean)} without any match or story stem")
    for r in rows:
        print(f"\n{r['pair']:<13} {r['regime']}, age {r['age']}, {r['candidates']} candidates, word difference {r['word_diff']:+d}")
        print(f"  R {r['relevant_idx']:>7} ({r['relevant_words']:2} words, {r['matched']}): {r['relevant_text']}")
        print(f"  G {r['generic_idx']:>7} ({r['generic_words']:2} words): {r['generic_text']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
