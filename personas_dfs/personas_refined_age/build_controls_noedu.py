"""Control set 2: relevant vs NON-EDUCATIONAL generic vs placebo.

Same 12 matched pairs and the same 12 knight-relevant personas (R) as
build_controls.py, but the generic arm (G) is a persona that is not about
school at all: same age as its relevant partner, interests unrelated to the
knight story (wording 1 of NONEDU in build_reworded.py). The placebo (P) is
that generic text with its words in random order (fixed seed), as before.

Decision (28 Nov 2026): the generic personas should be non-educational. The
first control set (controls_key.csv, chunks_controls/) is left untouched, so
both sets can be reported.

    python personas_dfs/personas_refined_age/build_controls_noedu.py
        -> chunks_controls_noedu/<regime>_controls.csv, controls_noedu_key.csv

Tags: relevant <regime>_R<pool id> (as before), generic <regime>_N<pair no.>,
placebo <regime>_PN<pair no.>.
"""
import csv
import os
import random

from build_reworded import NONEDU, school_in, stems_in

H = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(H, "chunks_controls_noedu")
OUT_KEY = os.path.join(H, "controls_noedu_key.csv")


def main():
    old = list(csv.DictReader(open(os.path.join(H, "controls_key.csv"))))
    rng = random.Random(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    key, by_regime = [], {}
    for r in old:
        if r["arm"] != "relevant":
            continue
        reg, pair, age = r["regime"], r["pair"], int(float(r["age"]))
        n = pair.rsplit("_", 1)[1]
        gen = NONEDU[pair][0]
        assert not stems_in(gen) and not school_in(gen), f"{pair}: generic not clean"
        w = gen.rstrip(".").split()
        orig = w[:]
        while w == orig:
            rng.shuffle(w)
        plac = " ".join(w)
        for arm, idx, text in (("relevant", r["tag"].split("_", 1)[1], r["persona_text"]),
                               ("generic", f"N{n}", gen), ("placebo", f"PN{n}", plac)):
            by_regime.setdefault(reg, []).append({"idx": idx, "persona_text": text, "age_refined": age})
            key.append({"tag": f"{reg}_{idx}", "arm": arm, "pair": pair, "regime": reg, "age": age,
                        "words": len(text.split()), "persona_text": text})
    for reg, rows in by_regime.items():
        with open(os.path.join(OUT_DIR, f"{reg}_controls.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, ["idx", "persona_text", "age_refined"])
            w.writeheader()
            w.writerows(rows)
    with open(OUT_KEY, "w", newline="") as f:
        w = csv.DictWriter(f, list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(f"{len(key)} personas ({len(key) // 3} pairs) in {len(by_regime)} files -> {OUT_DIR}")
    print(f"key -> {OUT_KEY}")


if __name__ == "__main__":
    main()
