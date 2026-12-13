"""Study 2 (Paper A): placebo personas, and the persona files the cluster jobs read.

Placebo persona: the generic persona's words in random order (final full stop removed), shuffled with a
fixed seed (random.Random(0)), pairs in the order of generics_key.csv; the shuffle is repeated until
the order differs from the original. It keeps the generic persona's words and removes their meaning.

Run select_generics.py first.

    python3 personas_dfs/personas_refined_age/make_placebos.py
Reads  personas_dfs/personas_refined_age/generics_key.csv
Writes personas_dfs/personas_refined_age/chunks_controls_pool/<regime>_controls.csv  (idx, persona_text, age_refined;
                                                                        the files CHUNKS_DIR points to)
       personas_dfs/personas_refined_age/controls_pool_key.csv   (tag, arm, pair, regime, age, words, persona_text;
                                                       same columns as controls_noedu_key.csv)
Persona tags: <regime>_R<idx> (relevant), <regime>_G<idx> (generic), <regime>_P<idx> (placebo).
"""
import csv
import os
import random

import screen_control_no_regime as S

KEY_IN = os.path.join(S.ROOT, "generics_key.csv")
OUT_DIR = os.path.join(S.ROOT, "chunks_controls_pool")
KEY_OUT = os.path.join(S.ROOT, "controls_pool_key.csv")
SEED = 0


def shuffle(text, rng):
    words = text.rstrip(".").split()
    out = words[:]
    while out == words:
        rng.shuffle(out)
    return " ".join(out)


def main():
    if not os.path.exists(KEY_IN):
        raise SystemExit("run select_generics.py first")
    pairs = list(csv.DictReader(open(KEY_IN, newline="")))
    rng, key, files = random.Random(SEED), [], {}
    for p in pairs:
        reg, age, g = p["regime"], int(p["age"]), p["generic_idx"]
        placebo = shuffle(p["generic_text"], rng)
        for arm, idx, text in (("relevant", f"R{p['relevant_idx']}", p["relevant_text"]),
                               ("generic", f"G{g}", p["generic_text"]),
                               ("placebo", f"P{g}", placebo)):
            files.setdefault(reg, []).append({"idx": idx, "persona_text": text, "age_refined": age})
            key.append({"tag": f"{reg}_{idx}", "arm": arm, "pair": p["pair"], "regime": reg, "age": age,
                        "words": len(text.split()), "persona_text": text})
        print(f"{p['pair']:<13} G: {p['generic_text']}\n{'':13} P: {placebo}")

    os.makedirs(OUT_DIR, exist_ok=True)
    for reg, rows in files.items():
        with open(os.path.join(OUT_DIR, f"{reg}_controls.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, ["idx", "persona_text", "age_refined"])
            w.writeheader()
            w.writerows(rows)
    with open(KEY_OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(f"\n{len(key)} personas ({len(pairs)} relevant, {len(pairs)} generic, {len(pairs)} placebo) "
          f"in {len(files)} files -> {OUT_DIR}\nkey -> {KEY_OUT}")


if __name__ == "__main__":
    main()
