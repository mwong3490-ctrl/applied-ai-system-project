"""
Accuracy evaluation for the question -> profile -> retrieval pipeline.

    python eval/run_eval.py

Each case lists what the question actually states (genre, mood, energy band,
or None when it doesn't say) and the songs a person would accept, labelled by
hand from data/songs.csv. Runs offline: Claude's wording is not evaluated here.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag import MIN_SCORE, excluded_by, find_exclusions, parse_question  # noqa: E402
from src.recommender import load_songs, normalize_label, recommend_songs  # noqa: E402

BANDS = {"low": (0.0, 0.45), "mid": (0.4, 0.7), "high": (0.65, 1.0)}
BAND_VALUE = {"low": 0.3, "mid": 0.55, "high": 0.85}

# (category, question, genre, mood, energy band, acceptable songs)
CASES = [
    ("direct", "happy pop song", "pop", "happy", None, {"Sunrise City", "Rooftop Lights"}),
    ("direct", "chill lofi for studying", "lofi", "chill", "low", {"Library Rain", "Midnight Coding", "Focus Flow"}),
    ("direct", "intense rock for the gym", "rock", "intense", "high", {"Storm Runner"}),
    ("direct", "aggressive metal", "metal", "aggressive", None, {"Iron Tide"}),
    ("direct", "peaceful classical music", "classical", "peaceful", None, {"Glass Cathedral"}),
    ("direct", "romantic r&b", "r&b", "romantic", None, {"Velvet Hours"}),
    ("direct", "nostalgic country songs", "country", "nostalgic", None, {"Porch Light Letters"}),
    ("direct", "euphoric edm for a party", "edm", "euphoric", "high", {"Neon Euphoria"}),
    ("direct", "confident hip hop", "hip-hop", "confident", None, {"Concrete Crown"}),
    ("direct", "carefree reggae for the beach", "reggae", "carefree", None, {"Island Hours"}),
    ("direct", "moody synthwave for a night drive", "synthwave", "moody", None, {"Night Drive Loop"}),
    ("direct", "melancholic blues", "blues", "melancholic", None, {"Rainwater Blues"}),
    ("direct", "hopeful folk", "folk", "hopeful", None, {"Barn Dance Revival"}),
    ("direct", "playful latin dance music", "latin", "playful", None, {"Fiesta de Luna"}),
    ("direct", "indie pop", "indie pop", None, None, {"Rooftop Lights"}),
    ("paraphrase", "relaxing jazz for a coffee shop", "jazz", "relaxed", "low", {"Coffee Shop Stories"}),
    ("paraphrase", "ambient music to fall asleep to", "ambient", None, "low", {"Spacewalk Thoughts", "Glass Cathedral"}),
    ("paraphrase", "something sad", None, "sad", None, {"Rainwater Blues", "Porch Light Letters"}),
    ("paraphrase", "angry music to work out to", None, "angry", "high", {"Iron Tide", "Storm Runner", "Gym Hero"}),
    ("paraphrase", "calm background music while I read", None, "calm", "low",
     {"Spacewalk Thoughts", "Library Rain", "Coffee Shop Stories", "Glass Cathedral", "Midnight Coding"}),
    ("paraphrase", "upbeat songs to dance to", None, "upbeat", "high",
     {"Sunrise City", "Rooftop Lights", "Fiesta de Luna", "Neon Euphoria", "Barn Dance Revival"}),
    ("paraphrase", "lo-fi beats to focus", "lofi", "focused", None, {"Focus Flow", "Library Rain", "Midnight Coding"}),
    ("paraphrase", "electronic music with lots of energy", "electronic", None, "high", {"Neon Euphoria", "Night Drive Loop"}),
    ("paraphrase", "rap", "rap", None, None, {"Concrete Crown"}),
    ("paraphrase", "classical piano to relax", "classical", None, "low", {"Glass Cathedral"}),
    ("paraphrase", "something romantic for a date night", None, "romantic", None, {"Velvet Hours"}),
    ("paraphrase", "high energy pop", "pop", None, "high", {"Gym Hero", "Sunrise City"}),
    ("paraphrase", "I want something to run to", None, None, "high",
     {"Gym Hero", "Storm Runner", "Neon Euphoria", "Iron Tide", "Barn Dance Revival", "Sunrise City"}),
    ("vague", "music for a rainy day", None, None, None,
     {"Rainwater Blues", "Library Rain", "Coffee Shop Stories", "Spacewalk Thoughts"}),
    ("vague", "a song for a road trip", None, None, None,
     {"Night Drive Loop", "Sunrise City", "Island Hours", "Barn Dance Revival"}),
    ("tricky", "anything but pop, something chill", None, "chill", None,
     {"Library Rain", "Midnight Coding", "Spacewalk Thoughts"}),
    ("tricky", "HAPPY POP!!!", "pop", "happy", None, {"Sunrise City", "Rooftop Lights"}),
    ("tricky", "polka music", None, None, None, set()),  # not in the catalog: nothing is correct
    ("negation", "not sad, something happy", None, "happy", None, {"Sunrise City", "Rooftop Lights"}),
    ("negation", "no pop, I want something happy", None, "happy", None,
     {"Fiesta de Luna", "Island Hours", "Barn Dance Revival", "Neon Euphoria"}),
    ("negation", "chill music but not lofi", None, "chill", None, {"Spacewalk Thoughts"}),
    ("negation", "rock, nothing aggressive", "rock", None, None, {"Storm Runner"}),
]


def field_ok(kind, expected, parsed, inferred):
    if expected is None:
        return not inferred[kind]  # should not invent a value the question didn't state
    if not inferred[kind]:
        return False
    if kind == "energy":
        low, high = BANDS[expected]
        return low <= parsed["energy"] <= high
    return normalize_label(parsed[kind]) == normalize_label(expected)


def oracle_prefs(genre, mood, band):
    return {"genre": genre, "mood": mood, "energy": BAND_VALUE[band] if band else None}


def main():
    songs = load_songs(str(ROOT / "data" / "songs.csv"))
    stats = {"stated": [0, 0], "unstated": [0, 0], "cases_parsed": 0,
             "top1": 0, "hit3": 0, "oracle_top1": 0, "oracle_hit3": 0, "scored": 0}
    by_cat = {}
    rows = []

    for cat, q, genre, mood, band, ok_songs in CASES:
        parsed, inferred = parse_question(q, songs)
        checks = {}
        for kind, exp in (("genre", genre), ("mood", mood), ("energy", band)):
            good = field_ok(kind, exp, parsed, inferred)
            bucket = "stated" if exp is not None else "unstated"
            stats[bucket][0] += good
            stats[bucket][1] += 1
            checks[kind] = good
        all_fields = all(checks.values())
        stats["cases_parsed"] += all_fields

        # A question with no usable details gets a clarifying question, not songs.
        exclusions = find_exclusions(q, songs)
        candidates = [s for s in songs if not excluded_by(s, exclusions, songs)]

        def ranked(prefs):
            if all(v is None for v in prefs.values()):
                return ["(asks to clarify)"]
            hits = [s["title"] for s, sc, _ in recommend_songs(prefs, candidates, k=5) if sc >= MIN_SCORE]
            return hits or ["(no matches)"]

        top = ranked(parsed)
        oracle = ranked(oracle_prefs(genre, mood, band))
        if ok_songs:
            stats["scored"] += 1
            t1, h3 = top[0] in ok_songs, bool(ok_songs & set(top[:3]))
            stats["top1"] += t1
            stats["hit3"] += h3
            stats["oracle_top1"] += oracle[0] in ok_songs
            stats["oracle_hit3"] += bool(ok_songs & set(oracle[:3]))
            c = by_cat.setdefault(cat, [0, 0])
            c[0] += t1
            c[1] += 1
            verdict = "OK" if t1 else ("top3" if h3 else "MISS")
        else:
            verdict = "OK (clarifies)" if top[0] == "(asks to clarify)" else "MISS (no warning)"

        missed = [k for k, v in checks.items() if not v]
        energy = f"{parsed['energy']:.2f}" if parsed["energy"] is not None else "any"
        profile = f"{parsed['genre'] or 'any'}/{parsed['mood'] or 'any'}/{energy}"
        rows.append((cat, q, profile, ",".join(missed) or "-", top[0], verdict))

    w = max(len(r[1]) for r in rows)
    print(f"\n{'category':<11}{'question':<{w + 2}}{'parsed profile':<28}{'parse errors':<20}{'top pick':<22}result")
    for cat, q, profile, missed, top1, verdict in rows:
        print(f"{cat:<11}{q:<{w + 2}}{profile:<28}{missed:<20}{top1:<22}{verdict}")

    n = len(CASES)
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.0f}%)"
    print("\nPARSING (question -> profile)")
    print(f"  stated fields read correctly:      {pct(*stats['stated'])}")
    print(f"  unstated fields left unscored:     {pct(*stats['unstated'])}")
    print(f"  questions with every field right:  {pct(stats['cases_parsed'], n)}")
    print("\nRETRIEVAL (cases with a correct answer in the catalog)")
    print(f"  top pick acceptable (top-1):       {pct(stats['top1'], stats['scored'])}")
    print(f"  acceptable song in top 3:          {pct(stats['hit3'], stats['scored'])}")
    print(f"  top-1 with a perfect profile:      {pct(stats['oracle_top1'], stats['scored'])}")
    print(f"  top 3 with a perfect profile:      {pct(stats['oracle_hit3'], stats['scored'])}")
    print("\nTOP-1 BY CATEGORY")
    for cat, (a, b) in by_cat.items():
        print(f"  {cat:<11} {pct(a, b)}")


if __name__ == "__main__":
    main()
