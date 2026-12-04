"""
Command line runner for the Music Recommender Simulation.

    python src/main.py                         # asks what kind of song you want
    python src/main.py --list                  # ranked list for the default profile
    python src/main.py --ask "chill lofi for studying"
    python src/main.py --ask "something upbeat" --genre pop --energy 0.8 --k 3
    python src/main.py --ask "..." --offline   # no API call, deterministic answer

--ask retrieves matching songs from data/songs.csv, then asks Claude to answer
using only those songs (see src/rag.py). Every run is logged to logs/rag.log.
"""

import argparse
import sys
import textwrap
from typing import Optional

from recommender import (
    load_songs,
    recommend_songs,
    score_song,
    GENRE_POINTS,
    MOOD_POINTS,
    ENERGY_POINTS,
)

WIDTH = 72                                         # total width of the printed layout
MAX_SCORE = GENRE_POINTS + MOOD_POINTS + ENERGY_POINTS
BAR_LENGTH = 20                                    # characters in the score bar


def score_bar(score: float) -> str:
    """Draws a simple text bar showing the score as a share of the max score."""
    filled = round(score / MAX_SCORE * BAR_LENGTH)
    return "[" + "#" * filled + "-" * (BAR_LENGTH - filled) + "]"


def print_header(user_prefs: dict, song_count: int) -> None:
    print()
    print("=" * WIDTH)
    print(" MUSIC RECOMMENDATIONS".center(WIDTH))
    print("=" * WIDTH)
    print(
        f" Profile:  genre = {user_prefs['genre']}  |  "
        f"mood = {user_prefs['mood']}  |  energy = {user_prefs['energy']:.2f}"
    )
    print(f" Ranking all {song_count} songs (max score {MAX_SCORE:.2f})")
    print("=" * WIDTH)


def print_recommendation(rank: int, song: dict, score: float, reasons: list, explanation: str) -> None:
    # Line 1: rank, title, artist on the left; score on the right.
    left = f" #{rank:<3}{song['title']}  ({song['artist']})"
    right = f"{score:.2f} / {MAX_SCORE:.2f} "
    print(left + right.rjust(WIDTH - len(left)))

    # Line 2: genre/mood tags and a visual score bar.
    print(f"      {song['genre']}, {song['mood']}".ljust(WIDTH - BAR_LENGTH - 3) + score_bar(score))

    # Point-by-point reasons from score_song.
    for reason in reasons:
        print(f"      + {reason}")

    # Plain-language explanation, wrapped to fit the layout.
    wrapped = textwrap.fill(
        explanation,
        width=WIDTH,
        initial_indent="      > ",
        subsequent_indent="        ",
    )
    print(wrapped)
    print("-" * WIDTH)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Music Recommender Simulation. With no options, asks what kind of song you want."
    )
    parser.add_argument("--ask", metavar="QUESTION", help="ask one question and exit")
    parser.add_argument("--list", action="store_true", help="print every song ranked for the default profile")
    parser.add_argument("--genre", help="override the genre parsed from the question")
    parser.add_argument("--mood", help="override the mood parsed from the question")
    parser.add_argument("--energy", type=float, help="override the energy (0 to 1) parsed from the question")
    parser.add_argument("--k", type=int, default=5, help="number of songs to retrieve (1-10, default 5)")
    parser.add_argument("--offline", action="store_true", help="skip Claude and print the deterministic answer")
    parser.add_argument("--verbose", action="store_true", help="also print the log to the console")
    return parser.parse_args(argv)


def overrides_from(args: argparse.Namespace) -> dict:
    return {key: getattr(args, key) for key in ("genre", "mood", "energy") if getattr(args, key) is not None}


def describe_profile(prefs: dict) -> str:
    """One line showing each detail, or 'any' when the user didn't give it (not scored)."""
    energy = f"{prefs['energy']:.2f}" if prefs["energy"] is not None else "any"
    return f"genre = {prefs['genre'] or 'any'}  |  mood = {prefs['mood'] or 'any'}  |  energy = {energy}"


def print_answer(question: str, result) -> None:
    prefs = result.prefs
    print()
    print("=" * WIDTH)
    print(" ASK THE RECOMMENDER".center(WIDTH))
    print("=" * WIDTH)
    print(f" Question: {question}")
    print(f" Profile:  {describe_profile(prefs)}")
    avoid = "; ".join(f"{kind} {', '.join(words)}" for kind, words in result.excluded.items() if words)
    if avoid:
        print(f" Avoiding: {avoid}")
    if result.retrieved:
        print(" Retrieved: " + ", ".join(f"{r['title']} ({r['score']:.2f})" for r in result.retrieved))
    print("-" * WIDTH)
    for paragraph in result.answer.splitlines():
        print(textwrap.fill(paragraph, width=WIDTH) if paragraph.strip() else "")
    print("-" * WIDTH)
    source = "Claude" if result.source == "claude" else f"fallback ({result.reason})"
    print(f" Answered by: {source}")
    for warning in result.warnings:
        print(f" Warning: {warning}")
    print(" Log: logs/rag.log")


def run_ask(args: argparse.Namespace) -> int:
    from rag import answer_question, setup_logging

    setup_logging(verbose=args.verbose)
    try:
        result = answer_question(args.ask, prefs=overrides_from(args), k=args.k, offline=args.offline)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print_answer(args.ask, result)
    return 0


# ------------------------------------------------------------ interactive mode

ENERGY_WORDS = {"low": 0.25, "medium": 0.55, "high": 0.9}


def ask_label(kind: str, songs: list, input_fn) -> Optional[str]:
    """Asks for a genre or mood until it is one the recommender knows. Enter skips."""
    from rag import parse_question

    options = ", ".join(sorted({song[kind] for song in songs}))
    while True:
        reply = input_fn(f"  I didn't catch a {kind}. Which one? ({options})\n  Press Enter to skip: ").strip()
        if not reply:
            return None
        parsed, inferred = parse_question(reply, songs)
        if inferred[kind]:
            return parsed[kind]
        print(f"  Sorry, I don't know the {kind} \"{reply}\". Try one from the list.")


def ask_energy(input_fn) -> Optional[float]:
    """Asks for an energy level as low/medium/high or a number from 0 to 1. Enter skips."""
    while True:
        reply = input_fn("  How energetic? (low, medium, high, or 0 to 1)\n  Press Enter to skip: ").strip().lower()
        if not reply:
            return None
        if reply in ENERGY_WORDS:
            return ENERGY_WORDS[reply]
        try:
            value = float(reply)
        except ValueError:
            value = -1.0
        if 0.0 <= value <= 1.0:
            return value
        print("  Please type low, medium, high, or a number from 0 to 1.")


def run_interactive(args: argparse.Namespace, input_fn=input) -> int:
    """Asks what kind of song the user wants, follows up on anything missing, and answers."""
    from rag import answer_question, parse_question, setup_logging, validate_question

    setup_logging(verbose=args.verbose)
    songs = load_songs("data/songs.csv")
    print()
    print("=" * WIDTH)
    print(" MUSIC RECOMMENDER".center(WIDTH))
    print("=" * WIDTH)
    print(" Describe the song you want, e.g. \"chill lofi for studying\".")
    print(" Press Enter on an empty line (or Ctrl+C) to quit.")

    try:
        while True:
            question = input_fn("\nWhat kind of song do you want?\n> ").strip()
            if not question:
                break
            try:
                question = validate_question(question)
            except ValueError as exc:
                print(f"  {exc}")
                continue

            # Ask only about what the question didn't say. Anything still
            # missing is left out of the scoring, not filled with a guess.
            parsed, inferred = parse_question(question, songs)
            prefs = overrides_from(args)
            for kind in ("genre", "mood"):
                if not inferred[kind] and kind not in prefs:
                    choice = ask_label(kind, songs, input_fn)
                    if choice is not None:
                        prefs[kind] = choice
            if not inferred["energy"] and "energy" not in prefs:
                choice = ask_energy(input_fn)
                if choice is not None:
                    prefs["energy"] = choice
            skipped = [kind for kind in ("genre", "mood", "energy") if not inferred[kind] and kind not in prefs]
            if skipped:
                print("  Not scoring " + ", ".join(skipped) + " (not given), so any value counts.")

            result = answer_question(question, prefs=prefs, k=args.k, songs=songs, offline=args.offline)
            print_answer(question, result)
    except (EOFError, KeyboardInterrupt):
        print()
    print("Goodbye!")
    return 0


# ------------------------------------------------------------ ranked list mode

def run_list() -> int:
    songs = load_songs("data/songs.csv")

    # Starter example profile
    user_prefs = {"genre": "pop", "mood": "happy", "energy": 0.8}

    # Rank every song in the catalog, however many are in the CSV.
    recommendations = recommend_songs(user_prefs, songs, k=len(songs))

    print_header(user_prefs, len(songs))
    for rank, (song, score, explanation) in enumerate(recommendations, start=1):
        _, reasons = score_song(user_prefs, song)
        print_recommendation(rank, song, score, reasons, explanation)
    return 0


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.ask is not None:
        sys.exit(run_ask(args))
    if args.list:
        sys.exit(run_list())
    sys.exit(run_interactive(args))


if __name__ == "__main__":
    main()
