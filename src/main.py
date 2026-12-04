"""
Command line runner for the Music Recommender Simulation.

    python src/main.py                         # ranked list for the default profile
    python src/main.py --ask "chill lofi for studying"
    python src/main.py --ask "something upbeat" --genre pop --energy 0.8 --k 3
    python src/main.py --ask "..." --offline   # no API call, deterministic answer

--ask retrieves matching songs from data/songs.csv, then asks Claude to answer
using only those songs (see src/rag.py). Every run is logged to logs/rag.log.
"""

import argparse
import sys
import textwrap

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
    parser = argparse.ArgumentParser(description="Music Recommender Simulation")
    parser.add_argument("--ask", metavar="QUESTION", help="ask a question answered from retrieved songs")
    parser.add_argument("--genre", help="override the genre parsed from the question")
    parser.add_argument("--mood", help="override the mood parsed from the question")
    parser.add_argument("--energy", type=float, help="override the energy (0 to 1) parsed from the question")
    parser.add_argument("--k", type=int, default=5, help="number of songs to retrieve (1-10, default 5)")
    parser.add_argument("--offline", action="store_true", help="skip Claude and print the deterministic answer")
    parser.add_argument("--verbose", action="store_true", help="also print the log to the console")
    return parser.parse_args(argv)


def run_ask(args: argparse.Namespace) -> int:
    from rag import answer_question, setup_logging

    setup_logging(verbose=args.verbose)
    overrides = {key: getattr(args, key) for key in ("genre", "mood", "energy") if getattr(args, key) is not None}
    try:
        result = answer_question(args.ask, prefs=overrides, k=args.k, offline=args.offline)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    prefs = result.prefs
    print()
    print("=" * WIDTH)
    print(" ASK THE RECOMMENDER".center(WIDTH))
    print("=" * WIDTH)
    print(f" Question: {args.ask}")
    print(f" Profile:  genre = {prefs['genre']}  |  mood = {prefs['mood']}  |  energy = {prefs['energy']:.2f}")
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
    return 0


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.ask is not None:
        sys.exit(run_ask(args))

    songs = load_songs("data/songs.csv")

    # Starter example profile
    user_prefs = {"genre": "pop", "mood": "happy", "energy": 0.8}

    # Rank every song in the catalog, however many are in the CSV.
    recommendations = recommend_songs(user_prefs, songs, k=len(songs))

    print_header(user_prefs, len(songs))
    for rank, (song, score, explanation) in enumerate(recommendations, start=1):
        _, reasons = score_song(user_prefs, song)
        print_recommendation(rank, song, score, reasons, explanation)


if __name__ == "__main__":
    main()
