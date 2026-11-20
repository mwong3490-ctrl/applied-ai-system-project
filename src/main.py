"""
Command line runner for the Music Recommender Simulation.

This file helps you quickly run and test your recommender.

You will implement the functions in recommender.py:
- load_songs
- score_song
- recommend_songs
"""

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


def main() -> None:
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
