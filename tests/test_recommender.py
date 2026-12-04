import pytest

from src.recommender import Song, UserProfile, Recommender, score_song, recommend_songs, explain_song, max_score

def make_small_recommender() -> Recommender:
    songs = [
        Song(
            id=1,
            title="Test Pop Track",
            artist="Test Artist",
            genre="pop",
            mood="happy",
            energy=0.8,
            tempo_bpm=120,
            valence=0.9,
            danceability=0.8,
            acousticness=0.2,
        ),
        Song(
            id=2,
            title="Chill Lofi Loop",
            artist="Test Artist",
            genre="lofi",
            mood="chill",
            energy=0.4,
            tempo_bpm=80,
            valence=0.6,
            danceability=0.5,
            acousticness=0.9,
        ),
    ]
    return Recommender(songs)


def test_recommend_returns_songs_sorted_by_score():
    user = UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        target_energy=0.8,
        likes_acoustic=False,
    )
    rec = make_small_recommender()
    results = rec.recommend(user, k=2)

    assert len(results) == 2
    # Starter expectation: the pop, happy, high energy song should score higher
    assert results[0].genre == "pop"
    assert results[0].mood == "happy"


def test_recommend_ranks_by_score_not_list_order():
    # Put the lofi song first so returning songs in list order would fail.
    rec = make_small_recommender()
    rec.songs.reverse()
    user = UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        target_energy=0.8,
        likes_acoustic=False,
    )
    results = rec.recommend(user, k=2)

    assert results[0].title == "Test Pop Track"
    assert results[1].title == "Chill Lofi Loop"


def test_recommend_prefers_closer_energy_not_higher():
    # Neither song matches (or is similar to) metal/aggressive, so only energy decides.
    # The pop song (0.8) has higher energy, but the lofi song (0.4) is closer.
    rec = make_small_recommender()
    user = UserProfile(
        favorite_genre="metal",
        favorite_mood="aggressive",
        target_energy=0.4,
        likes_acoustic=True,
    )
    results = rec.recommend(user, k=1)

    assert results[0].title == "Chill Lofi Loop"


def test_mood_and_energy_beat_genre_only_match():
    # A pop fan who wants calm music should get the chill song, not the
    # high-energy pop song that only matches on genre.
    rec = make_small_recommender()
    user = UserProfile(
        favorite_genre="pop",
        favorite_mood="chill",
        target_energy=0.4,
        likes_acoustic=False,
    )
    results = rec.recommend(user, k=1)

    assert results[0].title == "Chill Lofi Loop"


def test_labels_ignore_case_spaces_and_hyphens():
    song = {"genre": "hip-hop", "mood": "happy", "energy": 0.8}
    clean, _ = score_song({"genre": "hip-hop", "mood": "happy", "energy": 0.8}, song)
    messy, _ = score_song({"genre": " HipHop ", "mood": "Happy ", "energy": 0.8}, song)

    assert messy == pytest.approx(clean)


def test_similar_genre_and_mood_get_partial_credit():
    song = {"genre": "indie pop", "mood": "playful", "energy": 0.8}
    exact, _ = score_song({"genre": "indie pop", "mood": "playful", "energy": 0.8}, song)
    similar, _ = score_song({"genre": "pop", "mood": "happy", "energy": 0.8}, song)
    unrelated, _ = score_song({"genre": "metal", "mood": "sad", "energy": 0.8}, song)

    assert exact > similar > unrelated


@pytest.mark.parametrize(
    "prefs",
    [
        {"genre": "pop", "mood": "happy", "energy": 5},       # out of range
        {"genre": "pop", "mood": "happy", "energy": -0.1},    # out of range
        {"genre": "pop", "mood": "happy", "energy": "loud"},  # not a number
        {"genre": "pop", "mood": "happy"},                    # missing energy
        {"genre": "  ", "mood": "happy", "energy": 0.5},      # blank genre
    ],
)
def test_invalid_profiles_raise_value_error(prefs):
    with pytest.raises(ValueError):
        recommend_songs(prefs, [], k=1)


@pytest.mark.parametrize("k", [0, -1, 2.5])
def test_invalid_k_raises_value_error(k):
    with pytest.raises(ValueError):
        recommend_songs({"genre": "pop", "mood": "happy", "energy": 0.5}, [], k=k)


def test_explain_recommendation_returns_non_empty_string():
    user = UserProfile(
        favorite_genre="pop",
        favorite_mood="happy",
        target_energy=0.8,
        likes_acoustic=False,
    )
    rec = make_small_recommender()
    song = rec.songs[0]

    explanation = rec.explain_recommendation(user, song)
    assert isinstance(explanation, str)
    assert explanation.strip() != ""


# --- details the user didn't give (None) are not scored ---------------------

def test_missing_details_earn_no_points():
    song = {"genre": "pop", "mood": "happy", "energy": 0.8}
    score, reasons = score_song({"genre": None, "mood": "happy", "energy": None}, song)
    assert score == 1.0
    assert reasons == ["mood match: happy (+1.00)"]


def test_none_genre_does_not_favor_any_genre():
    songs = [
        {"id": 1, "title": "Pop", "artist": "a", "genre": "pop", "mood": "happy", "energy": 0.8},
        {"id": 2, "title": "Blues", "artist": "b", "genre": "blues", "mood": "sad", "energy": 0.4},
    ]
    top = recommend_songs({"genre": None, "mood": "sad", "energy": None}, songs, k=1)
    assert top[0][0]["title"] == "Blues"


def test_explanation_skips_missing_details():
    song = {"genre": "blues", "mood": "melancholic", "energy": 0.38}
    text = explain_song({"genre": None, "mood": "sad", "energy": None}, song)
    assert text == "Its melancholic mood is close to the sad mood you asked for."
    assert "genre" not in text and "energy" not in text


def test_max_score_counts_only_given_details():
    assert max_score({"genre": "pop", "mood": "happy", "energy": 0.5}) == 4.5
    assert max_score({"genre": None, "mood": "sad", "energy": None}) == 1.0


# --- breaking ties --------------------------------------------------------------

def _tied_songs():
    # All three are "similar" to sad (0.5 points each), in this CSV order.
    return [
        {"id": 1, "title": "Moody", "artist": "a", "genre": "synthwave", "mood": "moody", "energy": 0.7, "valence": 0.5, "acousticness": 0.2},
        {"id": 2, "title": "Nostalgic", "artist": "b", "genre": "country", "mood": "nostalgic", "energy": 0.5, "valence": 0.6, "acousticness": 0.7},
        {"id": 3, "title": "Melancholic", "artist": "c", "genre": "blues", "mood": "melancholic", "energy": 0.4, "valence": 0.2, "acousticness": 0.7},
    ]


def test_sad_ties_put_least_positive_song_first():
    ranked = recommend_songs({"genre": None, "mood": "sad", "energy": None}, _tied_songs(), k=3)
    assert [s["title"] for s, _, _ in ranked] == ["Melancholic", "Moody", "Nostalgic"]
    assert len({score for _, score, _ in ranked}) == 1  # scores are unchanged, only the order


def test_happy_ties_put_most_positive_song_first():
    songs = [dict(s, mood="playful") for s in _tied_songs()]
    ranked = recommend_songs({"genre": None, "mood": "happy", "energy": None}, songs, k=3)
    assert [s["title"] for s, _, _ in ranked] == ["Nostalgic", "Moody", "Melancholic"]


def test_tie_break_never_beats_a_higher_score():
    songs = _tied_songs()
    songs[0]["mood"] = "sad"  # exact match now scores 1.0, despite its higher valence
    ranked = recommend_songs({"genre": None, "mood": "sad", "energy": None}, songs, k=1)
    assert ranked[0][0]["title"] == "Moody"


def test_ties_without_a_mood_keep_catalog_order():
    songs = [dict(s, genre="lofi") for s in _tied_songs()]
    ranked = recommend_songs({"genre": "lofi", "mood": None, "energy": None}, songs, k=3)
    assert [s["title"] for s, _, _ in ranked] == ["Moody", "Nostalgic", "Melancholic"]


def test_tie_break_handles_songs_without_audio_features():
    songs = [{"id": 1, "title": "Bare", "artist": "a", "genre": "pop", "mood": "happy", "energy": 0.5}]
    assert recommend_songs({"genre": None, "mood": "happy", "energy": None}, songs, k=1)[0][0]["title"] == "Bare"
