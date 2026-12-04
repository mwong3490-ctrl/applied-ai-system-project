"""Tests for src/rag.py. Claude is replaced by a fake client, so no API key or network is needed."""

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from src.recommender import load_songs
from src.rag import (
    answer_question,
    find_ungrounded_titles,
    parse_question,
    validate_question,
)

SONGS = load_songs("data/songs.csv")


class FakeClient:
    """Mimics client.beta.messages.create and records each call."""

    def __init__(self, text="", stop_reason="end_turn", error=None):
        self.calls = []
        self._text, self._stop, self._error = text, stop_reason, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self._text)] if self._text else [],
            stop_reason=self._stop,
            model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=100, output_tokens=50),
        )


# ---------------------------------------------------------------- parsing

def test_parse_question_finds_genre_mood_and_energy():
    prefs, inferred = parse_question("some chill lofi for studying", SONGS)
    assert prefs == {"genre": "lofi", "mood": "chill", "energy": 0.25}
    assert all(inferred.values())


def test_parse_question_prefers_two_word_genres():
    prefs, _ = parse_question("I love indie pop and hip-hop", SONGS)
    assert prefs["genre"] == "indie pop"


def test_parse_question_reads_explicit_energy():
    prefs, _ = parse_question("rock with energy 0.7", SONGS)
    assert prefs["genre"] == "rock"
    assert prefs["energy"] == 0.7


def test_parse_question_leaves_unstated_details_empty():
    prefs, inferred = parse_question("surprise me", SONGS)
    assert not any(inferred.values())
    assert prefs == {"genre": None, "mood": None, "energy": None}


def test_unstated_genre_does_not_favor_pop():
    # Before: genre defaulted to pop, so happy pop Sunrise City beat the blues song.
    result = answer_question("something sad", songs=SONGS, offline=True)
    assert result.prefs["genre"] is None
    # The three sad-family songs tie; the least positive-sounding one wins the tie.
    assert [r["title"] for r in result.retrieved[:3]] == ["Rainwater Blues", "Night Drive Loop", "Porch Light Letters"]
    assert "Sunrise City" not in [r["title"] for r in result.retrieved[:3]]
    assert "/1.00" in result.answer  # scored out of mood points only


def test_question_with_no_details_asks_to_clarify():
    client = FakeClient(text="should not be called")
    result = answer_question("music for a rainy day", songs=SONGS, client=client)
    assert result.retrieved == []
    assert "couldn't tell" in result.answer
    assert client.calls == []


def test_parse_question_is_deterministic():
    q = "upbeat pop for a workout"
    assert parse_question(q, SONGS) == parse_question(q, SONGS)


# ------------------------------------------------------------- guardrails

@pytest.mark.parametrize("bad", ["", "   ", "x" * 501, None])
def test_invalid_questions_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_question(bad)


def test_control_characters_are_stripped():
    assert validate_question("pop\x00 music\x07") == "pop  music"


def test_k_above_limit_is_rejected():
    with pytest.raises(ValueError):
        answer_question("pop", k=50, songs=SONGS, offline=True)


def test_find_ungrounded_titles():
    retrieved = [{"title": "Sunrise City"}]
    assert find_ungrounded_titles("Try Sunrise City!", retrieved, SONGS) == []
    assert find_ungrounded_titles("Try Storm Runner.", retrieved, SONGS) == ["Storm Runner"]


# ----------------------------------------------------- retrieval + answer

def test_retrieval_uses_parsed_profile():
    result = answer_question("happy pop with energy 0.8", songs=SONGS, offline=True)
    assert result.retrieved[0]["title"] == "Sunrise City"
    assert len(result.retrieved) == 5


def test_explicit_prefs_override_parsed_ones():
    result = answer_question("happy pop", prefs={"genre": "metal"}, songs=SONGS, offline=True)
    assert result.prefs["genre"] == "metal"


def test_offline_mode_never_calls_claude():
    result = answer_question("chill lofi", songs=SONGS, offline=True)
    assert result.source == "fallback"
    assert result.reason == "offline mode"
    assert result.retrieved[0]["title"] in result.answer


def test_missing_api_key_falls_back(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    result = answer_question("chill lofi", songs=SONGS)
    assert result.source == "fallback"
    assert "ANTHROPIC_API_KEY" in result.reason


def test_grounded_claude_answer_is_returned():
    client = FakeClient(text="Try Sunrise City by Neon Echo. It's bright and upbeat.")
    result = answer_question("happy pop with energy 0.8", songs=SONGS, client=client)
    assert result.source == "claude"
    assert "Sunrise City" in result.answer
    # The prompt sent to Claude contains the retrieved songs and the question.
    prompt = client.calls[0]["messages"][0]["content"]
    assert "<retrieved_songs>" in prompt and "Sunrise City" in prompt
    assert "<question>\nhappy pop with energy 0.8\n</question>" in prompt


def test_answer_naming_unretrieved_song_is_blocked():
    # Iron Tide (metal) is in the catalog but not in the top 2 for happy pop.
    client = FakeClient(text="You should play Iron Tide.")
    result = answer_question("happy pop", k=2, songs=SONGS, client=client)
    assert result.source == "fallback"
    assert "not retrieved" in result.reason
    assert "Iron Tide" not in result.answer


def test_refusal_falls_back():
    client = FakeClient(text="", stop_reason="refusal")
    result = answer_question("happy pop", songs=SONGS, client=client)
    assert result.source == "fallback"
    assert result.reason == "model declined the request"


def test_api_error_falls_back():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(error=anthropic.APIConnectionError(request=request))
    result = answer_question("happy pop", songs=SONGS, client=client)
    assert result.source == "fallback"
    assert "APIConnectionError" in result.reason


def test_truncated_answer_is_flagged():
    client = FakeClient(text="Sunrise City is a great", stop_reason="max_tokens")
    result = answer_question("happy pop", songs=SONGS, client=client)
    assert result.source == "claude"
    assert result.warnings


def test_zero_score_songs_are_dropped():
    # Only Velvet Hours is romantic; the other songs earn no points at all.
    result = answer_question("something romantic", songs=SONGS, offline=True)
    assert [r["title"] for r in result.retrieved] == ["Velvet Hours"]
    assert "Sunrise City" not in result.answer


def test_no_matching_songs_skips_claude():
    client = FakeClient(text="should not be called")
    result = answer_question("music please", prefs={"genre": "polka"}, songs=SONGS, client=client)
    assert result.retrieved == []
    assert result.reason == "no songs matched any detail of the request"
    assert "No songs in the catalog match" in result.answer
    assert client.calls == []


def test_energy_keeps_full_list():
    # Every song earns some energy points, so a full profile still returns k songs.
    result = answer_question("happy pop with energy 0.8", songs=SONGS, offline=True)
    assert len(result.retrieved) == 5


# --- mood synonyms ---------------------------------------------------------------

@pytest.mark.parametrize("question, mood", [
    ("relaxing jazz for a coffee shop", "relaxed"),
    ("lo-fi beats to focus", "focused"),
    ("something laid back", "relaxed"),
    ("songs for when I'm depressed", "sad"),
    ("feeling blue tonight", "sad"),
    ("an uplifting folk song", "hopeful"),
    ("cheerful music", "happy"),
    ("dark synthwave", "moody"),
    ("motivational hip hop", "confident"),
    ("something fun", "playful"),
    ("soothing classical", "peaceful"),
    ("feel good songs", "happy"),
    ("Melancholy Blues", "melancholic"),
])
def test_everyday_mood_words_are_recognized(question, mood):
    prefs, inferred = parse_question(question, SONGS)
    assert inferred["mood"]
    assert prefs["mood"] == mood


@pytest.mark.parametrize("question", ["I love indie pop", "slow down rock", "pop music"])
def test_common_words_are_not_mistaken_for_moods(question):
    _, inferred = parse_question(question, SONGS)
    assert not inferred["mood"]


def test_specific_synonym_gets_full_credit():
    # "relaxing" -> "relaxed" exactly matches Coffee Shop Stories (1.0 mood point).
    result = answer_question("relaxing jazz", songs=SONGS, offline=True)
    assert result.prefs["mood"] == "relaxed"
    assert result.retrieved[0]["title"] == "Coffee Shop Stories"
    assert "it has the relaxed mood you're looking for" in result.answer


def test_mood_override_accepts_synonyms():
    result = answer_question("some music", prefs={"mood": "relaxing"}, songs=SONGS, offline=True)
    assert result.prefs["mood"] == "relaxed"


# --- negation ----------------------------------------------------------------

from src.rag import find_exclusions  # noqa: E402


@pytest.mark.parametrize("question, want, avoid", [
    ("anything but pop, something chill", {"genre": None, "mood": "chill"}, {"genre": ["pop"], "mood": []}),
    ("not sad, something happy", {"genre": None, "mood": "happy"}, {"genre": [], "mood": ["sad"]}),
    ("not pop but rock", {"genre": "rock", "mood": None}, {"genre": ["pop"], "mood": []}),
    ("I don't like pop I want rock", {"genre": "rock", "mood": None}, {"genre": ["pop"], "mood": []}),
    ("I don't want anything too sad", {"genre": None, "mood": None}, {"genre": [], "mood": ["sad"]}),
    ("no metal or punk please", {"genre": None, "mood": None}, {"genre": ["metal", "punk"], "mood": []}),
    ("not hip hop", {"genre": None, "mood": None}, {"genre": ["hip-hop"], "mood": []}),
    ("not depressed", {"genre": None, "mood": None}, {"genre": [], "mood": ["sad"]}),
    ("rock, nothing aggressive", {"genre": "rock", "mood": None}, {"genre": [], "mood": ["aggressive"]}),
])
def test_negated_words_become_exclusions(question, want, avoid):
    prefs, _ = parse_question(question, SONGS)
    assert {k: prefs[k] for k in want} == want
    assert find_exclusions(question, SONGS) == avoid


def test_nothing_but_means_only():
    prefs, _ = parse_question("nothing but jazz", SONGS)
    assert prefs["genre"] == "jazz"
    assert find_exclusions("nothing but jazz", SONGS) == {"genre": [], "mood": []}


def test_negated_energy_word_is_not_used():
    # "intense" is negated, so it sets neither the mood nor high energy.
    prefs, _ = parse_question("something not too intense", SONGS)
    assert prefs["energy"] is None and prefs["mood"] is None


def test_excluded_genre_removes_related_names():
    # Avoiding pop also avoids indie pop; every retrieved song is non-pop.
    result = answer_question("no pop, I want something happy", songs=SONGS, offline=True)
    titles = [r["title"] for r in result.retrieved]
    assert not {"Sunrise City", "Rooftop Lights", "Gym Hero"} & set(titles)
    assert result.excluded == {"genre": ["pop"], "mood": []}


def test_broad_mood_word_excludes_its_family():
    # "sad" isn't a catalog mood, so it excludes melancholic, moody, and nostalgic songs.
    result = answer_question("blues but nothing sad", songs=SONGS, offline=True)
    assert "Rainwater Blues" not in [r["title"] for r in result.retrieved]


def test_specific_mood_word_excludes_only_itself():
    result = answer_question("rock, nothing aggressive", songs=SONGS, offline=True)
    titles = [r["title"] for r in result.retrieved]
    assert titles[0] == "Storm Runner"  # intense, not aggressive
    assert "Iron Tide" not in titles


def test_only_exclusions_asks_what_they_do_want():
    result = answer_question("not sad", songs=SONGS, offline=True)
    assert result.retrieved == []
    assert result.answer.startswith("I'll avoid mood sad, but I couldn't tell what you do want.")


def test_claude_is_told_what_to_avoid():
    client = FakeClient(text="Try Spacewalk Thoughts.")
    answer_question("anything but lofi, something chill", songs=SONGS, client=client)
    prompt = client.calls[0]["messages"][0]["content"]
    assert "<avoid>" in prompt and "genre lofi" in prompt
    assert "Library Rain" not in prompt  # excluded songs never reach Claude
