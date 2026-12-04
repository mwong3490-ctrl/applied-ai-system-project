import csv
import math
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

# CSV columns that hold numbers and should be converted to floats for math.
NUMERIC_FIELDS = ["energy", "tempo_bpm", "valence", "danceability", "acousticness"]

# Scoring weights (max possible score = 4.5).
# Energy is worth more than mood so that mood + energy can beat a genre-only match.
GENRE_POINTS = 2.0
MOOD_POINTS = 1.0
ENERGY_POINTS = 1.5

# Share of the points given for a similar (not exact) genre or mood.
PARTIAL_CREDIT = 0.5

# How far energy can drift before points drop off sharply (Gaussian width).
ENERGY_TOLERANCE = 0.2

# Genres that sound alike earn partial credit. Labels are normalized
# (lowercase, no spaces or hyphens), so "indie pop" is written "indiepop".
GENRE_FAMILIES = {
    "calm": ["lofi", "ambient", "jazz", "classical"],
    "electronic": ["synthwave", "edm", "electronic", "house", "techno"],
    "pop": ["pop", "indiepop", "kpop"],
    "heavy": ["rock", "metal", "punk"],
    "roots": ["country", "folk", "blues", "bluegrass"],
    "groove": ["hiphop", "rap", "r&b", "reggae", "latin"],
}

# Moods with similar meanings earn partial credit, including common words
# users might type that aren't in the catalog (e.g. "sad", "calm").
MOOD_FAMILIES = {
    "calm": ["chill", "relaxed", "peaceful", "calm", "mellow", "focused"],
    "happy": ["happy", "playful", "carefree", "euphoric", "hopeful", "upbeat", "joyful"],
    "sad": ["melancholic", "sad", "moody", "nostalgic", "gloomy"],
    "intense": ["intense", "aggressive", "energetic", "angry", "confident"],
    "romantic": ["romantic", "loving", "sensual"],
}

# Breaking ties: when songs have the same score, the one whose sound best fits
# the requested mood comes first. Each mood family maps to the audio feature
# that defines it and which direction is better (+1 higher, -1 lower).
# Romantic has no clear signal, so its ties (and ties with no mood given)
# keep catalog order.
MOOD_SIGNATURES = {
    "happy": ("valence", +1),        # more positive-sounding
    "sad": ("valence", -1),          # less positive-sounding
    "calm": ("acousticness", +1),    # more acoustic
    "intense": ("energy", +1),       # more energetic
}

@dataclass
class Song:
    """
    Represents a song and its attributes.
    Required by tests/test_recommender.py
    """
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float

@dataclass
class UserProfile:
    """
    Represents a user's taste preferences.
    Required by tests/test_recommender.py
    """
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool

class Recommender:
    """
    OOP implementation of the recommendation logic.
    Required by tests/test_recommender.py
    """
    def __init__(self, songs: List[Song]):
        self.songs = songs

    @staticmethod
    def _user_prefs(user: UserProfile) -> Dict:
        """Converts a UserProfile into the dict format score_song expects."""
        return {
            "genre": user.favorite_genre,
            "mood": user.favorite_mood,
            "energy": user.target_energy,
        }

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        """Returns the top k songs for the user, ranked from highest to lowest score."""
        prefs = validate_prefs(self._user_prefs(user))
        validate_k(k)
        # Highest score first; ties broken by mood fit, then catalog order.
        ranked = sorted(
            self.songs,
            key=lambda song: ranking_key(prefs, asdict(song), score_song(prefs, asdict(song))[0]),
        )
        return ranked[:k]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        """Returns a plain-language explanation of why this song suits the user."""
        return explain_song(self._user_prefs(user), asdict(song))

def load_songs(csv_path: str) -> List[Dict]:
    """
    Loads songs from a CSV file.
    Required by src/main.py
    """
    print(f"Loading songs from {csv_path}...")
    songs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["id"] = int(row["id"])
            for field in NUMERIC_FIELDS:
                row[field] = float(row[field])
            songs.append(row)
    return songs

def normalize_label(text: str) -> str:
    """Lowercases a label and removes spaces, hyphens, and underscores for comparison."""
    return "".join(ch for ch in str(text).lower() if ch not in " -_")


def _family_of(label: str, families: Dict[str, List[str]]) -> Optional[str]:
    """Returns the name of the family a normalized label belongs to, or None."""
    for family, members in families.items():
        if label in members:
            return family
    return None


def match_level(user_value: str, song_value: str, families: Dict[str, List[str]]) -> str:
    """Returns 'exact', 'similar', or 'none' for how well a song label matches the user's."""
    user_label = normalize_label(user_value)
    song_label = normalize_label(song_value)
    if user_label == song_label:
        return "exact"
    # Partial name match, e.g. "indie" inside "indie pop" (ignore very short labels).
    shorter, longer = sorted((user_label, song_label), key=len)
    if len(shorter) >= 3 and shorter in longer:
        return "similar"
    user_family = _family_of(user_label, families)
    if user_family is not None and user_family == _family_of(song_label, families):
        return "similar"
    return "none"


def validate_prefs(user_prefs: Dict) -> Dict:
    """Checks a user profile and returns a cleaned copy, raising ValueError if invalid."""
    missing = [key for key in ("genre", "mood", "energy") if key not in user_prefs]
    if missing:
        raise ValueError(f"User profile is missing: {', '.join(missing)}")

    # None means the user didn't give this detail, so it won't be scored.
    genre, mood, energy = user_prefs["genre"], user_prefs["mood"], user_prefs["energy"]
    if genre is not None:
        genre = str(genre).strip()
    if mood is not None:
        mood = str(mood).strip()
    if genre == "" or mood == "":
        raise ValueError("Genre and mood must not be empty (use None if not given)")

    if energy is not None:
        try:
            energy = float(energy)
        except (TypeError, ValueError):
            raise ValueError(f"Energy must be a number, got {user_prefs['energy']!r}") from None
        if not 0.0 <= energy <= 1.0:
            raise ValueError(f"Energy must be between 0 and 1, got {energy}")

    return {"genre": genre, "mood": mood, "energy": energy}


def max_score(user_prefs: Dict) -> float:
    """The highest score possible for this profile: only given details earn points."""
    prefs = validate_prefs(user_prefs)
    return (
        (GENRE_POINTS if prefs["genre"] is not None else 0.0)
        + (MOOD_POINTS if prefs["mood"] is not None else 0.0)
        + (ENERGY_POINTS if prefs["energy"] is not None else 0.0)
    )


def validate_k(k: int) -> int:
    """Checks that k is a whole number of at least 1, raising ValueError otherwise."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a whole number of at least 1, got {k!r}")
    return k


def energy_similarity(song_energy: float, target_energy: float) -> float:
    """Returns 1.0 for an exact energy match, falling off quickly with distance (Gaussian)."""
    distance = song_energy - target_energy
    return math.exp(-(distance ** 2) / (2 * ENERGY_TOLERANCE ** 2))


def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """
    Scores a single song against user preferences.
    Details set to None were not given by the user and earn no points for any song.
    Required by recommend_songs() and src/main.py
    """
    prefs = validate_prefs(user_prefs)
    score = 0.0
    reasons = []

    # Genre: full points for an exact match, partial points for a similar genre.
    if prefs["genre"] is not None:
        genre_level = match_level(prefs["genre"], song["genre"], GENRE_FAMILIES)
        if genre_level == "exact":
            score += GENRE_POINTS
            reasons.append(f"genre match: {song['genre']} (+{GENRE_POINTS:.2f})")
        elif genre_level == "similar":
            points = GENRE_POINTS * PARTIAL_CREDIT
            score += points
            reasons.append(f"similar genre: {song['genre']} ~ {prefs['genre']} (+{points:.2f})")

    # Mood: full points for an exact match, partial points for a similar mood.
    if prefs["mood"] is not None:
        mood_level = match_level(prefs["mood"], song["mood"], MOOD_FAMILIES)
        if mood_level == "exact":
            score += MOOD_POINTS
            reasons.append(f"mood match: {song['mood']} (+{MOOD_POINTS:.2f})")
        elif mood_level == "similar":
            points = MOOD_POINTS * PARTIAL_CREDIT
            score += points
            reasons.append(f"similar mood: {song['mood']} ~ {prefs['mood']} (+{points:.2f})")

    # Energy: reward closeness to the target, not higher values.
    if prefs["energy"] is not None:
        energy_points = ENERGY_POINTS * energy_similarity(song["energy"], prefs["energy"])
        score += energy_points
        reasons.append(
            f"energy {song['energy']:.2f} vs target {prefs['energy']:.2f} (+{energy_points:.2f})"
        )

    return score, reasons


def describe_energy(song_energy: float, target_energy: float) -> str:
    """Describes in plain words how a song's energy compares to the user's target."""
    gap = song_energy - target_energy
    distance = abs(gap)
    direction = "higher" if gap > 0 else "lower"
    if distance <= 0.05:
        return f"its energy ({song_energy:.2f}) is almost exactly what you asked for ({target_energy:.2f})"
    if distance <= 0.15:
        return f"its energy ({song_energy:.2f}) is close to what you asked for ({target_energy:.2f})"
    if distance <= 0.30:
        return f"its energy ({song_energy:.2f}) is a bit {direction} than you asked for ({target_energy:.2f})"
    return f"its energy ({song_energy:.2f}) is much {direction} than you asked for ({target_energy:.2f})"


def explain_song(user_prefs: Dict, song: Dict) -> str:
    """Builds a plain-language sentence explaining why a song was recommended."""
    prefs = validate_prefs(user_prefs)
    given = {kind for kind in ("genre", "mood", "energy") if prefs[kind] is not None}
    if not given:
        return "No genre, mood, or energy was given, so this song wasn't ranked on anything."

    genre_level = match_level(prefs["genre"], song["genre"], GENRE_FAMILIES) if "genre" in given else None
    mood_level = match_level(prefs["mood"], song["mood"], MOOD_FAMILIES) if "mood" in given else None
    energy_text = describe_energy(song["energy"], prefs["energy"]) if "energy" in given else None

    if genre_level == "none" and mood_level == "none":
        tail = f", so it's ranked mainly on energy: {energy_text}." if energy_text else "."
        return f"It doesn't match your favorite genre or mood (it's {song['genre']}, {song['mood']}){tail}"

    positives, negatives = [], []
    if genre_level == "exact":
        positives.append(f"it's {song['genre']}, your favorite genre")
    elif genre_level == "similar":
        positives.append(f"it's {song['genre']}, which is similar to your favorite genre, {prefs['genre']}")
    elif genre_level == "none":
        negatives.append(f"it's {song['genre']} rather than {prefs['genre']}")

    if mood_level == "exact":
        positives.append(f"it has the {song['mood']} mood you're looking for")
    elif mood_level == "similar":
        positives.append(f"its {song['mood']} mood is close to the {prefs['mood']} mood you asked for")
    elif mood_level == "none":
        negatives.append(f"its mood is {song['mood']} rather than {prefs['mood']}")

    parts = positives + ([energy_text] if energy_text else [])
    if not parts:
        sentence = " and ".join(negatives) + "."
    else:
        if len(parts) == 1:
            sentence = parts[0] + "."
        else:
            sentence = ", ".join(parts[:-1]) + ", and " + parts[-1] + "."
        if negatives:
            sentence += " But " + " and ".join(negatives) + "."
    return sentence[0].upper() + sentence[1:]


def tie_break_value(user_prefs: Dict, song: Dict) -> float:
    """
    How well a song's sound fits the requested mood, used only to order songs
    with equal scores. Smaller sorts first. 0.0 when there is no signal.
    """
    mood = user_prefs.get("mood")
    if mood is None:
        return 0.0
    signature = MOOD_SIGNATURES.get(_family_of(normalize_label(mood), MOOD_FAMILIES))
    if signature is None:
        return 0.0
    feature, direction = signature
    value = song.get(feature)
    if value is None:
        return 0.0
    return -direction * float(value)


def ranking_key(user_prefs: Dict, song: Dict, score: float) -> Tuple[float, float]:
    """Sort key: highest score first, then best mood fit. Rounding absorbs float noise."""
    return (-round(score, 6), tie_break_value(user_prefs, song))


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, str]]:
    """
    Functional implementation of the recommendation logic.
    Required by src/main.py
    """
    prefs = validate_prefs(user_prefs)
    validate_k(k)
    scored = [
        (song, score_song(prefs, song)[0], explain_song(prefs, song))
        for song in songs
    ]
    # Highest score first; ties broken by mood fit, then CSV order (sorted is stable).
    return sorted(scored, key=lambda item: ranking_key(prefs, item[0], item[1]))[:k]
