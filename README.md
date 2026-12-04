# 🎵 Music Recommender Simulation

## Project Summary

In this project you will build and explain a small music recommender system.

Your goal is to:

- Represent songs and a user "taste profile" as data
- Design a scoring rule that turns that data into recommendations
- Evaluate what your system gets right and wrong
- Reflect on how this mirrors real world AI recommenders

Replace this paragraph with your own summary of what your version does.

---

## How The System Works

Explain your design in plain language.

Some prompts to answer:

- What features does each `Song` use in your system
  - For example: genre, mood, energy, tempo
- What information does your `UserProfile` store
- How does your `Recommender` compute a score for each song
- How do you choose which songs to recommend

You can include a simple diagram or bullet list if helpful.

Each song in `data/songs.csv` has a genre, mood, energy, tempo, valence, danceability, and acousticness. The scoring only uses **genre, mood, and energy**. The other columns are loaded but not scored yet. The user profile stores a favorite genre, a favorite mood, and a target energy between 0 and 1.

Each song gets a score out of **4.5 points**:

- **Genre (up to 2 points):** 2 for an exact match. 1 for a similar genre, either one in the same family (for example lofi, ambient, jazz and classical) or a partial name match ("indie pop" for a "pop" fan).
- **Mood (up to 1 point):** 1 for an exact match. 0.5 for a mood with a similar meaning (for example "melancholic" for "sad").
- **Energy (up to 1.5 points):** based on how *close* the song's energy is to the target, not how high it is. Points drop off sharply once a song is more than about 0.2 away.

Genre and mood are compared without capital letters, spaces or hyphens, so " HipHop " matches "hip-hop". Profiles with missing or invalid values (for example, energy outside 0–1) are rejected with an error.

The recommender scores every song, sorts them from highest to lowest, and returns the top k. Each recommendation comes with a breakdown of the points it earned and a plain-language explanation of why it was picked.

---

## Getting Started

### Setup

1. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Mac or Linux
   .venv\Scripts\activate         # Windows
   ```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the app from the project's top folder:

```bash
python src/main.py
```

To try a different taste profile, edit `user_prefs` in `src/main.py`.

### Ask a question (retrieval-augmented answers)

`--ask` lets you ask in plain English. The program first **retrieves** the best-matching songs from `data/songs.csv` with the scorer above, then asks Claude to answer using **only those songs**.

1. Get an API key from https://platform.claude.com and set it for your terminal:

   ```bash
   export ANTHROPIC_API_KEY="sk-ant-..."       # Mac or Linux
   $env:ANTHROPIC_API_KEY = "sk-ant-..."       # Windows PowerShell
   ```

2. Ask a question from the project's top folder:

   ```bash
   python src/main.py --ask "some chill lofi for studying"
   python src/main.py --ask "something upbeat" --genre pop --energy 0.8 --k 3
   python src/main.py --ask "rock with energy 0.7" --offline
   ```

| Option | What it does |
|---|---|
| `--genre`, `--mood`, `--energy` | Override what was read from the question |
| `--k` | How many songs to retrieve (1–10, default 5) |
| `--offline` | Skip Claude and print the answer built from the retrieved songs |
| `--verbose` | Print the full log to the console as well |

Without an API key the program still works. It prints the retrieved songs as the answer and says why.

**How it works** ([src/rag.py](src/rag.py)):

1. **Check the question.** Empty questions and questions over 500 characters are rejected. Control characters are removed.
2. **Read the profile.** Keyword rules turn the question into a genre, mood and energy ("chill lofi for studying" becomes lofi / chill / 0.25). Anything not mentioned uses a default (pop / happy / 0.5). The same question always gives the same profile.
3. **Retrieve.** `recommend_songs()` picks the top k songs.
4. **Generate.** Claude (`claude-opus-5-5`, set in `DEFAULT_MODEL`; override with the `RAG_MODEL` environment variable) gets the retrieved songs and the question. It is told to recommend only those songs and to say so if none fit.
5. **Check the answer.** If Claude names a catalog song that was not retrieved, the answer is thrown out. The program also falls back to the retrieved list when there is no API key, the request fails, Claude declines, or Claude returns no text. An answer cut off at the token limit is shown with a warning.

**Logging.** Every run adds lines to `logs/rag.log`: the profile read from the question, the retrieved song IDs and scores, the model, latency, token counts, the request ID, and whether the grounding check passed or why the fallback was used. The `logs/` folder is in `.gitignore`.

**Reproducibility.** Dependency versions are pinned in `requirements.txt`, and the model ID is fixed. Steps 1–3 and the fallback answer are deterministic. Claude's wording can still differ between runs, so use `--offline` when you need identical output, and check `logs/rag.log` to see exactly what Claude was given.

### Running Tests

Run the tests with:

```bash
pytest
```

The tests in `tests/test_recommender.py` check that songs are ranked by score, that closer energy beats higher energy, that mood + energy can beat a genre-only match, that similar labels get partial credit, and that invalid profiles are rejected.

The tests in `tests/test_rag.py` use a fake Claude client, so they need no API key or network. They cover question parsing, input checks, retrieval, the grounding check, and each fallback path (no key, API error, refusal, cut-off answer).

---

## Sample Recommendation Output

Paste a sample of your recommender's output here as a text block so a reader can see what it produces:

The program ranks all 20 songs. These are the top 5 for the default profile:

```
========================================================================
                          MUSIC RECOMMENDATIONS
========================================================================
 Profile:  genre = pop  |  mood = happy  |  energy = 0.80
 Ranking all 20 songs (max score 4.50)
========================================================================
 #1  Sunrise City  (Neon Echo)                              4.49 / 4.50
      pop, happy                                 [####################]
      + genre match: pop (+2.00)
      + mood match: happy (+1.00)
      + energy 0.82 vs target 0.80 (+1.49)
      > It's pop, your favorite genre, it has the happy mood you're
        looking for, and its energy (0.82) is almost exactly what you
        asked for (0.80).
------------------------------------------------------------------------
 #2  Rooftop Lights  (Indigo Parade)                        3.47 / 4.50
      indie pop, happy                           [###############-----]
      + similar genre: indie pop ~ pop (+1.00)
      + mood match: happy (+1.00)
      + energy 0.76 vs target 0.80 (+1.47)
      > It's indie pop, which is similar to your favorite genre, pop, it
        has the happy mood you're looking for, and its energy (0.76) is
        almost exactly what you asked for (0.80).
------------------------------------------------------------------------
 #3  Gym Hero  (Max Pulse)                                  3.21 / 4.50
      pop, intense                               [##############------]
      + genre match: pop (+2.00)
      + energy 0.93 vs target 0.80 (+1.21)
      > It's pop, your favorite genre, and its energy (0.93) is close to
        what you asked for (0.80). But its mood is intense rather than
        happy.
------------------------------------------------------------------------
 #4  Fiesta de Luna  (Los Brisas)                           2.00 / 4.50
      latin, playful                             [#########-----------]
      + similar mood: playful ~ happy (+0.50)
      + energy 0.80 vs target 0.80 (+1.50)
      > Its playful mood is close to the happy mood you asked for, and
        its energy (0.80) is almost exactly what you asked for (0.80).
        But it's latin rather than pop.
------------------------------------------------------------------------
 #5  Barn Dance Revival  (The Copper Pines)                 1.97 / 4.50
      folk, hopeful                              [#########-----------]
      + similar mood: hopeful ~ happy (+0.50)
      + energy 0.84 vs target 0.80 (+1.47)
      > Its hopeful mood is close to the happy mood you asked for, and
        its energy (0.84) is almost exactly what you asked for (0.80).
        But it's folk rather than pop.
------------------------------------------------------------------------
```
========================================================================
                          MUSIC RECOMMENDATIONS                         
========================================================================
 Profile:  genre = pop  |  mood = happy  |  energy = 0.80
 Ranking all 20 songs (max score 4.50)
========================================================================
 #1  Sunrise City  (Neon Echo)                              4.49 / 4.50 
      pop, happy                                 [####################]
      + genre match: pop (+2.00)
      + mood match: happy (+1.00)
      + energy 0.82 vs target 0.80 (+1.49)
      > It's pop, your favorite genre, it has the happy mood you're
        looking for, and its energy (0.82) is almost exactly what you
        asked for (0.80).
------------------------------------------------------------------------
 #2  Rooftop Lights  (Indigo Parade)                        3.47 / 4.50 
      indie pop, happy                           [###############-----]
      + similar genre: indie pop ~ pop (+1.00)
      + mood match: happy (+1.00)
      + energy 0.76 vs target 0.80 (+1.47)
      > It's indie pop, which is similar to your favorite genre, pop, it
        has the happy mood you're looking for, and its energy (0.76) is
        almost exactly what you asked for (0.80).
------------------------------------------------------------------------
 #3  Gym Hero  (Max Pulse)                                  3.21 / 4.50 
      pop, intense                               [##############------]
      + genre match: pop (+2.00)
      + energy 0.93 vs target 0.80 (+1.21)
      > It's pop, your favorite genre, and its energy (0.93) is close to
        what you asked for (0.80). But its mood is intense rather than
        happy.
------------------------------------------------------------------------
 #4  Fiesta de Luna  (Los Brisas)                           2.00 / 4.50 
      latin, playful                             [#########-----------]
      + similar mood: playful ~ happy (+0.50)
      + energy 0.80 vs target 0.80 (+1.50)
      > Its playful mood is close to the happy mood you asked for, and
        its energy (0.80) is almost exactly what you asked for (0.80).
        But it's latin rather than pop.
------------------------------------------------------------------------
 #5  Barn Dance Revival  (The Copper Pines)                 1.97 / 4.50 
      folk, hopeful                              [#########-----------]
      + similar mood: hopeful ~ happy (+0.50)
      + energy 0.84 vs target 0.80 (+1.47)
      > Its hopeful mood is close to the happy mood you asked for, and
        its energy (0.84) is almost exactly what you asked for (0.80).
        But it's folk rather than pop.
------------------------------------------------------------------------
**Screenshot or video** *(optional)*: <!-- Insert a screenshot or demo video link here -->

---

## Experiments You Tried

Use this section to document the experiments you ran. For example:

- What happened when you changed the weight on genre from 2.0 to 0.5
- What happened when you added tempo or valence to the score
- How did your system behave for different types of users

### Adversarial profiles: before and after fixes

I tested profiles designed to trick the recommender, then changed the scoring to handle them:

- Raised the energy weight from 0.5 to 1.5 and made energy points drop off sharply once a song is about 0.2 away from the target.
- Gave partial credit for similar genres and moods (for example, "indie pop" for a "pop" fan, or "melancholic" for "sad").
- Ignored capital letters, spaces and hyphens when comparing labels.
- Added checks that reject invalid profiles and values of k.

| Profile | Before | After |
|---|---|---|
| pop / chill / 0.30 | Sunrise City, **Gym Hero**, … | Spacewalk Thoughts, Library Rain, Midnight Coding |
| metal / peaceful / 0.20 | **Iron Tide** first | Glass Cathedral first, Iron Tide 2nd |
| lofi / intense / 0.90 | calm lofi songs first | Storm Runner (rock, intense, 0.91) first |
| indie / sad / 0.40 | near-tie decided by energy | Rainwater Blues first ("melancholic is close to sad") |
| "pop " / happy / 0.8 | Sunrise City lost its genre points | 4.49, full match |
| "hiphop" / confident / 0.8 | no genre points | Concrete Crown 4.49 |
| energy 5, missing energy, k = -1 | negative scores, crash, 19 songs | clear `ValueError` messages |

---

## Limitations and Risks

Summarize some limitations of your recommender.

Examples:

- It only works on a tiny catalog
- It does not understand lyrics or language
- It might over favor one genre or mood

You will go deeper on this in your model card.

- **The catalog is small.** With 20 songs, most genres have only one song, so a user with a niche taste may get only one real match.
- **Genre used to outweigh mood.** With the original weights (genre 2, mood 1, energy 0.5), a high-energy song could be recommended to a user who wanted something chill, just because the genre matched (for example, Gym Hero for a pop fan asking for chill music). Raising the energy weight fixed this; see the before/after table in Experiments.
- **The genre and mood families are hand-picked.** Deciding that "focused" is a calm mood or that latin belongs with hip-hop and reggae reflects one person's judgment, and those choices shape what users see.
- **Only three features are scored.** Tempo, valence, danceability, and acousticness are ignored, so two songs that feel very different can get the same score.
- **Labels are matched as words, not meaning.** A mood the families don't list (for example "dreamy") gets no credit, even if a song fits it.

---

## Reflection

Read and complete `model_card.md`:

[**Model Card**](model_card.md)

Write 1 to 2 paragraphs here about what you learned:

- about how recommenders turn data into predictions
- about where bias or unfairness could show up in systems like this
