Original 
The original project this was based on was the music mood matcher which was project #3. 
The goal of this project was to recommend songs to the user from a database. This was done by matching songs from a database to the user based on their profile.

Title: Music Vibe Program
What it does: It's a music recommendation program that picks the best matches from a catalog of songs and explains why. It has an API key that allows Claude to write the answers in plain English.

Diagram Explanation:

The [system diagram](system_diagram.md) shows how a question travels through the program, and where people and tests check the result.

Main path:

1. The question comes in, typed at the interactive prompt or with `--ask`, and an input check rejects empty or overly long questions.
2. The question is read with keyword rules. They pick out a genre, mood and energy, and anything negated ("not sad") goes on an avoid list.
3. Missing details are asked for in interactive mode. Anything you skip isn't scored.
4. Avoided songs are removed, then the rest of `songs.csv` is scored and ranked. Songs scoring 0 are dropped.
5. Claude writes the answer using only the retrieved songs. A grounding check makes sure it didn't name any other songs.

Exits that skip Claude:

- Ask to clarify: the question gave nothing to go on.
- No songs match: every song was excluded or scored 0.
- Fallback list: there's no API key, the request failed, Claude declined, or the grounding check failed. The retrieved songs are shown as the answer.

Where results are checked:

- 👤 The user sees the profile, the "Avoiding" line, the retrieved songs, and whether Claude or the fallback answered.
- 👤 A developer can check `logs/rag.log`, which records each step.
- 🧪 Pytest checks each guardrail and fallback with a stand-in for Claude, so no API key is needed.
- 🧪👤 The accuracy check (`eval/run_eval.py`) compares the program's choices with hand-written labels.

In short, retrieval decides which songs, Claude only decides how to say it, and every step can be seen or tested.

How to Run:

Run these from the project's top folder.

```powershell
pip install -r requirements.txt                          # first time only
python src/main.py                                       # asks what kind of song you want
python src/main.py --ask "some chill lofi for studying"  # one question, then exits
python src/main.py --ask "something sad" --k 3 --offline # 3 songs, no Claude
python src/main.py --list                                # all 20 songs ranked for pop / happy / 0.8
pytest                                                   # run the tests
python eval/run_eval.py                                  # run the accuracy check
```

To get answers written by Claude, set your API key first (it lasts until you close the terminal):

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

Examples:

These are real outputs from `python src/main.py --ask "..." --k 3`, run without an API key. Without a key, the program shows the songs it found instead of a Claude-written reply.

1. Input: `some chill lofi for studying`
   - Read as: lofi, chill, low energy
   - Output: Library Rain, Midnight Coding, Focus Flow
   - Why: all three are lofi; Library Rain is chill and closest in energy.

2. Input: `no pop, I want something happy`
   - Read as: happy mood, avoiding pop
   - Output: Fiesta de Luna, Island Hours, Neon Euphoria
   - Why: happy-sounding songs, with every pop song (including indie pop) left out.

3. Input: `something sad`
   - Read as: sad mood (no genre or energy given, so those aren't scored)
   - Output: Rainwater Blues, Night Drive Loop, Porch Light Letters
   - Why: their moods (melancholic, moody, nostalgic) are close to sad; Rainwater Blues is the saddest-sounding, so it comes first.

Full output for example 2, exactly as printed:

```
> python src/main.py --ask "no pop, I want something happy" --k 3
Loading songs from data/songs.csv...

========================================================================
                           ASK THE RECOMMENDER
========================================================================
 Question: no pop, I want something happy
 Profile:  genre = any  |  mood = happy  |  energy = any
 Avoiding: genre pop
 Retrieved: Fiesta de Luna (0.50), Island Hours (0.50), Neon Euphoria (0.50)
------------------------------------------------------------------------
Here are the closest matches in the catalog:
1. Fiesta de Luna by Los Brisas (0.50/1.00). Its playful mood is close
to the happy mood you asked for.
2. Island Hours by Sol Harbor (0.50/1.00). Its carefree mood is close to
the happy mood you asked for.
3. Neon Euphoria by Pulse Theory (0.50/1.00). Its euphoric mood is close
to the happy mood you asked for.
------------------------------------------------------------------------
 Answered by: fallback (no ANTHROPIC_API_KEY set)
 Log: logs/rag.log
```

Guardrail Results:

Each row is a real run. The guardrail stopped the problem before it reached Claude.

| Input | Guardrail | What the program did |
|---|---|---|
| `--ask ""` | Input check | `Error: Question must not be empty` |
| a 501-character question | Input check | `Error: Question is too long (501 characters, max 500)` |
| `music for a rainy day` | Ask to clarify | "I couldn't tell what kind of song you want. Try naming a genre..." (no Claude call) |
| `not sad` | Negation + ask to clarify | "I'll avoid mood sad, but I couldn't tell what you do want..." |
| `--ask "anything" --genre polka` | No songs match | "No songs in the catalog match that request..." (no Claude call) |
| any question, no API key | Fallback | Shows the retrieved songs, `Answered by: fallback (no ANTHROPIC_API_KEY set)` |

These guardrails need a misbehaving Claude to trigger, so they are checked by tests with a stand-in for Claude (all 6 pass, `pytest -k "unretrieved or refusal or api_error or missing_api_key or no_matching or clarify"`):

| Situation | What the program does |
|---|---|
| Claude names a song that wasn't retrieved | Answer is thrown out; the retrieved list is shown instead |
| Claude declines to answer | Retrieved list is shown instead |
| The API request fails | Retrieved list is shown instead |

Design Decisions:

- Retrieval picks the songs; Claude only writes the answer. This keeps Claude from making up songs that aren't in the catalog. Trade-off: Claude can't suggest anything outside the 20 songs.
- Questions are read with keyword rules instead of AI. The same question always gives the same result, it's free, and it's easy to test. Trade-off: it misses words that aren't on its lists, and misspellings.
- Details you don't give aren't scored. Before, missing details were filled with pop / happy, which pushed pop songs to the top for questions like "something sad." Trade-off: very vague questions ("music for a rainy day") get asked to clarify instead of getting songs.
- Negation removes songs instead of lowering their scores. "No pop" means no pop songs at all. Trade-off: long sentences can confuse it, for example "I don't think rock is bad" would wrongly drop rock.
- Ties are broken by mood fit (for example, the least positive-sounding song first for "sad"). Trade-off: which audio feature fits each mood is my own judgment.
- Safety nets everywhere: if there's no API key, the request fails, Claude declines, or Claude names a song that wasn't retrieved, the program shows the retrieved list instead. Trade-off: those answers are plainer than Claude's.
- Everything is logged to `logs/rag.log` so any answer can be traced back to how the question was read and which songs were picked.

Testing Summary:

What worked:

- All 94 automated tests pass. They use a stand-in for Claude, so they run without an API key.
- In an accuracy check of 37 hand-labelled questions, an acceptable song came first for 34 of 36 (94%) that had a right answer. Direct, reworded, and negated questions were all 100%. The out-of-catalog question ("polka music") was correctly asked to clarify.
- Questions were read correctly for 95% of the details they mentioned.

What didn't:

- Very vague questions (2 of 2) get asked to clarify instead of getting songs.
- Unlisted words and misspellings aren't understood.
- Claude's written answers haven't been tested with a real API key yet; only the song picks have.

What I learned:

- Most mistakes came from the rules around the AI, not the AI. The biggest one was filling missing details with defaults: fixing that raised accuracy from 84% to 91%.
- Testing with a "perfect" profile showed whether errors came from reading the question or from picking songs, which made problems much easier to find.
- The test labels were written while building the program, so the results may be a bit optimistic. Questions written by someone else would be a fairer test.

Reflection: This project shows how creative usage of AI can help solve problems at a much faster pace with less time and effort spent, as the Claude integration would've been very difficult to put in without AI assistance

Portfolio:

Code: https://github.com/mwong3490-ctrl/applied-ai-system-project

What this project says about me as an AI engineer: I care about AI that can be trusted, not just AI that works. Instead of letting Claude answer freely, I made the program find the songs first and only let Claude explain them, with checks and fallbacks for when Claude is wrong or unavailable. I measured accuracy with real test questions instead of guessing, and the results changed my plans: the biggest problems came from my own rules, not the AI, and fixing them raised accuracy from 84% to 94%. I also wrote down the system's limits and biases honestly, because knowing where AI falls short is as important as knowing when it is working.
