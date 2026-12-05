Original 
The original project this was based on was the music mood matcher which wsa project #3. 
The goal of this project was to recommend songs to the user from a database. This was done by matching songs from a database to the user based on their porfile.

Title: Music Vibe Program
What it does: It's a music recommendation program that picks the best matches from a catalog of songs and explains why. It has an API key that allows Claude to write the answers in plain english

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
