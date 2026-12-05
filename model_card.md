# Model Card: Music Vibe Program

A music recommender that reads a question like "chill lofi for studying", finds the best matches in a 20-song catalog (`data/songs.csv`), and has Claude explain the picks in plain English. If Claude isn't available, it shows the list of songs it found.

## Limitations and Biases

- **Tiny catalog.** Only 20 songs, and most genres have just one. Someone who likes country or reggae gets one real match, while pop and lofi fans get several.
- **One person's judgment is built in.** Which genres count as "similar" (for example, latin with hip-hop and reggae), which everyday words mean which mood, and which audio feature breaks ties for each mood were all hand-picked. Someone else might choose differently, and those choices shape what users see.
- **Genre is worth the most.** Genre gives up to 2 points, mood 1, and energy 1.5. A song in the right genre but the wrong mood can still beat a song with the right feel.
- **English keywords only.** Questions are read with fixed English word lists. Other languages, slang, and misspellings aren't understood.
- **Western genre labels.** The genres in the catalog (pop, lofi, rock, edm...) leave out many styles of music from around the world.
- **Negation is simple.** It works for short phrases like "not sad" or "anything but pop", but long sentences can confuse it ("I don't think rock is bad" would wrongly drop rock).
- **Only three features are scored.** Tempo, danceability, and acousticness are only used to break ties.

## Could It Be Misused?

The risk is low: it only recommends songs from a fixed list. The realistic risks, and what's in place for each:

- **Trying to make Claude say something off-topic or harmful** by putting instructions in the question. Questions are limited to 500 characters, Claude is told to treat the question as a request (not as new rules), it may only mention the retrieved songs, and a check rejects any answer that names other songs. Claude's own safety rules also apply; if it declines, the program shows the plain song list instead.
- **Running up API costs** by sending many questions. Each call is short and low-effort. For a public version I would add a limit on questions per user.
- **Leaking the API key.** The key is read from an environment variable and never stored in the code; `.env` is git-ignored.
- **Privacy.** Questions are saved in `logs/rag.log`. The `logs/` folder is git-ignored so it's never uploaded, but a public version should tell users their questions are logged, or stop logging the text.
- **Passing AI answers off as human picks.** Every answer says whether Claude or the built-in fallback wrote it.

## What Surprised Me While Testing

- **Most mistakes came from the rules, not the AI.** The biggest problem was filling in missing details with pop / happy. "Something sad" returned a happy pop song. Fixing that one rule raised first-pick accuracy from 84% to 91%.
- **Reading questions wasn't the main problem.** Testing with a "perfect" profile, filled in by hand, gave exactly the same accuracy as the real program. That showed the errors were in how songs were picked, not in how questions were read.
- **Ties were everywhere.** In 11 of 15 sample questions, two or more songs had the exact same score, and the winner was just whichever came first in the file. Breaking ties by mood fit raised accuracy to 94%.
- **Tests can be wrong too.** Some failing tests were checking the wrong thing: one expected the wrong score because "relaxing" also signals low energy. Every failure had to be checked before deciding whether the code or the test needed fixing.
- **Small spelling details mattered.** "Indie pop" and "indiepop" were treated as different labels until that was fixed.
- **The test labels may be optimistic.** They were written while building the program. Questions written by someone else would be a fairer test.

## Collaboration With AI

I built this project with Claude (in Claude Code). Claude wrote most of the code, tests, and evaluation script, ran them, and reported results. I decided what to build next, reviewed the changes, and chose what to commit.

**A suggestion I accepted:** After testing accuracy, Claude suggested that the program stop scoring details the user didn't give (instead of filling them with pop / happy). I accepted it as written because the testing showed this was the biggest cause of bad recommendations, and it was a small, clear change. It fixed questions like "something sad" and "rap".

**A suggestion I did not accept as written:** When my README was empty, Claude recommended restoring the old README (the class template with its notes) and adding a link to the diagram. I didn't accept that. I rewrote the README myself so it describes my project in my own words. Claude then added sections into my version instead of replacing it. Claude also suggested rewording one of my sentences ("It has an API key that allows Claude...") when fixing typos; I only had the typos fixed and kept my own wording.

**Ideas I left out as out of scope:** Claude offered extras such as letting Claude decide when to search the catalog with a tool, or loading songs from a music service instead of the CSV. I didn't build those because they would make the system more complicated without being needed for a 20-song catalog.
