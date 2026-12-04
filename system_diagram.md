# System Diagram

How a question becomes an answer, and where people and tests check the AI's output.

```mermaid
flowchart TD
    User(["👤 User question<br/>interactive prompt or --ask"]) --> Check["Input check<br/>empty / too long / control chars"]
    Check -->|rejected| Err["Error message"]
    Check --> Parse["Parse question<br/>keywords + mood synonyms<br/>negation splits wants from avoids"]

    Parse -->|"detail missing<br/>(interactive mode)"| FollowUp(["👤 Follow-up: which genre / mood / energy?<br/>Enter skips"])
    FollowUp --> Profile
    Parse --> Profile["Profile<br/>genre, mood, energy (missing = not scored)<br/>+ avoid list"]
    Profile -->|nothing wanted| Clarify["Ask user to clarify<br/>no Claude call"]

    CSV[("data/songs.csv")] --> Exclude
    Profile --> Exclude["Remove avoided songs<br/>'no pop' also drops indie pop"]
    Exclude --> Retrieve["Score and rank top-k<br/>only given details earn points<br/>ties: mood fit, then catalog order<br/>drop songs scoring 0"]
    Retrieve -->|no songs left| NoMatch["'No songs match'<br/>no Claude call"]

    Retrieve --> Claude["Claude writes answer<br/>using ONLY retrieved songs<br/>told what to avoid"]
    Retrieve --> Fallback["Fallback answer<br/>retrieved list, deterministic"]
    Claude --> Ground{"Grounding check<br/>only retrieved songs named?"}
    Ground -->|pass| Out(["Answer + profile + 'Avoiding' line<br/>+ 'Answered by' source"])
    Ground -->|fail| Fallback
    Claude -.->|no key / API error / refusal| Fallback
    Fallback & Clarify & NoMatch --> Out

    Out --> Review(["👤 User reviews answer,<br/>profile, and retrieved songs"])
    Profile & Exclude & Retrieve & Claude & Ground & Fallback -.-> Log[("logs/rag.log")]
    Log --> Dev(["👤 Developer audits logs"])

    Tests["🧪 pytest, fake Claude client<br/>parsing, negation, scoring, guardrails,<br/>fallbacks, interactive mode"] -.->|verifies| Check & Parse & Exclude & Retrieve & Ground
    Eval["🧪👤 eval/run_eval.py<br/>hand-labelled questions:<br/>parsing + retrieval accuracy"] -.->|measures| Parse & Retrieve
```

| Checkpoint | Who / what | What it catches |
|---|---|---|
| Input check | Code | Empty, oversized, or malformed questions |
| Follow-up questions | User | Missing genre, mood, or energy, so it isn't guessed; skipped details are not scored |
| Negation + exclusion filter | Code | "Not sad", "anything but pop": avoided songs never reach ranking or Claude |
| Clarify / no-match guardrails | Code | Questions with nothing to go on, or with no matching songs, get a clear message instead of arbitrary songs and no Claude call |
| Grounding check | Code | Claude naming songs that were not retrieved |
| Profile, "Avoiding" and source lines | User | Lets the user see how the question was read, what was excluded, and whether Claude or the fallback answered |
| `logs/rag.log` | Developer | Profile, exclusions and why each song was removed, retrieved songs, model, tokens, latency, and why any fallback happened |
| `tests/` | pytest | Every guardrail and fallback path, negation, tie-breaking, and the interactive prompts, with no API key needed |
| `eval/run_eval.py` | Developer + hand-written labels | How often questions are read correctly and an acceptable song is picked first (94% on 36 questions) |
