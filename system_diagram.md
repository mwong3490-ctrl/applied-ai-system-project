# System Diagram

How a question becomes an answer, and where people and tests check the AI's output.

```mermaid
flowchart TD
    User(["👤 User question<br/>(--ask)"]) --> Check["Input check<br/>empty / too long / control chars"]
    Check -->|rejected| Err["Error message"]
    Check --> Parse["Parse question<br/>keyword rules → genre, mood, energy"]

    CSV[("data/songs.csv")] --> Retrieve
    Parse --> Retrieve["Retrieve top-k songs<br/>recommend_songs() scorer"]

    Retrieve --> Claude["Claude generates answer<br/>using ONLY retrieved songs"]
    Retrieve --> Fallback["Fallback answer<br/>retrieved list, deterministic"]

    Claude --> Ground{"Grounding check<br/>only retrieved songs named?"}
    Ground -->|pass| Out(["Answer + source line<br/>'Answered by: Claude'"])
    Ground -->|fail| Fallback
    Claude -.->|no key / API error / refusal| Fallback
    Fallback --> Out

    Out --> Review(["👤 User reviews answer<br/>and retrieved songs"])
    Retrieve & Claude & Ground & Fallback -.-> Log[("logs/rag.log")]
    Log --> Dev(["👤 Developer audits logs"])

    Tests["🧪 pytest + fake Claude client<br/>parsing, retrieval, guardrails, fallbacks"] -.->|verifies| Check & Retrieve & Ground & Fallback
```

| Checkpoint | Who / what | What it catches |
|---|---|---|
| Input check | Code | Empty, oversized, or malformed questions |
| Grounding check | Code | Claude naming songs that were not retrieved |
| Source line + retrieved list | User | Lets the user see whether Claude or the fallback answered, and judge the picks |
| `logs/rag.log` | Developer | Profile, retrieved songs, model, tokens, latency, and why any fallback happened |
| `tests/test_rag.py` | pytest | Every guardrail and fallback path, with no API key needed |
