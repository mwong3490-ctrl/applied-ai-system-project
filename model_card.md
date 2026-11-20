# 🎧 Model Card: Music Recommender Simulation

## 1. Model Name  

Give your model a short, descriptive name.  
Example: **VibeFinder 1.0**  
Vibematcher

---

## 2. Intended Use  

Describe what your recommender is designed to do and who it is for. 

Prompts:  

- What kind of recommendations does it generate  
- What assumptions does it make about the user  
- Is this for real users or classroom exploration  

The recommender suggests songs from a small catalog based on three things a user tells it: their favorite genre, the mood they're in, and how energetic they want the music to be (from 0 to 1). It ranks every song and explains each pick in plain language.

It assumes the user can describe their taste with one genre, one mood, and one energy level, and that those preferences stay the same for the whole session. It doesn't learn from what the user listens to or skips.

This is for classroom exploration, not real users.
---

## 3. How the Model Works  

Explain your scoring approach in simple language.  

Prompts:  

- What features of each song are used (genre, energy, mood, etc.)  
- What user preferences are considered  
- How does the model turn those into a score  
- What changes did you make from the starter logic  

Avoid code here. Pretend you are explaining the idea to a friend who does not program.

Think of it like a judge giving each song points out of 4.5:

- **Genre (up to 2 points).** A song in your favorite genre gets 2 points. A song in a similar genre gets 1 point. For example, a lofi fan gets partial credit for jazz or ambient, and a pop fan gets partial credit for indie pop.
- **Mood (up to 1 point).** A song with the exact mood you asked for gets 1 point. A song with a similar mood gets half a point, for example "melancholic" when you asked for "sad".
- **Energy (up to 1.5 points).** The closer a song's energy is to what you asked for, the more points it gets. It's not "louder is better": if you want calm music, a calm song beats a loud one. Songs that are far from your energy level get almost nothing.

The songs with the most points are recommended first. Each one comes with a breakdown of its points and a sentence like "It's pop, your favorite genre, it has the happy mood you're looking for, and its energy is almost exactly what you asked for."

**Changes from the starter logic.** The starter code returned songs in file order. I first scored songs with genre 2, mood 1, and energy 0.5 points. Testing showed genre was too strong, because a song could win on genre alone even when its mood and energy were the opposite of what the user wanted. So I raised energy to 1.5 points, made energy points fall off faster, and added partial credit for similar genres and moods. The program also ignores capital letters, spaces and hyphens when comparing labels, and it rejects profiles with missing or invalid values.

---

## 4. Data  

Describe the dataset the model uses.  

Prompts:  

- How many songs are in the catalog  
- What genres or moods are represented  
- Did you add or remove data  
- Are there parts of musical taste missing in the dataset  

The catalog has **20 songs**. The starter file had 10, and I added 10 more to cover new genres and moods. All songs and artists are made up.

- **17 genres:** pop, indie pop, lofi, rock, metal, ambient, jazz, classical, synthwave, edm, hip-hop, r&b, reggae, latin, country, folk, and blues. Lofi has 3 songs and pop has 2. Every other genre has only 1.
- **16 moods**, including happy, chill, intense, relaxed, moody, focused, peaceful, aggressive, melancholic, romantic, and playful. Chill has 3 songs; most moods have 1.
- **Energy** ranges from 0.22 to 0.97.
- Each song also has tempo, valence (how happy it sounds), danceability, and acousticness. These are loaded but not used in scoring.

**What's missing:** lyrics, language, vocals, release year, popularity, and any listening history. The genres lean toward Western popular music, and there's no way to say you like more than one genre.

---

## 5. Strengths  

Where does your system seem to work well  

Prompts:  

- User types for which it gives reasonable results  
- Any patterns you think your scoring captures correctly  
- Cases where the recommendations matched your intuition  

- **Clear, consistent profiles work well.** For lofi / chill / 0.4, all three lofi songs come first. For pop / happy / 0.8, Sunrise City (pop, happy, 0.82 energy) scores 4.49 out of 4.5.
- **Energy is matched, not maximized.** Calm-music users get calm songs, and the loudest songs don't win by default.
- **Conflicting preferences are handled sensibly.** A pop fan who wants chill music gets chill songs instead of high-energy pop.
- **Near-misses still count.** "indie pop" helps a pop fan, and "melancholic" helps someone who asked for "sad".
- **Every recommendation is explained.** The point breakdown and sentence make it easy to see why a song ranked where it did.

---

## 6. Limitations and Bias 

Where the system struggles or behaves unfairly. 

Prompts:  

- Features it does not consider  
- Genres or moods that are underrepresented  
- Cases where the system overfits to one preference  
- Ways the scoring might unintentionally favor some users  

The dataset is very uneven as calm music isn't really present in there so users who want calm music end up being underserved. Songs that are too similar can crowd eachother out as it's very rare for unique songs to come first. The scoring system treats users with specific tastes unfairly

---

## 7. Evaluation  

How you checked whether the recommender behaved as expected. 

Prompts:  

- Which user profiles you tested  
- What you looked for in the recommendations  
- What surprised you  
- Any simple tests or comparisons you ran  

No need for numeric metrics unless you created some.

**Profiles tested:**

- Typical profiles: pop / happy / 0.8 and lofi / chill / 0.4.
- Conflicting profiles, where genre and mood point in different directions: pop / chill / 0.3, metal / peaceful / 0.2, and lofi / intense / 0.9.
- A profile with no exact matches: indie / sad / 0.4.
- Messy input: "pop " with a trailing space, and "hiphop" instead of "hip-hop".
- Invalid input: energy of 5, energy as text, a missing energy value, and asking for -1 songs.

**What I looked for:** whether the top songs fit the profile as a whole, not just one part of it, and whether the explanations matched the scores.

**What surprised me:** with the original weights, Gym Hero (the most intense song) ranked 2nd for a pop fan asking for chill music, and the only metal song ranked 1st for a "metal / peaceful" user even though it was the opposite of peaceful. Small typos like a trailing space also wiped out a perfect genre match. The before/after table in the README shows how the fixes changed each case.

**Automated tests:** 15 tests check that songs are ranked by score rather than file order, that closer energy beats higher energy, that mood + energy can beat a genre-only match, that messy labels score the same as clean ones, that similar labels get partial credit, and that invalid profiles and values of k are rejected.

---

## 8. Future Work  

Ideas for how you would improve the model next.  

Prompts:  

- Additional features or preferences  
- Better ways to explain recommendations  
- Improving diversity among the top results  
- Handling more complex user tastes  

- **Use more of the data.** Score acousticness (the user profile already has a "likes acoustic" setting that isn't used yet), tempo, and valence.
- **More diverse top results.** Avoid recommending several songs by the same artist, or from the same genre, back to back.
- **Richer profiles.** Let users list several favorite genres, or say what they *don't* want.
- **Learn from feedback.** Adjust the weights based on which songs users actually like or skip, instead of choosing them by hand.
- **Better mood understanding.** Match moods by meaning instead of fixed word lists, so words like "dreamy" still get credit.
- **A bigger catalog,** with more than one song per genre.

---

## 9. Personal Reflection  

A few sentences about your experience.  

Prompts:  

- What you learned about recommender systems  
- Something unexpected or interesting you discovered  
- How this changed the way you think about music recommendation apps  
I learned that it can be really easy to change the outcome of recommender systems based on relatively small adjustments like changing the number of categories considered or giving different weights to the categories. I discovered that depending on the user the outcome of recommendations can change drastically. I think this gives me a more informed perspective on how music recommendation apps work