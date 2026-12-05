import os
import re
from urllib.parse import quote_plus

import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
songs = pd.read_csv(os.path.join(BASE_DIR, "songs.csv")).fillna("")

# ---------------------------------------------------------------
# 1. Build the text each song is described by.
#    genre + mood are repeated so they weigh more than random keywords.
# ---------------------------------------------------------------
songs["features"] = (
    (songs["genre"] + " ") * 2
    + (songs["mood"] + " ") * 3
    + songs["keywords"] + " "
    + songs["artist"] + " "
    + songs["song"]
).str.lower()

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),   # "love song", "heart break" style pairs
    sublinear_tf=True,    # repeated words don't dominate
)
matrix = tfidf.fit_transform(songs["features"])

# ---------------------------------------------------------------
# 2. Query understanding: Tamil/Tanglish + everyday words -> keywords
#    in the dataset. This is what makes search "smart".
# ---------------------------------------------------------------
SYNONYMS = {
    # romantic
    "kadhal": "romantic love relationship",
    "kaadhal": "romantic love relationship",
    "kathal": "romantic love relationship",
    "crush": "romantic love attraction",
    "proposal": "romantic love forever",
    "wedding": "romantic love marriage forever",
    "marriage": "romantic love marriage forever",
    "girlfriend": "romantic love relationship",
    "boyfriend": "romantic love relationship",
    "valentine": "romantic love romance",
    "miss": "longing love emotional memories",
    "missing": "longing love emotional memories",
    # sad
    "sogam": "sad pain emotional",
    "soham": "sad pain emotional",
    "sogama": "sad pain emotional",
    "feel": "emotional",
    "feeling": "emotional",
    "cry": "sad pain heartbreak emotional",
    "crying": "sad pain heartbreak emotional",
    "tears": "sad pain heartbreak emotional",
    "breakup": "breakup heartbreak pain memories",
    "pirivu": "breakup heartbreak pain",
    "ex": "breakup heartbreak memories",
    "alone": "loneliness sad emotional",
    "lonely": "loneliness sad emotional",
    "thanimai": "loneliness sad emotional",
    "depressed": "sad pain loneliness",
    "hurt": "pain heartbreak sad",
    # happy / dance
    "santhosham": "happy fun celebration",
    "magizhchi": "happy fun celebration",
    "joy": "happy fun celebration",
    "party": "party dance celebration fun",
    "kuthu": "dance party energetic celebration mass",
    "mass": "mass dance energetic power",
    "dancing": "dance party fun energetic",
    "festival": "celebration folk fun",
    "birthday": "party celebration fun happy",
    "friends": "friends fun celebration nostalgia",
    "friendship": "friends fun celebration nostalgia",
    "nanban": "friends fun celebration",
    # power / motivation
    "kovam": "anger fight power",
    "angry": "anger fight power struggle",
    "gym": "workout energy power motivation",
    "workout": "workout energy power motivation",
    "exercise": "workout energy power motivation",
    "run": "energy power motivation",
    "win": "success power motivation confidence",
    "success": "success power motivation confidence",
    "motivation": "motivation power confidence",
    "motivated": "motivation power confidence",
    "study": "motivation hope positive",
    "exam": "motivation hope positive",
    "fight": "fight struggle power",
    # calm / family
    "calm": "soft calm melody",
    "relax": "soft calm melody",
    "sleep": "soft calm lullaby melody",
    "peace": "soft calm melody",
    "amma": "family love lullaby emotional",
    "appa": "family love emotional",
    "family": "family love lullaby emotional",
    "rain": "rain romance melody",
    "mazhai": "rain romance melody",
    "night": "night melody emotional",
}

MOODS = ["Romantic", "Sad", "Happy", "Power", "Emotional"]
MOOD_COLORS = {
    "Romantic": "#FF5C7A",
    "Sad": "#6C8CFF",
    "Happy": "#FFC233",
    "Power": "#FF8A3D",
    "Emotional": "#B58CFF",
}


def normalise(token: str) -> str:
    """very small stemmer so 'dancing', 'songs', 'sadness' still match."""
    for suffix in ("ing", "ness", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def expand_query(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    extra = []
    for t in tokens:
        for candidate in {t, normalise(t)}:
            if candidate in SYNONYMS:
                extra.append(SYNONYMS[candidate])
    # original words + expansion (expansion repeated so intent wins)
    return " ".join(tokens + extra + extra)


def detect_moods(text: str):
    """Which of our moods does the person seem to be asking for?"""
    lowered = expand_query(text)
    return {m for m in songs["mood"].unique() if m.lower() in lowered.split()}


def recommend(query: str, limit: int = 8):
    expanded = expand_query(query)
    if not expanded.strip():
        return []

    user_vec = tfidf.transform([expanded])
    scores = cosine_similarity(user_vec, matrix)[0].copy()

    # small boost when the song's mood is exactly what was asked for
    wanted = detect_moods(query)
    if wanted:
        scores += songs["mood"].isin(wanted).to_numpy().astype(float) * 0.08

    order = scores.argsort()[::-1]
    best = scores[order[0]]
    if best < 0.05:
        return []

    query_words = set(expanded.split())
    results = []
    for idx in order:
        if scores[idx] < max(0.05, best * 0.35):
            break
        row = songs.iloc[idx]
        matched = [
            w for w in dict.fromkeys(row["keywords"].split()) if w in query_words
        ][:4]
        search = quote_plus(f"{row['song']} {row['artist']}")
        results.append(
            {
                "song": row["song"],
                "artist": row["artist"],
                "genre": row["genre"],
                "mood": row["mood"],
                "color": MOOD_COLORS.get(row["mood"], "#FFC233"),
                "match": int(min(98, round(scores[idx] / best * 100))),
                "why": matched,
                "spotify": f"https://open.spotify.com/search/{search}",
                "youtube": f"https://www.youtube.com/results?search_query={search}",
            }
        )
        if len(results) == limit:
            break
    return results


@app.route("/", methods=["GET"])
def home():
    query = request.args.get("q", "").strip()[:300]
    results = recommend(query) if query else []
    return render_template(
        "index.html",
        query=query,
        results=results,
        searched=bool(query),
        moods=MOODS,
        mood_colors=MOOD_COLORS,
        total=len(songs),
    )


if __name__ == "__main__":
    app.run(debug=True)
