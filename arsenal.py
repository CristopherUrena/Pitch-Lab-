# pandas lets us filter and summarize the table
import pandas as pd
# difflib finds names that are close to what was typed (for typos)
import difflib

# Load the full-season pitch data
data = pd.read_csv("pitch_data.csv")


def clean(text):
    # Make a name easy to compare: lowercase, no commas, split into words.
    # "Webb, Logan" -> ["webb", "logan"]   "Logan Webb" -> ["logan", "webb"]
    return text.lower().replace(",", " ").split()


name = input("Pitcher name: ")
typed_words = clean(name)

# Every unique pitcher name in the data, so we check each name once
all_names = data["player_name"].dropna().unique()

# A name matches if EVERY typed word is in it, in any order
matches = [n for n in all_names if all(w in clean(n) for w in typed_words)]

if not matches:
    # No match, maybe a typo. Turn "Webb, Logan" into "logan webb"
    # and suggest the 3 closest names (at least 60% similar).
    readable = {" ".join(reversed(n.split(", "))).lower(): n for n in all_names}
    close = difflib.get_close_matches(name.lower(), readable.keys(), n=3, cutoff=0.6)
    if close:
        print("No exact match. Did you mean:", ", ".join(readable[c] for c in close))
    else:
        print("No pitcher found with that name.")
    exit()

# Keep only the matched pitcher's pitches
pitcher = data[data["player_name"].isin(matches)]
print("\nMatched:", ", ".join(matches))

# Summarize each pitch type he throws:
# count = how many, avg_speed = mph, avg_spin = rpm
arsenal = pitcher.groupby("pitch_name").agg(
    count=("pitch_name", "size"),
    avg_speed=("release_speed", "mean"),
    avg_spin=("release_spin_rate", "mean"),
)

# Usage % = share of all his pitches that were this type
arsenal["usage_%"] = arsenal["count"] / arsenal["count"].sum() * 100

# Most-used pitch first, rounded so it reads cleanly
arsenal = arsenal.sort_values("count", ascending=False).round(1)
print(arsenal.to_string())