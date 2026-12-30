import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("pitch_data.csv")


def clean(text):
    # lowercase, no commas, split into words (same trick as arsenal.py)
    return text.lower().replace(",", " ").split()


# --- Find the pitcher (only ONCE) ---
name = input("Pitcher name: ")
typed = clean(name)
names = data["player_name"].dropna().unique()
matches = [n for n in names if all(w in clean(n) for w in typed)]
if not matches:
    print("No pitcher found with that name.")
    exit()
pitcher = data[data["player_name"].isin(matches)].copy()
print("Pitcher:", ", ".join(matches))

# --- Put pitches in the order they were thrown ---
pitcher = pitcher.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])

# Previous pitch, and the one before that, in the same at-bat
at_bat = pitcher.groupby(["game_pk", "at_bat_number"])["pitch_type"]
pitcher["prev_pitch"] = at_bat.shift(1).fillna("NONE")
pitcher["prev_pitch_2"] = at_bat.shift(2).fillna("NONE")

# The count as one label, like "0-2" or "3-1"
pitcher["count"] = pitcher["balls"].astype(str) + "-" + pitcher["strikes"].astype(str)

# Runners: player ID or blank -> 1 or 0
for base in ["on_1b", "on_2b", "on_3b"]:
    pitcher[base] = pitcher[base].notna().astype(int)

# Lefty batter = 1, righty = 0
pitcher["batter_lefty"] = (pitcher["stand"] == "L").astype(int)

# Drop blanks and fake pitch types
pitcher = pitcher.dropna(subset=["pitch_type"])
pitcher = pitcher[~pitcher["pitch_type"].isin(["PO", "UN"])]

# --- The clues (check: a comma after EVERY name) ---
features = [
    "balls", "strikes", "outs_when_up", "inning", "pitch_number",
    "on_1b", "on_2b", "on_3b", "batter_lefty",
    "prev_pitch", "prev_pitch_2", "count",
]

# Text columns -> 0/1 columns the model can read
X = pd.get_dummies(pitcher[features], columns=["prev_pitch", "prev_pitch_2", "count"])
y = pitcher["pitch_type"]

# --- Split by GAME: learn from his earlier games, test on his latest 20% ---
# A random split would let the model study pitches from the same games it's tested on.
# (pitcher is already sorted by date, so games is oldest -> newest)
games = pitcher["game_pk"].unique()
if len(games) < 2:
    print("Need at least 2 games to train and test. Found:", len(games))
    exit()
n_test = max(1, round(len(games) * 0.2))
is_test = pitcher["game_pk"].isin(games[-n_test:])

X_train, X_test = X[~is_test], X[is_test]
y_train, y_test = y[~is_test], y[is_test]

# max_depth=8 keeps trees simple so it learns patterns instead of memorizing
model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# Baseline: always guess his favorite pitch, picked from the training games only
favorite = y_train.value_counts().idxmax()
baseline = (y_test == favorite).mean()

# Top 2: was the real pitch one of its 2 best guesses?
probs = model.predict_proba(X_test)
top2_names = model.classes_[np.argsort(probs, axis=1)[:, -2:]]
top2 = np.mean([actual in guesses for actual, guesses in zip(y_test, top2_names)])

print("Pitches used:", len(pitcher))
print("Trained on", len(games) - n_test, "earlier games, tested on the latest", n_test)
print("Model accuracy:   ", round(accuracy * 100, 1), "%")
print("Top-2 accuracy:   ", round(top2 * 100, 1), "%")
print("Always-guess-his-favorite baseline:", round(baseline * 100, 1), "%")