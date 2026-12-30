#pandas reads the CSV file into a table 
#scikit-learn gives a read-made model and helpers

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the pitches 
data = pd.read_csv("pitch_data.csv")

#  Pick the features the model gets to look at: 
# I can be speed, spin, and how much vertical and horizontal break it has (pfx_x) & (Pfx_z)

# More clues for the model: 
# release_extension = how far in front of the rubber the pitcher lets go 
#release_pos_x / _z = where the hand is at release
#spin_axis          = the direction the ball spins 
features = ["release_speed", "release_spin_rate", "pfx_x", "pfx_z", "release_extension", "release_pos_x", "release_pos_z",  "spin_axis"]

# Keep only the columns we need, and drop rows with missing values. 
data = data[features + ["pitch_type"]].dropna()

data = data[~data["pitch_type"].isin(["PO", "UN"])]

# Clues = the clues , Right_answer = the right answer (the pitch type)
Clues = data[features]
Rightansr = data["pitch_type"]

# Split the data : 80% to learn from, 20% hidden away to test it later. 
# Testing on pitches it never saw shows if it really learned, or just memorized. 
Clues_train, Clues_test , Rightansr_train , Rightansr_test = train_test_split(Clues , Rightansr, test_size=0.2, random_state=42)

# Create the model using a random forest
model  = RandomForestClassifier(n_estimators= 100, random_state= 42)

# Train the model
model.fit(Clues_train, Rightansr_train)

# guess the hidden 20% and compare to the real answers 
predictions = model.predict(Clues_test)
accuracy = accuracy_score(Rightansr_test, predictions)

print("Pitches used:", len(data))
print("Accuracy on unseen pitches:", round(accuracy * 100, 1),"%")

# Shows how well the model does on each pitch type, not just overall. 
# precision = when it guess this pitch, how often was it right? 
# recall = of all real pitches of this type, how many did it caught? 
# support = how many of that putch were in the hidden test set 

from sklearn.metrics import classification_report 
print(classification_report(Rightansr_test, predictions, zero_division = 0))

