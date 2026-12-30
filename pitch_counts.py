import pandas as pd 

#saved data
data =pd.read_csv("pitch_data.csv")

# player_name is the pitchers name 
# pitch_name is the pitch they threw 
data = data.dropna(subset = ["player_name", "pitch_name"])

# count how many of each pitch every pitcher threw. 
counts = data.groupby(["pitch_name", "player_name"]).size().reset_index(name = "count")

# For each pitch type, print the top 5 pitchers who threw it the most
for pitch, group in counts.groupby("pitch_name"):
    top5 = group.sort_values("count", ascending =False).head(5)
    print("\n=== Most", pitch + "s ===")
    print(top5[["player_name", "count"]].to_string(index=False))