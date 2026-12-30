# Import the statcast tool from pybaseball. 
# It downloads MLB pitch-by-pitch data from Baseball Savant.
from pybaseball import statcast





# Pull every pitch for the 2026 season with spring training included. 
# start_dt and end_dt are set for the day to pull the data. 
data = statcast(start_dt= "2026-03-01", end_dt = "2026-10-01")

# Keep only regular season games ("R")
# game_type is "S" for spring training and the other for playoffs

data = data[data["game_type"] == "R"]

# Keep only the columns we need
columns = [
    "player_name", "pitch_type", "pitch_name",
    "release_speed", "release_spin_rate", "pfx_x", "pfx_z",
    "release_extension", "release_pos_x", "release_pos_z", "spin_axis",
    "game_date",
    
    #Situation data 
    "balls", "strikes","outs_when_up", "inning",
    "stand", "on_1b", "on_2b", "on_3b" ,
    #lets me put the pitches in the order they were thrown
    "game_pk", "at_bat_number", "pitch_number",
]
data = data[columns]

# Save the data for train_model and pitch_counts
data.to_csv("pitch_data.csv", index = False)
print("Saved", len(data), "pitches to pitch_data.csv")