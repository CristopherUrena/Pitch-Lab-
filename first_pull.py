# Import the statcast tool from pybaseball. 
# It downloads MLB pitch-by-pitch data from Baseball Savant.
from pybaseball import statcast

# Download every pitch thrown on July 4, 2025. 
# start_dt and end_dt are set for the day to pull the data. 
data = statcast(start_dt= "2025-07-04", end_dt = "2025-07-04")
# How many pitches we got back
print(len(data),"pitches")

# Show the first 5 rows to see what the data looks like. 
print(data.head())

# Count many times each pitch type was thrown 
# FF = four-seam fastball, SL = slider, FC = cutter, CH = Changeup , CU = Curveball 
print(data["pitch_type"].value_counts())

#Average Speed for each pitch type, slowes to fastes: 
# 1. groupby("pitch_type") puts the pitches into one pile per pitch type 
# 2. ["release_speed"] looks only at how fast the ball left the hand (mph)
# 3. Take the average speed of each pile 
# 4. .sort_values() lines them up from slowest to fastest 
print(data.groupby("pitch_type")["release_speed"].mean().sort_values())