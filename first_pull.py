from pybaseball import statcast

data = statcast(start_dt= "2025-07-04", end_dt = "2025-07-04")
print(len(data),"pitches")
print(data.head())

print(data["pitch_type"].value_counts())