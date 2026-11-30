import pandas as pd
import numpy as np

# Generates 6000 synthetic records and saves them to dataset.csv
np.random.seed(42)
records = 6000
data = []

for _ in range(records):
    rainfall = np.random.randint(0, 201)
    river_level = round(np.random.uniform(1, 10), 2)
    vibration = round(np.random.uniform(0, 5), 2)
    temperature = np.random.randint(20, 46)
    humidity = np.random.randint(30, 101)

    score = 0
    if rainfall > 120:
        score += 1
    if river_level > 7:
        score += 1
    if vibration > 3.5:
        score += 1
    if temperature > 38:
        score += 1
    if humidity > 90:
        score += 1

    disaster = 1 if score >= 2 else 0
    data.append([rainfall, river_level, vibration, temperature, humidity, disaster])

df = pd.DataFrame(data, columns=[
    "rainfall", "river_level", "vibration", "temperature", "humidity", "disaster"
])
df.to_csv("dataset.csv", index=False)

print("Dataset Created Successfully")
print(df.head())
print("\nTotal Records:", len(df))
