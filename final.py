import pandas as pd
import numpy as np
import pickle

# Load dataseta
matches = pd.read_csv("data/archive (3)/matches.csv")
deliveries = pd.read_csv("data/archive (3)/deliveries.csv")

# Merge datasets
df = deliveries.merge(matches, left_on='match_id', right_on='id')

# Keep only 1st innings
df = df[df['inning'] == 1]

# Create features
df['current_score'] = df.groupby('id')['total_runs'].cumsum()
df['balls_left'] = 120 - (df['over']*6 + df['ball'])
df['wickets'] = df.groupby('id')['player_dismissed'].transform(lambda x: x.notnull().cumsum())
# Run rate
df['crr'] = df['current_score'] / ( (120 - df['balls_left']) / 6 )
# Final score (target)
final_df = df.groupby('id').sum()['total_runs'].reset_index()
final_df.columns = ['id', 'final_score']

df = df.merge(final_df, on='id')

# Select useful columns ONLY
df = df[['batting_team','bowling_team','venue','current_score','balls_left','wickets','crr','final_score']]

# Remove nulls
df.dropna(inplace=True)

# Encode categorical
df = pd.get_dummies(df, columns=['batting_team','bowling_team','venue'])

# Split
X = df.drop('final_score', axis=1)
y = df['final_score']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Model
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import mean_absolute_error
pred = model.predict(X_test)
print("✅ MAE:", mean_absolute_error(y_test, pred))

# Save model + columns
pickle.dump(model, open("ipl_model.pkl","wb"))
pickle.dump(X.columns, open("columns.pkl","wb"))

print("🎯 Improved model saved!")