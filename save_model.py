# save_model.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load the dataset
house_data = pd.read_excel('data/regression_data.xls')

# Preprocessing the dataset
house_processed = house_data.copy()

# Drop irrelevant columns 
columns_to_drop = ['id', 'date', 'zipcode']
house_processed = house_processed.drop(columns_to_drop, axis=1)

# Feature engineering
house_processed['house_age'] = 2015 - house_processed['yr_built']
house_processed['is_renovated'] = (house_processed['yr_renovated'] > 0).astype(int)
house_processed['living_space_ratio'] = house_processed['sqft_living'] / house_processed['sqft_lot']
house_processed['has_basement'] = (house_processed['sqft_basement'] > 0).astype(int)
house_processed['above_ground_ratio'] = house_processed['sqft_above'] / house_processed['sqft_living']
house_processed['luxury_score'] = house_processed['grade'] * house_processed['condition']

# Prepare features and target
X = house_processed.drop(['price'], axis=1)
y = house_processed['price']

# Train the final model 
final_model = RandomForestRegressor(n_estimators=650, max_depth=20, random_state=42, n_jobs=-1)
final_model.fit(X, y)

# Save the model and feature names
joblib.dump(final_model, 'house_price_model.pkl')
joblib.dump(list(X.columns), 'feature_names.pkl')

print("Model saved successfully!")
print(f"Model features: {list(X.columns)}")