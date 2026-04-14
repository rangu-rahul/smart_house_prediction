import pickle
import os

print("🚀 Script Started")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, 'ml_models', 'house_price_model.pkl')
location_path = os.path.join(BASE_DIR, 'ml_models', 'location_mapping.pkl')

# Load model
with open(model_path, 'rb') as f:
    model = pickle.load(f)

# Load location mapping
with open(location_path, 'rb') as f:
    location_map = pickle.load(f)

print("✅ Model Loaded Successfully\n")

# Model type
print("🔹 Model Type:", type(model))

# Parameters
if hasattr(model, 'get_params'):
    print("\n🔹 Model Parameters:")
    print(model.get_params())

# Feature Importance
if hasattr(model, 'feature_importances_'):
    print("\n🔹 Feature Importance:")
    print(model.feature_importances_)

# Location mapping
print("\n🔹 Location Mapping Sample:")
print(list(location_map.items())[:5])



sample = [[1200, 2, 2, 5654000, 80, 0.3, 1, 0]]  # adjust features

prediction = model.predict(sample)

print("\n💰 Predicted Price:", prediction)


