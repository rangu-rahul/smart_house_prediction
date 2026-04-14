from django.shortcuts import render, redirect
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages  # <--- Critical for alerts
import pandas as pd
import pickle
import os
import requests
import folium
from django.contrib.auth.models import User
from .forms import UserRegistrationForm
from .models import HousePrediction

# 1. CONFIGURATION & API KEYS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'ml_models', 'house_price_model.pkl')
MAPPING_PATH = os.path.join(BASE_DIR, 'ml_models', 'location_mapping.pkl')
AQI_CSV_PATH = os.path.join(BASE_DIR, 'ml_models', 'hyderabad_aqi_dataset.csv')

#  KEEP YOUR API KEYS
OWM_API_KEY = "94fb5eb0247a60c4e3ec7b41c4a1c493"
GOOGLE_MAPS_API_KEY = "AIzaSyCwZoJn3fD-jY8D6i-jUyv1r9CEGfxi1mU"
IT_HUB_LAT = 17.4435
IT_HUB_LON = 78.3772

# All major Hyderabad IT Hubs with coordinates
IT_HUBS = [
    {'name': 'Hitech City',    'icon': '💻', 'lat': 17.4435, 'lon': 78.3772},
    {'name': 'Gachibowli',     'icon': '🏢', 'lat': 17.4375, 'lon': 78.3483},
    {'name': 'Madhapur',       'icon': '🏙️', 'lat': 17.4400, 'lon': 78.3900},
    {'name': 'Kondapur',       'icon': '🖥️', 'lat': 17.4600, 'lon': 78.3600},
    {'name': 'Uppal IT Park',  'icon': '🏗️', 'lat': 17.4050, 'lon': 78.5597},
    {'name': 'Begumpet',       'icon': '✈️', 'lat': 17.4432, 'lon': 78.4648},
]

# HARDCODED COORDINATES for all Hyderabad areas (guaranteed correct locations)
HYDERABAD_COORDS = {
    "Banjara Hills":    (17.4156, 78.4479),
    "Jubilee Hills":    (17.4241, 78.4071),
    "Hitech City":      (17.4435, 78.3772),
    "Kukatpally":       (17.4849, 78.3997),
    "Miyapur":          (17.4939, 78.3600),
    "Begumpet":         (17.4432, 78.4648),
    "Uppal":            (17.4003, 78.5598),
    "LB Nagar":         (17.3457, 78.5543),
    "Madhapur":         (17.4400, 78.3900),
    "Gachibowli":       (17.4375, 78.3483),
    "Kondapur":         (17.4600, 78.3600),
    "Manikonda":        (17.4019, 78.3897),
    "Narsingi":         (17.3944, 78.3552),
    "Patancheru":       (17.5348, 78.2640),
    "Secunderabad":     (17.4399, 78.4983),
    "Dilsukhnagar":     (17.3688, 78.5278),
    "Ameerpet":         (17.4374, 78.4483),
    "Somajiguda":       (17.4272, 78.4604),
    "Mehdipatnam":      (17.3929, 78.4416),
    "Tolichowki":       (17.4011, 78.4264),
    "Nizampet":         (17.5018, 78.3814),
    "Kompally":         (17.5448, 78.4605),
    "Shamshabad":       (17.2473, 78.4290),
    "Hayathnagar":      (17.3320, 78.6071),
    "Alwal":            (17.5010, 78.5098),
    "Bowenpally":       (17.4786, 78.4949),
    "Nagole":           (17.3980, 78.5630),
    "Kapra":            (17.4718, 78.5576),
    "Malkajgiri":       (17.4482, 78.5263),
    "Sainikpuri":       (17.4774, 78.5514),
    "Vanasthalipuram":  (17.3359, 78.5452),
    "Nacharam":         (17.4125, 78.5467),
    "Boduppal":         (17.4249, 78.5771),
    "Ghatkesar":        (17.4489, 78.6874),
    "Medchal":          (17.6280, 78.4819),
    "Shamirpet":        (17.5694, 78.5536),
    "Balanagar":        (17.4780, 78.4355),
    "Moosapet":         (17.4643, 78.4337),
    "Erragadda":        (17.4546, 78.4341),
    "Nampally":         (17.3900, 78.4700),
    "Abids":            (17.3940, 78.4753),
    "Lakdikapul":       (17.3965, 78.4666),
    "Khairatabad":      (17.4182, 78.4561),
    "Panjagutta":       (17.4254, 78.4529),
    "Himayatnagar":     (17.4048, 78.4783),
    "Narayanaguda":     (17.3955, 78.4887),
    "Malakpet":         (17.3696, 78.4956),
    "Charminar":        (17.3616, 78.4747),
    "Falaknuma":        (17.3250, 78.4638),
    "Langar Houz":      (17.3600, 78.4451),
    "Old Bowenpally":   (17.4849, 78.5010),
    "Quthbullapur":     (17.5360, 78.4300),
    "Chintal":          (17.5000, 78.4165),
    "Suraram":          (17.5330, 78.4480),
    "Bachupally":       (17.5380, 78.3750),
    "Nizampet Road":    (17.5085, 78.3950),
    "Maheswaram":       (17.2680, 78.5160),
    "Attapur":          (17.3730, 78.4290),
    "Rajendra Nagar":   (17.3360, 78.4380),
    "Bandlaguda":       (17.3240, 78.4730),
    "Kothapet":         (17.3610, 78.5390),
    "Film Nagar":       (17.4100, 78.4350),
    "Malkajgiri":       (17.4482, 78.5263),
    "Quthbullapur":     (17.5360, 78.4300),
}

# CRIME DATASET (Curated mapping for Hyderabad Areas)
CRIME_DATASET = {
    # Premium/IT Zones (Highly Safe)
    "Banjara Hills": {"score": 92, "level": "Low", "desc": "Premium residential area with heavy patrolling and high CCTV coverage.", "model_val": 1},
    "Jubilee Hills": {"score": 94, "level": "Low", "desc": "Exclusive neighborhood, private security, extremely safe.", "model_val": 1},
    "Hitech City": {"score": 88, "level": "Low", "desc": "Corporate IT hub, 24/7 security, very safe but high traffic.", "model_val": 1},
    "Gachibowli": {"score": 86, "level": "Low", "desc": "Major tech corridor, well-lit and secure at all hours.", "model_val": 1},
    "Madhapur": {"score": 85, "level": "Low", "desc": "Busy IT sector with constant police presence.", "model_val": 1},
    "Kondapur": {"score": 84, "level": "Low", "desc": "Safe residential zone favored by IT professionals.", "model_val": 1},
    "Somajiguda": {"score": 82, "level": "Low", "desc": "Central commercial area, generally safe.", "model_val": 1},
    "Begumpet": {"score": 80, "level": "Low", "desc": "Important transit hub, well guarded.", "model_val": 3},
    "Panjagutta": {"score": 79, "level": "Low", "desc": "High commercial activity, constant movement makes it safe.", "model_val": 2},
    "Khairatabad": {"score": 81, "level": "Low", "desc": "Government & commercial zone, good security.", "model_val": 2},
    "Manikonda": {"score": 78, "level": "Moderate", "desc": "Rapidly developing, largely safe residential area.", "model_val": 2},
    
    # Moderate/Residential Zones (Good Safety)
    "Kukatpally": {"score": 75, "level": "Moderate", "desc": "Dense residential, mostly safe with scattered petty thefts.", "model_val": 3},
    "Miyapur": {"score": 73, "level": "Moderate", "desc": "Growing residential suburb, improving security infrastructure.", "model_val": 3},
    "Secunderabad": {"score": 76, "level": "Moderate", "desc": "Cantonment proximity adds security, bustling commercial areas.", "model_val": 2},
    "Dilsukhnagar": {"score": 74, "level": "Moderate", "desc": "Very crowded, beware of pickpocketing, but violent crime is rare.", "model_val": 4},
    "LB Nagar": {"score": 73, "level": "Moderate", "desc": "Major transit point, active police presence.", "model_val": 4},
    "Ameerpet": {"score": 70, "level": "Moderate", "desc": "Student hub, very crowded, petty crimes occur occasionally.", "model_val": 4},
    "Mehdipatnam": {"score": 69, "level": "Moderate", "desc": "Major bus hub, bustling crowds, standard precautions needed.", "model_val": 4},
    "Nizampet": {"score": 74, "level": "Moderate", "desc": "Family-friendly suburban area, generally safe.", "model_val": 3},
    "Kompally": {"score": 77, "level": "Low", "desc": "Peaceful suburb on the highway, good safety record.", "model_val": 2},
    "Sainikpuri": {"score": 85, "level": "Low", "desc": "Retired military personnel area, very peaceful and safe.", "model_val": 1},
    "Malkajgiri": {"score": 70, "level": "Moderate", "desc": "Old residential area, mostly safe but highly congested.", "model_val": 4},
    
    # Busy / Lower scores
    "Charminar": {"score": 60, "level": "High", "desc": "Extremely crowded historic center, high risk of pickpocketing.", "model_val": 5},
    "Falaknuma": {"score": 62, "level": "High", "desc": "Older parts of the city with narrow lanes and less camera surveillance.", "model_val": 5},
    "Patancheru": {"score": 65, "level": "Moderate", "desc": "Industrial belt, less residential security at night.", "model_val": 4},
    "Erragadda": {"score": 66, "level": "Moderate", "desc": "Busy commercial/residential mix.", "model_val": 4},
    
    # Default for remaining
    "Default": {"score": 72, "level": "Moderate", "desc": "Standard urban safety level, exercise normal precautions.", "model_val": 3}
}

# HARDCODED FACILITIES — Real names for all Hyderabad areas
# Format: area → {metro_name, metro_km, hospital_name, hosp_km, school_name, sch_km, mall_name, mall_km}
HYDERABAD_FACILITIES = {
    "Banjara Hills":    {"metro": ("Ameerpet Metro", 2.1),      "hospital": ("Apollo Hospitals Jubilee Hills", 1.4), "school": ("Meridian School", 0.9),           "mall": ("City Centre Mall", 1.8)},
    "Jubilee Hills":    {"metro": ("Jubilee Hills Check Post Metro", 0.8), "hospital": ("Care Hospitals Jubilee Hills", 1.1), "school": ("Delhi Public School", 1.2), "mall": ("City Centre Mall", 2.1)},
    "Hitech City":      {"metro": ("Hitech City Metro", 0.4),   "hospital": ("Continental Hospitals", 1.8),          "school": ("Oakridge International School", 2.1), "mall": ("Inorbit Mall", 1.5)},
    "Gachibowli":       {"metro": ("Raidurg Metro", 1.2),       "hospital": ("AIG Hospitals", 2.2),                  "school": ("Chirec Public School", 1.5),       "mall": ("Inorbit Mall", 3.0)},
    "Madhapur":         {"metro": ("Durgam Cheruvu Metro", 1.0),"hospital": ("Medicover Hospitals", 1.7),            "school": ("Vibgyor High School", 1.2),        "mall": ("Sarath City Capital Mall", 2.5)},
    "Kondapur":         {"metro": ("KPHB Metro", 2.5),          "hospital": ("Sunshine Hospitals", 2.0),             "school": ("Indus International School", 1.8), "mall": ("Sarath City Capital Mall", 3.1)},
    "Kukatpally":       {"metro": ("KPHB Metro", 0.6),          "hospital": ("Citizens Hospital", 1.5),              "school": ("Silver Oaks School", 1.1),         "mall": ("Sarath City Capital Mall", 2.2)},
    "Miyapur":          {"metro": ("Miyapur Metro", 0.5),       "hospital": ("Medicover Hospitals Miyapur", 2.1),    "school": ("P Obul Reddy Public School", 1.4), "mall": ("Manjeera Mall", 3.5)},
    "Ameerpet":         {"metro": ("Ameerpet Metro", 0.3),      "hospital": ("Yashoda Hospitals Ameerpet", 0.8),     "school": ("Bhashyam Public School", 0.7),     "mall": ("Panjagutta Metro Mall", 1.5)},
    "Begumpet":         {"metro": ("Begumpet Metro", 0.4),      "hospital": ("KIMS Hospitals Secunderabad", 2.1),    "school": ("Hyderabad Public School", 1.2),    "mall": ("Westside Begumpet", 0.9)},
    "Secunderabad":     {"metro": ("Secunderabad East Metro", 1.1), "hospital": ("KIMS Hospitals", 1.5),             "school": ("St. Ann's High School", 0.8),      "mall": ("Big C Mall Secunderabad", 1.2)},
    "Dilsukhnagar":     {"metro": ("Dilsukhnagar Metro", 0.3),  "hospital": ("Care Hospitals Dilsukhnagar", 0.7),   "school": ("BGS National Public School", 0.9), "mall": ("Dilsukhnagar Shopping Complex", 0.5)},
    "LB Nagar":         {"metro": ("LB Nagar Metro", 0.4),      "hospital": ("KIMS Hospitals LB Nagar", 1.2),       "school": ("Alphores High School", 0.8),       "mall": ("LB Nagar Mall", 0.6)},
    "Uppal":            {"metro": ("Uppal Metro", 0.5),         "hospital": ("Sunshine Hospitals Uppal", 1.1),       "school": ("Gowtham Model School", 0.9),       "mall": ("Uppal Shopping Centre", 0.8)},
    "Nagole":           {"metro": ("Nagole Metro", 0.4),        "hospital": ("Ankura Hospitals Nagole", 1.0),        "school": ("DPS Nacharam", 1.8),               "mall": ("Forum Mall Uppal", 3.2)},
    "Manikonda":        {"metro": ("Raidurg Metro", 3.2),       "hospital": ("Apollo Cradle & Children's Hospital", 2.5), "school": ("Pathways World School", 2.1), "mall": ("Pista House Manikonda", 1.0)},
    "Narsingi":         {"metro": ("Raidurg Metro", 4.5),       "hospital": ("Continental Hospitals", 5.2),          "school": ("Chirec Public School", 4.0),       "mall": ("Inorbit Mall", 6.1)},
    "Somajiguda":       {"metro": ("Ameerpet Metro", 1.0),      "hospital": ("CARE Hospitals Somajiguda", 0.6),      "school": ("Meridian School", 1.4),            "mall": ("GVK One Mall", 2.0)},
    "Khairatabad":      {"metro": ("Khairatabad Metro", 0.4),   "hospital": ("Nizam's Institute NIMS", 0.8),         "school": ("St. Ann's High School", 1.1),      "mall": ("Westside Begumpet", 2.2)},
    "Panjagutta":       {"metro": ("Panjagutta Metro", 0.3),    "hospital": ("Apollo Hospitals Jubilee Hills", 2.2), "school": ("Bhavan's Vivekananda College", 0.6), "mall": ("GVK One Mall", 1.4)},
    "Mehdipatnam":      {"metro": ("Mehdipatnam Metro", 0.4),   "hospital": ("Mahavir Hospitals", 0.9),              "school": ("Momin Public School", 0.7),        "mall": ("Mehdipatnam Shopping Area", 0.5)},
    "Tolichowki":       {"metro": ("Mehdipatnam Metro", 1.8),   "hospital": ("Citizens Hospital Tolichowki", 1.2),   "school": ("The Shri Ram Universal School", 1.5), "mall": ("GVK One Mall", 3.5)},
    "Himayatnagar":     {"metro": ("Narayanaguda Metro", 0.8),  "hospital": ("Fernandez Hospital", 1.2),             "school": ("Hyderabad Grammar School", 0.9),   "mall": ("KLM Mall", 1.8)},
    "Narayanaguda":     {"metro": ("Narayanaguda Metro", 0.4),  "hospital": ("Government General Hospital", 1.1),    "school": ("Vidyaranya High School", 0.7),     "mall": ("KLM Mall", 1.5)},
    "Malakpet":         {"metro": ("Malakpet Metro", 0.4),      "hospital": ("Gandhi Hospital", 2.1),                "school": ("St. Xavier's High School", 0.8),   "mall": ("Malakpet Shopping Area", 0.6)},
    "Abids":            {"metro": ("Nampally Metro", 0.8),      "hospital": ("Osmania General Hospital", 1.0),       "school": ("Mahboob College", 0.9),            "mall": ("Paradise Food Court", 1.5)},
    "Nampally":         {"metro": ("Nampally Metro", 0.3),      "hospital": ("Owaisi Hospital", 0.7),                "school": ("Madrasa Aliya", 0.5),              "mall": ("Abids Shopping Area", 0.9)},
    "Lakdikapul":       {"metro": ("Khairatabad Metro", 0.8),   "hospital": ("NIMS Hospital", 1.1),                  "school": ("Loyola Academy", 1.5),             "mall": ("GVK One Mall", 2.5)},
    "Charminar":        {"metro": ("Charminar Metro", 0.5),     "hospital": ("Unani General Hospital", 0.8),         "school": ("MIM High School", 0.6),            "mall": ("Madina Shopping Centre", 0.4)},
    "Falaknuma":        {"metro": ("Falaknuma Metro", 0.6),     "hospital": ("Gandhi Hospital", 3.5),                "school": ("Jubilee High School", 1.1),        "mall": ("Madina Shopping Centre", 3.8)},
    "Nizampet":         {"metro": ("JNTU Metro", 1.8),          "hospital": ("Tridents Hospitals", 1.5),             "school": ("Delhi Public School Nizampet", 0.9), "mall": ("Manjeera Mall", 2.5)},
    "Kompally":         {"metro": ("JNTU Metro", 5.5),          "hospital": ("Aware Global Hospitals", 3.5),         "school": ("Suchitra Academy", 1.2),           "mall": ("Kompally Shopping Area", 0.8)},
    "Patancheru":       {"metro": ("Miyapur Metro", 8.2),       "hospital": ("Care Hospitals Patancheru", 2.1),      "school": ("Prakash Public School", 1.5),      "mall": ("Manjeera Mall", 8.5)},
    "Shamshabad":       {"metro": ("Raidurg Metro", 15.0),      "hospital": ("AIG Hospitals", 12.0),                 "school": ("Global International School", 2.5), "mall": ("Forum Mall", 14.0)},
    "Alwal":            {"metro": ("Secunderabad East Metro", 2.8), "hospital": ("KIMS Hospitals", 4.5),             "school": ("St. Joseph's High School", 1.2),   "mall": ("Alwal Shopping Area", 0.7)},
    "Bowenpally":       {"metro": ("JBS Metro", 1.5),           "hospital": ("Vasavi Hospital", 1.1),                "school": ("Saraswathi High School", 0.8),     "mall": ("Anantapur Mall", 2.5)},
    "Malkajgiri":       {"metro": ("Mettuguda Metro", 2.1),     "hospital": ("Malla Reddy Hospital", 1.4),           "school": ("Kendriya Vidyalaya", 1.1),         "mall": ("Malkajgiri Shopping Complex", 0.9)},
    "Sainikpuri":       {"metro": ("Mettuguda Metro", 3.5),     "hospital": ("Omega Hospital", 2.8),                 "school": ("Kendriya Vidyalaya Sainikpuri", 0.6), "mall": ("Sainikpuri Shopping Area", 0.8)},
    "Kapra":            {"metro": ("Tarnaka Metro", 3.8),       "hospital": ("Rainbow Children's Hospital", 4.5),    "school": ("Little Flower High School", 1.2),  "mall": ("Forum Mall Uppal", 4.5)},
    "Boduppal":         {"metro": ("Uppal Metro", 3.2),         "hospital": ("Sunshine Hospitals", 4.1),             "school": ("Vidyaranya High School Boduppal", 1.0), "mall": ("Forum Mall Uppal", 4.0)},
    "Ghatkesar":        {"metro": ("Uppal Metro", 5.8),         "hospital": ("Omega Hospitals Ghatkesar", 2.5),      "school": ("Narayana School Ghatkesar", 1.4),  "mall": ("Inorbit Mall", 12.0)},
    "Medchal":          {"metro": ("JBS Metro", 7.5),           "hospital": ("Yashodha Hospitals Medchal", 3.2),     "school": ("Sri Chaitanya School", 1.8),       "mall": ("Kompally Shopping Area", 5.5)},
    "Hayathnagar":      {"metro": ("LB Nagar Metro", 4.8),      "hospital": ("Yashoda Hospitals LB Nagar", 5.2),     "school": ("Alphores High School", 2.1),       "mall": ("LB Nagar Mall", 5.0)},
    "Vanasthalipuram":  {"metro": ("LB Nagar Metro", 2.5),      "hospital": ("Aware Global Hospitals", 2.8),         "school": ("DPS Nacharam", 3.5),               "mall": ("LB Nagar Mall", 3.0)},
    "Nacharam":         {"metro": ("Uppal Metro", 2.2),         "hospital": ("Kamineni Hospitals Nacharam", 1.5),    "school": ("DPS Nacharam", 0.6),               "mall": ("Forum Mall Uppal", 3.0)},
    "Balanagar":        {"metro": ("Balanagar Metro", 0.4),     "hospital": ("Medicover Hospitals Balanagar", 0.9),  "school": ("Vidyashram School", 1.2),          "mall": ("Manjeera Mall", 3.8)},
    "Moosapet":         {"metro": ("Moosapet Metro", 0.3),      "hospital": ("Citizens Hospital Moosapet", 1.1),     "school": ("Johnson Grammar School", 0.9),     "mall": ("Manjeera Mall", 2.5)},
    "Erragadda":        {"metro": ("Erragadda Metro", 0.4),     "hospital": ("Government Hospital Erragadda", 0.6),  "school": ("Bhashyam Public School", 1.2),     "mall": ("Manjeera Mall", 3.0)},
    "Kothapet":         {"metro": ("Dilsukhnagar Metro", 1.8),  "hospital": ("Ankura Hospital Kothapet", 1.2),       "school": ("Alphores High School", 1.5),       "mall": ("Dilsukhnagar Shopping", 2.0)},
    "Film Nagar":       {"metro": ("Jubilee Hills Check Post Metro", 1.2), "hospital": ("Apollo Hospitals", 2.0),    "school": ("Jubilee Hills Public School", 1.5), "mall": ("City Centre Mall", 2.8)},
    "Attapur":          {"metro": ("Mehdipatnam Metro", 1.5),   "hospital": ("Citizens Hospital", 2.0),              "school": ("Pragathi Model School", 1.1),      "mall": ("GVK One Mall", 4.0)},
    "Rajendra Nagar":   {"metro": ("Mehdipatnam Metro", 3.5),   "hospital": ("Southend Hospital", 1.8),              "school": ("Narayana School", 1.5),            "mall": ("GSM Mall", 2.2)},
    "Bandlaguda":       {"metro": ("Falaknuma Metro", 2.8),     "hospital": ("Government Maternity Hospital", 3.2),  "school": ("St. Vincent's High School", 2.1),  "mall": ("GSM Mall", 3.0)},
    "Langar Houz":      {"metro": ("Charminar Metro", 2.0),     "hospital": ("ESI Hospital", 1.5),                   "school": ("Government High School", 0.8),     "mall": ("Madina Shopping Centre", 2.2)},
    "Bachupally":       {"metro": ("Miyapur Metro", 3.5),       "hospital": ("Medicover Hospitals", 4.5),            "school": ("Bhashyam School Bachupally", 1.0), "mall": ("Manjeera Mall", 5.0)},
    "Chintal":          {"metro": ("JNTU Metro", 2.5),          "hospital": ("Rainbow Hospitals", 3.0),              "school": ("Alphores High School Chintal", 1.2), "mall": ("Manjeera Mall", 4.0)},
    "Maheswaram":       {"metro": ("Raidurg Metro", 12.5),      "hospital": ("Government Hospital Maheswaram", 2.0), "school": ("Sri Chaitanya School", 2.5),       "mall": ("Forum Mall", 13.0)},
}


try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(MAPPING_PATH, 'rb') as f:
        location_mapping = pickle.load(f)
    print("✅ ML Model & Mapping Loaded Successfully.")
except Exception as e:
    print(f"❌ Error Loading Model: {e}")
    model = None
    location_mapping = {}

# 2b. LOAD AQI DATASET FROM CSV
try:
    _aqi_df = pd.read_csv(AQI_CSV_PATH)
    # Build a fast lookup dict: { area_name: {aqi, aqi_level, pm2_5, pm10, no2, o3, so2, co, label} }
    AQI_DATASET = {
        row['area']: {
            'aqi':       float(row['aqi']),
            'aqi_level': int(row['aqi_level']),
            'label':     str(row['label']),
            'components': {
                'pm2_5': float(row['pm2_5']),
                'pm10':  float(row['pm10']),
                'no2':   float(row['no2']),
                'o3':    float(row['o3']),
                'so2':   float(row['so2']),
                'co':    float(row['co']),
            }
        }
        for _, row in _aqi_df.iterrows()
    }
    print(f"✅ AQI Dataset Loaded: {len(AQI_DATASET)} areas")
except Exception as e:
    print(f"⚠️ AQI Dataset load error: {e}")
    AQI_DATASET = {}

import math
import random

def get_nearby_facility_info(lat, lon, feature_type, api_key):
    """Fetches nearest facility name + distance using Places API and Haversine formula"""
    try:
        url = f"https://maps.googleapis.com/maps/api/place/nearbysearch/json?location={lat},{lon}&rankby=distance&type={feature_type}&key={api_key}"
        resp = requests.get(url, timeout=3).json()
        if resp['status'] == 'OK' and len(resp['results']) > 0:
            place     = resp['results'][0]
            place_name = place.get('name', '')
            place_lat  = place['geometry']['location']['lat']
            place_lon  = place['geometry']['location']['lng']

            R = 6371
            dLat = math.radians(place_lat - lat)
            dLon = math.radians(place_lon - lon)
            lat1 = math.radians(lat)
            lat2 = math.radians(place_lat)

            a    = math.sin(dLat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dLon/2)**2
            c    = 2 * math.asin(math.sqrt(a))
            dist = max(0.1, round(R * c * 1.3, 1))
            return place_name, dist
    except:
        pass

    # Fallback generic names + random distances
    fallbacks = {
        'school':        ('Nearby School',          round(random.uniform(0.5, 2.5), 1)),
        'subway_station':('Hyderabad Metro Station', round(random.uniform(1.0, 5.0), 1)),
        'hospital':      ('Nearby Hospital',         round(random.uniform(0.5, 3.5), 1)),
        'shopping_mall': ('Nearby Mall',             round(random.uniform(1.5, 6.0), 1)),
    }
    return fallbacks.get(feature_type, ('Nearby Facility', 2.5))

# 3. HELPER: FETCH LIVE DATA & COORDINATES
def get_live_smart_data(location):
    # Default Fallback Values
    aqi = 100
    commute = 30
    crime = 2
    flood = 0
    education = 7
    lat, lon = 17.3850, 78.4867  # Default to Hyderabad Center
    aqi_level = 5                 # OWM 1-5 scale
    aqi_components = {}           # Pollutant breakdown
    commute_km = 12.5
    landmarks_data = []
    facilities = {
        'dist_school': 1.5,    'school_name':   'Nearby School',
        'dist_metro':  3.0,    'metro_name':    'Hyderabad Metro Station',
        'dist_hospital': 2.0,  'hospital_name': 'Nearby Hospital',
        'dist_mall':   4.0,    'mall_name':     'Nearby Mall',
    }

    # A. Get coordinates — use hardcoded table first (100% accurate for Hyderabad areas)
    #    Fall back to OWM geocoding only if area not in our table
    if location in HYDERABAD_COORDS:
        lat, lon = HYDERABAD_COORDS[location]
        print(f"📍 Using hardcoded coords for {location}: ({lat}, {lon})")
    else:
        try:
            geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={location},Hyderabad,IN&limit=1&appid={OWM_API_KEY}"
            geo_resp = requests.get(geo_url, timeout=5).json()
            if geo_resp:
                # Validate: returned coords must be within Hyderabad bounding box
                g_lat = geo_resp[0].get('lat', 0)
                g_lon = geo_resp[0].get('lon', 0)
                if 16.8 <= g_lat <= 18.0 and 77.8 <= g_lon <= 79.2:
                    lat, lon = g_lat, g_lon
                    print(f"📍 OWM geocoded {location}: ({lat}, {lon})")
                else:
                    print(f"⚠️ OWM returned out-of-bounds coords for {location}, using defaults")
        except Exception as e:
            print(f"OWM geocoding error: {e}")

    # B. AQI — look up from CSV dataset first (gives unique per-area values)
    if location in AQI_DATASET:
        _aqi_row       = AQI_DATASET[location]
        aqi            = _aqi_row['aqi']
        aqi_level      = _aqi_row['aqi_level']
        aqi_components = _aqi_row['components']
        print(f"🌫️ CSV AQI for {location}: {aqi} ({_aqi_row['label']})")
    else:
        # Fallback: OWM live API for areas not in dataset
        try:
            aqi_url  = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={OWM_API_KEY}"
            aqi_resp = requests.get(aqi_url, timeout=5).json()
            aqi_level      = aqi_resp['list'][0]['main']['aqi']
            aqi_components = aqi_resp['list'][0]['components']
            p25  = aqi_components.get('pm2_5', 10)
            p10  = aqi_components.get('pm10',  20)
            _no2 = aqi_components.get('no2',   5)
            _o3  = aqi_components.get('o3',    5)
            aqi  = round((p25 * 1.8) + (p10 * 0.5) + (_no2 * 0.2) + (_o3 * 0.1) + (aqi_level * 5), 1)
            print(f"🌫️ OWM AQI (fallback) for {location}: {aqi}")
        except Exception as e:
            print(f"OWM AQI error: {e}")

    # C. Build per-request IT hub list — ALWAYS Haversine first (guaranteed values)
    it_hubs = []
    for h in IT_HUBS:
        dLat = math.radians(h['lat'] - lat)
        dLon = math.radians(h['lon'] - lon)
        a    = math.sin(dLat/2)**2 + math.cos(math.radians(lat)) * math.cos(math.radians(h['lat'])) * math.sin(dLon/2)**2
        km   = round(6371 * 2 * math.asin(math.sqrt(max(0, a))) * 1.3, 1)
        it_hubs.append({
            'name': h['name'],
            'icon': h['icon'],
            'lat':  h['lat'],
            'lon':  h['lon'],
            'km':   km,
            'min':  max(1, round(km / 0.4)),   # ~24 km/h avg urban speed
        })

    # Set default commute from closest hub (Haversine)
    _closest = min(it_hubs, key=lambda h: h['km'])
    commute    = _closest['min']
    commute_km = _closest['km']

    # D. Google Maps — try to upgrade hub distances + get landmark data
    try:
        hub_coords      = "|".join(f"{h['lat']},{h['lon']}" for h in IT_HUBS)
        landmarks_coords = "17.3616,78.4747|17.3833,78.4011|17.4239,78.4738"
        dist_url = (f"https://maps.googleapis.com/maps/api/distancematrix/json"
                    f"?origins={lat},{lon}"
                    f"&destinations={hub_coords}|{landmarks_coords}"
                    f"&key={GOOGLE_MAPS_API_KEY}")
        dist_resp = requests.get(dist_url, timeout=5).json()

        if dist_resp.get('status') == 'OK':
            elements = dist_resp['rows'][0]['elements']
            n_hubs   = len(it_hubs)

            # Upgrade hub distances with real road data
            for i, hub in enumerate(it_hubs):
                if i < len(elements) and elements[i].get('status') == 'OK':
                    hub['km']  = round(elements[i]['distance']['value'] / 1000, 1)
                    hub['min'] = max(1, round(elements[i]['duration']['value'] / 60))

            # Recalculate primary commute from best real data
            _closest   = min(it_hubs, key=lambda h: h['km'])
            commute    = _closest['min']
            commute_km = _closest['km']

            # Landmark distances
            landmark_names = ['Charminar', 'Golconda Fort', 'Hussain Sagar']
            for i, lname in enumerate(landmark_names):
                idx = n_hubs + i
                if idx < len(elements) and elements[idx].get('status') == 'OK':
                    landmarks_data.append({
                        'name': lname,
                        'dist': round(elements[idx]['distance']['value'] / 1000, 1),
                        'time': round(elements[idx]['duration']['value'] / 60)
                    })
            landmarks_data = sorted(landmarks_data, key=lambda x: x['dist'])[:3]
        else:
            print(f"Maps API non-OK status: {dist_resp.get('status')} — using Haversine values")

    except Exception as e:
        print(f"Maps API error: {e} — using Haversine values")

    # D. Location Intelligence — hardcoded dataset with nearest-neighbour fallback
    def _get_facilities_for(area_name, area_lat, area_lon):
        """Look up facility names: exact match → nearest known area → API → generic"""
        # 1. Exact match
        if area_name in HYDERABAD_FACILITIES:
            return HYDERABAD_FACILITIES[area_name]

        # 2. Nearest neighbour — find closest area in dataset by coordinate distance
        if area_lat and area_lon and HYDERABAD_COORDS:
            best_area, best_dist = None, float('inf')
            for known_area, (k_lat, k_lon) in HYDERABAD_COORDS.items():
                if known_area not in HYDERABAD_FACILITIES:
                    continue
                dLat = math.radians(k_lat - area_lat)
                dLon = math.radians(k_lon - area_lon)
                a = math.sin(dLat/2)**2 + math.cos(math.radians(area_lat)) * math.cos(math.radians(k_lat)) * math.sin(dLon/2)**2
                d = 6371 * 2 * math.asin(math.sqrt(max(0, a)))
                if d < best_dist:
                    best_dist, best_area = d, known_area

            if best_area:
                base = HYDERABAD_FACILITIES[best_area]
                offset = round(best_dist * 0.8, 1)   # rough road-distance offset
                print(f"📍 Nearest-neighbour facilities: {area_name} → {best_area} (+{offset} km offset)")
                return {
                    'metro':    (base['metro'][0],    round(base['metro'][1]    + offset, 1)),
                    'hospital': (base['hospital'][0], round(base['hospital'][1] + offset, 1)),
                    'school':   (base['school'][0],   round(base['school'][1]   + offset, 1)),
                    'mall':     (base['mall'][0],      round(base['mall'][1]     + offset, 1)),
                }
        return None   # give up — caller will use API / generic

    _fac = _get_facilities_for(location, lat, lon)
    if _fac:
        facilities['metro_name'],    facilities['dist_metro']    = _fac['metro']
        facilities['hospital_name'], facilities['dist_hospital'] = _fac['hospital']
        facilities['school_name'],   facilities['dist_school']   = _fac['school']
        facilities['mall_name'],     facilities['dist_mall']     = _fac['mall']
    elif lat and lon:
        # Last resort: live Google Places API
        facilities['school_name'],   facilities['dist_school']   = get_nearby_facility_info(lat, lon, 'school',         GOOGLE_MAPS_API_KEY)
        facilities['metro_name'],    facilities['dist_metro']    = get_nearby_facility_info(lat, lon, 'subway_station',  GOOGLE_MAPS_API_KEY)
        facilities['hospital_name'], facilities['dist_hospital'] = get_nearby_facility_info(lat, lon, 'hospital',        GOOGLE_MAPS_API_KEY)
        facilities['mall_name'],     facilities['dist_mall']     = get_nearby_facility_info(lat, lon, 'shopping_mall',   GOOGLE_MAPS_API_KEY)


    # C. Static Logic for specific zones
    if any(x in location for x in ['Banjara', 'Jubilee', 'Hitech']):
        crime = 1; flood = 0; education = 9
    elif any(x in location for x in ['Kukatpally', 'Miyapur', 'Begumpet']):
        crime = 3; flood = 1
    elif any(x in location for x in ['Uppal', 'LB Nagar']):
        crime = 4; flood = 0

    return aqi, commute, crime, flood, education, lat, lon, aqi_components, aqi_level, commute_km, landmarks_data, facilities, it_hubs

# 4. PUBLIC VIEWS (No Login Needed)
def home(request):
    """Landing Page"""
    return render(request, 'home.html')

def about(request):
    """About Page"""
    return render(request, 'about.html')
def register_view(request):
    if request.method == "POST":
        # Pass the POST data to the custom form
        form = UserRegistrationForm(request.POST)
        
        if form.is_valid():
            # The form handles password hashing and validation automatically
            user = form.save()
            
            # The email is already saved because it's in the form's Meta fields
            
            login(request, user)
            messages.success(request, f"🎉 Account created! Welcome, {user.username}.")
            return redirect('dashboard')
            
        else:
            # If form is invalid, loop through errors and display them
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{error}")
    else:
        form = UserRegistrationForm()

    return render(request, 'register.html', {'form': form})

# --- UPDATED LOGIN (Login with Email) ---
def login_view(request):
    if request.method == "POST":
        email = request.POST.get('username') # In HTML, we'll name the email input 'username' to trick Django forms easily, or handle manually
        password = request.POST.get('password')
        
        # 1. Find the user with this Email
        try:
            user_obj = User.objects.get(email=email)
            # 2. Authenticate using their ACTUAL username and the password provided
            user = authenticate(username=user_obj.username, password=password)
            
            if user is not None:
                login(request, user)
                messages.success(request, f"👋 Welcome back!")
                if 'next' in request.POST:
                    return redirect(request.POST.get('next'))
                return redirect('dashboard')
            else:
                messages.error(request, "⚠️ Incorrect password.")
        except User.DoesNotExist:
            messages.error(request, "⚠️ No account found with this email.")
            
    return render(request, 'login.html')

def logout_view(request):
    logout(request)
    messages.info(request, "You have been logged out.")
    return redirect('home')

# 6. PROTECTED VIEWS (Login Required)

@login_required(login_url='login')
def dashboard(request):
    """Main interface where user selects location"""
    locations = sorted(location_mapping.keys())
    return render(request, 'dashboard.html', {'locations': locations, 'user': request.user})

@login_required(login_url='login')
def predict(request):
    """Handles the prediction logic"""
    if request.method == 'POST':
        # 1. Get Inputs
        loc = request.POST.get('location')
        sqft = float(request.POST.get('sqft'))
        bhk = int(request.POST.get('bhk'))

        # 2. Get Live Data (now includes facilities data)
        aqi, commute, crime, flood, education, lat, lon, aqi_components, aqi_level, commute_km, landmarks_data, facilities, it_hubs = get_live_smart_data(loc)

        # 3. Predict Price
        loc_val = location_mapping.get(loc, 4500)
        
        # DataFrame MUST use Original XGBoost Features to keep prices exactly the same
        # ['Square_Feet', 'BHK', 'Location_Encoded', 'AQI', 'Commute_Time', 'Crime_Rate', 'Flood_Risk', 'Education_Index']
        input_data = pd.DataFrame([[
            sqft, bhk, loc_val, aqi, commute, crime, flood, education
        ]], columns=['Square_Feet', 'BHK', 'Location_Encoded', 'AQI', 'Commute_Time', 'Crime_Rate', 'Flood_Risk', 'Education_Index'])

        price = model.predict(input_data)[0]
        # ✅ SAVE TO DATABASE
        HousePrediction.objects.create(
            location=loc,
            area=sqft,
            bedrooms=bhk,
            predicted_price=price
        )

        # 4. Price text
        if price > 10000000:
            price_text = f"{price/10000000:.2f} Cr"
        else:
            price_text = f"{price/100000:.2f} Lakhs"

        # 5. AQI Category label — use CSV dataset label if available
        if loc in AQI_DATASET:
            aqi_label = AQI_DATASET[loc]['label']
        else:
            aqi_labels_map = {1: 'Good', 2: 'Fair', 3: 'Moderate', 4: 'Poor', 5: 'Very Poor'}
            aqi_label = aqi_labels_map.get(aqi_level, 'Unknown')

        # 5b. Compute AQI color from actual score (US AQI scale)
        def get_aqi_color(score):
            score = float(score)
            if score <= 50:   return {'hex': '#16a34a', 'bg': '#dcfce7', 'text': '#166534', 'border': 'success', 'icon': '🟢'}
            if score <= 100:  return {'hex': '#ca8a04', 'bg': '#fef9c3', 'text': '#854d0e', 'border': 'warning', 'icon': '🟡'}
            if score <= 150:  return {'hex': '#ea580c', 'bg': '#ffedd5', 'text': '#9a3412', 'border': 'orange',  'icon': '🟠'}
            if score <= 200:  return {'hex': '#dc2626', 'bg': '#fee2e2', 'text': '#991b1b', 'border': 'danger',  'icon': '🔴'}
            if score <= 300:  return {'hex': '#9333ea', 'bg': '#f3e8ff', 'text': '#6b21a8', 'border': 'purple',  'icon': '🟣'}
            return               {'hex': '#7f1d1d', 'bg': '#fca5a5', 'text': '#450a0a', 'border': 'danger',  'icon': '☠️'}
        aqi_color = get_aqi_color(aqi)

        # 5c. ── SMART LIVABILITY SCORE (AI-Based, 0–100) ──
        # Retrieves crime_info early for livability computation
        crime_info = CRIME_DATASET.get(loc, CRIME_DATASET.get("Default"))

        def compute_livability(aqi_val, safety_score, commute_min, dist_hosp, dist_sch, dist_metro, flood, price_val):
            score = 0

            # 1. AIR QUALITY  (max 20 pts) — lower AQI = better air
            if   aqi_val <= 50:  score += 20
            elif aqi_val <= 100: score += 16
            elif aqi_val <= 150: score += 11
            elif aqi_val <= 200: score += 6
            else:                score += 2

            # 2. SAFETY  (max 20 pts) — crime_score already 0-100
            score += round(safety_score / 100 * 20)

            # 3. IT HUB CONNECTIVITY  (max 20 pts) — quicker commute = better
            if   commute_min <= 15: score += 20
            elif commute_min <= 25: score += 17
            elif commute_min <= 35: score += 13
            elif commute_min <= 50: score += 9
            elif commute_min <= 70: score += 5
            else:                   score += 2

            # 4. FACILITIES — hospitals + schools + metro  (max 20 pts)
            fac_score = 0
            fac_score += 7  if dist_hosp  <= 2.0 else (4 if dist_hosp  <= 5.0 else 1)
            fac_score += 7  if dist_sch   <= 2.0 else (4 if dist_sch   <= 5.0 else 1)
            fac_score += 6  if dist_metro <= 2.0 else (3 if dist_metro <= 5.0 else 1)
            score += min(fac_score, 20)

            # 5. COST OF LIVING  (max 15 pts) — lower price/sqft = more affordable
            if   price_val < 3000:  score += 15
            elif price_val < 5000:  score += 12
            elif price_val < 7000:  score += 9
            elif price_val < 10000: score += 6
            else:                   score += 3

            # 6. FLOOD RISK  (penalty: -5 pts if high risk)
            if flood == 1:
                score -= 5

            return max(0, min(100, score))

        livability_score = compute_livability(
            aqi, crime_info['score'], commute,
            facilities['dist_hospital'], facilities['dist_school'], facilities['dist_metro'],
            flood, loc_val
        )

        # Livability grade label + messaging
        if livability_score >= 85:
            liv_grade = 'A+';  liv_tag = 'Outstanding — Ideal for Families';       liv_icon = '🏆'; liv_color = '#16a34a'; liv_bg = '#dcfce7'; liv_text = '#166534'
        elif livability_score >= 75:
            liv_grade = 'A';   liv_tag = 'Highly Suitable for Families';            liv_icon = '🌟'; liv_color = '#2563eb'; liv_bg = '#dbeafe'; liv_text = '#1e3a8a'
        elif livability_score >= 65:
            liv_grade = 'B+';  liv_tag = 'Good for Working Professionals';          liv_icon = '👍'; liv_color = '#0891b2'; liv_bg = '#cffafe'; liv_text = '#164e63'
        elif livability_score >= 55:
            liv_grade = 'B';   liv_tag = 'Moderate — Worth Considering';            liv_icon = '⚖️'; liv_color = '#ca8a04'; liv_bg = '#fef9c3'; liv_text = '#854d0e'
        elif livability_score >= 40:
            liv_grade = 'C';   liv_tag = 'Below Average — Consider Alternatives';   liv_icon = '⚠️'; liv_color = '#ea580c'; liv_bg = '#ffedd5'; liv_text = '#9a3412'
        else:
            liv_grade = 'D';   liv_tag = 'High Risk — Not Recommended';             liv_icon = '🚨'; liv_color = '#dc2626'; liv_bg = '#fee2e2'; liv_text = '#991b1b'

        # 6. Market Average for Chart (REVERTED TO ZIP LOGIC)
        market_avg_price = loc_val * sqft

        # Round pollutant values for template display
        def r(v): return round(v, 2) if v else 0
        comp = aqi_components

        # Crime detail retrieval for UI (already set above)

        # ── REAL-TIME LISTINGS GENERATION (3 RANDOM HOUSES) ──
        import random
        listing_prefixes = ["Skyline", "Emerald", "Golden", "Vista", "Siva Sai", "Rainbow", "Aditya", "My Home"]
        listing_suffixes = ["Signature", "Heights", "Residency", "Towers", "Gardens", "Park", "Greens", "Enclave"]
        
        listings = []
        for i in range(3):
            name = f"{random.choice(listing_prefixes)} {random.choice(listing_suffixes)} {random.randint(10, 99)}"
            l_bhk = random.choice([bhk, bhk+1]) if bhk < 5 else bhk
            l_sqft = sqft + random.randint(-200, 400)
            l_addr = f"Plot {random.randint(1,150)}, Phase {random.randint(1,5)}, Near {random.choice(['Main Road', 'Parkview', 'Metro Pillar ' + str(random.randint(10,50))])}, {loc}"
            
            # Predict price for listing
            l_input = pd.DataFrame([[l_sqft, l_bhk, loc_val, aqi, commute, crime, flood, education]], 
                                  columns=['Square_Feet', 'BHK', 'Location_Encoded', 'AQI', 'Commute_Time', 'Crime_Rate', 'Flood_Risk', 'Education_Index'])
            l_price = model.predict(l_input)[0]
            l_price_text = f"{l_price/100000:.1f} L" if l_price < 10000000 else f"{l_price/10000000:.2f} Cr"
            
            # Simulated exact locations (slight offset from area center)
            l_lat = lat + (random.uniform(-0.005, 0.005))
            l_lon = lon + (random.uniform(-0.005, 0.005))

            listings.append({
                'name': name, 'bhk': l_bhk, 'sqft': l_sqft, 'price': l_price_text,
                'address': l_addr, 'lat': l_lat, 'lon': l_lon
            })

        context = {
            'price': price_text,
            'raw_price': int(price),
            'market_avg': int(market_avg_price),
            'location': loc,
            'sqft': sqft,
            'bhk': bhk,
            
            # Smart Data
            'aqi': aqi,
            'aqi_label': aqi_label,
            'aqi_level': aqi_level,
            'aqi_hex':    aqi_color['hex'],
            'aqi_bg':     aqi_color['bg'],
            'aqi_text':   aqi_color['text'],
            'aqi_border': aqi_color['border'],
            'aqi_icon':   aqi_color['icon'],
            'pm25': r(comp.get('pm2_5')), 'pm10': r(comp.get('pm10')),
            'no2': r(comp.get('no2')), 'o3': r(comp.get('o3')),
            
            'commute': commute,
            'commute_km': commute_km,
            
            'crime_score': crime_info['score'],
            'crime_level': crime_info['level'],
            'crime_desc': crime_info['desc'],
            
            # Livability Score
            'livability_score': livability_score,
            'liv_grade':  liv_grade,
            'liv_tag':    liv_tag,
            'liv_icon':   liv_icon,
            'liv_color':  liv_color,
            'liv_bg':     liv_bg,
            'liv_text':   liv_text,
            
            'flood': "High Risk" if flood == 1 else "Safe Zone",
            'flood_flag': flood,
            
            'lat': lat,
            'lon': lon,
            'landmarks': landmarks_data,
            'it_hubs': it_hubs,
            'dist_school':    facilities['dist_school'],
            'school_name':    facilities['school_name'],
            'dist_metro':     facilities['dist_metro'],
            'metro_name':     facilities['metro_name'],
            'dist_hospital':  facilities['dist_hospital'],
            'hospital_name':  facilities['hospital_name'],
            'dist_mall':      facilities['dist_mall'],
            'mall_name':      facilities['mall_name'],
            'listings': listings
        }
        return render(request, 'result.html', context)
    
    return redirect('dashboard')

@login_required(login_url='login')
def emi_calculator(request):
    """EMI / Affordability Calculator — accepts optional prefill params from result page"""
    context = {
        'prefill_price':    request.GET.get('price', ''),
        'prefill_location': request.GET.get('location', ''),
        'prefill_bhk':      request.GET.get('bhk', ''),
        'prefill_sqft':     request.GET.get('sqft', ''),
    }
    return render(request, 'emi.html', context)


@login_required(login_url='login')
def history(request):
    data = HousePrediction.objects.all().order_by('-created_at')
    return render(request, 'history.html', {'data': data})


#history
# def predict(request):
#     if request.method == 'POST':
#         location = request.POST.get('location')
#         area = float(request.POST.get('sqft'))   # ✅ FIXED
#         bedrooms = int(request.POST.get('bhk'))

#         price = area * 5000  # your ML logic

#         HousePrediction.objects.create(
#             location=location,
#             area=area,
#             bedrooms=bedrooms,
#             predicted_price=price
#         )

#         return render(request, 'result.html', {'price': price})


