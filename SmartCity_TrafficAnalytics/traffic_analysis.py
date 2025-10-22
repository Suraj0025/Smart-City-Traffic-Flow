import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import os 

# --- Project Configuration ---
CAPACITY_INCREASE_PROPOSAL = 0.10 
BASE_VC_RATIO_PEAK = 0.95 
ASSUMED_HIGH_DELAY_SEC = 150.0 

# Create an 'outputs' folder if it doesn't exist to keep things tidy
if not os.path.exists('traffic_outputs'):
    os.makedirs('traffic_outputs')

print("Starting Traffic Flow Analytics script...")
print("-" * 50)

# PHASE A: DATA PREP & FILTERING (The ABSOLUTE PATH FIX)
# --- ABSOLUTE PATHS TO YOUR FILES ---
# Using the paths you provided directly.
READINGS_FILE_PATH = r"C:\Users\Suraj\Downloads\project4_readings.csv"
SENSORS_FILE_PATH = r"C:\Users\Suraj\Downloads\project4_sensors.csv"

# Load the raw data files using the explicit absolute paths
try:
    df_readings = pd.read_csv(READINGS_FILE_PATH)
    df_sensors = pd.read_csv(SENSORS_FILE_PATH)
    print("Files loaded successfully using absolute paths.")
except FileNotFoundError as e:
    print("FATAL ERROR: Could not find data files.")
    print("Please double-check the file names and paths in the script match your file explorer exactly.")
    print(f"Original Pandas Error: {e}")
    exit()

# 1. Filter Traffic Sensors 
print("A.1: Filtering for 'Traffic' sensors...")
traffic_sensors = df_sensors[df_sensors['sensor_type'] == 'Traffic'].copy()

# 2. Merge Readings 
print("A.2: Merging readings with sensor locations...")
traffic_data = df_readings.merge(
    traffic_sensors[['sensor_id', 'location_zone', 'latitude', 'longitude']],
    on='sensor_id',
    how='inner'
)

# 3. Clean Time Data 
print("A.3: Cleaning and setting timestamp index...")

# FIX: Use errors='coerce' to turn invalid timestamps (like hour 32) into NaT.
traffic_data['timestamp'] = pd.to_datetime(
    traffic_data['timestamp'], 
    errors='coerce' 
)

# Remove any rows where the timestamp failed to convert (dropped the bad data)
traffic_data.dropna(subset=['timestamp'], inplace=True)

traffic_data.set_index('timestamp', inplace=True)
# Select key columns and extract time features
traffic_data = traffic_data[['sensor_id', 'location_zone', 'traffic_flow_vehicles_hour', 'anomaly_detected']].copy()
traffic_data['hour'] = traffic_data.index.hour
traffic_data['day_of_week'] = traffic_data.index.day_name()
print(f"Total traffic records isolated: {len(traffic_data)}")

# PHASE B: CURRENT CONGESTION ANALYSIS (Requirement 1)

# B.1 & B.2. Daily/Weekly Patterns
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
traffic_pattern = traffic_data.groupby(['day_of_week', 'hour'])['traffic_flow_vehicles_hour'].mean().unstack(level=0)
traffic_pattern = traffic_pattern.reindex(columns=day_order)

# B.3 Geographical Bottlenecks (Identify Peak Zone and Hour)
zone_flow = traffic_data.groupby('location_zone')['traffic_flow_vehicles_hour'].mean().sort_values(ascending=False)
peak_zone = zone_flow.index[0]
peak_data = traffic_data[traffic_data['location_zone'] == peak_zone]
peak_hour_in_zone = peak_data.groupby('hour')['traffic_flow_vehicles_hour'].mean().idxmax()
peak_flow_value = peak_data.groupby('hour')['traffic_flow_vehicles_hour'].mean().max()

print(f"\n--- B.3: Peak Congestion Identified ---")
print(f"Peak Zone: {peak_zone} | Peak Hour: {peak_hour_in_zone}:00 | Flow: {peak_flow_value:.0f} veh/hr")

# B.4 Visualize Patterns (Heatmap)
plt.figure(figsize=(10, 6))
sns.heatmap(
    traffic_pattern,
    cmap='viridis',
    annot=True,
    fmt=".0f",
    linewidths=.5,
    cbar_kws={'label': 'Average Traffic Flow (Vehicles/Hour)'}
)
plt.title('Current Congestion Heatmap (Average Traffic Flow by Hour and Day)')
plt.ylabel('Hour of Day')
plt.xlabel('Day of Week')
# Ensure saving to the 'traffic_outputs' folder
plt.tight_layout()
plt.savefig('traffic_outputs/B4_current_congestion_heatmap.png')
plt.close()

# Prepare and save hourly time series for Phase C
hourly_traffic_ts = traffic_data.drop(columns=['sensor_id', 'location_zone', 'anomaly_detected', 'hour', 'day_of_week']).resample('H').mean().dropna()
hourly_traffic_ts.rename(columns={'traffic_flow_vehicles_hour': 'avg_traffic_flow'}, inplace=True)
# Ensure saving to the 'traffic_outputs' folder
hourly_traffic_ts.to_csv('traffic_outputs/hourly_traffic_flow_for_forecasting.csv')
print("B.4: Current congestion heatmap saved and hourly time series saved for forecasting.")

# PHASE C: PROJECTED CONGESTION (Forecasting) (Requirement 2)
# C.1 Seasonal Decomposition
print("\n--- C.1: Performing Time Series Decomposition for Projected Congestion ---")
# Reload the aggregated data (read from the output folder)
hourly_traffic_ts = pd.read_csv('traffic_outputs/hourly_traffic_flow_for_forecasting.csv', index_col='timestamp', parse_dates=True)

# Decompose time series (period=24 for daily seasonality)
# Temporary fix: setting period=12 allows the analysis with only 24 data points.
decomposition = seasonal_decompose(hourly_traffic_ts['avg_traffic_flow'], model='additive', period=12)

# Plot Decomposition (Seasonal Component is the projected pattern)
plt.figure(figsize=(12, 10))
plt.subplot(411)
plt.plot(decomposition.observed, label='Observed')
plt.title('Observed Traffic Flow')
plt.subplot(413)
plt.plot(decomposition.seasonal, label='Seasonal')
plt.title('Seasonal Component (Daily Projected Pattern)')
plt.tight_layout()
# Ensure saving to the 'traffic_outputs' folder
plt.savefig('traffic_outputs/C1_projected_congestion_decomposition.png')
plt.close()
print("C.1: Decomposition plot saved to 'traffic_outputs/C1_projected_congestion_decomposition.png'.")

# PHASE D: SIGNAL TIMING PROPOSAL & SIMULATION (Requirement 3)

# D.1 & D.2: Define Simulation Baseline ("Before" State)
V_peak = peak_flow_value
VC_ratio_old = BASE_VC_RATIO_PEAK 
D_old = ASSUMED_HIGH_DELAY_SEC
C_old = V_peak / VC_ratio_old 

# D.3 Intervention and New Capacity ("After" State)
C_new = C_old * (1 + CAPACITY_INCREASE_PROPOSAL) 

# D.4 Simulate Travel Time Impact (Simplified Delay Model)
D_new = D_old * ((C_old - V_peak) / (C_new - V_peak))
delay_reduction_percent = (1 - (D_new / D_old)) * 100
VC_ratio_new = V_peak / C_new

print(f"\n--- D.4: Signal Simulation Result ---")
print(f"Simulated Delay Reduction: {delay_reduction_percent:.2f}%")

# D.5 Create Before/After Dashboard Data
simulation_data = {
    'Metric': ['Average Delay (s/veh)', 'Junction Capacity (veh/hr)', 'V/C Ratio'],
    'Before Signal Adjustment': [D_old, C_old, VC_ratio_old],
    'After Signal Adjustment': [D_new, C_new, VC_ratio_new],
    'Change (%)': [
        -delay_reduction_percent,
        (CAPACITY_INCREASE_PROPOSAL * 100),
        ((VC_ratio_new - VC_ratio_old) / VC_ratio_old) * 100
    ]
}
simulation_df = pd.DataFrame(simulation_data)
simulation_df['Before Signal Adjustment'] = simulation_df['Before Signal Adjustment'].round(2)
simulation_df['After Signal Adjustment'] = simulation_df['After Signal Adjustment'].round(2)
simulation_df['Change (%)'] = simulation_df['Change (%)'].round(2)

# Ensure saving to the 'traffic_outputs' folder
simulation_df.to_csv('traffic_outputs/D5_signal_adjustment_simulation_results.csv', index=False)
print("D.5: Simulation results saved to 'traffic_outputs/D5_signal_adjustment_simulation_results.csv'.")