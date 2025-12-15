"""Check the format of RF CSV file"""
import pandas as pd

# Read first 10 lines
with open('Other_model_result/Optimizaed_RF.csv') as f:
    lines = [f.readline() for _ in range(10)]
    
for i, line in enumerate(lines, 1):
    fields = line.strip().split(',')
    print(f'Line {i}: {len(fields)} fields')
    print(f'  First 10 values: {fields[:10]}')
    print()

# Try reading with fill missing values
print("\nTrying to read with on_bad_lines='warn'...")
try:
    df = pd.read_csv('Other_model_result/Optimizaed_RF.csv', header=None, on_bad_lines='warn')
    print(f"Success! Shape: {df.shape}")
    print(f"First 5 rows, first 10 columns:")
    print(df.iloc[:5, :10])
except Exception as e:
    print(f"Error: {e}")
