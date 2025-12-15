"""Test RF loading function"""
import pandas as pd
import numpy as np

def load_rf_model_predictions(file_path, skip_rows=122):
    """Load RF predictions from variable-length CSV rows"""
    print(f"Loading RF predictions from: {file_path}")
    
    # Read line by line since different participants have different lengths
    all_series = []
    with open(file_path, 'r') as f:
        for line in f:
            values = [float(x) for x in line.strip().split(',')]
            all_series.append(values)
    
    n_rows = len(all_series)
    print(f"  Total rows read: {n_rows}")
    
    # Each pair of rows is one participant (GT, Prediction)
    n_participants = n_rows // 2
    print(f"  Number of participants: {n_participants}")
    
    # Find the maximum length across all series
    max_len = max(len(s) for s in all_series)
    print(f"  Maximum time series length: {max_len}")
    
    # Create a dictionary to hold data for each participant
    data_dict = {}
    
    for i in range(n_participants):
        gt_idx = i * 2
        pred_idx = i * 2 + 1
        
        gt_series = all_series[gt_idx]
        pred_series = all_series[pred_idx]
        
        # Pad shorter series with NaN to match max length
        if len(gt_series) < max_len:
            gt_series = gt_series + [float('nan')] * (max_len - len(gt_series))
        if len(pred_series) < max_len:
            pred_series = pred_series + [float('nan')] * (max_len - len(pred_series))
        
        data_dict[f'Participant_{i+1}_GroundTruth'] = gt_series
        data_dict[f'Participant_{i+1}_RF_Prediction'] = pred_series
    
    # Create DataFrame
    df = pd.DataFrame(data_dict)
    print(f"  DataFrame shape before skipping: {df.shape}")
    
    # Skip initial rows if specified (for temporal alignment)
    if skip_rows > 0 and len(df) > skip_rows:
        df = df.iloc[skip_rows:]
        print(f"  After skipping {skip_rows} rows: {df.shape}")
    
    # Reset index
    df = df.reset_index(drop=True)
    
    print(f"  Final shape: {df.shape}")
    print(f"  First few columns: {df.columns.tolist()[:4]}")
    
    return df

# Test the function
df = load_rf_model_predictions('Other_model_result/Optimizaed_RF.csv', skip_rows=122)

# Check participant 9
print("\nParticipant 9 data:")
print(f"  GroundTruth column: Participant_9_GroundTruth")
print(f"  Prediction column: Participant_9_RF_Prediction")
print(f"  Sample values (first 10):")
print(f"    GT: {df['Participant_9_GroundTruth'].iloc[:10].tolist()}")
print(f"    Pred: {df['Participant_9_RF_Prediction'].iloc[:10].tolist()}")
