"""
Plot comparison of raw (no filter) vs filtered signals
5 input signals in rows: VE, ACC, HR, CAD, BF
2 columns: Raw (left) and Filtered (right)
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
print("Loading data...")
df_raw = pd.read_csv('Processed_data_with_dHR_no_filter.csv')
df_filtered = pd.read_csv('Processed_data_with_dHR_lowpass_filter.csv')

print(f"Raw data shape: {df_raw.shape}")
print(f"Filtered data shape: {df_filtered.shape}")
print(f"Columns: {df_raw.columns.tolist()}")

# Select one participant for visualization (e.g., participant 1)
participant_id = 1
df_raw_p1 = df_raw[df_raw['ID'] == participant_id].reset_index(drop=True)
df_filtered_p1 = df_filtered[df_filtered['ID'] == participant_id].reset_index(drop=True)

print(f"\nParticipant {participant_id}:")
print(f"  Raw samples: {len(df_raw_p1)}")
print(f"  Filtered samples: {len(df_filtered_p1)}")

# Define signals to plot
signals = ['VE', 'ACC', 'HR', 'CAD', 'BF']
signal_labels = {
    'VE': 'Ventilation (VE)',
    'ACC': 'Acceleration (ACC)',
    'HR': 'Heart Rate (HR)',
    'CAD': 'Cadence (CAD)',
    'BF': 'Breathing Frequency (BF)'
}

# Create figure with 5 rows x 1 column
fig, axes = plt.subplots(5, 1, figsize=(14, 16))
fig.suptitle(f'Raw vs Filtered Signals Comparison - Participant {participant_id}', 
             fontsize=16, fontweight='bold', y=0.995)

# Time axis
time_raw = np.arange(len(df_raw_p1))

# Plot each signal
for i, signal in enumerate(signals):
    ax = axes[i]
    
    # Plot raw signal (black solid line)
    ax.plot(time_raw, df_raw_p1[signal].values, 
            color='black', linewidth=1.5, alpha=0.7, 
            label='Raw (No Filter)', linestyle='-')
    
    # Plot filtered signal (blue line)
    ax.plot(time_raw, df_filtered_p1[signal].values,
            color='#1f77b4', linewidth=1.8, alpha=0.85,
            label='Filtered (Lowpass)', linestyle='-')
    
    ax.set_ylabel(signal_labels[signal], fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add legend only to the first subplot
    if i == 0:
        ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
    
    if i == 4:
        ax.set_xlabel('Sample Index', fontsize=12, fontweight='bold')
    
    # Add statistics
    raw_mean = df_raw_p1[signal].mean()
    raw_std = df_raw_p1[signal].std()
    filtered_mean = df_filtered_p1[signal].mean()
    filtered_std = df_filtered_p1[signal].std()
    
    stats_text = f'Raw: μ={raw_mean:.2f}, σ={raw_std:.2f}\nFiltered: μ={filtered_mean:.2f}, σ={filtered_std:.2f}'
    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes, verticalalignment='top',
            fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

plt.tight_layout()

# Save plot
save_path = f'raw_vs_filtered_comparison_participant_{participant_id}.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\nPlot saved to: {save_path}")

plt.show()
