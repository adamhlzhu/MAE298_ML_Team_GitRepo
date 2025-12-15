"""
Feature Importance Analysis using Information Theory
-----------------------------------------------------
This script analyzes which features contain the most information for predicting VO2_per_kg
using multiple information-theoretic approaches:
1. Mutual Information (MI) - measures dependency between features and target
2. Conditional Mutual Information - measures unique information when controlling for other features
3. Transfer Entropy - measures directional information transfer
4. Feature Redundancy Analysis - identifies correlated features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')


def calculate_mi_knn(df, feature_cols, target_col, n_neighbors=3):
    """
    Calculate MI using k-nearest neighbors estimator (continuous method).
    This is the default sklearn method for continuous variables.
    
    Uses Kraskov-Stögbauer-Grassberger estimator.
    """
    X = df[feature_cols].values
    y = df[target_col].values
    
    mi_scores = mutual_info_regression(X, y, n_neighbors=n_neighbors, random_state=42)
    
    # Verify MI is non-negative
    assert all(mi_scores >= 0), "ERROR: Mutual Information should always be non-negative!"
    
    return mi_scores


def calculate_mi_discretized(df, feature_cols, target_col, n_bins=10):
    """
    Calculate MI using discretization/binning method.
    This converts continuous variables to discrete bins first.
    
    MI(X;Y) = Σ Σ p(x,y) * log(p(x,y) / (p(x)*p(y)))
    
    Parameters:
    -----------
    n_bins : int
        Number of bins for discretization (typically 5-20)
    """
    from sklearn.preprocessing import KBinsDiscretizer
    
    mi_scores = []
    y = df[target_col].values
    
    # Discretize target variable
    y_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
    y_binned = y_discretizer.fit_transform(y.reshape(-1, 1)).flatten().astype(int)
    
    for feature in feature_cols:
        X_feature = df[feature].values.reshape(-1, 1)
        
        # Discretize feature
        X_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
        X_binned = X_discretizer.fit_transform(X_feature).flatten().astype(int)
        
        # Calculate joint and marginal probabilities
        # Create 2D histogram
        joint_hist = np.zeros((n_bins, n_bins))
        for i in range(len(X_binned)):
            joint_hist[int(X_binned[i]), int(y_binned[i])] += 1
        
        # Normalize to get probabilities
        p_xy = joint_hist / joint_hist.sum()
        
        # Marginal probabilities
        p_x = p_xy.sum(axis=1)
        p_y = p_xy.sum(axis=0)
        
        # Calculate MI
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                if p_xy[i, j] > 0:
                    mi += p_xy[i, j] * np.log(p_xy[i, j] / (p_x[i] * p_y[j] + 1e-10))
        
        mi_scores.append(mi)
    
    return np.array(mi_scores)


def calculate_mutual_information(df, feature_cols, target_col, n_neighbors=3, n_bins=10, method='both'):
    """
    Calculate mutual information between each feature and the target variable.
    
    MI(X;Y) measures how much information feature X provides about target Y.
    Higher MI = more predictive power.
    
    Two methods available:
    1. KNN-based (continuous): Uses k-nearest neighbors estimator
    2. Discretization-based: Bins data first, then calculates MI
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and target
    feature_cols : list
        List of feature column names
    target_col : str
        Target column name
    n_neighbors : int
        Number of neighbors for KNN method
    n_bins : int
        Number of bins for discretization method
    method : str
        'knn', 'discretized', or 'both'
    
    Returns:
    --------
    mi_df : pandas.DataFrame
        Mutual information scores for each feature
    """
    
    if method in ['knn', 'both']:
        mi_knn = calculate_mi_knn(df, feature_cols, target_col, n_neighbors)
    
    if method in ['discretized', 'both']:
        mi_disc = calculate_mi_discretized(df, feature_cols, target_col, n_bins)
    
    # Create results dataframe
    if method == 'knn':
        mi_df = pd.DataFrame({
            'Feature': feature_cols,
            'MI_KNN': mi_knn,
            'MI_Normalized': mi_knn / mi_knn.sum() if mi_knn.sum() > 0 else mi_knn
        })
        mi_df = mi_df.sort_values('MI_KNN', ascending=False)
    elif method == 'discretized':
        mi_df = pd.DataFrame({
            'Feature': feature_cols,
            'MI_Discretized': mi_disc,
            'MI_Normalized': mi_disc / mi_disc.sum() if mi_disc.sum() > 0 else mi_disc
        })
        mi_df = mi_df.sort_values('MI_Discretized', ascending=False)
    else:  # both
        mi_df = pd.DataFrame({
            'Feature': feature_cols,
            'MI_KNN': mi_knn,
            'MI_Discretized': mi_disc,
            'MI_Average': (mi_knn + mi_disc) / 2,
            'MI_Normalized': ((mi_knn + mi_disc) / 2) / ((mi_knn + mi_disc) / 2).sum()
        })
        mi_df = mi_df.sort_values('MI_Average', ascending=False)
    
    return mi_df


def calculate_conditional_mi(df, feature_cols, target_col, n_bins=10):
    """
    Calculate conditional mutual information: MI(X_i; Y | X_others)
    Uses DISCRETIZED method for MI calculation.
    
    This measures how much UNIQUE information each feature provides about the target
    when all other features are already known.
    
    Interpretation:
    - Individual_MI: Information from this feature alone
    - MI_without_feature: Information from all OTHER features (excluding this one)
    - Unique_MI: mi_all_features - mi_without_feature (unique contribution)
    - Redundant_MI: Individual_MI - Unique_MI (overlapping information)
    - Redundancy_%: Percentage of feature's MI that's redundant
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and target
    feature_cols : list
        List of feature column names
    target_col : str
        Target column name
    n_bins : int
        Number of bins for discretization
    
    Returns:
    --------
    conditional_mi_df : pandas.DataFrame
        Conditional MI scores showing unique contribution of each feature
    mi_all_features : float
        Total MI with all features combined
    """
    from sklearn.preprocessing import KBinsDiscretizer
    
    y = df[target_col].values
    
    # Discretize target
    y_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
    y_binned = y_discretizer.fit_transform(y.reshape(-1, 1)).flatten().astype(int)
    
    # Helper function to calculate MI using discretization
    def calc_mi_discrete(X_features, y_binned, n_bins):
        """Calculate MI for multiple features combined."""
        if X_features.shape[1] == 0:
            return 0.0
        
        # Discretize all features
        X_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
        X_binned = X_discretizer.fit_transform(X_features)
        
        # Create combined bins for multi-dimensional features
        # Use base-n encoding to create unique bin ID for each combination
        n_samples = X_binned.shape[0]
        combined_bins = np.zeros(n_samples, dtype=int)
        for i in range(X_binned.shape[1]):
            combined_bins += X_binned[:, i].astype(int) * (n_bins ** i)
        
        # Calculate joint probability
        unique_x_bins = len(np.unique(combined_bins))
        joint_hist = np.zeros((unique_x_bins, n_bins))
        
        x_bin_mapping = {val: idx for idx, val in enumerate(np.unique(combined_bins))}
        for i in range(n_samples):
            x_idx = x_bin_mapping[combined_bins[i]]
            y_idx = int(y_binned[i])
            joint_hist[x_idx, y_idx] += 1
        
        # Normalize to probabilities
        p_xy = joint_hist / joint_hist.sum()
        p_x = p_xy.sum(axis=1)
        p_y = p_xy.sum(axis=0)
        
        # Calculate MI
        mi = 0.0
        for i in range(unique_x_bins):
            for j in range(n_bins):
                if p_xy[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                    mi += p_xy[i, j] * np.log(p_xy[i, j] / (p_x[i] * p_y[j]))
        
        return mi
    
    # Calculate MI with all features
    X_all = df[feature_cols].values
    mi_all_features = calc_mi_discrete(X_all, y_binned, n_bins)
    
    conditional_scores = []
    
    for feature in feature_cols:
        # MI with just this feature (using existing function for single feature)
        mi_single = calculate_mi_discretized(df, [feature], target_col, n_bins=n_bins)[0]
        
        # MI with all OTHER features (excluding this one)
        # This is MI_without_feature - the key metric you asked about!
        other_features = [f for f in feature_cols if f != feature]
        if len(other_features) > 0:
            X_others = df[other_features].values
            mi_without_feature = calc_mi_discrete(X_others, y_binned, n_bins)
        else:
            mi_without_feature = 0.0
        
        # Unique contribution: How much does adding this feature increase total MI?
        # This is: MI(all features) - MI(all features except this one)
        unique_contribution = mi_all_features - mi_without_feature
        
        # Redundancy: How much of this feature's MI is already captured by others?
        redundancy = mi_single - unique_contribution if mi_single > unique_contribution else 0.0
        redundancy_pct = (redundancy / mi_single * 100) if mi_single > 0 else 0.0
        
        conditional_scores.append({
            'Feature': feature,
            'Individual_MI': mi_single,
            'MI_without_feature': mi_without_feature,  # MI of all OTHER features
            'Unique_MI': unique_contribution,
            'Redundant_MI': redundancy,
            'Redundancy_%': redundancy_pct
        })
    
    cmi_df = pd.DataFrame(conditional_scores)
    cmi_df = cmi_df.sort_values('Unique_MI', ascending=False)
    
    return cmi_df, mi_all_features


def calculate_feature_redundancy(df, feature_cols):
    """
    Calculate feature redundancy (inter-feature correlations).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and target
    feature_cols : list
        List of feature column names
    
    Returns:
    --------
    feature_corr_matrix : pandas.DataFrame
        Inter-feature correlation matrix
    """
    
    # Feature redundancy matrix
    feature_corr_matrix = df[feature_cols].corr()
    
    return feature_corr_matrix


def calculate_entropy(data, bins=20):
    """
    Calculate Shannon entropy of a variable.
    
    H(X) = -Σ p(x) * log2(p(x))
    
    Higher entropy = more uncertainty/variability
    Entropy is always >= 0
    """
    # Create histogram and normalize to get probabilities (must sum to 1)
    hist, _ = np.histogram(data, bins=bins)
    hist = hist / hist.sum()  # Convert counts to probabilities
    hist = hist[hist > 0]  # Remove zero probability bins
    
    # Calculate Shannon entropy
    entropy = -np.sum(hist * np.log2(hist))
    return entropy


def analyze_feature_entropy(df, feature_cols, target_col):
    """
    Calculate entropy for each feature and the target.
    Features with high entropy contain more information.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and target
    feature_cols : list
        List of feature column names
    target_col : str
        Target column name
    
    Returns:
    --------
    entropy_df : pandas.DataFrame
        Entropy scores for each feature
    """
    
    entropies = []
    
    for feature in feature_cols:
        H_feature = calculate_entropy(df[feature].values)
        entropies.append({
            'Feature': feature,
            'Entropy': H_feature
        })
    
    # Add target entropy for reference
    H_target = calculate_entropy(df[target_col].values)
    entropies.append({
        'Feature': f'{target_col} (target)',
        'Entropy': H_target
    })
    
    entropy_df = pd.DataFrame(entropies)
    
    return entropy_df


def plot_mi_comparison(mi_df, save_path="feature_importance_MI.png"):
    """
    Create bar plot comparing mutual information scores from both methods.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plot 1: KNN Method
    ax1 = axes[0]
    colors1 = plt.cm.viridis(np.linspace(0.3, 0.9, len(mi_df)))
    ax1.barh(mi_df['Feature'], mi_df['MI_KNN'], color=colors1, edgecolor='black', linewidth=1.2)
    ax1.set_xlabel('MI Score (KNN Method)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Features', fontsize=12, fontweight='bold')
    ax1.set_title('(A) Mutual Information - KNN Estimator', fontsize=13, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(mi_df.iterrows()):
        ax1.text(row['MI_KNN'], i, f" {row['MI_KNN']:.3f}", va='center', fontsize=9, fontweight='bold')
    
    # Plot 2: Discretized Method
    ax2 = axes[1]
    colors2 = plt.cm.plasma(np.linspace(0.3, 0.9, len(mi_df)))
    ax2.barh(mi_df['Feature'], mi_df['MI_Discretized'], color=colors2, edgecolor='black', linewidth=1.2)
    ax2.set_xlabel('MI Score (Discretized)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Features', fontsize=12, fontweight='bold')
    ax2.set_title('(B) Mutual Information - Binning Method', fontsize=13, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(mi_df.iterrows()):
        ax2.text(row['MI_Discretized'], i, f" {row['MI_Discretized']:.3f}", va='center', fontsize=9, fontweight='bold')
    
    # Plot 3: Normalized Average (percentage)
    ax3 = axes[2]
    colors3 = plt.cm.cividis(np.linspace(0.3, 0.9, len(mi_df)))
    ax3.barh(mi_df['Feature'], mi_df['MI_Normalized'] * 100, color=colors3, edgecolor='black', linewidth=1.2)
    ax3.set_xlabel('Information Content (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Features', fontsize=12, fontweight='bold')
    ax3.set_title('(C) Relative Importance (Average)', fontsize=13, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(mi_df.iterrows()):
        ax3.text(row['MI_Normalized'] * 100, i, f" {row['MI_Normalized']*100:.1f}%", 
                va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved MI comparison plot to: {save_path}")


def plot_correlation_heatmap(feature_corr_matrix, save_path="feature_redundancy_heatmap.png"):
    """
    Create heatmap showing inter-feature correlations (redundancy).
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(feature_corr_matrix, dtype=bool))
    
    # Plot heatmap
    sns.heatmap(feature_corr_matrix, mask=mask, annot=True, fmt='.3f', 
                cmap='coolwarm', center=0, vmin=-1, vmax=1,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax)
    
    ax.set_title('Feature Redundancy Matrix (Pearson Correlation)', 
                fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved redundancy heatmap to: {save_path}")


def plot_comprehensive_comparison(mi_df, entropy_df, save_path="comprehensive_feature_analysis.png"):
    """
    Create comprehensive comparison of mutual information and entropy.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Mutual Information
    ax1 = axes[0]
    colors1 = plt.cm.viridis(np.linspace(0.3, 0.9, len(mi_df)))
    ax1.barh(mi_df['Feature'], mi_df['MI_Discretized'], color=colors1, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Mutual Information Score', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Features', fontsize=13, fontweight='bold')
    ax1.set_title('(A) Mutual Information with VO₂/kg', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(mi_df.iterrows()):
        ax1.text(row['MI_Discretized'], i, f" {row['MI_Discretized']:.3f}", va='center', fontsize=10, fontweight='bold')
    
    # Plot 2: Entropy
    ax2 = axes[1]
    entropy_features = entropy_df[entropy_df['Feature'] != entropy_df['Feature'].iloc[-1]]  # Exclude target
    colors2 = plt.cm.plasma(np.linspace(0.3, 0.9, len(entropy_features)))
    ax2.barh(entropy_features['Feature'], entropy_features['Entropy'], color=colors2, edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('Shannon Entropy (bits)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Features', fontsize=13, fontweight='bold')
    ax2.set_title('(B) Feature Variability (Entropy)', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(entropy_features.iterrows()):
        ax2.text(row['Entropy'], i, f" {row['Entropy']:.2f}", va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved comprehensive analysis plot to: {save_path}")


def plot_discretized_data(df, feature_cols, target_col, n_bins=10, save_path="discretized_data_visualization.png"):
    """
    Visualize the discretization of continuous features into bins.
    Shows how the data is binned for MI calculation.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and target
    feature_cols : list
        List of feature column names
    target_col : str
        Target column name
    n_bins : int
        Number of bins for discretization
    save_path : str
        Path to save the plot
    """
    from sklearn.preprocessing import KBinsDiscretizer
    
    n_features = len(feature_cols)
    n_rows = (n_features + 1) // 2
    n_cols = 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()
    
    for idx, feature in enumerate(feature_cols):
        ax = axes[idx]
        
        # Get original data
        X_original = df[feature].values
        
        # Discretize data
        discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
        X_binned = discretizer.fit_transform(X_original.reshape(-1, 1)).flatten()
        
        # Get bin edges
        bin_edges = discretizer.bin_edges_[0]
        
        # Create histogram of original data with bin edges
        ax.hist(X_original, bins=bin_edges, alpha=0.6, color='steelblue', edgecolor='black', linewidth=1.2)
        
        # Add vertical lines at bin edges
        for edge in bin_edges:
            ax.axvline(edge, color='red', linestyle='--', linewidth=1, alpha=0.7)
        
        # Add bin labels
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        y_max = ax.get_ylim()[1]
        for i, center in enumerate(bin_centers):
            ax.text(center, y_max * 0.95, f'Bin {i}', 
                   ha='center', va='top', fontsize=8, 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
        
        ax.set_xlabel(f'{feature} Value', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title(f'{feature} - Discretization into {n_bins} Bins', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add text box with statistics
        textstr = f'Min: {X_original.min():.2f}\nMax: {X_original.max():.2f}\nBins: {n_bins}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)
    
    # Hide any unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved discretization visualization to: {save_path}")


def plot_joint_distributions(df, feature_cols, target_col, n_bins=10, save_path="joint_distributions.png"):
    """
    Plot 2D histograms (heatmaps) showing joint distributions between each feature and target.
    This visualizes what the discretized MI calculation is measuring.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and target
    feature_cols : list
        List of feature column names
    target_col : str
        Target column name
    n_bins : int
        Number of bins for discretization
    save_path : str
        Path to save the plot
    """
    from sklearn.preprocessing import KBinsDiscretizer
    
    n_features = len(feature_cols)
    n_rows = (n_features + 1) // 2
    n_cols = 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    axes = axes.flatten()
    
    # Discretize target
    y = df[target_col].values
    y_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
    y_binned = y_discretizer.fit_transform(y.reshape(-1, 1)).flatten().astype(int)
    
    for idx, feature in enumerate(feature_cols):
        ax = axes[idx]
        
        # Discretize feature
        X = df[feature].values
        X_discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
        X_binned = X_discretizer.fit_transform(X.reshape(-1, 1)).flatten().astype(int)
        
        # Create 2D histogram (joint probability)
        joint_hist = np.zeros((n_bins, n_bins))
        for i in range(len(X_binned)):
            joint_hist[int(X_binned[i]), int(y_binned[i])] += 1
        
        # Normalize to probabilities
        joint_prob = joint_hist / joint_hist.sum()
        
        # Plot heatmap
        im = ax.imshow(joint_prob, cmap='YlOrRd', aspect='auto', origin='lower', 
                      interpolation='nearest')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('P(X, Y)', fontsize=10, fontweight='bold')
        
        ax.set_xlabel(f'{target_col} Bin', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'{feature} Bin', fontsize=11, fontweight='bold')
        ax.set_title(f'Joint Distribution: {feature} vs {target_col}', fontsize=12, fontweight='bold')
        
        # Set tick labels
        ax.set_xticks(range(n_bins))
        ax.set_yticks(range(n_bins))
        
        # Calculate MI for this feature
        p_x = joint_prob.sum(axis=1)
        p_y = joint_prob.sum(axis=0)
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                if joint_prob[i, j] > 0:
                    mi += joint_prob[i, j] * np.log(joint_prob[i, j] / (p_x[i] * p_y[j] + 1e-10))
        
        # Add MI value as text
        textstr = f'MI = {mi:.3f}'
        props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        ax.text(0.98, 0.98, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', horizontalalignment='right', 
                bbox=props, fontweight='bold')
    
    # Hide any unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved joint distributions plot to: {save_path}")


def plot_conditional_mi(cmi_df, mi_total, save_path="conditional_MI_unique_info.png"):
    """
    Visualize Individual vs Unique Mutual Information.
    
    Shows how much information each feature provides alone (Individual MI) 
    versus how much UNIQUE information it provides when all other features 
    are already known (Unique MI).
    
    Parameters:
    -----------
    cmi_df : pandas.DataFrame
        Conditional MI results from calculate_conditional_mi
    mi_total : float
        Total MI with all features combined (not used in single plot)
    save_path : str
        Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x_pos = np.arange(len(cmi_df))
    width = 0.35
    
    bars1 = ax.bar(x_pos - width/2, cmi_df['Individual_MI'], width, 
                    label='Individual MI', color='steelblue', edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x_pos + width/2, cmi_df['Unique_MI'], width,
                    label='Unique MI', color='coral', edgecolor='black', linewidth=1.2)
    
    ax.set_xlabel('Features', fontsize=13, fontweight='bold')
    ax.set_ylabel('Mutual Information', fontsize=13, fontweight='bold')
    ax.set_title('Individual vs Unique Mutual Information', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cmi_df['Feature'], rotation=45, ha='right', fontsize=11)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Add explanatory text box
    explanation = "Individual MI: Feature alone\nUnique MI: When others known"
    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    ax.text(0.02, 0.98, explanation, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved conditional MI plot to: {save_path}")


def main():
    """
    Main analysis pipeline.
    """
    print("="*70)
    print("FEATURE IMPORTANCE ANALYSIS USING INFORMATION THEORY")
    print("="*70)
    
    # Load data
    print("\nLoading data...")
    df_lowpass = pd.read_csv("Processed_data_with_dHR_lowpass_filter.csv")
    print(f"Loaded {len(df_lowpass)} samples from lowpass filtered data")
    
    # Define features and target
    feature_cols = ["BF", "VE", "ACC", "HR", "CAD", "dHR(bpm)"]
    target_col = "VO2_per_kg"
    
    print(f"\nFeatures: {feature_cols}")
    print(f"Target: {target_col}")
    
    # 1. Mutual Information Analysis
    print("\n" + "-"*70)
    print("1. MUTUAL INFORMATION ANALYSIS (TWO METHODS)")
    print("-"*70)
    mi_df = calculate_mutual_information(df_lowpass, feature_cols, target_col, 
                                         n_neighbors=5, n_bins=10, method='both')
    print("\nMutual Information Scores (Comparing Methods):")
    print(mi_df.to_string(index=False))
    
    print("\nMethod Comparison:")
    print("  • MI_KNN: k-nearest neighbors estimator (continuous, non-parametric)")
    print("  • MI_Discretized: Binning method (converts to discrete, then calculates MI)")
    print("  • MI_Average: Mean of both methods (more robust)")
    
    # Check correlation between methods
    method_corr = np.corrcoef(mi_df['MI_KNN'], mi_df['MI_Discretized'])[0, 1]
    print(f"\n  Correlation between methods: {method_corr:.3f}")
    if method_corr > 0.9:
        print("  → Excellent agreement between methods!")
    elif method_corr > 0.7:
        print("  → Good agreement - results are reliable")
    else:
        print("  → Warning: Methods disagree - results may be sensitive to parameters")
    
    print("\nInterpretation:")
    print("- MI values measure dependency strength (always >= 0)")
    print("- Higher MI = stronger predictive relationship with VO2_per_kg")
    print("- MI Normalized: Relative importance as percentage")
    print(f"- Top feature: {mi_df.iloc[0]['Feature']} (MI_Avg: {mi_df.iloc[0]['MI_Average']:.3f})")
    print("\nNote: MI captures both linear AND non-linear relationships")
    print("      KNN method is continuous; Discretization uses binning strategy")
    
    # Compare with linear regression for validation
    print("\n" + "-"*70)
    print("COMPARISON: Mutual Information vs Linear Regression Coefficients")
    print("-"*70)
    
    # Fit linear regression
    X = df_lowpass[feature_cols].values
    y = df_lowpass[target_col].values
    
    # Standardize features for fair comparison of coefficients
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    lr_model = LinearRegression()
    lr_model.fit(X_scaled, y)
    
    comparison_df = pd.DataFrame({
        'Feature': feature_cols,
        'MI_KNN': [mi_df[mi_df['Feature'] == f]['MI_KNN'].values[0] for f in feature_cols],
        'MI_Discretized': [mi_df[mi_df['Feature'] == f]['MI_Discretized'].values[0] for f in feature_cols],
        'MI_Average': [mi_df[mi_df['Feature'] == f]['MI_Average'].values[0] for f in feature_cols],
        'MI_Rank': [mi_df[mi_df['Feature'] == f].index[0] + 1 for f in feature_cols],
        'LR_Coefficient': lr_model.coef_,
        'LR_Abs_Coef': np.abs(lr_model.coef_)
    })
    comparison_df['LR_Rank'] = comparison_df['LR_Abs_Coef'].rank(ascending=False).astype(int)
    comparison_df = comparison_df.sort_values('MI_Average', ascending=False)
    
    print("\nFeature Comparison (MI vs Linear Regression):")
    print(comparison_df[['Feature', 'MI_Average', 'MI_Rank', 'LR_Coefficient', 'LR_Rank']].to_string(index=False))
    
    print("\nKey Differences:")
    print("  • MI captures both linear AND non-linear relationships")
    print("  • LR coefficients only capture linear relationships")
    print("  • MI is always positive; LR coefficients can be negative")
    print("  • If rankings differ significantly, non-linear relationships may be important!")
    
    # Calculate rank correlation
    from scipy.stats import spearmanr
    rank_corr, _ = spearmanr(comparison_df['MI_Rank'], comparison_df['LR_Rank'])
    print(f"\n  Rank correlation between MI and LR: {rank_corr:.3f}")
    if rank_corr > 0.8:
        print("  → High agreement: Relationships are mostly linear")
    elif rank_corr > 0.5:
        print("  → Moderate agreement: Some non-linear relationships present")
    else:
        print("  → Low agreement: Strong non-linear relationships detected!")
    
    # 2. Conditional Mutual Information Analysis
    print("\n" + "-"*70)
    print("2. CONDITIONAL MUTUAL INFORMATION ANALYSIS (DISCRETIZED METHOD)")
    print("-"*70)
    cmi_df, mi_total = calculate_conditional_mi(df_lowpass, feature_cols, target_col, n_bins=10)
    print("\nConditional MI Analysis (Unique vs Redundant Information):")
    print(cmi_df.to_string(index=False))
    
    print(f"\nTotal MI with all features: {mi_total:.3f}")
    print("\nInterpretation:")
    print("  • Individual_MI: Information from this feature alone")
    print("  • MI_without_feature: Information from ALL OTHER features (excluding this one)")
    print("  • Unique_MI: MI(all) - MI(without this) = unique contribution")
    print("  • Redundant_MI: Individual_MI - Unique_MI = overlapping information")
    print("  • Redundancy_%: Percentage of feature's information that's redundant")
    print("\nFeature Selection Guidance:")
    print("  → High Unique_MI = Essential feature (hard to replace)")
    print("  → High Redundancy_% = Can potentially drop without losing much information")
    print("  → MI_without_feature shows how well OTHER features predict without this one")
    
    # 3. Shannon Entropy Analysis
    print("\n" + "-"*70)
    print("3. SHANNON ENTROPY ANALYSIS")
    print("-"*70)
    entropy_df = analyze_feature_entropy(df_lowpass, feature_cols, target_col)
    print("\nFeature Entropy (Variability):")
    print(entropy_df.to_string(index=False))
    
    print("\nInterpretation:")
    print("- Higher entropy = more variability/information in the feature")
    print("- Features with low entropy may have limited predictive power")
    print("- Entropy values are always positive (measured in bits)")
    print("- Maximum entropy occurs when all bins have equal probability")
    print("- Minimum entropy (0) occurs when only one value is present")
    
    print(f"\nEntropy Statistics:")
    entropy_features = entropy_df[entropy_df['Feature'] != entropy_df['Feature'].iloc[-1]]
    print(f"  Highest: {entropy_features.iloc[entropy_features['Entropy'].argmax()]['Feature']} ({entropy_features['Entropy'].max():.2f} bits)")
    print(f"  Lowest:  {entropy_features.iloc[entropy_features['Entropy'].argmin()]['Feature']} ({entropy_features['Entropy'].min():.2f} bits)")
    print(f"  Mean:    {entropy_features['Entropy'].mean():.2f} bits")
    
    # 4. Feature Redundancy Analysis
    print("\n" + "-"*70)
    print("4. INTER-FEATURE CORRELATION ANALYSIS")
    print("-"*70)
    feature_corr_matrix = calculate_feature_redundancy(df_lowpass, feature_cols)
    print("\nInter-feature Correlation Matrix:")
    print(feature_corr_matrix.to_string())
    
    # Find highly correlated pairs
    print("\nHighly Correlated Feature Pairs (|r| > 0.7):")
    for i in range(len(feature_cols)):
        for j in range(i+1, len(feature_cols)):
            corr_val = feature_corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:
                print(f"  {feature_cols[i]} <-> {feature_cols[j]}: r = {corr_val:.3f}")
    
    # 5. Summary and Recommendations
    print("\n" + "="*70)
    print("SUMMARY AND RECOMMENDATIONS")
    print("="*70)
    
    # Create comprehensive ranking table
    print("\nComprehensive Feature Ranking:")
    ranking_df = pd.DataFrame({
        'Feature': feature_cols,
        'Individual_MI': [cmi_df[cmi_df['Feature'] == f]['Individual_MI'].values[0] for f in feature_cols],
        'Unique_MI': [cmi_df[cmi_df['Feature'] == f]['Unique_MI'].values[0] for f in feature_cols],
        'Redundancy_%': [cmi_df[cmi_df['Feature'] == f]['Redundancy_%'].values[0] for f in feature_cols],
    })
    ranking_df = ranking_df.sort_values('Unique_MI', ascending=False)
    print(ranking_df.to_string(index=False))
    
    print("\nFeature Selection Recommendations:")
    print(f"  1. MUST INCLUDE (High Unique MI):")
    top_3 = ranking_df.head(3)
    for i, (idx, row) in enumerate(top_3.iterrows()):
        print(f"     • {row['Feature']:12s} - Unique MI: {row['Unique_MI']:.3f} ({row['Redundancy_%']:.1f}% redundant)")
    
    print(f"\n  2. CONSIDER CAREFULLY (Moderate Redundancy):")
    middle = ranking_df.iloc[3:5] if len(ranking_df) > 3 else ranking_df.iloc[3:]
    for i, (idx, row) in enumerate(middle.iterrows()):
        print(f"     • {row['Feature']:12s} - Unique MI: {row['Unique_MI']:.3f} ({row['Redundancy_%']:.1f}% redundant)")
    
    if len(ranking_df) > 5:
        print(f"\n  3. POTENTIALLY REDUNDANT (High Redundancy):")
        bottom = ranking_df.tail(1)
        for i, (idx, row) in enumerate(bottom.iterrows()):
            print(f"     • {row['Feature']:12s} - Unique MI: {row['Unique_MI']:.3f} ({row['Redundancy_%']:.1f}% redundant)")
    
    print("\nKey Insights:")
    top_feature = ranking_df.iloc[0]['Feature']
    top_unique_mi = ranking_df.iloc[0]['Unique_MI']
    print(f"  • {top_feature} provides the most unique information (Unique MI: {top_unique_mi:.3f})")
    print(f"  • Total information from all features: {mi_total:.3f}")
    print(f"  • Using top 3 features captures {ranking_df.head(3)['Unique_MI'].sum()/mi_total*100:.1f}% of total information")
    
    # Generate visualizations
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    plot_mi_comparison(mi_df, save_path="feature_importance_MI.png")
    plot_conditional_mi(cmi_df, mi_total, save_path="conditional_MI_unique_info.png")
    plot_correlation_heatmap(feature_corr_matrix, save_path="feature_redundancy_heatmap.png")
    plot_comprehensive_comparison(mi_df, entropy_df, save_path="comprehensive_feature_analysis.png")
    plot_discretized_data(df_lowpass, feature_cols, target_col, n_bins=10, save_path="discretized_data_visualization.png")
    plot_joint_distributions(df_lowpass, feature_cols, target_col, n_bins=10, save_path="joint_distributions.png")
    
    # Save results to CSV
    print("\nSaving results to CSV files...")
    mi_df.to_csv("feature_MI_scores.csv", index=False)
    cmi_df.to_csv("feature_conditional_MI.csv", index=False)
    entropy_df.to_csv("feature_entropy.csv", index=False)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("\nGenerated files:")
    print("  CSV Files:")
    print("    - feature_MI_scores.csv (individual MI scores)")
    print("    - feature_conditional_MI.csv (unique contributions)")
    print("    - feature_entropy.csv (variability measures)")
    print("  Visualizations:")
    print("    - feature_importance_MI.png")
    print("    - conditional_MI_unique_info.png (Individual vs Unique MI)")
    print("    - feature_redundancy_heatmap.png")
    print("    - comprehensive_feature_analysis.png")
    print("    - discretized_data_visualization.png")
    print("    - joint_distributions.png")


if __name__ == "__main__":
    main()
