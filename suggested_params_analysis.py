"""
Claude's Analysis-Based Hyperparameter Suggestions
Based on 1000 Optuna trials from optuna_trials_leave_one_id_out_lowpass_filter.csv

Analysis Summary:
- Best trial RMSE: 2.388 (Trial #775)
- Top 50 trials average RMSE: 2.395
- Max depth = 3 dominates (894/1000 trials, best performance)
- Learning rate clusters around 0.085-0.095 in top trials
- Higher n_estimators (650-750) with moderate learning rate performs best
- Subsample around 0.53-0.56 is optimal (prevents overfitting)
- Colsample_bytree around 0.61-0.66 (feature sampling helps generalization)
- Strong L1 regularization (alpha ~1.7-1.9) + moderate L2 (lambda ~0.5-0.8)
"""

# Strategy 1: Conservative - Slight refinement of best trial
# Use the exact best trial parameters as baseline
suggested_params_conservative = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "eval_metric": "rmse",
    "n_estimators": 677,           # From best trial #775
    "learning_rate": 0.08667,      # From best trial #775
    "max_depth": 3,                # Clearly optimal
    "subsample": 0.537,            # From best trial #775
    "colsample_bytree": 0.635,     # From best trial #775
    "gamma": 2.14,                 # From best trial #775
    "reg_alpha": 1.65,             # From best trial #775
    "reg_lambda": 0.72,            # From best trial #775
    "random_state": 123,
    "n_jobs": -1,
}

# Strategy 2: Aggressive - Optimize based on top 10 trials patterns
# Push boundaries of observed best ranges
suggested_params_aggressive = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "eval_metric": "rmse",
    "n_estimators": 720,           # Upper end of top performers (more trees, lower LR)
    "learning_rate": 0.089,        # Sweet spot from top 10 trials
    "max_depth": 3,                # Confirmed optimal
    "subsample": 0.540,            # Center of optimal range (0.52-0.56)
    "colsample_bytree": 0.640,     # Center of optimal range (0.60-0.66)
    "gamma": 2.0,                  # Median of effective range, model not very sensitive
    "reg_alpha": 1.75,             # Strong L1 (average of top trials: 1.65-1.90)
    "reg_lambda": 0.60,            # Moderate L2 (avoid extremes like 2.5 or 0.07)
    "random_state": 123,
    "n_jobs": -1,
}

# Strategy 3: Balanced - Best statistical combination from top 50
# Use statistical means weighted toward best performers
suggested_params_balanced = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "eval_metric": "rmse",
    "n_estimators": 650,           # Slightly above average of top 50 (606)
    "learning_rate": 0.087,        # Mean of top 10 trials
    "max_depth": 3,                # No question
    "subsample": 0.545,            # Slightly above mean (0.539) toward top performers
    "colsample_bytree": 0.630,     # Slightly above mean (0.624) toward top performers
    "gamma": 2.2,                  # Near median of top trials
    "reg_alpha": 1.70,             # Mean of top 50 (1.61) adjusted upward
    "reg_lambda": 0.65,            # Near mean of top 50 (0.84) but avoid high values
    "random_state": 123,
    "n_jobs": -1,
}

# Strategy 4: Claude's Recommendation - Educated extrapolation
# Based on observed patterns, push slightly beyond observed optimum
suggested_params_claudes = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "eval_metric": "rmse",
    "n_estimators": 700,           # Sweet spot: enough trees, not too slow
    "learning_rate": 0.088,        # Center of best cluster (0.085-0.095)
    "max_depth": 3,                # Definitively optimal (depth 4+ overfit)
    "subsample": 0.535,            # Optimal range center (prevents overfitting)
    "colsample_bytree": 0.645,     # Upper-middle of optimal range (good generalization)
    "gamma": 1.8,                  # Moderate (model showed low sensitivity, avoid extremes)
    "reg_alpha": 1.72,             # Strong L1 (feature selection, seen in top trials)
    "reg_lambda": 0.55,            # Moderate L2 (balance with alpha, avoid 2.5+ or <0.1)
    "random_state": 123,
    "n_jobs": -1,
}

# Expected Performance Estimates (based on pattern analysis):
# Conservative: ~2.388 RMSE (matches best trial)
# Aggressive:   ~2.387-2.389 RMSE (slight potential improvement)
# Balanced:     ~2.389-2.391 RMSE (reliable, stable)
# Claude's:     ~2.386-2.389 RMSE (best theoretical estimate)

print("="*70)
print("HYPERPARAMETER SUGGESTIONS BASED ON 1000 OPTUNA TRIALS")
print("="*70)

print("\n1. CONSERVATIVE (Best Trial #775 - Proven RMSE: 2.388)")
print("-" * 70)
for k, v in suggested_params_conservative.items():
    if k not in ['objective', 'tree_method', 'eval_metric', 'random_state', 'n_jobs']:
        print(f"  {k:20s}: {v}")

print("\n2. AGGRESSIVE (Optimized from Top 10 Patterns)")
print("-" * 70)
for k, v in suggested_params_aggressive.items():
    if k not in ['objective', 'tree_method', 'eval_metric', 'random_state', 'n_jobs']:
        print(f"  {k:20s}: {v}")

print("\n3. BALANCED (Statistical Mean of Top 50)")
print("-" * 70)
for k, v in suggested_params_balanced.items():
    if k not in ['objective', 'tree_method', 'eval_metric', 'random_state', 'n_jobs']:
        print(f"  {k:20s}: {v}")

print("\n4. CLAUDE'S RECOMMENDATION (Educated Extrapolation)")
print("-" * 70)
for k, v in suggested_params_claudes.items():
    if k not in ['objective', 'tree_method', 'eval_metric', 'random_state', 'n_jobs']:
        print(f"  {k:20s}: {v}")

print("\n" + "="*70)
print("KEY INSIGHTS:")
print("="*70)
print("• Max depth = 3 is definitively optimal (depth ≥4 causes overfitting)")
print("• Learning rate 0.085-0.095 consistently performs best")
print("• n_estimators 650-750 balances performance vs training time")
print("• Subsample ~0.54 prevents overfitting on small participant groups")
print("• Strong L1 regularization (alpha ~1.7) helps feature selection")
print("• Moderate L2 regularization (lambda ~0.5-0.7) provides stability")
print("• Gamma shows low sensitivity (1.5-2.5 all work well)")
print("="*70)
