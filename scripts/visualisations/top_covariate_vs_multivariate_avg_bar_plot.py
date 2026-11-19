# Imports
import pandas as pd
import os
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 12})

# Constants and dictionaries
# ---------------------------
SAVE_FIGURES_PATH = '../../reports/all_models/figures'
TABLES_PATH = '../../reports/all_models/tables'

TABLES_TO_CONCATENATE = ['deep_learning_models', 'foundation_models', 'statistical_models', 'mlp_models', 'time_moe_covariate_models']

MODELS_TO_PLOT = ['time_moe + statistical_linear_regression', 
                  'statistical + time_moe_linear_regression',
                  'statistical + time_moe_ridge_regression', 
                  'linear_regression_multivariate', 
                  'ridge_regression_multivariate',
                  'mlp_multivariate',
                  'n_hits_multivariate',
                  'timesfm_multivariate']

english_to_slovene = {
    'time_moe + statistical_linear_regression': 'ZP: TMoE + LR',
    'statistical + time_moe_linear_regression': 'ZP: LR + TMoE',
    'statistical + time_moe_ridge_regression': 'ZP: LR (L2) + TMoE', 
    'linear_regression_multivariate': 'Multivariatna linearna  regresija',
    'ridge_regression_multivariate': 'Multivariatna linearna regresija (L2)',
    'mlp_multivariate': 'Multivariatni MLP',
    'n_hits_multivariate': 'N-HITS',
    'timesfm_multivariate': 'TimesFM'
}

# Define colors for the models
colors = ['#CC6677','#CC6677','#CC6677', '#332288', '#332288', '#44AA99', '#44AA99', '#117733']

# Main part
# ----------------------------
# Get the deep_learning_models, foundation_models and statistical_models tables
# and concatenate them
results_df = pd.DataFrame()
for table_name in TABLES_TO_CONCATENATE:
    table = pd.read_csv(os.path.join(TABLES_PATH, f'{table_name}.csv'))
    results_df = pd.concat([results_df, table], axis=1)

# Extract the specified models from the dataframe
models_df = results_df[MODELS_TO_PLOT]

# Calculate average R² scores across all horizons for each model
avg_scores = models_df.mean(axis=0)

# Sort models by average R² scores (descending order)
sorted_indices = avg_scores.sort_values(ascending=True).index
sorted_models = [model for model in sorted_indices]
sorted_avg_scores = [avg_scores[model] for model in sorted_models]

# Assign colors based on original model order (every 2 models get the same color)
model_colors = []
for i, model in enumerate(sorted_models):
    original_index = MODELS_TO_PLOT.index(model)
    color_index = original_index
    model_colors.append(colors[color_index % len(colors)])

# Create a horizontal bar plot comparing the average scores of the selected models
plt.figure(figsize=(10, 6))
y = range(len(sorted_models))

bars = plt.barh(y, sorted_avg_scores, color=model_colors)

plt.ylabel('Modeli')
plt.xlabel('Povprečne vrednosti R²')
plt.title('Povprečne R² vrednosti za razširitve Time-MoE in multivariatne modele')
plt.yticks(y, [english_to_slovene[model] for model in sorted_models])
#plt.legend(bars, [english_to_slovene[model] for model in sorted_models])
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the plot
plt.savefig(os.path.join(SAVE_FIGURES_PATH, 'top_covariate_vs_multivariate_avg_bar_plot.pdf'), bbox_inches='tight')
plt.show()