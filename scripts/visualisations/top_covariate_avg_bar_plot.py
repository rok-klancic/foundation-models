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

MODELS_TO_PLOT = ['statistical + time_moe_ridge_regression',
                  'statistical + time_moe_linear_regression',
                  'time_moe + statistical_linear_regression',
                  'time_moe + statistical_ridge_regression',
                  'statistical + Time-MoE + statistical_ridge_regression',
                  'statistical + Time-MoE + statistical_linear_regression', 
                  'hidden_layer + statistical_gradient_boosting',
                  'hidden_layer + statistical_random_forest',
                  'last_layer_weather_injection_weather_mlp']

english_to_slovene = {
    'statistical + time_moe_ridge_regression': 'ZP: LR (L2) + TMoE', 
    'statistical + time_moe_linear_regression': 'ZP: LR + TMoE',
    'time_moe + statistical_ridge_regression': 'ZP: TMoE + LR (L2)',
    'statistical + Time-MoE + statistical_ridge_regression': 'VP: LR (L2) + TMoE',
    'statistical + Time-MoE + statistical_linear_regression': 'VP: LR + TMoE',
    'time_moe + statistical_linear_regression': 'ZP: TMoE + LR', 
    'hidden_layer + statistical_random_forest': 'Zadnji sloj + RF',
    'hidden_layer + statistical_gradient_boosting': 'Zadnji sloj + GBR',
    'last_layer_weather_injection_weather_mlp': 'Vnos zunanjih spremenljivk'
}

# Define colors for the models
colors = ['#117733', '#999933', '#DDCC77', '#CC6677', '#882255']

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
    color_index = original_index // 2
    model_colors.append(colors[color_index % len(colors)])

# Create a horizontal bar plot comparing the average scores of the selected models
plt.figure(figsize=(10, 6))
y = range(len(sorted_models))

bars = plt.barh(y, sorted_avg_scores, color=model_colors)

plt.ylabel('Modeli')
plt.xlabel('Povprečne vrednosti R²')
plt.title('Primerjava povprečnih R² vrednosti za razširitve Time-MoE')
plt.yticks(y, [english_to_slovene[model] for model in sorted_models])
#plt.legend(bars, [english_to_slovene[model] for model in sorted_models])
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the plot
plt.savefig(os.path.join(SAVE_FIGURES_PATH, 'top_covariate_avg_bar_plot.pdf'), bbox_inches='tight')
plt.show()