import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def generate_and_save_plots(df, output_dir='reports'):
    """
    Generates all visualization plots from the EDA notebook and saves them to the output directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Set modern plotting aesthetics
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12, 'figure.titlesize': 16})

    # 1. Missing Values Plot
    print("Generating missing values plot...")
    missing_values_count = df.isnull().sum()
    missing_values_count = missing_values_count[missing_values_count > 0]
    
    if len(missing_values_count) > 0:
        plt.figure(figsize=(10, 6))
        sns.barplot(x=missing_values_count.index, y=missing_values_count.values, hue=missing_values_count.index, palette='viridis', legend=False)
        plt.title('Count of Missing Values per Column')
        plt.xlabel('Column')
        plt.ylabel('Number of Missing Values')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'missing_values.png'))
        plt.close()
    
    # 2. Correlation Matrix Plot
    print("Generating correlation matrix plot...")
    numeric_cols = df.select_dtypes(include=['number']).columns
    cols_for_corr = [col for col in numeric_cols if col not in ['StudentID', 'IsAnomaly']]
    correlation_matrix = df[cols_for_corr].corr()
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Matrix of Numeric Features')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_matrix.png'))
    plt.close()

    # 3. Influence on PlacementStatus (Correlation)
    print("Generating feature correlation with PlacementStatus plot...")
    independent_variables = [
        'CGPA', 'AttendancePercent', 'Internships', 'Projects', 'Workshops',
        'Certifications', 'Publications', 'AptitudeTestScore', 'SoftSkillsRating',
        'CodingTestScore', 'MockInterviewScore', 'ExtraCurricular'
    ]
    # Handle missing values temporarily for correlation calculation
    temp_df = df.copy()
    for col in independent_variables:
        if col in temp_df.columns:
            temp_df[col] = temp_df[col].fillna(temp_df[col].mean())
            
    correlations = temp_df[independent_variables + ['PlacementStatus']].corr()['PlacementStatus'].drop('PlacementStatus')
    correlations = correlations.sort_values(ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=correlations.values, y=correlations.index, hue=correlations.index, palette='viridis', legend=False)
    plt.title('Influence of Variables on PlacementStatus (Correlation Coefficient)')
    plt.xlabel('Correlation Coefficient')
    plt.ylabel('Variables')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_influence.png'))
    plt.close()

    # 4. Box Plots by Placement Status
    print("Generating box plots by Placement Status...")
    variables_for_boxplot = [
        'CGPA', 'Internships', 'Projects', 'Workshops', 'Certifications',
        'AptitudeTestScore', 'SoftSkillsRating', 'CodingTestScore', 'MockInterviewScore'
    ]
    n_vars_bp = len(variables_for_boxplot)
    n_cols_bp = 2
    n_rows_bp = (n_vars_bp + n_cols_bp - 1) // n_cols_bp
    
    plt.figure(figsize=(n_cols_bp * 6, n_rows_bp * 5))
    for i, col in enumerate(variables_for_boxplot):
        if col in temp_df.columns:
            plt.subplot(n_rows_bp, n_cols_bp, i + 1)
            sns.boxplot(x='PlacementStatus', y=col, data=temp_df, hue='PlacementStatus', palette='viridis', legend=False)
            plt.title(f'{col} Distribution by Placement Status')
            plt.xlabel('Placement Status (0: Not Placed, 1: Placed)')
            plt.ylabel(col)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boxplots_by_placement.png'))
    plt.close()

    # 5. Categorical Feature Placement Rates
    print("Generating placement rates by categorical columns plot...")
    categorical_cols = ["Gender", "CollegeTier", "CGPA_Tier", "Stream", "HistoryOfBacklogs", "Hostel"]
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    axes = axes.flatten()
    
    for idx, col in enumerate(categorical_cols):
        if col in temp_df.columns:
            sub_group = temp_df.groupby(col)["PlacementStatus"].agg(["count", "mean"]).reset_index()
            sub_group.columns = [col, "Total Students", "Placement Rate"]
            
            sns.barplot(x=col, y="Placement Rate", data=sub_group, ax=axes[idx], hue=col, palette="viridis", legend=False)
            axes[idx].set_title(f"Placement Rate by {col}")
            axes[idx].set_ylim(0, 1.1)
            axes[idx].set_ylabel("Placement Rate")
            
            for p in axes[idx].patches:
                height = p.get_height()
                axes[idx].text(p.get_x() + p.get_width()/2., height + 0.02, f'{height:.2%}', ha="center")
                
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'categorical_placement_rates.png'))
    plt.close()
    
    print(f"All visual plots saved successfully to the folder: {output_dir}")
