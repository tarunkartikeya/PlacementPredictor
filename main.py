import os
import joblib
from src.data_loader import load_data
from src.preprocessing import PlacementPreprocessor
from src.plots import generate_and_save_plots
from src.model import train_and_evaluate_model

def main():
    dataset_path = 'placement_predict_50k Dataset.csv'
    model_dir = 'models'
    reports_dir = 'reports'
    
    print("Step 1: Loading dataset...")
    df = load_data(dataset_path)
    print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    print("\nStep 2: Generating and saving EDA plots...")
    generate_and_save_plots(df, output_dir=reports_dir)
    
    print("\nStep 3: Fitting preprocessor...")
    preprocessor = PlacementPreprocessor()
    preprocessor.fit(df)
    
    # Save the preprocessor
    os.makedirs(model_dir, exist_ok=True)
    preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Preprocessor saved successfully to: {preprocessor_path}")
    
    print("\nStep 4: Preprocessing dataset...")
    X = preprocessor.transform(df)
    y = df['PlacementStatus'].astype(int)
    
    print("\nStep 5: Training and evaluating model...")
    model = train_and_evaluate_model(X, y, model_dir=model_dir)
    print("\nPipeline execution complete! Check 'reports/' for visualizations and 'models/' for saved artifacts.")

if __name__ == '__main__':
    main()
