import os
import sys
import joblib
import pandas as pd

def get_input(prompt, type_func, default, choices=None):
    while True:
        try:
            val = input(f"{prompt} [{default}]: ").strip()
            if not val:
                return default
            typed_val = type_func(val)
            if choices and typed_val not in choices:
                print(f"Invalid choice. Please select from {choices}.")
                continue
            return typed_val
        except ValueError:
            print("Invalid input format. Please try again.")

def main():
    model_path = os.path.join('models', 'placement_model.joblib')
    preprocessor_path = os.path.join('models', 'preprocessor.joblib')
    
    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        print("Error: Saved model or preprocessor files not found in 'models/' directory.")
        print("Please run 'python main.py' first to train the model.")
        sys.exit(1)
        
    print("="*60)
    print("PLACEMENT PREDICTOR CLI")
    print("="*60)
    print("Please enter the student's details (press Enter to accept default):")
    
    # Numerical Inputs
    cgpa = get_input("CGPA (0.0 to 10.0)", float, 8.5)
    attendance = get_input("Attendance Percent (0.0 to 100.0)", float, 85.0)
    internships = get_input("Number of Internships", int, 1)
    projects = get_input("Number of Projects", int, 2)
    workshops = get_input("Number of Workshops Attended", int, 1)
    certifications = get_input("Number of Certifications", int, 1)
    publications = get_input("Number of Publications", int, 0)
    extracurricular = get_input("Extra-Curricular Activities (1 for Yes, 0 for No)", int, 1, choices=[0, 1])
    
    aptitude = get_input("Aptitude Test Score (0.0 to 100.0)", float, 75.0)
    soft_skills = get_input("Soft Skills Rating (0.0 to 5.0)", float, 4.0)
    coding_test = get_input("Coding Test Score (0.0 to 100.0)", float, 80.0)
    mock_interview = get_input("Mock Interview Score (0.0 to 100.0)", float, 78.0)
    
    # Categorical Inputs
    gender = get_input("Gender (Male / Female)", str, "Male", choices=["Male", "Female"])
    college_tier = get_input("College Tier (Tier1 / Tier2 / Tier3)", str, "Tier2", choices=["Tier1", "Tier2", "Tier3"])
    stream = get_input("Stream (CS / IT / ECE / EE / Mechanical / Civil)", str, "CS", choices=["CS", "IT", "ECE", "EE", "Mechanical", "Civil"])
    backlogs = get_input("History of Backlogs (Yes / No)", str, "No", choices=["Yes", "No"])
    hostel = get_input("Hostel (Yes / No)", str, "No", choices=["Yes", "No"])
    
    # Derive CGPA Tier
    cgpa_tier = 'Low' if cgpa < 7.0 else ('Mid' if cgpa < 8.0 else 'High')
    
    # Create input dictionary matching columns of original dataframe
    student_data = {
        'CGPA': [cgpa],
        'AttendancePercent': [attendance],
        'Internships': [internships],
        'Projects': [projects],
        'Workshops': [workshops],
        'Certifications': [certifications],
        'Publications': [publications],
        'ExtraCurricular': [extracurricular],
        'AptitudeTestScore': [aptitude],
        'SoftSkillsRating': [soft_skills],
        'CodingTestScore': [coding_test],
        'MockInterviewScore': [mock_interview],
        'Gender': [gender],
        'CollegeTier': [college_tier],
        'Stream': [stream],
        'HistoryOfBacklogs': [backlogs],
        'Hostel': [hostel],
        'CGPA_Tier': [cgpa_tier]
    }
    
    df_input = pd.DataFrame(student_data)
    
    print("\nLoading preprocessor and model...")
    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    
    # Preprocess
    X_processed = preprocessor.transform(df_input)
    
    # Predict
    prediction = model.predict(X_processed)[0]
    probability = model.predict_proba(X_processed)[0][1]
    
    print("\n" + "="*50)
    print("PLACEMENT PREDICTION RESULT")
    print("="*50)
    if prediction == 1:
        print(f"Status: PLACED [YES]")
    else:
        print(f"Status: NOT PLACED [NO]")
    print(f"Placement Probability: {probability*100:.2f}%")
    print("="*50)

if __name__ == '__main__':
    main()
