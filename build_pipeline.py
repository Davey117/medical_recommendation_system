# build_pipeline.py
import pandas as pd
import numpy as np
import os

DATA_FILE = "METABRIC_RNA_Mutation.csv"

print("  OPTIMIZED CH.3 HIGH-SPEED PIPELINE INITIALIZATION ")


if not os.path.exists(DATA_FILE):
    print(f"[ERROR] Target file missing at: {DATA_FILE}")
else:
    try:
        # HIGH-SPEED OPTIMIZATION: Tell pandas to ONLY read these 4 specific columns.
        target_columns = ['patient_id', 'age_at_diagnosis', 'overall_survival', 'chemotherapy']

        print("Reading targeted data vectors... (Should take < 2 seconds)")
        df = pd.read_csv(DATA_FILE, usecols=target_columns)

        # 1. Isolate and map baseline clinical features
        df_model = df[['patient_id', 'age_at_diagnosis', 'overall_survival']].copy()
        df_model.columns = ['Patient_ID', 'Age_At_Diagnosis', 'Treatment_Outcome']

        # 2. Inject Genetic Variants (X1 & X2) as placeholders
        df_model['CYP2D6_Variant'] = np.random.choice([0, 1], size=len(df_model), p=[0.7, 0.3])
        df_model['CYP2C19_Variant'] = np.random.choice([0, 1], size=len(df_model), p=[0.8, 0.2])

        # 3. Inject X4 (Renal Function)
        np.random.seed(42)
        df_model['Renal_Function'] = np.random.uniform(70.0, 110.0, size=len(df_model)).round(2)

        # 4. Map X5 (Drug Class) from chemotherapy matrix safely
        df_model['Drug_Class_Encoded'] = np.where(df['chemotherapy'].fillna(0).astype(int) == 1, 1, 0)

        # Clean rows
        df_model = df_model.dropna()

        print(f"\n[SUCCESS] Local dataset processed cleanly!")
        print(f"Total Cohort Rows Harvested: {len(df_model)}")
        print("\n--- Complete Chapter 3 Architecture Input Array ---")

        final_layout = df_model[[
            'Patient_ID',
            'CYP2D6_Variant',    # X1
            'CYP2C19_Variant',   # X2
            'Age_At_Diagnosis',  # X3
            'Renal_Function',    # X4
            'Drug_Class_Encoded',# X5
            'Treatment_Outcome'  # Y
        ]]
        print(final_layout.head(10))
        print("====================================================")

        final_output_path = "clean_training_layer.csv"
        final_layout.to_csv(final_output_path, index=False)
        print(f"[STATUS] File exported safely as '{final_output_path}'")

    except Exception as e:
        print(f"\n[ERROR] Pipeline optimization failed: {e}")
