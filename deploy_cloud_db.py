# deploy_cloud_db.py
import pandas as pd
import psycopg2
import os
import toml
from sqlalchemy import create_engine

# 1. Coordinate absolute internal file tracking vectors
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANNOTATIONS_FILE = os.path.join(BASE_DIR, "clinical_annotations.tsv")
ALLELES_FILE = os.path.join(BASE_DIR, "clinical_ann_alleles.tsv")
SECRETS_PATH = os.path.join(BASE_DIR, ".streamlit", "secrets.toml")


print("   TRANSMITTING KNOWLEDGE & USER LAYER TO CLOUD     ")


if not os.path.exists(SECRETS_PATH):
    print(f"[ERROR] Secrets file not found at {SECRETS_PATH}")
elif not os.path.exists(ANNOTATIONS_FILE) or not os.path.exists(ALLELES_FILE):
    print(f"[ERROR] Source clinical TSV files missing from: {BASE_DIR}")
else:
    try:
        # Load cloud credentials securely
        config_env = toml.load(SECRETS_PATH)
        CLOUD_DB_URI = config_env["CLOUD_DB_URI"]

        # Establish connection to Render PostgreSQL
        conn = psycopg2.connect(CLOUD_DB_URI)
        cursor = conn.cursor()

        print("1. Flushing legacy schemas and re-instantiating Cloud tables...")
        # CASCADE ensures we drop dependencies cleanly
        cursor.execute("DROP TABLE IF EXISTS phgkb_alleles CASCADE;")
        cursor.execute("DROP TABLE IF EXISTS phgkb_annotations CASCADE;")
        cursor.execute("DROP TABLE IF EXISTS patient_records CASCADE;")
        conn.commit()

        # Table A: Knowledge base Guidelines
        cursor.execute("""
            CREATE TABLE phgkb_annotations (
                annotation_id INTEGER PRIMARY KEY,
                gene TEXT,
                level_of_evidence TEXT,
                drugs TEXT,
                phenotypes TEXT
            );
        """)

        # Table B: Genomic Allele Logic
        cursor.execute("""
            CREATE TABLE phgkb_alleles (
                id SERIAL PRIMARY KEY,
                annotation_id INTEGER REFERENCES phgkb_annotations(annotation_id),
                genotype_allele TEXT,
                annotation_text TEXT
            );
        """)

        # Table C: Patient EHR Demographics (Specific Objective 1)
        cursor.execute("""
            CREATE TABLE patient_records (
                patient_id VARCHAR(50) PRIMARY KEY,
                age INTEGER,
                renal_function REAL,
                cyp2d6_profile TEXT,
                cyp2c19_profile TEXT,
                medical_history_notes TEXT
            );
        """)
        conn.commit()

        # 2. Ingest Sample Patient Data
        print("2. Ingesting baseline patient clinical history matrices...")
        sample_patients = [
            ("PT-2026735", 31, 70.0, "Wild-Type (Normal)", "Wild-Type (Normal)", "Baseline check. No prior ADR events recorded."),
            ("PT-9948211", 78, 35.5, "Mutant Variant / Intermediate", "Mutant Variant / Intermediate", "Chronic renal insufficiency. High risk cardiovascular monitoring."),
            ("PT-4410293", 52, 95.0, "Wild-Type (Normal)", "Mutant Variant / Intermediate", "Prior adverse reaction to anti-epileptic treatment line.")
        ]
        cursor.executemany("""
            INSERT INTO patient_records VALUES (%s, %s, %s, %s, %s, %s);
        """, sample_patients)
        conn.commit()

        # 3. Parse and load PharmGKB data layers
        print("3. Processing PharmGKB source tables for cloud upload...")
        df_ann = pd.read_csv(ANNOTATIONS_FILE, sep="\t", low_memory=False)
        df_all = pd.read_csv(ALLELES_FILE, sep="\t", low_memory=False)

        df_ann.columns = df_ann.columns.str.upper()
        df_all.columns = df_all.columns.str.upper()

        # Filter for relevant genomic markers
        df_ann_filtered = df_ann[df_ann['GENE'].astype(str).str.upper().str.contains('CYP')].copy()

        ann_inserts = df_ann_filtered[['CLINICAL ANNOTATION ID', 'GENE', 'LEVEL OF EVIDENCE', 'DRUG(S)', 'PHENOTYPE(S)']].copy()
        ann_inserts.columns = ['annotation_id', 'gene', 'level_of_evidence', 'drugs', 'phenotypes']
        ann_inserts = ann_inserts.fillna("None")

        all_inserts = df_all[['CLINICAL ANNOTATION ID', 'GENOTYPE/ALLELE', 'ANNOTATION TEXT']].copy()
        all_inserts.columns = ['annotation_id', 'genotype_allele', 'annotation_text']
        all_inserts = all_inserts[all_inserts['annotation_id'].isin(ann_inserts['annotation_id'])]
        all_inserts = all_inserts.fillna("None")

        print("4. Streaming relational matrices to the Cloud PostgreSQL node...")
        engine = create_engine(CLOUD_DB_URI.replace("postgresql://", "postgresql+psycopg2://"))

        # Use SQLAlchemy to bulk-load data frames efficiently
        ann_inserts.to_sql('phgkb_annotations', engine, if_exists='append', index=False)
        all_inserts.to_sql('phgkb_alleles', engine, if_exists='append', index=False)

        print("\n====================================================")
        print("[SUCCESS] Cloud infrastructure deployed successfully!")
        print(f"-> 'patient_records': {len(sample_patients)} samples.")
        print(f"-> 'phgkb_annotations': {len(ann_inserts)} knowledge rules.")
        print("====================================================")

        conn.close()
    except Exception as e:
        print(f"\n[ERROR] Cloud schema deployment failed: {e}")
