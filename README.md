# Genome-Guided Decision Support System (GG-DSS)
### Hybrid SMOTE-BPSO Feature Optimization & Cloud EHR Management System

---

## Live Production Deployment
The infrastructure is fully containerized, deployed, and operating live on the cloud. Clinicians, supervisors, and external assessment panels can interact with the system in real time here:
**[Live System Portal Host](https://medicalrecommendationsystem.streamlit.app/)**

---

## Comprehensive Project Overview
This repository contains the full production source code and architectural pipeline for our B.Sc. Computer Science Honors Final Year Project. 

In modern clinical setups, traditional electronic health reporting solutions often lack the predictive agility required to anticipate localized patient vulnerabilities to severe toxic side effects. This research addresses this gap by engineering a web-decentralized **Genome-Guided Decision Support System (GG-DSS)**. The primary objective is to equip medical officers with an automated, data-driven utility capable of evaluating complex interactions between patient clinical metrics and high-risk pharmacogenomic variations before standard therapy lines are initiated.

Our backend framework introduces a multi-tier pipeline engineered around a **Hybrid SMOTE-BPSO (Synthetic Minority Over-sampling Technique & Binary Particle Swarm Optimization)** classification architecture. The system successfully balances highly skewed clinical training arrays, identifies high-priority genomic features, and handles live patient ingestion using an encrypted relational cloud database socket.

---

## Specific Project Objectives
* **Objective 1 (Cloud EHR Ingestion):** Design and provision a centralized, cloud-hosted relational infrastructure using **PostgreSQL on Render** to handle patient baseline demographics, clinical variables, and historic clinical tracking metrics.
* **Objective 2 (Knowledge Base Aggregation):** Programmatically extract, clean, and map functional pharmacogenomic annotation pathways from raw **PharmGKB relational datasets**, filtering out irrelevant arrays to target key Cytochrome P450 (CYP) enzyme configurations.
* **Objective 3 (Web UI Engineering):** Construct a lightweight, highly scannable, and secure front-end presentation layer using **Streamlit** to give clinicians high-speed access to real-time risk summaries on any standard web browser.
* **Objective 4 (System Performance Auditing):** Evaluate the classification core using a strict **Safety-First Framework**, establishing conservative diagnostic thresholds that explicitly penalize missed adverse reactions (False Negatives) to ensure patient safety.

---

## System Architecture & Decoupled Infrastructure
To ensure absolute reliability, enterprise scalability, and compliance with data isolation standards, the system's design is fully decoupled across three independent cloud tiers:
