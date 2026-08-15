# Customer Segmentation — Unsupervised Learning

## Overview
Segments retail customers into actionable personas using K-Means clustering and PCA, 
built as Project 3 for DecodeLabs' Data Science Industrial Training (Batch 2026).

## Methodology
1. Feature engineering — expanded 4 base columns into 21 features via interaction terms, 
   polynomial terms, and encoding
2. Standardization (StandardScaler)
3. Dimensionality reduction (PCA → 3 components)
4. K-Means clustering, K selected via Elbow Method + Silhouette Score (K=4)
5. Cluster translation into 4 business personas

## Results
4 customer personas identified:
- The Cautious Elders
- The Reserved Earners
- The Budget-Conscious Spenders
- The High-Value Trendsetters

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn

## How to Run
1. Activate environment: `conda activate base` (or your venv)
2. Install dependencies: `pip install -r requirements.txt`
3. Open `notebook/customer_segmentation_analysis.ipynb` and run all cells