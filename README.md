# Titanic Survival Data — Cleaning & Feature Engineering

This is my first data science project, built as part of the DecodeLabs 
Data Science training kit. The goal was to take a messy, real-world 
dataset and turn it into something ready for machine learning — handling 
missing data, fixing outliers, and creating new useful features from 
scratch.

I used the classic Titanic dataset for this, since it has real 
missing values and outliers rather than a dataset that's already clean.

---

## 📌 Project Overview

Using the Titanic dataset, this project demonstrates essential data preprocessing techniques, including:

- Handling missing values
- Treating outliers using the IQR method
- Creating new predictive features
- Encoding categorical variables
- Preparing the dataset for machine learning

---

## 📂 Dataset

- **Dataset:** Titanic Survival Dataset
- **Rows:** 891
- **Original Features:** 12

---

## What I Did

### Missing Values

- Removed the 2 missing `Embarked` records.
- Filled missing `Age` values using the **median age within each passenger class**.
- Converted the highly incomplete `Cabin` column into a new binary feature (`Has_Cabin`) and removed the original column.

### Outliers

- Detected outliers in `Age` and `Fare` using the **Interquartile Range (IQR)** method.
- Capped extreme values instead of removing rows to preserve the dataset.

### Feature Engineering

Created three new features:

- `Family_Size`
- `Title`
- `Has_Cabin`

### Encoding

Applied **One-Hot Encoding** to categorical variables and removed columns that were redundant or not useful for modeling.

---

## Result

891 rows, 12 columns → 889 rows, 13 columns
raw & messy → clean & ML-ready

Final output: `output/titanic_cleaned.csv`

## Tools

Python, Pandas, NumPy, Matplotlib, Seaborn — all in a Jupyter notebook.

## Files

- `notebooks/01_eda_exploration.ipynb` — full exploration and cleaning 
  process, step by step
- `output/titanic_cleaned.csv` — final cleaned dataset

## Run It

```bash
python scripts/clean_data.py
```