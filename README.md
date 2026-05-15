# Customer Segmentation using Clustering

This project applies unsupervised machine learning to group customers based on their credit card usage patterns, enabling targeted marketing strategies.

## Project Structure

```text
Customer Segmentation using Clustering/
├── data/                                    # Dataset files
├── Customer_Segmentation_using_Clustering.ipynb # Main exploration and clustering notebook
├── evaluate_segmentation.py                 # Script for clustering quality evaluation
└── project_report.html                      # Visual report of results
```

## Dataset

The project uses the "Credit Card Dataset for Clustering" from Kaggle.
- **File**: `Credit_Card_Dataset.csv`
- **Features**: Includes Balance, Purchases, Cash Advance, Credit Limit, Payments, etc.

## Methodology

1.  **Preprocessing**: Handling missing values (imputation) and feature scaling (StandardScaler).
2.  **Dimensionality Reduction**: Using PCA to visualize high-dimensional clusters.
3.  **Clustering Algorithms**:
    - K-Means
    - Agglomerative Clustering (Ward)
    - Gaussian Mixture Models (GMM)
4.  **Quality Metrics**: Unlike supervised learning, this project evaluates quality using:
    - Silhouette Score (Density and Separation)
    - Davies-Bouldin Index
    - Calinski-Harabasz Index

## How to Run

### 1. Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 2. Run Evaluation Script
To compare different clustering configurations:
```bash
python evaluate_segmentation.py --k_min 2 --k_max 8
```

### 3. Run Notebook
Open `Customer_Segmentation_using_Clustering.ipynb` to view the EDA, PCA visualizations, and final segment analysis.
