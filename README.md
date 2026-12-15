# Airbnb Listing Segmentation and Recommendation System

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](https://airbnb-listing-segmentation.streamlit.app/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Deployed-success)](https://airbnb-listing-segmentation.streamlit.app/)

## Project Overview

Airbnb Listing Segmentation is a machine learning-based application designed to identify meaningful market segments within Airbnb listings and provide actionable insights for hosts and travellers.

The project analyses Airbnb listings from Barcelona, Catalonia, Spain, using property characteristics such as price, location, room type, amenities, review scores and guest capacity.

K-Means clustering is used to group similar properties, the Elbow Method helps determine the optimal number of clusters, and Principal Component Analysis (PCA) enables cluster visualization.

An interactive Streamlit application extends the clustering model into a practical property analysis and recommendation system.

## Live Application

**Try the application:** [Airbnb Listing Segmentation](https://airbnb-listing-segmentation.streamlit.app/)

The application is publicly accessible through Streamlit Community Cloud and requires no local installation.

## Problem Statement

Airbnb Listing Segmentation – Group listings by price, location, amenities and review scores to understand market segments for hosts and travellers. Apply K-Means with the Elbow Method to decide the number of clusters and use PCA to visualise them.

## Project Objectives

- Analyse and preprocess real-world Airbnb listing data.
- Identify meaningful market segments using unsupervised machine learning.
- Determine an appropriate number of clusters using the Elbow Method.
- Visualize high-dimensional listing data using PCA.
- Generate property-specific pricing and recommendation insights.
- Develop and deploy an interactive web application for practical use.

## Key Features

| Feature | Description |
|---|---|
| Market Segment Prediction | Identifies the market segment of a property using the trained K-Means model. |
| Estimated Nightly Price | Estimates a suitable nightly price based on comparable listings. |
| Similar Property Recommendations | Identifies properties with similar characteristics using distance-based similarity. |
| Value-for-Money Analysis | Evaluates property value using pricing, amenities, ratings and capacity. |
| Suitable Location Recommendations | Suggests relevant Barcelona districts based on property characteristics. |
| Price Evaluation | Compares the entered price against comparable properties to assess its market positioning. |
| Amenity Recommendations | Suggests popular amenities based on comparable and highly rated listings. |

## Dataset

The project uses publicly available Airbnb listing data obtained from Inside Airbnb.

- **Source:** [Inside Airbnb](https://insideairbnb.com/get-the-data/)
- **Location:** Barcelona, Catalonia, Spain
- **Original records:** 15,236
- **Original attributes:** 90
- **Dataset format:** CSV
- **Learning approach:** Unsupervised learning

### Selected Input Features

| Feature | Data Type | Description |
|---|---|---|
| Price | Numerical | Nightly listing price |
| Location | Categorical | District in Barcelona |
| Room Type | Categorical | Type of accommodation |
| Amenities Count | Numerical | Number of available amenities |
| Review Score | Numerical | Overall guest review rating |
| Guest Capacity | Numerical | Maximum number of accommodated guests |

## System Architecture

```mermaid
flowchart TD
    A[Inside Airbnb Dataset] --> B[Data Cleaning and Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Encoding and Feature Scaling]
    D --> E[Elbow Method]
    E --> F[K-Means Clustering]
    F --> G[Cluster Profiling]
    F --> H[PCA Visualization]
    G --> I[Saved Model and Processed Data]
    I --> J[Streamlit Application]
    K[User Input] --> J
    J --> L[Market Segment Prediction]
    J --> M[Pricing Analysis]
    J --> N[Property Recommendations]
    J --> O[Location and Amenity Insights]
```

## Machine Learning Methodology

### 1. Data Preprocessing

- Handle missing values and invalid records.
- Convert price values into numerical format.
- Extract amenity counts from listing information.
- Apply median imputation for missing review scores.
- Handle extreme price values using the Interquartile Range (IQR) method.

### 2. Feature Engineering

- Select relevant property characteristics.
- Apply One-Hot Encoding to categorical features.
- Standardize numerical features using StandardScaler.
- Combine preprocessing operations using ColumnTransformer.

### 3. Optimal Cluster Selection

The Elbow Method evaluates different cluster counts using Within-Cluster Sum of Squares (WCSS) to identify a suitable number of clusters.

### 4. K-Means Clustering

K-Means groups properties based on similarities across their transformed feature values. The resulting clusters represent distinct market segments with different property characteristics.

### 5. Principal Component Analysis

PCA reduces the dimensionality of the transformed dataset for two-dimensional and three-dimensional cluster visualization.

PCA is used for visualization, while clustering is performed using the complete preprocessed feature set.

### 6. Recommendation and Pricing Analysis

Comparable properties are identified using distance-based similarity. Statistical analysis, cluster profiles and amenity frequencies are used to generate additional recommendations.

These features extend the existing clustering model without requiring separate supervised machine learning models.

### 7. Application Deployment

The trained model and processed datasets are integrated into a Streamlit application and deployed through Streamlit Community Cloud.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Preprocessing, K-Means clustering and PCA |
| Matplotlib | Statistical visualization |
| Seaborn | Exploratory data analysis |
| Plotly | Interactive cluster visualization |
| Kneed | Elbow point identification |
| Joblib | Model serialization and loading |
| Jupyter Notebook | Model development and experimentation |
| Streamlit | Interactive web application |
| Git and GitHub | Version control and source code management |
| Streamlit Community Cloud | Application hosting and deployment |

## Project Structure

```text
Airbnb-Listing-Segmentation/
│
├── dataset/
│   ├── listings.csv
│   ├── cleaned_listings.csv
│   ├── segmented_listings.csv
│   ├── cluster_profiles.csv
│   ├── elbow_results.csv
│   ├── model_evaluation.csv
│   └── recommendation_listings.csv
│
├── models/
│   ├── airbnb_pipeline.pkl
│   ├── metadata.pkl
│   ├── evaluation_metrics.pkl
│   ├── pca_2d.pkl
│   └── pca_3d.pkl
│
├── notebooks/
│   └── model_training.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Prasadkhachane13/Airbnb-Listing-Segmentation.git
cd Airbnb-Listing-Segmentation
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## How to Use

1. Open the live application or run it locally.
2. Enter the nightly price of the property.
3. Select the location and room type.
4. Enter the number of amenities, review score and guest capacity.
5. Click **Analyze Property**.
6. Explore the predicted market segment, pricing insights and recommendations.

### Example Input

| Parameter | Value |
|---|---|
| Nightly Price | 150 |
| Location | Eixample |
| Room Type | Entire home/apt |
| Amenities Count | 25 |
| Review Score | 4.7 |
| Guest Capacity | 4 |

The application processes these inputs and generates property-specific market insights.

## Model Evaluation

The clustering model is evaluated using internal clustering validation metrics.

| Metric | Purpose |
|---|---|
| Silhouette Score | Measures cluster cohesion and separation. |
| Davies-Bouldin Index | Evaluates similarity between clusters. |
| Calinski-Harabasz Score | Measures between-cluster and within-cluster dispersion. |
| WCSS | Measures the compactness of clusters. |
| PCA Explained Variance | Measures information retained by the principal components. |

Evaluation results are stored in `dataset/model_evaluation.csv` and `models/evaluation_metrics.pkl`.

## Key Results

The project identifies distinct Airbnb market segments based on pricing, location, accommodation characteristics, amenities and guest ratings.

The trained clustering model is integrated with statistical pricing analysis and recommendation techniques to deliver seven practical analytical features through a single interactive application.

## Applications

### For Hosts

- Understand property positioning within the local market.
- Compare properties with similar listings.
- Evaluate competitive pricing strategies.
- Identify potentially valuable amenities.

### For Travellers

- Explore accommodation market segments.
- Identify properties with similar characteristics.
- Assess value for money.
- Discover suitable locations and accommodation options.

### For Market Analysts

- Study accommodation market segmentation.
- Analyse property characteristics across districts.
- Identify patterns in pricing and amenities.

## Limitations

- The model is trained on historical Airbnb listings from Barcelona.
- Recommendations depend on the quality and availability of the dataset.
- Estimated prices are based on comparable listings rather than real-time market conditions.
- Value-for-money scores are heuristic assessments.
- The application does not predict future occupancy, booking demand or guaranteed revenue.

## Future Scope

- Extend the application to multiple cities and countries.
- Integrate regularly updated Airbnb datasets.
- Develop supervised machine learning models for price prediction.
- Incorporate seasonal demand and occupancy analysis.
- Introduce interactive geographical visualizations.
- Enhance recommendation algorithms with additional property characteristics.
- Compare K-Means with alternative clustering algorithms such as DBSCAN and Hierarchical Clustering.



## References

- [Inside Airbnb — Dataset](https://insideairbnb.com/get-the-data/)
- [Scikit-learn — K-Means Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [Scikit-learn — Principal Component Analysis](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Plotly Documentation](https://plotly.com/python/)

## Acknowledgements

We would like to express our gratitude to our project guide, Prof. Princy Verma, and the Department of Artificial Intelligence and Data Science at Zeal College of Engineering and Research for their guidance and support throughout the development of this project.

We also acknowledge Inside Airbnb for providing publicly available listing data and the open-source community for developing the tools and libraries used in this application.

---

Developed as an academic machine learning project to transform Airbnb listing data into meaningful market insights and practical property recommendations.

**[Launch Live Application](https://airbnb-listing-segmentation.streamlit.app/)**
