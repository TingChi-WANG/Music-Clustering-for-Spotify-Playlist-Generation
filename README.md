# Music Clustering for Spotify Playlist Generation

> **中文說明請見 [README_zh.md](README_zh.md)**

Automatically segment 114,000 Spotify tracks into mood-based playlists using K-Means clustering on audio features, with PCA-driven visualization.

---

## Table of Contents

- [Overview](#overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Visualizations](#visualizations)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Team](#team)

---

## Overview

This project applies unsupervised machine learning to optimize Spotify's automated playlist curation. By analyzing audio features such as danceability, energy, acousticness, and valence, we group songs into distinct mood or activity-based clusters — providing a data-driven foundation for improving recommendation quality and user experience.

---

## Business Problem

> **Marketing Analytics:** How can song audio features (danceability, energy, valence, tempo, etc.) be used to automatically group tracks that match specific moods or activities — e.g., *workout*, *relax*, *party* playlists?

**Objective:** Improve the relevance of algorithmic playlists and enhance user listening experience through intelligent, feature-driven segmentation.

---

## Dataset

**Source:** [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

| Property | Detail |
|---|---|
| Observations | 114,000 songs |
| Variables | 21 columns |

### Feature Types

| Type | Features |
|---|---|
| Numerical | `popularity`, `duration_ms`, `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `time_signature` |
| Categorical | `track_id`, `artists`, `album_name`, `track_name`, `track_genre` |
| Boolean | `explicit` |

---

## Methodology

### 1. Data Cleaning
- Imputed missing values in text columns (`artists`, `album_name`, `track_name`)
- Dropped redundant index column (`Unnamed: 0`)
- Verified zero duplicate rows — final dataset: **114,000 × 20**

### 2. Feature Selection
- Computed correlation matrix to detect multicollinearity
- Found strong correlation between `energy` and `loudness` (r = 0.76) → dropped `loudness`
- **Final 8 features:** `danceability`, `energy`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`

### 3. Feature Scaling
- Applied `StandardScaler` (mean ≈ 0, std ≈ 1) so all features contribute equally to distance calculations

### 4. Optimal K — Elbow Method
- Tested K = 1–10, evaluated Within-Cluster Sum of Squares (WCSS)
- Clear elbow at **K = 3** → selected as optimal number of clusters

### 5. K-Means Clustering
- Algorithm: K-Means with `k-means++` initialization
- `random_state=42`, `n_init=10`
- Partitioned all 114,000 songs into 3 clusters

### 6. Dimensionality Reduction (PCA)
- Reduced 8 features → 2 principal components
- **Total explained variance: ~45.2%**

| Component | Variance | Interpretation |
|---|---|---|
| PC1 (27.5%) | Acoustic/Instrumental ↔ High-Energy/Electronic | Positive: energy, valence, danceability; Negative: acousticness, instrumentalness |
| PC2 (17.7%) | Intense/Fast ↔ Chill/Happy Groove | Positive: danceability, valence, acousticness; Negative: energy, tempo |

---

## Results

Three musically distinct clusters were identified:

### Cluster 0 — "Upbeat Party Hits" (49,602 songs)
- **High:** valence (+0.77), danceability (+0.70)
- **Low:** acousticness, instrumentalness
- **Playlist use:** Party, upbeat pop, social gatherings

### Cluster 1 — "Acoustic & Chill" (26,732 songs)
- **High:** acousticness (+1.34)
- **Low:** energy (−1.35), danceability, tempo
- **Playlist use:** Relaxation, meditation, classical, acoustic sessions

### Cluster 2 — "Intense & Heavy Beats" (37,666 songs)
- **High:** energy (+0.65), tempo (+0.45)
- **Low:** acousticness (−0.71), valence
- **Playlist use:** Heavy rock, hard EDM, intense workouts

---

## Visualizations

| Chart | Purpose |
|---|---|
| Correlation Heatmap | Feature multicollinearity detection |
| Elbow Plot | Optimal K selection (WCSS vs. K) |
| PCA Scatter Plot | 2D cluster separation |
| Feature Loadings Heatmap | PCA component interpretation |
| Radar Chart | 8-dimensional audio profiles per cluster |
| Cluster Centers Heatmap | Z-score feature means per cluster |
| Parallel Coordinates Plot | Cross-feature cluster comparison |

---

## Getting Started

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Running the Notebook

This project is designed for **Google Colab**.

1. Open `Spotify_Project_Code.ipynb` in Google Colab
2. When prompted, upload the dataset file: `Group4_Spotify_Project_Dataset.csv`  
   *(Download from [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset))*
3. Run all cells sequentially

### Cell Guide

| Cells | Step |
|---|---|
| 0–7 | Import libraries & load dataset |
| 11–17 | Data exploration & cleaning |
| 20–23 | Feature selection, scaling, correlation |
| 26–42 | Clustering, PCA visualization, analysis & application |

---

## Project Structure

```
Music-Clustering-for-Spotify-Playlist-Generation/
├── Spotify_Project_Code.ipynb   # Main analysis notebook
├── README.md                    # English documentation (this file)
└── README_zh.md                 # Chinese documentation
```

---

## Team

| Name | Role |
|---|---|
| Ting Chi Wang | Data Analysis & Clustering |
| Yi Chun Hsiao | Data Analysis & Clustering |
| Sheng Che Lin | Data Analysis & Clustering |
| Paula Naomi Ortiz Yepez | Data Analysis & Clustering |
