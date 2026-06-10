# 音樂分群：Spotify 歌單自動生成

> **English documentation: [README.md](README.md)**

利用 K-Means 分群演算法對 Spotify 11.4 萬首歌曲的音訊特徵進行分析，並透過 PCA 視覺化呈現，自動將歌曲歸類至符合情境的歌單群組。

---

## 目錄

- [專案概述](#專案概述)
- [商業問題](#商業問題)
- [資料集](#資料集)
- [研究方法](#研究方法)
- [分析結果](#分析結果)
- [視覺化圖表](#視覺化圖表)
- [執行方式](#執行方式)
- [檔案結構](#檔案結構)
- [團隊成員](#團隊成員)

---

## 專案概述

本專案運用非監督式機器學習，優化 Spotify 自動歌單的策展品質。透過分析音訊特徵（如舞蹈性、能量、原聲性、情感效價），將歌曲自動歸類為具有明顯特色的群組，為提升推薦品質與使用者體驗提供數據驅動的基礎。

---

## 商業問題

> **行銷分析：** 如何利用歌曲音訊特徵（舞蹈性、能量、情感效價、節拍速度等）自動將歌曲分組，以符合特定情境或活動（如「健身」、「放鬆」、「派對」歌單）？

**目標：** 提升演算法歌單的相關性，透過智慧化特徵分群來優化使用者聆聽體驗。

---

## 資料集

**來源：** [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

| 屬性 | 說明 |
|---|---|
| 資料筆數 | 114,000 首歌曲 |
| 欄位數 | 21 個變數 |

### 特徵類型

| 類型 | 欄位 |
|---|---|
| 數值型 | `popularity`、`duration_ms`、`danceability`、`energy`、`key`、`loudness`、`mode`、`speechiness`、`acousticness`、`instrumentalness`、`liveness`、`valence`、`tempo`、`time_signature` |
| 類別型 | `track_id`、`artists`、`album_name`、`track_name`、`track_genre` |
| 布林型 | `explicit` |

---

## 研究方法

### 1. 資料清理
- 補值文字欄位中的缺失值（`artists`、`album_name`、`track_name`）
- 刪除多餘的索引欄位（`Unnamed: 0`）
- 確認無重複資料 — 最終資料集：**114,000 × 20**

### 2. 特徵選取
- 計算相關矩陣，偵測多重共線性
- 發現 `energy` 與 `loudness` 相關係數高達 r = 0.76 → 移除 `loudness`
- **最終選用 8 個特徵：** `danceability`、`energy`、`speechiness`、`acousticness`、`instrumentalness`、`liveness`、`valence`、`tempo`

### 3. 特徵標準化
- 使用 `StandardScaler`（平均值 ≈ 0，標準差 ≈ 1），確保各特徵對距離計算的貢獻相等

### 4. 最佳 K 值 — 肘部法則
- 測試 K = 1–10，評估群內誤差平方和（WCSS）
- **K = 3** 出現明顯肘部轉折 → 選定為最佳群數

### 5. K-Means 分群
- 演算法：K-Means，採用 `k-means++` 初始化
- `random_state=42`，`n_init=10`
- 將全部 114,000 首歌曲分為 3 個群組

### 6. 降維分析（PCA）
- 將 8 個特徵降至 2 個主成分
- **總解釋變異量：約 45.2%**

| 主成分 | 變異量 | 解釋 |
|---|---|---|
| PC1（27.5%）| 原聲/樂器 ↔ 高能量/電子 | 正向：energy、valence、danceability；負向：acousticness、instrumentalness |
| PC2（17.7%）| 強烈/快速 ↔ 輕鬆/愉悅 | 正向：danceability、valence、acousticness；負向：energy、tempo |

---

## 分析結果

共識別出三個音樂特徵鮮明的群組：

### 群組 0 — 「活力派對金曲」（49,602 首）
- **高：** 情感效價（+0.77）、舞蹈性（+0.70）
- **低：** 原聲性、器樂性
- **適用歌單：** 派對、流行樂、社交場合

### 群組 1 — 「原聲放鬆風」（26,732 首）
- **高：** 原聲性（+1.34）
- **低：** 能量（−1.35）、舞蹈性、節拍速度
- **適用歌單：** 放鬆、冥想、古典、原聲樂器

### 群組 2 — 「重拍強力節奏」（37,666 首）
- **高：** 能量（+0.65）、節拍速度（+0.45）
- **低：** 原聲性（−0.71）、情感效價
- **適用歌單：** 重金屬、硬式電子樂、高強度健身

---

## 視覺化圖表

| 圖表 | 用途 |
|---|---|
| 相關係數熱圖 | 偵測特徵多重共線性 |
| 肘部法則圖 | 最佳 K 值選取（WCSS vs. K） |
| PCA 散佈圖 | 2D 群組分離效果呈現 |
| 特徵載荷熱圖 | PCA 主成分解釋 |
| 雷達圖 | 各群組 8 維音訊特徵側寫 |
| 群組中心熱圖 | 各群組 Z 分數特徵均值 |
| 平行座標圖 | 各群組跨特徵比較 |

---

## 執行方式

### 環境需求

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 開啟 Notebook

本專案設計於 **Google Colab** 執行：

1. 在 Google Colab 開啟 `Spotify_Project_Code.ipynb`
2. 出現提示時，上傳資料集檔案：`Group4_Spotify_Project_Dataset.csv`  
   *（可從 [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) 下載）*
3. 依序執行所有儲存格

### 儲存格說明

| 儲存格 | 步驟 |
|---|---|
| 0–7 | 載入套件與資料集 |
| 11–17 | 資料探索與清理 |
| 20–23 | 特徵選取、標準化、相關分析 |
| 26–42 | 分群、PCA 視覺化、分析與應用 |

---

## 檔案結構

```
Music-Clustering-for-Spotify-Playlist-Generation/
├── Spotify_Project_Code.ipynb   # 主要分析 Notebook
├── README.md                    # 英文說明文件
└── README_zh.md                 # 中文說明文件（本文件）
```

---

## 團隊成員

| 姓名 | 職責 |
|---|---|
| 王庭綺 Ting Chi Wang | 資料分析與分群 |
| 蕭宜均 Yi Chun Hsiao | 資料分析與分群 |
| 林聖哲 Sheng Che Lin | 資料分析與分群 |
| Paula Naomi Ortiz Yepez | 資料分析與分群 |
