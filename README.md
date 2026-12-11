# CMP6202 Coursework: Will a manga get an anime?

Predicts whether a Japanese manga gets an anime adaptation (yes / no) using data from MyAnimeList.
Module: CMP6202 Artificial Intelligence and Machine Learning, Birmingham City University.

## Files in this repository
| File | What it is |
|---|---|
| `manga_anime_model.py` | All the code (steps 1 to 11, with comments) |
| `anime_cleaned.csv` | Raw anime dataset (MyAnimeList Dataset, Kaggle) |
| `manga_model_data.csv` | The cleaned manga data used for modelling (created by the script) |
| `figure1_class_balance.png` ... `figure5_top_features.png` | The 5 charts created by the script (Figures 1 to 5 in the report) |

## Raw datasets
- **Manga 2024 Details With Review** (ddmasterdon, Kaggle): https://www.kaggle.com/datasets/ddmasterdon/manga-2023-details-with-review
  The file `manga_cleaned.csv` is too large for GitHub (65 MB), so download it from the link above.
- **MyAnimeList Dataset** (Račinský, 2018, Kaggle): https://www.kaggle.com/datasets/azathoth42/myanimelist
  `anime_cleaned.csv` is included in this repository.

Both datasets are under the Database Contents License (DbCL) v1.0.

## How to run
1. Install Python 3 and the libraries:

       python -m pip install numpy pandas scikit-learn matplotlib

2. Download `manga_cleaned.csv` from Kaggle (link above) and put it in the same folder as `manga_anime_model.py` and `anime_cleaned.csv`.
3. Run:

       python manga_anime_model.py

It takes about 2 minutes. The results are printed on screen, and the cleaned data and 5 figures are saved in the same folder.
All randomness is fixed (`random_state=42`), so the results are the same every time.

## GenAI use
The code was written with help from Claude (Anthropic, 2026). This is stated at the top of `manga_anime_model.py` and in the AI declaration in the report.
