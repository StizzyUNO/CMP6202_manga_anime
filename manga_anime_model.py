# CMP6202 coursework - predict whether a manga gets an anime (1 = yes, 0 = no)
# Data: manga_cleaned.csv and anime_cleaned.csv from Kaggle (MyAnimeList)
# GenAI reference: code written with help from Claude (Anthropic, 2026), https://claude.ai and clarified on the final report.
# I ran and checked every step myself. No other code tutorials were copied.

import ast
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix

# ---------- Step 1: load the data ----------
HERE = os.path.dirname(os.path.abspath(__file__))       # the folder this script is in
os.chdir(HERE)                                          # so charts are saved next to the script

def find(name):                                         # look for the csv in a few likely places
    for path in [name, os.path.join("data_raw", name), os.path.join(name, name)]:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(name + " not found - put it in the same folder as this script")

manga = pd.read_csv(find("manga_cleaned.csv"))
anime = pd.read_csv(find("anime_cleaned.csv"))
print("Manga rows:", len(manga), "| Anime rows:", len(anime))
tv = anime[anime["type"] == "TV"]
print(f"TV anime based on manga: {(tv['source'] == 'Manga').mean():.1%} | original stories: {(tv['source'] == 'Original').mean():.1%}")

# ---------- Step 2: make the label ----------
# each anime lists the manga it was based on, so collect those manga IDs
adapted_ids = set()
for text in anime["related"]:
    related = ast.literal_eval(text)              # turn the text into a python dictionary
    if isinstance(related, dict):
        for item in related.get("Adaptation", []):
            if item["type"] == "manga":
                adapted_ids.add(item["mal_id"])
manga["adapted"] = manga["id"].isin(adapted_ids).astype(int)   # 1 if the manga got an anime
print("Manga with an anime:", len(adapted_ids))

# ---------- Step 3: clean the data ----------
manga["start_year"] = pd.to_numeric(manga["start_date"].astype(str).str[:4], errors="coerce")
df = manga[manga["media_type"] == "manga"]                   # japanese manga only
print("\nRows after each cleaning step:", len(manga), "->", len(df), end="")
df = df[df["start_year"].between(2000, 2015)]                # anime data ends in 2018
print(" ->", len(df), end="")
df = df[df["serialization"].notna()]                         # magazine must be known
print(" ->", len(df), end="")
df = df[~df["genres"].str.contains("Hentai|Erotica")].copy()  # remove adult titles
print(" ->", len(df))
df["num_chapters"] = df["num_chapters"].replace(0, np.nan)   # 0 means unknown
df["num_volumes"] = df["num_volumes"].replace(0, np.nan)
print("Manga used:", len(df), "| adapted:", df["adapted"].sum())

# ---------- Step 4: make the features ----------
def audience(genres):                             # target audience is inside the genre list
    for a in ["Shounen", "Seinen", "Shoujo", "Josei", "Kids"]:
        if a in genres:
            return a
    return "None"
df["audience"] = df["genres"].apply(audience)

GENRES = ["Action", "Adventure", "Comedy", "Drama", "Fantasy", "Romance", "School",
          "Slice of Life", "Supernatural", "Sci-Fi", "Mecha", "Sports", "Mystery", "Horror"]
for g in GENRES:                                  # 1 if the manga has this genre, else 0
    df["genre_" + g] = df["genres"].str.contains(f"'{g}'", regex=False).astype(int)

df["magazine"] = df["serialization"].str.split(",").str[0].str.strip()
print("Number of magazines:", df["magazine"].nunique())
top20 = df["magazine"].value_counts().head(20).index
df["magazine"] = df["magazine"].where(df["magazine"].isin(top20), "Other")   # small magazines -> "Other"

features = ["start_year", "num_chapters", "num_volumes", "audience", "magazine", "status"] + ["genre_" + g for g in GENRES]
df[["id", "title"] + features + ["adapted"]].to_csv("manga_model_data.csv", index=False)   # save the cleaned data (pre-processing stage)
X = pd.get_dummies(df[features], columns=["audience", "magazine", "status"], dtype=int)  # text -> 0/1 columns
y = df["adapted"]

# ---------- Step 5: split 80% train / 20% test ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
medians = X_train[["num_chapters", "num_volumes"]].median()
X_train = X_train.fillna(medians)                 # fill unknown chapters/volumes with the median
X_test = X_test.fillna(medians)
print("Training rows:", len(X_train), "| Test rows:", len(X_test))

# ---------- Step 6: explore the training data (saves 3 charts) ----------
train = df.loc[X_train.index]
print("\n% adapted by audience:\n", (train.groupby("audience")["adapted"].mean() * 100).round(1))
print("\n% adapted by magazine (biggest magazines):\n", (train.groupby("magazine")["adapted"].mean() * 100).round(1).sort_values(ascending=False).head(8))
print("\nMedian chapters (0 = not adapted, 1 = adapted):\n", train.groupby("adapted")["num_chapters"].median())

# Figure 1: how many manga were adapted
train["adapted"].value_counts().plot(kind="bar", color=["#257de0", "#f47230"], figsize=(5, 4))
plt.title("Not adapted (0) vs adapted (1)"); plt.xlabel(""); plt.ylabel("Number of manga")
plt.tight_layout(); plt.savefig("figure1_class_balance.png", dpi=150); plt.close()

# Figure 2: % adapted for each target audience
(train.groupby("audience")["adapted"].mean() * 100).sort_values().plot(kind="barh", color="#257de0", figsize=(5, 4))
plt.title("% adapted by target audience"); plt.xlabel("% adapted"); plt.ylabel("")
plt.tight_layout(); plt.savefig("figure2_audience.png", dpi=150); plt.close()

# Figure 3: number of chapters for each group (log scale because some series are very long)
train.boxplot(column="num_chapters", by="adapted", figsize=(5, 4))
plt.yscale("log"); plt.suptitle(""); plt.title("Chapters: not adapted (0) vs adapted (1)")
plt.xlabel(""); plt.ylabel("Number of chapters")
plt.tight_layout(); plt.savefig("figure3_chapters.png", dpi=150); plt.close()

# ---------- Step 7: compare 3 models (5-fold cross-validation) ----------
# class_weight="balanced" makes the rare "adapted" class count more
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),   # scale the numbers first, logistic regression needs this
                                         LogisticRegression(class_weight="balanced", max_iter=2000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
}
print("\nCross-validation score (PR-AUC, random guessing = 0.085):")
for name, model in models.items():
    score = cross_val_score(model, X_train, y_train, cv=5, scoring="average_precision").mean()
    print(f"  {name}: {score:.3f}")

# ---------- Step 8: tune the Random Forest ----------
grid = {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5, 10]}   # settings to try
search = GridSearchCV(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
                      grid, cv=5, scoring="average_precision")
search.fit(X_train, y_train)
model = search.best_estimator_
print("\nBest settings:", search.best_params_, "| score:", round(search.best_score_, 3))

# ---------- Step 9: test on the unseen 20% ----------
probs = model.predict_proba(X_test)[:, 1]         # chance of being adapted
preds = model.predict(X_test)                     # 1 or 0
print("\nTest PR-AUC:", round(average_precision_score(y_test, probs), 3))
print(classification_report(y_test, preds, target_names=["not adapted", "adapted"]))
print("Confusion matrix:\n", confusion_matrix(y_test, preds))
# Figure 4: simple picture of the confusion matrix (green = right, red = wrong)
cm = confusion_matrix(y_test, preds)
words = [["Correctly said NO", "Wrongly said YES"], ["Missed (said NO)", "Correctly found"]]
colours = [["#d4edda", "#f8d7da"], ["#f8d7da", "#d4edda"]]
fig, ax = plt.subplots(figsize=(6, 4))
for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=colours[i][j], edgecolor="white", linewidth=4))
        ax.text(j + 0.5, 1.5 - i, f"{cm[i, j]}\n{words[i][j]}", ha="center", va="center", fontsize=12)
ax.set_xlim(0, 2); ax.set_ylim(0, 2)
ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Model said NO", "Model said YES"])
ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(["Did NOT get\nan anime", "DID get\nan anime"])
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
plt.title("Model's answers on the 2,882 test manga")
plt.tight_layout(); plt.savefig("figure4_confusion_matrix.png", dpi=150); plt.close()   # Figure 4 in the report
top25 = y_test.values[np.argsort(-probs)[:25]]
print("Of the model's top 25 picks, really adapted:", top25.sum())

# ---------- Step 10: which features mattered most ----------
importance = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nTop 10 features:\n", importance.head(10).round(3))
importance.head(10).sort_values().plot(kind="barh", figsize=(7, 4), color="#257de0", title="Top 10 features (Random Forest)")
plt.tight_layout()
plt.savefig("figure5_top_features.png", dpi=150); plt.close()   # Figure 5 in the report

# ---------- Step 11: leakage check ----------
# popularity was recorded in 2023, AFTER any anime aired, so it partly gives away the answer
X2_train = X_train.assign(readers=df.loc[X_train.index, "num_list_users"], score=df.loc[X_train.index, "mean"])
X2_test = X_test.assign(readers=df.loc[X_test.index, "num_list_users"], score=df.loc[X_test.index, "mean"])
leaky = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, **search.best_params_)
leaky.fit(X2_train, y_train)
print("\nPR-AUC without popularity:", round(average_precision_score(y_test, probs), 3))
print("PR-AUC with popularity:   ", round(average_precision_score(y_test, leaky.predict_proba(X2_test)[:, 1]), 3))
