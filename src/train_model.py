import re
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import MaxAbsScaler


# ─────────────────────────────────────────────
# 1. Text Cleaning
# ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─────────────────────────────────────────────
# 2. Load Dataset
# ─────────────────────────────────────────────
print("=" * 50)
print("         MOVIE GENRE CLASSIFIER")
print("=" * 50)
print("\nLoading dataset...")

data = pd.read_csv(
    "dataset/train_data.txt",
    sep=":::",
    engine="python",
    names=["id", "title", "genre", "description"]
)

data["title"]       = data["title"].apply(clean_text)
data["description"] = data["description"].apply(clean_text)
data["genre"]       = data["genre"].str.strip()

print(f"Total samples  : {len(data)}")
print(f"Unique genres  : {data['genre'].nunique()}")


# ─────────────────────────────────────────────
# 3. Smart Genre Merging
#    - Merges weak/similar genres for better learning
#    - Based on actual sample counts from dataset
# ─────────────────────────────────────────────
merge_map = {
    # Very small genres (under 350 samples)
    'war'       : 'action',       # 132 → action
    'news'      : 'documentary',  # 181 → documentary
    'game-show' : 'talk-show',    # 194 → talk-show
    'history'   : 'documentary',  # 243 → documentary
    'biography' : 'documentary',  # 265 → documentary
    'musical'   : 'music',        # 277 → music
    'mystery'   : 'thriller',     # 319 → thriller
    'fantasy'   : 'sci-fi',       # 323 → sci-fi

    # Semantically overlapping
    'crime'     : 'thriller',     # 505 → thriller
    'romance'   : 'drama',        # 672 → drama

    # Still weak after previous merging
    'family'    : 'animation',    # 784 → animation
    'adventure' : 'action',       # 775 → action
}

data["genre"] = data["genre"].replace(merge_map)
print(f"Genres after merging: {data['genre'].nunique()}")
print(f"\nGenre distribution:")
print(data["genre"].value_counts().to_string())
print()


# ─────────────────────────────────────────────
# 4. Genre Keyword Extraction from Title
#    Adds extra genre signal from title words
# ─────────────────────────────────────────────
def extract_keywords(title):
    keyword_map = {
        'horror_kw'  : ['haunted','ghost','demon','evil','dead','death','kill',
                         'blood','fear','dark','zombie','monster','curse','possessed'],
        'comedy_kw'  : ['funny','laugh','comedy','humor','hilarious','crazy',
                         'silly','fun','joke','prank'],
        'action_kw'  : ['war','battle','fight','agent','mission','hero','force',
                         'attack','strike','soldier','warrior'],
        'scifi_kw'   : ['space','future','alien','robot','galaxy','star',
                         'planet','cyber','time','dimension'],
        'doc_kw'     : ['story','history','world','life','real','true',
                         'documentary','untold','journey'],
        'thriller_kw': ['secret','mystery','suspense','detective','police',
                         'crime','killer','murder','spy'],
        'western_kw' : ['cowboy','outlaw','sheriff','frontier','ranch',
                         'saloon','gunfighter'],
        'music_kw'   : ['song','music','band','concert','singer','rock',
                         'jazz','blues','melody','rhythm'],
        'sport_kw'   : ['champion','tournament','race','game','team',
                         'player','coach','stadium','league'],
        'animation_kw': ['cartoon','animated','animation','pixar','disney',
                          'kids','children','puppet'],
    }
    title_lower = title.lower()
    found = []
    for kw_label, words in keyword_map.items():
        for word in words:
            if word in title_lower:
                found.append(kw_label)
                break
    return ' '.join(found)


data["keywords"] = data["title"].apply(extract_keywords)

# Final text: title ×4 + description + keywords
data["text"] = (
    data["title"] + " " +
    data["title"] + " " +
    data["title"] + " " +
    data["title"] + " " +
    data["description"] + " " +
    data["keywords"]
)

X = data["text"]
y = data["genre"]


# ─────────────────────────────────────────────
# 5. TF-IDF Vectorization
# ─────────────────────────────────────────────
print("Vectorizing text...")
vectorizer = TfidfVectorizer(
    max_features=75000,
    ngram_range=(1, 3),
    stop_words="english",
    sublinear_tf=True,
    min_df=2,
    max_df=0.90,
    analyzer='word',
    strip_accents='unicode',
    token_pattern=r'\b[a-zA-Z][a-zA-Z]+\b'
)

X_vec = vectorizer.fit_transform(X)
print(f"Vocabulary size : {len(vectorizer.vocabulary_)}")


# ─────────────────────────────────────────────
# 6. Train / Test Split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}\n")


# ─────────────────────────────────────────────
# 7. Scale for Naive Bayes
# ─────────────────────────────────────────────
scaler = MaxAbsScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# ─────────────────────────────────────────────
# 8. LinearSVC with GridSearch
# ─────────────────────────────────────────────
print("Tuning LinearSVC (takes 10-15 mins)...")
svc_grid = GridSearchCV(
    LinearSVC(max_iter=10000, class_weight='balanced'),
    {'C': [0.1, 0.5, 1.0, 5.0, 10.0]},
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)
svc_grid.fit(X_train, y_train)
best_C = svc_grid.best_params_['C']
print(f"Best SVC C: {best_C}\n")

best_svc = LinearSVC(C=best_C, max_iter=10000, class_weight='balanced')
best_svc.fit(X_train, y_train)


# ─────────────────────────────────────────────
# 9. Logistic Regression
#    - lbfgs solver: converges better than saga
#    - multinomial: better for multi-class
#    - max_iter=5000: enough to fully converge
# ─────────────────────────────────────────────
print("Training Logistic Regression...")
lr = LogisticRegression(
    C=5,
    max_iter=5000,
    solver='lbfgs',
    class_weight='balanced'
)
lr.fit(X_train, y_train)
print("Done!\n")


# ─────────────────────────────────────────────
# 10. Complement Naive Bayes
# ─────────────────────────────────────────────
print("Training Complement Naive Bayes...")
cnb = ComplementNB(alpha=0.05)
cnb.fit(X_train_scaled, y_train)
print("Done!\n")


# ─────────────────────────────────────────────
# 11. Voting Ensemble (SVC + LR)
# ─────────────────────────────────────────────
print("Training Voting Ensemble (SVC + LR)...")
ensemble = VotingClassifier(
    estimators=[
        ('svc', LinearSVC(C=best_C, max_iter=10000, class_weight='balanced')),
        ('lr',  LogisticRegression(
                    C=5,
                    max_iter=5000,
                    solver='lbfgs',
                    class_weight='balanced'
                )),
    ],
    voting='hard'
)
ensemble.fit(X_train, y_train)
print("Done!\n")


# ─────────────────────────────────────────────
# 12. Evaluate All Models
# ─────────────────────────────────────────────
svc_preds      = best_svc.predict(X_test)
lr_preds       = lr.predict(X_test)
cnb_preds      = cnb.predict(X_test_scaled)
ensemble_preds = ensemble.predict(X_test)

svc_acc      = accuracy_score(y_test, svc_preds)
lr_acc       = accuracy_score(y_test, lr_preds)
cnb_acc      = accuracy_score(y_test, cnb_preds)
ensemble_acc = accuracy_score(y_test, ensemble_preds)

print("=" * 50)
print("       INDIVIDUAL MODEL RESULTS")
print("=" * 50)
print(f"  LinearSVC           : {svc_acc:.4f}")
print(f"  Logistic Regression : {lr_acc:.4f}")
print(f"  Complement NB       : {cnb_acc:.4f}")
print(f"  Voting Ensemble     : {ensemble_acc:.4f}")
print("=" * 50)


# ─────────────────────────────────────────────
# 13. Pick Best Model Automatically
# ─────────────────────────────────────────────
results = {
    "LinearSVC"          : (svc_acc,      best_svc,  svc_preds,      False),
    "LogisticRegression" : (lr_acc,       lr,        lr_preds,       False),
    "ComplementNB"       : (cnb_acc,      cnb,       cnb_preds,      True),
    "VotingEnsemble"     : (ensemble_acc, ensemble,  ensemble_preds, False),
}

best_name = max(results, key=lambda k: results[k][0])
best_acc, best_model, best_preds, needs_scaler = results[best_name]

print(f"\n  Best Model    : {best_name}")
print(f"  Final Accuracy: {best_acc:.4f}")
print("=" * 50)
print("\nClassification Report:")
print(classification_report(y_test, best_preds))


# ─────────────────────────────────────────────
# 14. Save Everything
# ─────────────────────────────────────────────
pickle.dump(best_model,   open("model/genre_model.pkl",  "wb"))
pickle.dump(vectorizer,   open("model/vectorizer.pkl",   "wb"))
pickle.dump(needs_scaler, open("model/needs_scaler.pkl", "wb"))
pickle.dump(merge_map,    open("model/merge_map.pkl",    "wb"))

if needs_scaler:
    pickle.dump(scaler, open("model/scaler.pkl", "wb"))
    print("\nSaved: genre_model.pkl, vectorizer.pkl, scaler.pkl, needs_scaler.pkl, merge_map.pkl")
else:
    print("\nSaved: genre_model.pkl, vectorizer.pkl, needs_scaler.pkl, merge_map.pkl")

print("\nTraining complete!")
print("=" * 50)