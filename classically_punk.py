# =====================================================
# Music Genre Classification (Full Python Script)
# =====================================================

# -----------------------
# Imports
# -----------------------
import os
import warnings
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

plt.style.use("seaborn")
sns.set_palette("husl")

print("✅ All libraries imported successfully!")


# -----------------------
# Dataset Configuration
# -----------------------
DATASET_PATH = "genres/"  # CHANGE if needed

GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
]

print(f"Dataset path: {DATASET_PATH}")
print(f"Genres to classify: {GENRES}")


# -----------------------
# Audio Loading
# -----------------------
def load_audio_file(file_path, duration=30):
    try:
        y, sr = librosa.load(file_path, duration=duration, sr=22050)
        y = librosa.util.normalize(y)
        return y, sr
    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None, None


# -----------------------
# Collect Audio Files
# -----------------------
def collect_audio_files(dataset_path, genres):
    audio_files = []

    for genre in genres:
        genre_path = os.path.join(dataset_path, genre)

        if not os.path.exists(genre_path):
            print(f"⚠️ Warning: {genre_path} does not exist")
            continue

        for filename in os.listdir(genre_path):
            if filename.endswith((".wav", ".au")):
                audio_files.append(
                    (os.path.join(genre_path, filename), genre)
                )

    return audio_files


audio_files = collect_audio_files(DATASET_PATH, GENRES)
print(f"\n✅ Found {len(audio_files)} audio files")


# -----------------------
# Feature Extraction
# -----------------------
def extract_features(file_path):
    y, sr = load_audio_file(file_path)
    if y is None:
        return None

    try:
        features = {}

        # MFCCs
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
            features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features["chroma_mean"] = np.mean(chroma)
        features["chroma_std"] = np.std(chroma)

        # Spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        features["spectral_centroid_mean"] = np.mean(spectral_centroid)
        features["spectral_centroid_std"] = np.std(spectral_centroid)

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)
        features["zcr_mean"] = np.mean(zcr)
        features["zcr_std"] = np.std(zcr)

        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features["spectral_rolloff_mean"] = np.mean(rolloff)
        features["spectral_rolloff_std"] = np.std(rolloff)

        # Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features["tempo"] = tempo

        return features

    except Exception as e:
        print(f"❌ Feature extraction failed for {file_path}: {e}")
        return None


# -----------------------
# Extract Features for All Files
# -----------------------
print("\nStarting feature extraction...")

data = []
failed = 0

for i, (file_path, genre) in enumerate(audio_files):
    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/{len(audio_files)} files")

    features = extract_features(file_path)

    if features:
        features["genre"] = genre
        features["filename"] = os.path.basename(file_path)
        data.append(features)
    else:
        failed += 1

df = pd.DataFrame(data)

print("\n✅ Feature extraction complete")
print(f"Processed: {len(df)} files")
print(f"Failed: {failed}")


# -----------------------
# Prepare Data
# -----------------------
X = df.drop(columns=["genre", "filename"])
y = df["genre"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)


# -----------------------
# Feature Scaling
# -----------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Features scaled successfully")


# -----------------------
# Logistic Regression
# -----------------------
print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=5000,
    random_state=42,
    multi_class="multinomial"
)

lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_preds)

print(f"🎯 Logistic Regression Accuracy: {lr_accuracy:.2%}")


# -----------------------
# K-Nearest Neighbors
# -----------------------
print("\nTraining KNN...")

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
knn_preds = knn_model.predict(X_test_scaled)
knn_accuracy = accuracy_score(y_test, knn_preds)

print(f"🎯 KNN Accuracy: {knn_accuracy:.2%}")


# -----------------------
# Classification Report
# -----------------------
print("\n" + "=" * 60)
print("LOGISTIC REGRESSION CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, lr_preds, target_names=label_encoder.classes_))


# -----------------------
# Confusion Matrix
# -----------------------
cm = confusion_matrix(y_test, lr_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# -----------------------
# Model Comparison
# -----------------------
comparison_df = pd.DataFrame({
    "Model": ["Logistic Regression", "KNN"],
    "Accuracy": [lr_accuracy, knn_accuracy]
})

plt.figure(figsize=(8, 5))
bars = plt.bar(comparison_df["Model"], comparison_df["Accuracy"])
plt.ylim(0, 1)
plt.title("Model Performance Comparison")

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():.2%}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()

print("\nMODEL COMPARISON")
print(comparison_df)


# -----------------------
# Save Results
# -----------------------
df.to_csv("music_features.csv", index=False)

results = {
    "Logistic Regression Accuracy": lr_accuracy,
    "KNN Accuracy": knn_accuracy,
    "Total Samples": len(df),
    "Features Extracted": X.shape[1],
    "Genres": len(label_encoder.classes_)
}

pd.DataFrame([results]).to_csv("model_results.csv", index=False)

print("\n✅ Files saved:")
print("- music_features.csv")
print("- model_results.csv")
print("\n🎉 PROJECT COMPLETE!")