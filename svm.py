# Task-03: SVM Image Classification - Cats vs Dogs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import cv2
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: LOAD AND PREPROCESS IMAGES
# ============================================================

IMG_SIZE = 64  # Resize all images to 64x64

def load_images_from_folder(folder, label, max_images=1000):
    """Load images from folder, resize, flatten and label them."""
    data = []
    labels = []
    count = 0
    for filename in os.listdir(folder):
        if count >= max_images:
            break
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # Grayscale for SVM
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            data.append(img.flatten())  # Flatten 64x64 -> 4096 features
            labels.append(label)
            count += 1
    return data, labels

# --- OPTION A: Use Kaggle dataset structure ---
# After downloading from Kaggle, your folder structure will be:
# dogs-vs-cats/train/cats/  -> cat images
# dogs-vs-cats/train/dogs/  -> dog images

CATS_FOLDER = "archive/cat"
DOGS_FOLDER = "archive/dog"

print("Loading images...")
cat_data, cat_labels = load_images_from_folder(CATS_FOLDER, label=0, max_images=1000)  # 0 = cat
dog_data, dog_labels = load_images_from_folder(DOGS_FOLDER, label=1, max_images=1000)  # 1 = dog

print(f"Cats loaded: {len(cat_data)}")
print(f"Dogs loaded: {len(dog_data)}")

# ============================================================
# STEP 2: PREPARE DATA
# ============================================================

X = np.array(cat_data + dog_data)
y = np.array(cat_labels + dog_labels)

print(f"\nDataset shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"Class distribution - Cats: {sum(y==0)}, Dogs: {sum(y==1)}")

# ============================================================
# STEP 3: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")

# ============================================================
# STEP 4: FEATURE SCALING
# ============================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ============================================================
# STEP 5: TRAIN SVM MODEL
# ============================================================

print("\nTraining SVM model (this may take a few minutes)...")

svm_model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)

print("Training complete!")

# ============================================================
# STEP 6: EVALUATE THE MODEL
# ============================================================

y_pred = svm_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

# ============================================================
# STEP 7: VISUALIZATIONS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Task-03: SVM - Cats vs Dogs Classification', fontsize=14, fontweight='bold')

# --- Plot 1: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cat', 'Dog'],
            yticklabels=['Cat', 'Dog'], ax=axes[0])
axes[0].set_title('Confusion Matrix')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

# --- Plot 2: Class Distribution ---
class_counts = pd.Series(y).map({0: 'Cat', 1: 'Dog'}).value_counts()
axes[1].bar(class_counts.index, class_counts.values, color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
axes[1].set_title('Class Distribution in Dataset')
axes[1].set_xlabel('Class')
axes[1].set_ylabel('Count')
for i, v in enumerate(class_counts.values):
    axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')

# --- Plot 3: Sample Predictions ---
axes[2].axis('off')
label_map = {0: 'Cat', 1: 'Dog'}
results_text = (
    f"Model: SVM (RBF Kernel)\n"
    f"Image Size: {IMG_SIZE}x{IMG_SIZE} (Grayscale)\n"
    f"Features per Image: {IMG_SIZE*IMG_SIZE}\n\n"
    f"Training Samples: {X_train.shape[0]}\n"
    f"Testing Samples:  {X_test.shape[0]}\n\n"
    f"Accuracy: {accuracy * 100:.2f}%\n"
    f"Correct: {sum(y_pred == y_test)}/{len(y_test)}"
)
axes[2].text(0.1, 0.5, results_text, transform=axes[2].transAxes,
             fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
axes[2].set_title('Model Summary')

plt.tight_layout()
plt.savefig('task03_svm_cats_vs_dogs.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nPlot saved as 'task03_svm_cats_vs_dogs.png'")

# ============================================================
# STEP 8: PREDICT ON A SINGLE IMAGE
# ============================================================

def predict_image(img_path, model, scaler, img_size=64):
    """Predict whether a single image is a cat or dog."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (img_size, img_size))
    img_flat = img.flatten().reshape(1, -1)
    img_scaled = scaler.transform(img_flat)
    prediction = model.predict(img_scaled)[0]
    return "Dog 🐶" if prediction == 1 else "Cat 🐱"

# Example usage (replace with any image path):
# result = predict_image("test_image.jpg", svm_model, scaler)
# print(f"Prediction: {result}")