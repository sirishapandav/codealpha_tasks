"""
CodeAlpha Internship - Task 1: Iris Flower Classification
============================================================
Goal: Train a simple machine learning model that can look at a flower's
sepal and petal measurements and predict which of the three Iris
species it belongs to:
    - Iris-setosa
    - Iris-versicolor
    - Iris-virginica

This script follows the classic supervised-learning workflow:
load data -> explore data -> split data -> train model -> test model -> evaluate.

Every step below is explained in plain language for a beginner.
"""

# ---------------------------------------------------------------------------
# STEP 1: Import the required libraries
# ---------------------------------------------------------------------------
# pandas -> used to load and explore the dataset (works with tables/DataFrames)
# train_test_split -> splits our data into a "training" part and a "testing" part
# DecisionTreeClassifier -> the beginner-friendly ML model we will train
# accuracy_score, classification_report, confusion_matrix -> tools to check
#   how good our model's predictions are
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# STEP 2: Load the exact "Iris.csv" file provided for this task
# ---------------------------------------------------------------------------
# pd.read_csv() reads a CSV file and turns it into a pandas DataFrame,
# which is basically a table (like an Excel sheet) that Python can work with.
# NOTE: We only ever READ this file. We never write back to it, so the
# original Iris.csv is never modified.
DATA_PATH = "Iris.csv"
df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------------------
# STEP 3: Display and inspect the dataset
# ---------------------------------------------------------------------------
print("=" * 60)
print("STEP 3: First look at the dataset")
print("=" * 60)

# .head() shows the first 5 rows so we can see what the data looks like
print("\nFirst 5 rows of the dataset:")
print(df.head())

# .tail() shows the last 5 rows - useful to confirm the file loaded fully
print("\nLast 5 rows of the dataset:")
print(df.tail())

# ---------------------------------------------------------------------------
# STEP 4: Check dataset shape, column names, data types, and missing values
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Understanding the structure of the data")
print("=" * 60)

# .shape tells us (number_of_rows, number_of_columns)
print(f"\nDataset shape (rows, columns): {df.shape}")

# .columns lists every column name in the dataset
print(f"\nColumn names: {list(df.columns)}")

# .dtypes tells us what kind of data is in each column (numbers, text, etc.)
print("\nData types of each column:")
print(df.dtypes)

# .isnull().sum() counts how many missing (empty) values are in each column.
# A clean dataset like Iris.csv should show 0 missing values everywhere.
print("\nMissing values in each column:")
print(df.isnull().sum())

# .describe() gives basic statistics (mean, min, max, etc.) for numeric columns
# This helps us understand the range/scale of each measurement.
print("\nStatistical summary of numeric columns:")
print(df.describe())

# Let's also confirm the three species classes are present and roughly balanced
print("\nNumber of samples per species:")
print(df["Species"].value_counts())

# ---------------------------------------------------------------------------
# STEP 5: Separate the four flower measurements as X and Species as y
# ---------------------------------------------------------------------------
# In machine learning:
#   X = the "input features" the model learns from (the measurements)
#   y = the "target" the model is trying to predict (the species name)
#
# We drop the "Id" column because it's just a row number/identifier and has
# no real relationship with the species - including it would confuse the model.
# We also drop "Species" from X because that's the answer we're trying to predict.
feature_columns = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

X = df[feature_columns]   # input features: the 4 measurements
y = df["Species"]         # target: the species label we want to predict

print("\n" + "=" * 60)
print("STEP 5: Features (X) and Target (y)")
print("=" * 60)
print(f"\nFeature columns used: {feature_columns}")
print("Target column used: 'Species'")

# ---------------------------------------------------------------------------
# STEP 6: Split X and y into training and testing sets
# ---------------------------------------------------------------------------
# We don't want to train and test the model on the exact same data, because
# that wouldn't tell us how well it works on NEW, unseen flowers.
# So we split the dataset:
#   - 80% of the rows -> used to TRAIN the model
#   - 20% of the rows -> kept aside to TEST the model afterwards
#
# test_size=0.2      -> 20% of the data goes into the test set
# random_state=42    -> makes the split reproducible (same split every run)
# stratify=y         -> ensures each species is proportionally represented in
#                       both the training and testing sets (important since
#                       we have 3 balanced classes of 50 samples each)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "=" * 60)
print("STEP 6: Splitting into training and testing sets")
print("=" * 60)
print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size:  {X_test.shape[0]} samples")

# ---------------------------------------------------------------------------
# STEP 7: Train a classification model
# ---------------------------------------------------------------------------
# We use a Decision Tree Classifier - a simple, beginner-friendly model that
# works by asking a series of yes/no questions about the measurements
# (e.g. "Is PetalLengthCm < 2.5?") to arrive at a species prediction.
# It's easy to understand and performs very well on the Iris dataset.
#
# random_state=42 -> makes the model's internal randomness reproducible
model = DecisionTreeClassifier(random_state=42)

# .fit() is where the actual "learning" happens: the model looks at the
# training measurements (X_train) together with their correct species
# labels (y_train) and learns the patterns that separate the 3 species.
model.fit(X_train, y_train)

print("\n" + "=" * 60)
print("STEP 7: Model training")
print("=" * 60)
print("\nDecisionTreeClassifier has been trained on the training data.")

# ---------------------------------------------------------------------------
# STEP 8: Make predictions using the test data
# ---------------------------------------------------------------------------
# Now we ask the trained model to predict species for the test set
# measurements (X_test), which it has NEVER seen before.
y_pred = model.predict(X_test)

print("\n" + "=" * 60)
print("STEP 8: Making predictions on the test data")
print("=" * 60)
print("\nSample of predictions vs actual values:")
comparison = pd.DataFrame({
    "Actual Species": y_test.values,
    "Predicted Species": y_pred
})
print(comparison.head(10))

# ---------------------------------------------------------------------------
# STEP 9: Calculate and display the model's accuracy
# ---------------------------------------------------------------------------
# accuracy_score compares the model's predictions (y_pred) to the true
# answers (y_test) and returns the fraction it got correct.
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("STEP 9: Model Accuracy")
print("=" * 60)
print(f"\nAccuracy on test data: {accuracy:.4f}  ({accuracy * 100:.2f}%)")

# ---------------------------------------------------------------------------
# STEP 10: Classification report and confusion matrix
# ---------------------------------------------------------------------------
# The classification report shows, for EACH species:
#   - precision: of the flowers the model called this species, how many
#                actually were?
#   - recall:    of the flowers that actually were this species, how many
#                did the model correctly find?
#   - f1-score:  a balance between precision and recall
print("\n" + "=" * 60)
print("STEP 10: Classification Report")
print("=" * 60)
print("\n" + classification_report(y_test, y_pred))

# The confusion matrix is a table showing correct vs incorrect predictions
# for each species. Rows = actual species, Columns = predicted species.
# Numbers on the diagonal = correct predictions.
# Numbers off the diagonal = mistakes (which species got confused with which).
print("=" * 60)
print("Confusion Matrix")
print("=" * 60)
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print("\n(Rows = Actual species, Columns = Predicted species)\n")
print(cm_df)

# ---------------------------------------------------------------------------
# STEP 11: Explain the final result in simple terms
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 11: Final Result Explained")
print("=" * 60)
correct_count = (y_pred == y_test.values).sum()
total_count = len(y_test)
print(f"""
In simple terms:
- We trained a Decision Tree model on {X_train.shape[0]} flower samples.
- We then tested it on {total_count} NEW flower samples it had never seen.
- The model correctly predicted the species for {correct_count} out of
  {total_count} test flowers, giving an accuracy of {accuracy * 100:.2f}%.
- This means that, based only on sepal and petal measurements, the model
  can reliably tell apart Iris-setosa, Iris-versicolor, and Iris-virginica.
- The confusion matrix above shows exactly which (if any) flowers were
  misclassified, and the classification report shows the model's precision
  and recall for each individual species.
""")
