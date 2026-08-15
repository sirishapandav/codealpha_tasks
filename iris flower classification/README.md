# CodeAlpha Internship — Task 1: Iris Flower Classification

## 📌 Objective
Build a machine learning model that classifies an Iris flower into one of
three species — **Iris-setosa**, **Iris-versicolor**, or **Iris-virginica**
— based on four measurements:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

## 📁 Project Structure
```
CodeAlpha_Iris_Classification/
│
├── data/
│   └── Iris.csv              # Original dataset (unmodified)
├── iris_classification.py    # Main script: full ML workflow
└── README.md                 # Project documentation
```

## 🧰 Tools & Libraries
- Python 3
- pandas — loading and exploring the dataset
- scikit-learn — model training, splitting, and evaluation

## 🔎 Dataset
The dataset (`data/Iris.csv`) contains 150 flower samples, 50 of each
species, with the following columns:

| Column        | Description                          |
|---------------|---------------------------------------|
| Id            | Row identifier (not used as a feature) |
| SepalLengthCm | Sepal length in centimeters           |
| SepalWidthCm  | Sepal width in centimeters            |
| PetalLengthCm | Petal length in centimeters           |
| PetalWidthCm  | Petal width in centimeters            |
| Species       | Target class to predict               |

## ⚙️ Workflow
1. Load `Iris.csv` with pandas
2. Explore the data (shape, types, missing values, summary statistics)
3. Separate input features (`X`) from the target label (`y`)
4. Split data into training (80%) and testing (20%) sets
5. Train a `DecisionTreeClassifier` on the training set
6. Predict species for the unseen test set
7. Evaluate performance with accuracy, a classification report, and a
   confusion matrix

## ▶️ How to Run
```bash
pip install pandas scikit-learn
python iris_classification.py
```

## 📊 Results
On a random 80/20 train-test split (`random_state=42`), the model achieved:

- **Accuracy: 93.33%** (28 out of 30 test samples correctly classified)
- Perfect classification of Iris-setosa (it's linearly separable from the
  other two species)
- A small amount of confusion between Iris-versicolor and Iris-virginica,
  which is expected since their measurements naturally overlap slightly

Exact numbers may vary slightly depending on library versions, but the
model consistently performs well above 90% accuracy on this dataset.

## 🧠 Key Learning Outcomes
- How to load and explore a real dataset with pandas
- How to prepare features (`X`) and a target (`y`) for a supervised model
- Why data must be split into training and testing sets
- How to train and evaluate a classification model with scikit-learn
- How to interpret accuracy, precision, recall, and a confusion matrix

## ✅ Notes
- The original `Iris.csv` file is never modified, renamed, or overwritten.
- Only a single, beginner-friendly model (Decision Tree) is used, as
  required by the task — no ensembling, deployment, or web app added.

---
*Submitted as part of the CodeAlpha Data Science Internship — Task 1.*
