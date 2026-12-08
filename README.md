
<H3>EX. NO.6</H3>

<H1 ALIGN =CENTER>chronic kidney disease prediction using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict chronic kidney disease  using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the heart disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data.iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>
!pip -q install liac-arff

import arff
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Load the ARFF dataset
file_path = "/content/chronic_kidney_disease_full.arff"

with open(file_path, "r") as file:
    dataset = arff.load(file)

# Create a DataFrame from the ARFF contents
columns = [attribute[0] for attribute in dataset["attributes"]]
data = pd.DataFrame(dataset["data"], columns=columns)

# Clean missing values and whitespace
data = data.replace("?", np.nan)

for column in data.select_dtypes(include="object").columns:
    data[column] = data[column].map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    data[column] = data[column].replace("", np.nan)

# Remove rows with a missing target
data = data.dropna(subset=["class"])

# Separate input features and target
X = data.drop(columns=["class"])
y_text = data["class"].astype(str).str.strip().str.lower()

# Encode target labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_text)

# Display dataset information
print("Instances:", len(data))
print("Number of input features:", X.shape[1])
print("Target classes:", label_encoder.classes_)
print("\nClass counts:")
print(y_text.value_counts())

# Identify numeric and categorical features
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# Preprocess numeric features: impute missing values and scale
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Preprocess categorical features: impute missing values and one-hot encode
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Apply the appropriate preprocessing to each feature type
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Split into training and testing sets while preserving class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Fit preprocessing on training data and transform both sets
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# Create and train the MLP classifier
model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    max_iter=1000,
    early_stopping=True,
    random_state=42
)

model.fit(X_train, y_train)

# Predict the test labels
y_pred = model.predict(X_test)

# Calculate and print accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

# Print classification report
print("\nClassification report:")
print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
))

# Display confusion matrix
ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_))
    ),
    display_labels=label_encoder.classes_
).plot(cmap="Blues", values_format="d")

plt.title("CKD MLP Confusion Matrix")
plt.show()

# Plot MLP training loss convergence
plt.plot(model.loss_curve_)
plt.xlabel("Training iteration")
plt.ylabel("Loss")
plt.title("MLP Training Convergence")
plt.grid(True)
plt.show()

# Compare actual and predicted labels
comparison = pd.DataFrame({
    "Actual": label_encoder.inverse_transform(y_test),
    "Predicted": label_encoder.inverse_transform(y_pred)
})

print("\nActual vs. predicted (first 20 test records):")
print(comparison.head(20).to_string(index=False))

<H3>Output:</H3>

<img width="821" height="743" alt="image" src="https://github.com/user-attachments/assets/db6be650-4560-479d-a6cd-ea26919d8a5c" />

<img width="692" height="991" alt="image" src="https://github.com/user-attachments/assets/b6517065-b958-45b4-9c29-a4384c7f095d" />


<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the chronic kidney disease using python.
