import os
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier 
from sklearn.datasets import load_iris
from sklearn.datasets import load_iris
iris = load_iris()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)
cm_file_path = os.path.join(output_dir, "confusion_matrix.png")
disp = ConfusionMatrixDisplay.from_estimator(
    model, 
    X_test, 
    y_test, 
    display_labels=iris.target_names,
    cmap=plt.cm.Blues,
    normalize=None)
plt.savefig(cm_file_path)
plt.close() 
print(f"Confusion matrix saved successfully to {cm_file_path}")
model_file_path = os.path.join(output_dir, "iris_model.joblib")
try:
    joblib.dump(model, model_file_path)
    print(f"Trained model saved successfully to {model_file_path}")
except Exception as e:
    print(f"Error saving model: {e}")
