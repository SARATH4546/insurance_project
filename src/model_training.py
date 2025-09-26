import os
import joblib
from sklearn.svm import SVC
from data_preprocessing import load_data, preprocess

def train_svm(X_train, y_train):
    model = SVC(kernel='rbf', probability=True, random_state=42)
    model.fit(X_train, y_train)
    # Save the model to models directory
    project_root = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(project_root, 'models', 'svm_insurance.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved at {model_path}")

if __name__ == '__main__':
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess(df)
    train_svm(X_train, y_train)
