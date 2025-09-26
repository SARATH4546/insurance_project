import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def evaluate(X_test, y_test):
    model = joblib.load('../models/svm_insurance.pkl')
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Report:\n", classification_report(y_test, y_pred))

from data_preprocessing import load_data, preprocess

if __name__ == '__main__':
    df = load_data()                # no argument now
    X_train, X_test, y_train, y_test = preprocess(df)
    # then evaluate...
