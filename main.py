from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import train_models
from src.evaluate import evaluate_models
from src.utils import print_banner

def main():
    print_banner()

    # Load dataset
    df = load_data("data/credit_data.csv")
    print("Dataset Loaded:", df.shape)

    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(df, target_column="default")
    print("Data Preprocessed.")

    # Train models
    models = train_models(X_train, y_train)
    print("Models Trained.")

    # Evaluate models
    evaluate_models(models, X_test, y_test)

if __name__ == "__main__":
    main()
