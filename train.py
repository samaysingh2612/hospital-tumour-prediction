
# Import required libraries
import os
import joblib
from pipeline.data import prepare_data
from pipeline.model import build_model


# Train and evaluate the tumour classification model
def train_model(epochs=50):
    # Prepare the dataset
    X_train, X_test, y_train, y_test, scaler = prepare_data()

    # Build the neural network
    model = build_model(X_train.shape[1])

    # Train the model
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    # Evaluate the model on test data
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    print("\nModel Evaluation Results")
    print("------------------------")
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    # Create folder to store trained artifacts
    os.makedirs("artifacts", exist_ok=True)

    # Save trained model and scaler
    model.save("artifacts/tumour_model.keras")
    joblib.dump(scaler, "artifacts/scaler.pkl")

    print("\nModel and scaler saved successfully!")

    return accuracy


# Execute the training pipeline
def main():
    accuracy = train_model(epochs=50)
    print(f"\nFinal Accuracy: {accuracy:.4f}")


# Run the main function
if __name__ == "__main__":
    main()
