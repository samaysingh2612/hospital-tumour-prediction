
# Import argparse for command-line arguments
import argparse


# Check whether model accuracy meets the quality threshold
def evaluate_gate(accuracy, threshold=0.90):

    print("\nQUALITY GATE")
    print("----------------------")
    print(f"Model Accuracy: {accuracy:.4f}")
    print(f"Required Accuracy: {threshold:.2f}")

    if accuracy < threshold:
        print("QUALITY GATE FAILED!")
        raise ValueError("Model accuracy is below the threshold.")

    print("QUALITY GATE PASSED!")
    return True


# Execute the quality gate from the command line
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--accuracy",
        type=float,
        required=True
    )

    args = parser.parse_args()

    evaluate_gate(args.accuracy)


# Run the main function
if __name__ == "__main__":
    main()
