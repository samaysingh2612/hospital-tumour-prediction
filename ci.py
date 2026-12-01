
%%writefile ci.py

# Import required libraries
import os
import sys
import py_compile
import subprocess

from train import train_model
from evaluate_gate import evaluate_gate
from deploy import deploy_model

# Check whether all required Python files have valid syntax
def code_check():
    files = [
        "pipeline/data.py",
        "pipeline/model.py",
        "train.py",
        "evaluate_gate.py",
        "deploy.py",
        "tests/test_data.py",
        "tests/test_model.py"
    ]

    for file in files:
        if not os.path.exists(file):
            raise FileNotFoundError(f"Required file missing: {file}")
        py_compile.compile(file, doraise=True)

    print("CODE CHECK PASSED!")

# Run all unit tests using pytest
def run_tests():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        check=True
    )
    print("UNIT TESTS PASSED!")

# Execute all five stages of the CI/CD pipeline
def run_pipeline():
    stages = [
        "Code Check",
        "Unit Tests",
        "Train",
        "Quality Gate",
        "Deploy"
    ]

    current_stage = 0

    try:
        print("\nSTAGE 1: CODE CHECK")
        current_stage = 1
        code_check()

        print("\nSTAGE 2: UNIT TESTS")
        current_stage = 2
        run_tests()

        print("\nSTAGE 3: TRAIN")
        current_stage = 3
        accuracy = train_model(epochs=50)

        print("\nSTAGE 4: QUALITY GATE")
        current_stage = 4
        evaluate_gate(accuracy, threshold=0.90)

        print("\nSTAGE 5: DEPLOY")
        current_stage = 5
        deploy_model()

        print("\nCI/CD PIPELINE COMPLETED SUCCESSFULLY!")

    except Exception as error:
        print(f"\nPIPELINE FAILED AT: {stages[current_stage - 1]}")
        print("Error:", error)

        skipped = stages[current_stage:]
        if skipped:
            print("\nSKIPPED STAGES:")
            for stage in skipped:
                print("-", stage)

        return False

    return True

# Run the CI/CD pipeline
if __name__ == "__main__":
    run_pipeline()
