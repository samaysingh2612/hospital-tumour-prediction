
# Import required libraries
import os
import shutil

# Deploy the trained model by copying it to the deployment folder
def deploy_model(
    model_path="artifacts/tumour_model.keras",
    deploy_dir="deployment"
):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found!")

    os.makedirs(deploy_dir, exist_ok=True)

    shutil.copy2(
        model_path,
        os.path.join(deploy_dir, "tumour_model.keras")
    )

    scaler_path = "artifacts/scaler.pkl"

    if os.path.exists(scaler_path):
        shutil.copy2(
            scaler_path,
            os.path.join(deploy_dir, "scaler.pkl")
        )

    print("DEPLOYMENT SUCCESSFUL!")
    print("Model copied to:", deploy_dir)

# Run the deployment function
if __name__ == "__main__":
    deploy_model()
