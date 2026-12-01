

# Import NumPy and the model-building function
import numpy as np
from pipeline.model import build_model


# Test that model predictions are between 0 and 1
def test_model_output_between_zero_and_one():
    model = build_model(n_features=30)

    # Create sample input with 30 features
    sample_data = np.random.random((5, 30))

    # Generate predictions
    predictions = model.predict(sample_data, verbose=0)

    # Check prediction range
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)
