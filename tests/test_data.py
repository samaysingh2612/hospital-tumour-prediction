
# Import the data preparation function
from pipeline.data import prepare_data


# Test that prepared training and testing data contain 30 features
def test_prepared_data_has_30_features():
    X_train, X_test, y_train, y_test, scaler = prepare_data()

    assert X_train.shape[1] == 30
    assert X_test.shape[1] == 30
