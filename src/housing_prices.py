import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing

random_state = 42

def load_data():
    """
    Load and return the California housing dataset as a Pandas DataFrame.
    
    Returns:
    df (pd.DataFrame): California housing dataset.
    """
    df = fetch_california_housing(as_frame=True).frame
    df = df.rename(columns={"MedHouseVal": "Price"})
    return df

def preprocess_data(df):
    """
    Split and preprocess the data, handling missing values and scaling features.
    
    Parameters:
    df (pd.DataFrame): California housing dataset.

    Returns:
    X_train_scaled (np.ndarray): Scaled training features.
    X_test_scaled (np.ndarray): Scaled test features.
    y_train (np.ndarray): Training target variable.
    y_test (np.ndarray): Test target variable.
    scaler: StandardScaler object fit to training data.
    """
    # Drop target variable for feature selection
    X = df.drop(columns=['Price'])
    y = df['Price'].to_numpy(dtype=np.float32).reshape(-1, 1)
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=random_state)
    
    # Standardize numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def build_model(input_shape):
    """
    Build and return a PyTorch neural network model.
    
    Parameters:
    input_shape (int): Number of features.

    Returns:
    model (torch.nn.Module): Neural network model.
    """
    model = nn.Sequential(
        nn.Linear(input_shape, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1)
    )
    return model

def train_model(model, X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
    """
    Train the model and return per-epoch training and validation losses.
    
    Parameters:
    model (torch.nn.Module): Neural network model.
    X_train (np.ndarray): Scaled training features.
    y_train (np.ndarray): Training target variable.
    X_test (np.ndarray): Scaled test features.
    y_test (np.ndarray): Test target variable.
    epochs (int): Number of training epochs.
    batch_size (int): Batch size for training.

    Returns:
    history (dict): Training and validation loss values by epoch.
    """

    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=random_state)

    X_train_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.as_tensor(y_train, dtype=torch.float32)
    X_val_tensor = torch.as_tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.as_tensor(y_val, dtype=torch.float32)

    dataset = TensorDataset(X_train_tensor, y_train_tensor)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = {
        "loss": [],
        "val_loss": []
    }

    for epoch in range(100):

        model.train()

        total_train_loss = 0

        for X_batch, y_batch in dataloader:

            predictions = model(X_batch)

            loss = criterion(predictions, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X_batch.size(0)

        avg_train_loss = total_train_loss / len(dataloader.dataset)

        model.eval()

        with torch.no_grad():
            val_predictions = model(X_val_tensor)
            val_loss = criterion(val_predictions, y_val_tensor)

        history["loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss.item())

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}: "
                f"Train Loss: {avg_train_loss:.4f}, "
                f"Val Loss: {val_loss.item():.4f}"
            )

    return history

def evaluate_model(model: torch.nn.Module, X_test: np.array, y_test: np.array):
    """
    Evaluates the model and returns the test loss and MAE.

    Parameters:
    model (torch.nn.Module): Trained neural network model.
    X_test (np.ndarray): Scaled test features.
    y_test (np.ndarray): Test target variable.

    Returns:
    loss (float): Test loss.
    mae (float): Test mean absolute error.
    """
    X_test_tensor = torch.as_tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.as_tensor(y_test, dtype=torch.float32)
    
    model.eval()

    mse = nn.MSELoss()
    mae_metric = nn.L1Loss()

    with torch.no_grad():
        predictions = model(X_test_tensor)
        loss = mse(predictions, y_test_tensor)
        mae = mae_metric(predictions, y_test_tensor)

    return loss, mae

def plot_loss(history):
    """Plots the training and validation loss curves."""
    plt.figure(figsize=(12, 5))
    plt.plot(history['loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.title('Model Training Loss Curve')
    plt.show()

def plot_predictions(y_test, y_pred):
    """Plots actual vs predicted prices."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color='b')
    plt.xlabel('Actual Prices')
    plt.ylabel('Predicted Prices')
    plt.title('Actual vs Predicted House Prices')
    plt.show()

def predict_house_price(model, house_features, scaler):
    """
    Predicts the price of a single house.
    
    Parameters:
    model (torch.nn.Module): Trained neural network model.
    house_features (list): List of house features (same order as training data).
    scaler: Scaler object used for data preprocessing.
   
    Returns:
    predicted_price (float): Predicted house price.
    """
    # Convert input to a NumPy array and reshape for model
    X = np.asarray(house_features, dtype=np.float32).reshape(1, -1)

    # Scale the input features using the same scaler used in training
    X_scaled = scaler.transform(X)

    # Predict price
    model.eval()

    with torch.no_grad():
        X_tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
        predicted_price = model(X_tensor).item()
    
    return predicted_price

# Main execution
if __name__ == "__main__":
    # Step 1: Load data
    df = load_data()

    # Step 2: Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    # Step 3: Build and train the model
    model = build_model(X_train.shape[1])
    history = train_model(model, X_train, y_train, X_test, y_test)
    
    # Step 4: Evaluate the model
    loss, mae = evaluate_model(model, X_test, y_test)
    print(f"Test Mean Absolute Error: {mae:.2f}")

    # Step 5: Plot loss and predictions
    plot_loss(history)
    y_pred = model(torch.as_tensor(X_test, dtype=torch.float32)).detach().numpy()
    plot_predictions(y_test, y_pred)

    # Example new house features (same order as dataset)
    new_house = [8.32, 41.0, 6.984127, 1.02381, 322.0, 2.555556, 37.88, -122.23]  # Example house data

    # Step 6: Predict the house price
    predicted_price = predict_house_price(model, new_house, scaler)
    print(f"Predicted House Price: ${predicted_price * 100000:.2f}")  # Scale back to a realistic price
