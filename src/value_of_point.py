import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

seed = 42

def true_function(x):
    return np.sin(x) + 0.1 * x**2

def generate_training_data(seed=seed, num_samples=500):
    """
    Generate random training data.
    
    Parameters:
    seed (int): Random seed for reproducibility.
    num_samples (int): Number of training samples.

    Returns:
    x_train (np.ndarray): Input training data.
    y_train (np.ndarray): Output training data.
    """
    rng = np.random.default_rng(seed)
    x_train = rng.uniform(-10, 10, num_samples).reshape(-1, 1)
    y_train = true_function(x_train)
    return x_train, y_train

def build_model():
    """
    Builds and returns a neural network model.
    
    Returns:
    model (torch.nn.Module): Neural network model.
    """
    model = nn.Sequential(
        nn.Linear(1, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1)
    )
    return model

def train_model(model, x_train, y_train, epochs=500, batch_size=32):
    """
    Trains the model on the training data.
    
    Parameters:
    model (torch.nn.Module): Neural network model.
    x_train (np.ndarray): Input training data.
    y_train (np.ndarray): Output training data.
    epochs (int): Number of training epochs.
    batch_size (int): Batch size for training.

    Returns:
    history (list[float]): Training loss for each epoch.
    """
    x_train_tensor = torch.as_tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.as_tensor(y_train, dtype=torch.float32)

    dataset = TensorDataset(x_train_tensor, y_train_tensor)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = []

    for epoch in range(epochs):

        model.train()

        total_train_loss = 0

        for x_batch, y_batch in dataloader:

            predictions = model(x_batch)

            loss = criterion(predictions, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * x_batch.size(0)
            
        avg_train_loss = total_train_loss / len(dataloader.dataset)

        history.append(avg_train_loss)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}: "
                f"Train Loss: {avg_train_loss:.4f}"
            )


    return history

def evaluate_model(model, x_test):
    """
    Evaluates the model on the test data
    
    Parameters:
    model (torch.nn.Module): Trained neural network model.
    x_test (np.ndarray): Input test data.

    Returns:
    y_pred (np.ndarray): Predicted output
    """
    x_test_tensor = torch.as_tensor(x_test, dtype=torch.float32)
        
    model.eval()
    
    with torch.no_grad():
        output = model(x_test_tensor)
    
    return output

def visualize_results(x_train, y_train, x_test, y_pred):
    """Visualize the training data and model predictions."""
    plt.figure(figsize=(8, 5))
    plt.scatter(x_train, y_train, label="Training Data", alpha=0.3)
    plt.plot(x_test, true_function(x_test), label="True Function", color="green", linestyle="dashed")
    plt.plot(x_test, y_pred, label="NN Prediction", color="red")
    plt.legend()
    plt.title("Function Approximation using Neural Network")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.show()

def predict(model, x_new):
    """
    Predicts the value of a new point.
    
    Parameters:
    model (torch.nn.Module): Trained neural network model.
    x_new (float): New input value.

    Returns:
    predicted_value (float): Predicted output value.
    """     
    model.eval()
    
    with torch.no_grad():
        x_tensor = torch.tensor([[x_new]], dtype=torch.float32)
        predicted_value = model(x_tensor).item()
    
    return predicted_value

# Main Execution
if __name__ == "__main__":
    # Step 1: Generate Data
    x_train, y_train = generate_training_data()
    x_test = np.linspace(-10, 10, 100).reshape(-1, 1)

    # Step 2: Build and Train Model
    torch.manual_seed(seed)
    model = build_model()
    train_model(model, x_train, y_train)
    
    # Step 3: Evaluate Model
    y_pred = evaluate_model(model, x_test)
    
    # Step 4: Visualize Results
    visualize_results(x_train, y_train, x_test, y_pred)
    
    # Step 5: Predict a new value
    x_new = 7
    y_new_pred = predict(model, x_new)
    print(f"Predicted value at x={x_new}: {y_new_pred:.4f}")
