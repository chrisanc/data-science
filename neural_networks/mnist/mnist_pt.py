import torch.nn as nn
import torch.optim as optim
import torch
import pandas as pd
import random
import matplotlib.pyplot as plt

class NeuralNetwork(nn.Module):
    """
    PyTorch NN definition
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layer = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
        
    def forward(self, x):
        return self.layer(x)

    def accuracy(self, preds, y):
        predicted = torch.argmax(preds, dim=1)
        correct = (predicted == y).sum().item()
        return correct / len(y)

    

def get_data(path: str):
    df = pd.read_csv(path)
    # Divide the dataset in input and output
    X = df.iloc[:, 1:]
    y = df.iloc[:, 0]
    
    return X.to_numpy(), y.to_numpy()


def train():
    # Define our neural network
    model = NeuralNetwork()
    # Define a loss funcion
    loss_func: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
    # Define an optimizer (Stochastic Gradient Descent)
    optimizer = optim.Adam(params=model.parameters(), lr=0.001)
    
    # Get the params
    X, y = get_data("archive/mnist_train.csv")
    # Parse the NumPy -> Tensors
    X, y = torch.tensor(X).float() / 255, torch.tensor(y)
    epochs = 1000
    
    for epoch in range(epochs):
        # Get the output of the forward pass
        out = model(X)
        # Calculate the loss
        loss = loss_func(out, y)
        
        # Set to zero the gradients
        optimizer.zero_grad()
        # Apply the backprop
        loss.backward()
        # Update the model parameters based on the gradients
        optimizer.step()
        
        if epoch % 50 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch} loss: {loss.item()}")
            print(f"Accuracy of {model.accuracy(out, y):.2%}\n")
        
    # Save the model in a file
    torch.save(model.state_dict(), "model.pth")


def test():
    model = NeuralNetwork()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    
    X, y = get_data("archive/mnist_test.csv")
    X, y = torch.tensor(X).float(), torch.tensor(y)
    
    with torch.no_grad():
        index = random.randrange(0, X.shape[0])
        in_data = X[index, :]
        real_y = y[index]
        
        out = model(in_data)
        pred = torch.argmax(out)
        
        print(f"Real value: {real_y}")
        print(f"Predicted: {pred}")
        
        current_image = in_data.reshape((28, 28)) * 255
        plt.gray()
        plt.imshow(current_image, interpolation='nearest')
        plt.show()

    
if __name__ == "__main__":
    test()