import pandas as pd
import numpy as np

"""
Neural Network for the MNIST dataset from SCRATCH!
"""

class NeuralNetwork:
    """
    Neural Network for our MNIST
    """
    def __init__(self):
        """
        Init the params we gon use
        """
        # Read the entire dataset
        df = pd.read_csv("archive/mnist_train.csv")
        # Divide the dataset in input and output
        self.X = df.iloc[:, 1:]
        self.y = df.iloc[:, 0]
        

    def init_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create random weights and biases at first
        """
        # Generate the random values for our inputs
        # First fully-connected layer
        W1 = np.random.rand(128, 60000)
        b1 = np.random.rand(128, 784)
        # Second fully-connected layer
        W2 = np.random.rand(10, 784)
        b2 = np.random.rand(10, 128)
        
        return W1, b1, W2, b2


    def relu(self, Z: np.ndarray) -> np.ndarray:
        """
        Apply the ReLU activation function to the data
        """
        return np.maximum(0, Z)


    def relu_derivative(self, Z: np.ndarray) -> np.ndarray:
        """
        Calculate the derivative of ReLU mathematical function
        """
        return Z > 0


    def softmax(self, Z:np.ndarray) -> np.ndarray:
        """
        Apply the softmax activation function for the output layer
        """
        return np.exp(Z) / sum(np.exp(Z))
    

    def forward_prop(self, W1, b1, W2, b2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Ponderated sum of the data
        # Z1 shape = (784, 128)
        # Z2 shape = (128, 10)
        Z1 = W1 @ self.X + b1
        Z1 = Z1.T
        A1 = self.relu(Z1)
        Z2 = W2 @ A1 + b2
        # Transpose the results
        Z2 = Z2.T
        # Get the activated data (non-linearity)
        A2 = self.softmax(Z2)
        
        return Z1, A1, Z2, A2


    def calculate_loss(self, y: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """
        Cross-Entropy Loss Calculation
        y and pred should have the same shape, pred being the softmax results
        """
        # Calculate and return the MSE of the predicted and the actual values
        return -1 * sum(y - np.log(pred))
    
    
    def loss_derivative(self, y: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """
        Derivative of the Cross-Entropy loss function with respect the prediction
        """
        return -1 * (y / pred)


    def backward_prop(self, Z1, A1, Z2, A2, W1, b1, W2, b2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Backwards propagation for the data
        This is used along with another methods such as update_params()
        Used to make the model learn
        """
        # Derivative of Z in respect to W
        dZ2 = A2
        dA2 = A2 - self.y
        dW2 = self.loss_derivative(self.y, A2) * dZ2 * dA2
        db2 = dA2 * self.loss_derivative(self.y, A2)
        dZ1 = A1
        dA1 = self.relu_derivative(A2)
        dW1 = self.loss_derivative(self.y, A1) * dZ1 * dA2
        db1 = dA1 * self.loss_derivative(self.y, A1)
        
        return dW1, db1, dW2, db2


    def update_params(self, W1, dW1, b1, db1, W2, dW2, b2, db2, LR = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Based on the derivatives, we update the parameters
        """
        print(f"W1 SHAPE: {W1.shape}\ndW1 SHAPE: {dW1.shape}")
        return W1 - (dW1 * LR), b1 - (db1 * LR), W2 - (dW2 * LR), b2 - (db2 * LR)


    def gradient_descent(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Gradient Descent algorithm.
        
        This is what makes the model learn
        """
        W1, b1, W2, b2 = self.init_params()
        epochs = 1000
        
        # Start the algorithm
        for epoch in range(epochs):
            Z1, A1, Z2, A2 = self.forward_prop(W1, b1, W2, b2)
            dW1, db1, dW2, db2 = self.backward_prop(Z1, A1, Z2, A2, W1, b1, W2, b2)
            W1, b1, W2, b2 = self.update_params(W1, dW1, b1, db1, W2, dW2, b2, db2)

            if (epoch % 50 == 0):
                print(f"Iteration {epoch}")
            
        return W1, b1, W2, b2


if __name__ == "__main__":
    nn = NeuralNetwork()
    print(f"X shape: {nn.X.shape}")
    print(f"y shape: {nn.y.shape}")
    nn.gradient_descent()