### **MNIST Dataset Classification**

**My experience and thoughts**
This is was my first approach to *Neural Networks*, doing it from scratch to understand better the core concepts.

**What did I learn?**
I think this is the best way to start off your Neural Networks journey. Before, I didn't really knew something about this topics, not even the methods they used to make machines learn difficult patterns of the data. With this, now the process became clear.

- First, we've got to define how many layers and neurons-per-layer our network will have. For the input, you must have the same neurons as the features of your dataset and, for output, as the classifications you'll have. But what about the hidden layers? Well, there's not a standard value and it will always depend on the problem, but I've read that the hidden should have neurons of 2^N for better practices.
With this, another doubt came out: What's the default value of the learning rate? And, just like the hidden layers, there's not a defined number. We must understand that this hyperparams fully depends on the problem and we must test values to find the best one.

- After defining the layers and values, we must define which **activation functions** we're going to use. For this, we've got multiple of them as they're used for different purposes. For this case, I used **ReLU** to introduce non-linearity to the network and **Softmax** to get probabilities on the output. We'll need the derivatives of this functions.

- Just after this, we are ready to implement **forward propagation**. This is the process of feeding the network with data and get an output. This is needed to adjust the weights and biases, making the network "learn".

- After **forward prop** we'll need to calculate the error and it's derivative. For this, we can certainly use multiple error functions and choose the best one for our problem. For this, I used the *Cross-Entropy Loss*.

- Now, it's time to make the network learn. Personally, this process was the most complicated (and still it's) but practice makes perfect. This process consist of applying the *Gradient Descent* algorithm (which needs a bunch of derivatives from our data and hyperparams such as **Learning Rate**). This is a iterative process, making the network learn step-by-step (just as a human).

We must repeat this process until our error is very low (high accuracy) but making sure our network doesn't overfit.

The algorithm is still pending, as I still got some doubts of the implementation from scratch. But this didn't stop me from using PyTorch and understanding what happens from inside out!.