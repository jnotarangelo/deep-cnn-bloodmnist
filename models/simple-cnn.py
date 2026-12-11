import torch
from torch import nn


class simpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "simpleCNN"
        # Convolution 3*3, 16 filters
        self.conv1 = nn.Conv2d(3, 30, kernel_size=3, stride=1, padding=1)
        # Dividing the shape by 2
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Convolution 3*3, 16 filters
        self.conv2 = nn.Conv2d(30, 30, kernel_size=3, stride=1, padding=1)
        # Dividing the shape by 2
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Convolution 3*3, 20 filters
        self.conv3 = nn.Conv2d(30, 30, kernel_size=3)
        # Initiating the weights
        torch.nn.init.xavier_uniform_(self.conv1.weight)
        torch.nn.init.xavier_uniform_(self.conv2.weight)
        torch.nn.init.xavier_uniform_(self.conv3.weight)
        # Input layer
        self.lin1 = nn.Linear(5*5*30, 200)
        # Hidden layers
        self.lin2 = nn.Linear(200, 100)
        self.lin3 = nn.Linear(100, 50)
        # Output layer
        self.lin4 = nn.Linear(50, 8)
        # Convolutions
        self.feature = nn.Sequential(self.conv1, nn.ReLU(), self.pool1, self.conv2, nn.ReLU(), self.pool2, self.conv3)
        # Classifier
        self.classifier = nn.Sequential(self.lin1, nn.ReLU(), self.lin2, nn.ReLU(), self.lin3, nn.ReLU(), self.lin4)

    def forward(self, x):
        yhat = self.feature(x)
        yhat = yhat.view(yhat.size(0), -1)
        yhat = self.classifier(yhat)
        return yhat


