
import torch
import torch.nn as nn
import torch.optim as optim

# 1. XOR dataset
X = torch.tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=torch.float32)

Y = torch.tensor([
    [0],
    [1],
    [1],
    [0]
], dtype=torch.float32)

# 2. Create neural network
class XORNetwork(nn.Module):
    def __init__(self):
        super(XORNetwork, self).__init__()

        self.hidden = nn.Linear(2, 4)
        self.output = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid(self.hidden(x))
        x = self.sigmoid(self.output(x))
        return x

# 3. Initialize model
model = XORNetwork()

# 4. Define loss and optimizer
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.5)

# 5. Train the network
for epoch in range(10000):
    predictions = model(X)

    loss = criterion(predictions, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 2000 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 6. Test the network
print("\nXOR Predictions:")

with torch.no_grad():
    predictions = model(X)

    for i in range(len(X)):
        result = 1 if predictions[i].item() >= 0.5 else 0
        print(X[i].tolist(), "=", result)
