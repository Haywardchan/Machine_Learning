import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.autograd import Variable

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Generate true sin data
def generate_real_data(n_samples):
    x = np.linspace(0, 4*np.pi, n_samples)
    y = np.sin(x)
    return x, y

# Generator Network
class Generator(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        return self.net(x)

# Discriminator Network
class Discriminator(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.net(x)

# Training parameters
n_samples = 1000
n_epochs = 2000
batch_size = 32
lr = 0.0002

# Generate training data
x_real, y_real = generate_real_data(n_samples)
x_tensor = torch.FloatTensor(x_real.reshape(-1, 1))
y_tensor = torch.FloatTensor(y_real.reshape(-1, 1))

# Initialize networks and optimizers
G = Generator()
D = Discriminator()
g_optimizer = torch.optim.Adam(G.parameters(), lr=lr)
d_optimizer = torch.optim.Adam(D.parameters(), lr=lr)
criterion = nn.BCELoss()

# Lists to store losses
d_losses = []
g_losses = []

# Training loop
for epoch in range(n_epochs):
    # Train discriminator
    d_optimizer.zero_grad()
    
    # Generate fake data
    y_fake = G(x_tensor)
    
    # Train on real data
    d_real = D(y_tensor)
    d_real_loss = criterion(d_real, torch.ones_like(d_real))
    
    # Train on fake data
    d_fake = D(y_fake.detach())
    d_fake_loss = criterion(d_fake, torch.zeros_like(d_fake))
    
    # Combined discriminator loss
    d_loss = d_real_loss + d_fake_loss
    d_loss.backward()
    d_optimizer.step()
    
    # Train generator
    g_optimizer.zero_grad()
    
    # Generate fake data and compute loss
    y_fake = G(x_tensor)
    d_fake = D(y_fake)
    g_loss = criterion(d_fake, torch.ones_like(d_fake))
    
    g_loss.backward()
    g_optimizer.step()
    
    # Store losses
    d_losses.append(d_loss.item())
    g_losses.append(g_loss.item())
    
    if (epoch + 1) % 200 == 0:
        print(f'Epoch [{epoch+1}/{n_epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}')

# Plot training losses
plt.figure(figsize=(10, 5))
plt.plot(d_losses, label='Discriminator Loss')
plt.plot(g_losses, label='Generator Loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Training Losses')
plt.legend()
plt.grid(True)
plt.show()

# Generate final predictions
G.eval()
with torch.no_grad():
    y_pred = G(x_tensor).numpy()

# Calculate MSE
mse = np.mean((y_pred.flatten() - y_real) ** 2)
print(f'\nFinal MSE: {mse:.6f}')

# Plot final results
plt.figure(figsize=(10, 5))
plt.plot(x_real, y_real, label='True Sin')
plt.plot(x_real, y_pred, label='Generated Sin')
plt.xlabel('x')
plt.ylabel('y')
plt.title('True vs Generated Sin Function')
plt.legend()
plt.grid(True)
plt.show()
