import torch 
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)

def gaussian_function(x, mu=0, sigma=1):
    return 1/(sigma * np.sqrt(2 * np.pi)) * torch.exp(-0.5 * ((x - mu)/sigma)**2)

def generate_data_samples(n=100):
    x = torch.rand(n) * 6 - 3
    y = gaussian_function(x)
    x = x.view(n,1)
    y = y.view(n,1)
    y_data = torch.ones((n,1))
    return torch.hstack((x, y)), y_data

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        self.fc1 = nn.Linear(5,15)
        self.fc2 = nn.Linear(15, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(2, 25)
        self.fc2 = nn.Linear(25,1)

    def forward(self,x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        return x

def generate_dummy_fake_data(n):
    x = torch.rand(n) * 6 - 3  # Range from -3 to 3
    y = torch.rand(n)  # Random y values between 0 and 1
    x = x.view(n,1)
    y = y.view(n,1)
    y_fake = torch.zeros((n,1))
    return torch.hstack((x, y)), y_fake

def generate_latent_points(n, latent_dim=5):
    return torch.randn(n, latent_dim)

def generate_fake_samples(generator, n, latent_dim=5):
    z = generate_latent_points(n, latent_dim)
    fake_data = generator(z)
    return fake_data 

# Initialize models and create initial fake data
discriminator = Discriminator()
x_fake, y_fake = generate_dummy_fake_data(100)

training_steps = 200000    

# Models
generator = Generator()
discriminator = Discriminator()

# Optimizers
generator_optimizer = torch.optim.Adam(generator.parameters(), lr=0.001)
discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.001)

# loss
loss = nn.BCELoss()

N = 128

# Lists to store losses for plotting
g_losses = []
d_losses = []

for i in range(training_steps):
    generator_optimizer.zero_grad()
    
    # Create fake data
    fake_data = generate_fake_samples(generator, N)
    fake_data_label = torch.ones(N,1)

    # Generate real data
    real_data, real_data_label = generate_data_samples(N)
    
    # Train generator
    generator_discriminator_out = discriminator(fake_data)
    generator_loss = loss(generator_discriminator_out, fake_data_label)
    generator_loss.backward()
    generator_optimizer.step()

    # Train discriminator
    discriminator_optimizer.zero_grad()
    true_discriminator_out = discriminator(real_data)
    true_discriminator_loss = loss(true_discriminator_out, real_data_label)

    generator_discriminator_out = discriminator(fake_data.detach())
    generator_discriminator_loss = loss(generator_discriminator_out, torch.zeros(N,1))
    discriminator_loss = (true_discriminator_loss + generator_discriminator_loss) / 2
    discriminator_loss.backward()
    discriminator_optimizer.step()
    
    if i % 5000 == 0:
        g_losses.append(generator_loss.item())
        d_losses.append(discriminator_loss.item())
        print(f"Epoch #{i + 1}: Generative Loss: {generator_loss.item()}, Discriminative Loss: {discriminator_loss.item()}")

# Plot training losses
plt.figure(figsize=(10, 5))
plt.plot(g_losses, label='Generator Loss')
plt.plot(d_losses, label='Discriminator Loss')
plt.xlabel('Steps (x5000)')
plt.ylabel('Loss')
plt.title('Training Losses')
plt.legend()
plt.savefig('gan_losses_gaussian.png')
plt.close()

# Plot final results
plt.figure(figsize=(10, 5))
plt.scatter(real_data[:,0].detach().numpy(), real_data[:,1].detach().numpy(), 
           c='blue', label='Real Data (Gaussian)', alpha=0.5)
plt.scatter(fake_data[:,0].detach().numpy(), fake_data[:,1].detach().numpy(), 
           c='red', label='Generated Data', alpha=0.5)
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.title('Real vs Generated Gaussian Distribution')
plt.legend()
plt.grid(True)
plt.savefig('gan_results_gaussian.png')
plt.close()