import torch 
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Set random seed for reproducibility
torch.manual_seed(42)

def sine_function(x):
    return torch.sin(x)

def generate_data_samples(n=100):
    x1 = torch.rand(n) * 2 * torch.pi
    x2 = sine_function(x1)
    x1 = x1.view(n,1)
    x2 = x2.view(n,1)
    y_data = torch.ones((n,1))
    return torch.hstack((x1, x2)), y_data

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        # Increased network capacity
        self.model = nn.Sequential(
            nn.Linear(5, 64),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(64),
            nn.Linear(64, 128), 
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2), 
            nn.BatchNorm1d(64),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        # Increased network capacity with dropout
        self.model = nn.Sequential(
            nn.Linear(2, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self,x):
        return self.model(x)

def generate_dummy_fake_data(n):
    x1 = torch.rand(n) * 2 * torch.pi
    x2 = torch.rand(n) * 2 * torch.pi
    x1 = x1.view(n,1)
    x2 = x2.view(n,1)
    y_fake = torch.zeros((n,1))
    return torch.hstack((x1, x2)), y_fake

def generate_latent_points(n, latent_dim=5):
    return torch.randn(n, latent_dim)

def generate_fake_samples(generator, n, latent_dim=5):
    z = generate_latent_points(n, latent_dim)
    fake_data = generator(z)
    return fake_data 

# Initialize models and create initial fake data
discriminator = Discriminator()
x_fake, y_fake = generate_dummy_fake_data(100)

training_steps = 100000 # Reduced training steps since architecture is more efficient

# Models
generator = Generator()
discriminator = Discriminator()

# Optimizers with better learning rates and beta parameters
generator_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

# Using BCE loss with label smoothing
def loss_fn(predictions, targets):
    # targets = targets * 0.9  # Label smoothing
    return nn.BCELoss()(predictions, targets)

N = 256  # Increased batch size

# Lists to store losses for plotting
g_losses = []
d_losses = []

for i in range(training_steps):
    # Train discriminator multiple times per generator step
    for _ in range(2):
        discriminator_optimizer.zero_grad()
        
        # Real data
        real_data, real_data_label = generate_data_samples(N)
        true_discriminator_out = discriminator(real_data)
        true_discriminator_loss = loss_fn(true_discriminator_out, real_data_label)

        # Fake data
        fake_data = generate_fake_samples(generator, N)
        generator_discriminator_out = discriminator(fake_data.detach())
        generator_discriminator_loss = loss_fn(generator_discriminator_out, torch.zeros(N,1))
        
        # Total discriminator loss
        discriminator_loss = (true_discriminator_loss + generator_discriminator_loss) / 2
        discriminator_loss.backward()
        discriminator_optimizer.step()

    # Train generator
    generator_optimizer.zero_grad()
    fake_data = generate_fake_samples(generator, N)
    generator_discriminator_out = discriminator(fake_data)
    generator_loss = loss_fn(generator_discriminator_out, torch.ones(N,1))
    generator_loss.backward()
    generator_optimizer.step()

    # Train discriminator
    discriminator_optimizer.zero_grad()
    true_discriminator_out = discriminator(real_data)
    true_discriminator_loss = loss_fn(true_discriminator_out, real_data_label)

    generator_discriminator_out = discriminator(fake_data.detach())
    generator_discriminator_loss = loss_fn(generator_discriminator_out, torch.zeros(N,1))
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
plt.savefig('gan_losses_v2.png')
plt.close()

# Plot final results
plt.figure(figsize=(10, 5))
plt.scatter(real_data[:,0].detach().numpy(), real_data[:,1].detach().numpy(), 
           c='blue', label='Real Data', alpha=0.5)
plt.scatter(fake_data[:,0].detach().numpy(), fake_data[:,1].detach().numpy(), 
           c='red', label='Generated Data', alpha=0.5)
plt.xlabel('x')
plt.ylabel('sin(x)')
plt.title('Real vs Generated Sine Function')
plt.legend()
plt.grid(True)
plt.savefig('gan_results_v2.png')
plt.close()