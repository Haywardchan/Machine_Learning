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

        self.fc1 = nn.Linear(5,15)
        self.fc2 = nn.Linear(15, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        # note that here we are not adding any activation functions
        # since we assume the linear output as the values can be negative as well
        # in other words this activation function here is just an "identity function" f(x)=x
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
plt.savefig('gan_losses.png')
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
plt.savefig('gan_results.png')
plt.close()















# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import numpy as np

# # Define the sine function
# def sine_function(x):
#     return torch.sin(x)

# # Generate real data samples from the sine function
# def generate_data_samples(n=100):
#     x1 = torch.rand(n) * 2 * torch.pi
#     x2 = sine_function(x1)
#     x1 = x1.view(n, 1)
#     x2 = x2.view(n, 1)
#     y_data = torch.ones((n, 1))
#     return torch.hstack((x1, x2)), y_data

# # Define the Discriminator network
# class Discriminator(nn.Module):
#     def __init__(self):
#         super(Discriminator, self).__init__()
#         self.fc1 = nn.Linear(2, 25)
#         self.fc2 = nn.Linear(25, 1)

#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         x = torch.sigmoid(self.fc2(x))
#         return x

# # Define the Generator network
# class Generator(nn.Module):
#     def __init__(self):
#         super(Generator, self).__init__()
#         self.fc1 = nn.Linear(1, 25)
#         self.fc2 = nn.Linear(25, 1)

#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         x = self.fc2(x)
#         return x

# # Create models
# discriminator = Discriminator()
# generator = Generator()

# # Define loss function and optimizers
# criterion = nn.BCELoss()
# d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.001)
# g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.001)

# # Training loop
# epochs = 5000
# for epoch in range(epochs):
#     # Train Discriminator
#     real_data, real_labels = generate_data_samples(100)
#     fake_data, fake_labels = generate_dummy_fake_data(100)

#     d_optimizer.zero_grad()
    
#     # Train on real data
#     real_pred = discriminator(real_data)
#     real_loss = criterion(real_pred, real_labels)

#     # Train on fake data
#     noise = torch.rand(100, 1) * 2 * torch.pi
#     generated_data = torch.hstack((noise, generator(noise)))
#     fake_pred = discriminator(generated_data)
#     fake_loss = criterion(fake_pred, fake_labels)

#     # Backprop and optimize
#     d_loss = real_loss + fake_loss
#     d_loss.backward()
#     d_optimizer.step()

#     # Train Generator
#     g_optimizer.zero_grad()

#     noise = torch.rand(100, 1) * 2 * torch.pi
#     generated_data = torch.hstack((noise, generator(noise)))
#     fake_pred = discriminator(generated_data)
#     g_loss = criterion(fake_pred, real_labels)

#     g_loss.backward()
#     g_optimizer.step()

#     # Print losses occasionally
#     if epoch % 500 == 0:
#         print(f'Epoch {epoch}, D Loss: {d_loss.item()}, G Loss: {g_loss.item()}')

# # Plotting
# real_data, _ = generate_data_samples(1000)
# fake_data, _ = generate_dummy_fake_data(1000)

# plt.figure(figsize=(10, 5))
# plt.scatter(real_data[:, 0].detach().numpy(), real_data[:, 1].detach().numpy(), label='Real Data', alpha=0.6)
# plt.scatter(fake_data[:, 0].detach().numpy(), fake_data[:, 1].detach().numpy(), label='Fake Data', alpha=0.6)
# plt.xlabel('x')
# plt.ylabel('sin(x)')
# plt.legend()
# plt.title('Real vs Fake Data')
# plt.show()

# # Save the plot
# plt.savefig('gan_sine_plot.png')



# import torch 
# import torch.nn as nn
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import numpy as np

# # Set random seed for reproducibility
# torch.manual_seed(42)

# def sine_function(x):
#     return torch.sin(x)

# def generate_data_samples(n=100):
#     x1 = torch.rand(n) * 2 * torch.pi
#     x2 = sine_function(x1)
#     x1 = x1.view(n,1)
#     x2 = x2.view(n,1)
#     y_data = torch.ones((n,1))
#     return torch.hstack((x1, x2)), y_data

# # class Generator(nn.Module):
# #     def __init__(self):
# #         super(Generator, self).__init__()
# #         self.fc1 = nn.Linear(1, 32)
# #         self.fc2 = nn.Linear(32, 64)
# #         self.fc3 = nn.Linear(64, 2)
        
# #     def forward(self, x):
# #         x = F.relu(self.fc1(x))
# #         x = F.relu(self.fc2(x))
# #         x = self.fc3(x)
# #         return x

# class Generator(nn.Module):
#     def __init__(self):
#         super(Generator, self).__init__()

#         self.fc1 = nn.Linear(5,15)
#         self.fc2 = nn.Linear(15, 2)

#     def forward(self, x):
#         x = self.fc1(x)
#         x = F.relu(x)
#         x = self.fc2(x)
#         # note that here we are not adding any activation functions
#         # since we assume the linear output as the values can be negative as well
#         # in other words this activation function here is just an "identity function" f(x)=x
#         return x
    
# class Discriminator(nn.Module):
#     def __init__(self):
#         super(Discriminator, self).__init__()
#         self.fc1 = nn.Linear(2, 25)
#         self.fc2 = nn.Linear(25, 1)

#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         x = torch.sigmoid(self.fc2(x))
#         return x

# def generate_noise(n):
#     return torch.rand(n, 1) * 2 * torch.pi

# def train_gan(generator, discriminator, n_epochs=200000, batch_size=128, lr=0.001):
#     g_optimizer = torch.optim.Adam(generator.parameters(), lr=lr)
#     d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=lr)
#     criterion = nn.BCELoss()
    
#     g_losses = []
#     d_losses = []
    
#     for epoch in range(n_epochs):
#         # Train Discriminator
#         real_data, real_labels = generate_data_samples(batch_size)
#         noise = generate_noise(batch_size)
#         fake_data = generator(noise)
#         fake_labels = torch.zeros((batch_size, 1))
        
#         # Real data
#         d_optimizer.zero_grad()
#         real_output = discriminator(real_data)
#         d_real_loss = criterion(real_output, real_labels)
        
#         # Fake data
#         fake_output = discriminator(fake_data.detach())
#         d_fake_loss = criterion(fake_output, fake_labels)
        
#         d_loss = d_real_loss + d_fake_loss
#         d_loss.backward()
#         d_optimizer.step()
        
#         # Train Generator
#         g_optimizer.zero_grad()
#         fake_output = discriminator(fake_data)
#         g_loss = criterion(fake_output, real_labels)
#         g_loss.backward()
#         g_optimizer.step()
        
#         if (epoch + 1) % 500 == 0:
#             print(f'Epoch [{epoch+1}/{n_epochs}], d_loss: {d_loss.item():.4f}, g_loss: {g_loss.item():.4f}')
        
#         g_losses.append(g_loss.item())
#         d_losses.append(d_loss.item())
    
#     return g_losses, d_losses

# # Initialize models
# generator = Generator()
# discriminator = Discriminator()

# # Train the GAN
# g_losses, d_losses = train_gan(generator, discriminator)

# # Plot training losses
# plt.figure(figsize=(10, 5))
# plt.plot(g_losses, label='Generator Loss')
# plt.plot(d_losses, label='Discriminator Loss')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.title('Training Losses')
# plt.legend()
# plt.savefig('gan_losses.png')
# plt.close()

# # Generate and plot results
# with torch.no_grad():
#     # Generate real data
#     real_data, _ = generate_data_samples(1000)
    
#     # Generate fake data
#     noise = generate_noise(1000)
#     fake_data = generator(noise)
    
#     plt.figure(figsize=(10, 5))
#     plt.scatter(real_data[:,0].numpy(), real_data[:,1].numpy(), 
#                c='blue', label='Real Data', alpha=0.5)
#     plt.scatter(fake_data[:,0].numpy(), fake_data[:,1].numpy(), 
#                c='red', label='Generated Data', alpha=0.5)
#     plt.xlabel('x')
#     plt.ylabel('sin(x)')
#     plt.title('Real vs Generated Sine Function')
#     plt.legend()
#     plt.grid(True)
#     plt.savefig('gan_results.png')
#     plt.close()

# # Plot a continuous line for the generated data
# with torch.no_grad():
#     x_test = torch.linspace(0, 2*torch.pi, 1000).view(-1, 1)
#     y_test = generator(x_test)
    
#     plt.figure(figsize=(10, 5))
#     plt.plot(x_test.numpy(), y_test[:,1].numpy(), 'r-', label='Generated Function')
#     plt.plot(x_test.numpy(), torch.sin(x_test).numpy(), 'b--', label='True Sine Function')
#     plt.xlabel('x')
#     plt.ylabel('y')
#     plt.title('Generated Function vs True Sine Function')
#     plt.legend()
#     plt.grid(True)
#     plt.savefig('gan_continuous.png')
#     plt.close()































# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import matplotlib.pyplot as plt

# def sample_data(n_samples=10000, x_vals=np.arange(0, 5, .1), max_offset=100, mul_range=[1, 2]):
#     vectors = []
#     for i in range(n_samples):
#         offset = np.random.random() * max_offset
#         mul = mul_range[0] + np.random.random() * (mul_range[1] - mul_range[0])
#         vectors.append(
#             np.sin(offset + x_vals * mul) / 2 + .5
#         )
#     return torch.FloatTensor(vectors)

# class Generator(nn.Module):
#     def __init__(self, input_dim=10, hidden_dim=128, num_layers=2, out_dim=50):
#         super(Generator, self).__init__()
#         self.hidden_dim = hidden_dim
#         self.num_layers = num_layers
        
#         self.lstm = nn.LSTM(
#             input_size=1,
#             hidden_size=hidden_dim,
#             num_layers=num_layers,
#             batch_first=True
#         )
        
#         self.fc_input = nn.Linear(input_dim, input_dim)
#         self.fc_output = nn.Linear(hidden_dim, 1)
#         self.out_dim = out_dim
        
#     def forward(self, x):
#         batch_size = x.size(0)
        
#         # Transform input
#         x = self.fc_input(x)
#         x = x.unsqueeze(-1)  # Add feature dimension
#         x = x.repeat(1, self.out_dim, 1)  # Repeat for sequence length
        
#         # Initialize hidden state
#         h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
#         c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
        
#         # LSTM forward pass
#         output, _ = self.lstm(x, (h0, c0))
        
#         # Transform output
#         output = self.fc_output(output)
#         output = output.squeeze(-1)  # Remove feature dimension
#         return torch.tanh(output)

# class Discriminator(nn.Module):
#     def __init__(self, input_dim=50, hidden_dim=128, num_layers=2):
#         super(Discriminator, self).__init__()
        
#         self.lstm = nn.LSTM(
#             input_size=1,
#             hidden_size=hidden_dim,
#             num_layers=num_layers,
#             batch_first=True
#         )
        
#         self.fc = nn.Sequential(
#             nn.Linear(hidden_dim, 1)
#         )
        
#     def forward(self, x):
#         x = x.unsqueeze(-1)  # Add feature dimension
        
#         # LSTM forward pass
#         output, _ = self.lstm(x)
        
#         # Use only the last output
#         output = output[:, -1, :]
        
#         # Final transformation
#         output = self.fc(output)
#         return output.squeeze(-1)

# # WGAN training parameters
# CRITIC_ITERATIONS = 5
# WEIGHT_CLIP = 0.01

# def train_wgan(generator, critic, n_epochs=1000, batch_size=64, n_samples=10000, noise_dim=10, lr=1e-4):
#     generator_optimizer = optim.RMSprop(generator.parameters(), lr=lr)
#     critic_optimizer = optim.RMSprop(critic.parameters(), lr=lr)
    
#     g_losses = []
#     c_losses = []
    
#     for epoch in range(n_epochs):
#         # Train Critic
#         for _ in range(CRITIC_ITERATIONS):
#             critic.zero_grad()
            
#             # Real data
#             real_data = sample_data(n_samples=batch_size)
#             real_output = critic(real_data)
            
#             # Fake data
#             noise = torch.randn(batch_size, noise_dim)
#             fake_data = generator(noise)
#             fake_output = critic(fake_data.detach())
            
#             # Compute WGAN critic loss
#             critic_loss = -(torch.mean(real_output) - torch.mean(fake_output))
#             critic_loss.backward()
#             critic_optimizer.step()
            
#             # Clip critic weights
#             for p in critic.parameters():
#                 p.data.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
        
#         # Train Generator
#         generator.zero_grad()
#         noise = torch.randn(batch_size, noise_dim)
#         fake_data = generator(noise)
#         fake_output = critic(fake_data)
        
#         # Compute WGAN generator loss
#         generator_loss = -torch.mean(fake_output)
#         generator_loss.backward()
#         generator_optimizer.step()
        
#         if (epoch + 1) % 50 == 0:
#             print(f"Epoch {epoch+1}/{n_epochs}")
#             print(f"Critic Loss: {critic_loss.item()}")
#             print(f"Generator Loss: {generator_loss.item()}\n")
            
#         g_losses.append(generator_loss.item())
#         c_losses.append(critic_loss.item())
    
#     return g_losses, c_losses

# # Initialize models
# generator = Generator()
# critic = Discriminator()

# # Training
# g_losses, c_losses = train_wgan(generator, critic)

# # Plot losses
# plt.figure(figsize=(10, 6))
# plt.plot(g_losses, label='Generator Loss')
# plt.plot(c_losses, label='Critic Loss')
# plt.title('WGAN Training Loss')
# plt.xlabel('Epochs')
# plt.ylabel('Loss')
# plt.legend()
# plt.grid(True)
# plt.show()

# def visualize_results(generator, n_samples=5, noise_dim=10):
#     # Get original training samples
#     x_vals = np.arange(0, 5, .1)
#     real_samples = sample_data(n_samples=n_samples, x_vals=x_vals)
    
#     # Generate fake samples
#     with torch.no_grad():
#         noise = torch.randn(n_samples, noise_dim)
#         fake_samples = generator(noise)
    
#     plt.figure(figsize=(12, 6))
    
#     # Plot real samples
#     plt.subplot(1, 2, 1)
#     for i in range(n_samples):
#         plt.plot(x_vals, real_samples[i].numpy(), label=f'Real Sample {i+1}')
#     plt.title('Real Training Samples')
#     plt.xlabel('x')
#     plt.ylabel('sin(x)')
#     plt.legend()
#     plt.grid(True)
    
#     # Plot generated samples
#     plt.subplot(1, 2, 2)
#     x_vals_generated = np.linspace(0, 5, 50)
#     for i in range(n_samples):
#         plt.plot(x_vals_generated, fake_samples[i].numpy(), label=f'Generated Sample {i+1}')
#     plt.title('WGAN Generated Samples')
#     plt.xlabel('x')
#     plt.ylabel('sin(x)')
#     plt.legend()
#     plt.grid(True)
    
#     plt.tight_layout()
#     plt.show()
#     plt.savefig("gan.png",dpi=600)

# # Visualize results
# visualize_results(generator)



# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# def sample_data(n_samples=10000, x_vals=np.arange(0, 5, .1), max_offset=100, mul_range=[1, 2]):
#     vectors = []
#     for i in range(n_samples):
#         offset = np.random.random() * max_offset
#         mul = mul_range[0] + np.random.random() * (mul_range[1] - mul_range[0])
#         vectors.append(
#             np.sin(offset + x_vals * mul) / 2 + .5
#         )
#     return torch.FloatTensor(vectors)

# class Generator(nn.Module):
#     def __init__(self, input_dim=10, dense_dim=200, out_dim=50):
#         super(Generator, self).__init__()
#         self.model = nn.Sequential(
#             nn.Linear(input_dim, dense_dim),
#             nn.Tanh(),
#             nn.Linear(dense_dim, out_dim),
#             nn.Tanh()
#         )
        
#     def forward(self, x):
#         return self.model(x)

# class Discriminator(nn.Module):
#     def __init__(self, input_dim=50, n_channels=50, conv_sz=5, drate=0.25):
#         super(Discriminator, self).__init__()
#         self.conv = nn.Sequential(
#             nn.Conv1d(1, n_channels, conv_sz),
#             nn.ReLU(),
#             nn.Dropout(drate)
#         )
        
#         # Calculate the size after convolution
#         conv_out_size = input_dim - conv_sz + 1
        
#         self.fc = nn.Sequential(
#             nn.Linear(n_channels * conv_out_size, n_channels),
#             nn.Linear(n_channels, 2),
#             nn.Sigmoid()
#         )
        
#     def forward(self, x):
#         x = x.unsqueeze(1)  # Add channel dimension
#         x = self.conv(x)
#         x = x.view(x.size(0), -1)  # Flatten
#         return self.fc(x)

# class GAN(nn.Module):
#     def __init__(self, generator, discriminator):
#         super(GAN, self).__init__()
#         self.generator = generator
#         self.discriminator = discriminator
        
#     def forward(self, x):
#         generated = self.generator(x)
#         discriminator_output = self.discriminator(generated)
#         return discriminator_output

# # Initialize models
# generator = Generator()
# discriminator = Discriminator()
# gan = GAN(generator, discriminator)

# # Optimizers
# g_optimizer = optim.SGD(generator.parameters(), lr=1e-3)
# d_optimizer = optim.Adam(discriminator.parameters(), lr=1e-3)
# gan_optimizer = optim.SGD(generator.parameters(), lr=1e-3)

# # Loss function
# criterion = nn.BCELoss()

# def sample_data_and_gen(generator, noise_dim=10, n_samples=10000):
#     real_data = sample_data(n_samples=n_samples)
#     noise = torch.rand(n_samples, noise_dim)
#     fake_data = generator(noise).detach()
#     X = torch.cat((real_data, fake_data))
#     y = torch.zeros(2 * n_samples, 2)
#     y[:n_samples, 1] = 1
#     y[n_samples:, 0] = 1
#     return X, y

# def sample_noise(batch_size=10000, noise_dim=10):
#     X = torch.rand(batch_size, noise_dim)
#     y = torch.zeros(batch_size, 2)
#     y[:, 1] = 1
#     return X, y

# def train(gan, generator, discriminator, epochs=1000, n_samples=10000, noise_dim=10, batch_size=32, v_freq=50):
#     d_losses = []
#     g_losses = []
    
#     for epoch in range(epochs):
#         # Train Discriminator
#         X, y = sample_data_and_gen(generator, n_samples=n_samples, noise_dim=noise_dim)
#         discriminator.train()
#         generator.eval()
        
#         d_optimizer.zero_grad()
#         d_output = discriminator(X)
#         d_loss = criterion(d_output, y)
#         d_loss.backward()
#         d_optimizer.step()
#         d_losses.append(d_loss.item())
        
#         # Train Generator through GAN
#         X, y = sample_noise(n_samples, noise_dim)
#         discriminator.eval()
#         generator.train()
        
#         gan_optimizer.zero_grad()
#         gan_output = gan(X)
#         g_loss = criterion(gan_output, y)
#         g_loss.backward()
#         gan_optimizer.step()
#         g_losses.append(g_loss.item())
        
#         if (epoch + 1) % v_freq == 0:
#             print(f"Epoch #{epoch + 1}: Generative Loss: {g_loss.item()}, Discriminative Loss: {d_loss.item()}")
            
#     return d_losses, g_losses

# # Training
# d_losses, g_losses = train(gan, generator, discriminator)

# # Plot losses
# plt.figure(figsize=(10, 6))
# plt.plot(g_losses, label='Generative Loss')
# plt.plot(d_losses, label='Discriminative Loss')
# plt.title('Training Loss')
# plt.xlabel('Epochs')
# plt.ylabel('Loss')
# plt.yscale('log')
# plt.legend()
# plt.show()
# plt.savefig("gan.png",dpi=600)


# def visualize_results(generator, n_samples=1, noise_dim=10):
#     # Get original training samples
#     x_vals = np.arange(0, 5, .1)
#     real_samples = sample_data(n_samples=n_samples, x_vals=x_vals)
    
#     # Generate fake samples
#     with torch.no_grad():
#         noise = torch.rand(n_samples, noise_dim)
#         fake_samples = generator(noise)
    
#     plt.figure(figsize=(12, 6))
    
#     # Plot real samples
#     plt.subplot(1, 2, 1)
#     for i in range(n_samples):
#         plt.plot(x_vals, real_samples[i].numpy(), label=f'Real Sample {i+1}')
#     plt.title('Real Training Samples')
#     plt.xlabel('x')
#     plt.ylabel('sin(x)')
#     plt.legend()
#     plt.grid(True)
    
#     # Plot generated samples
#     plt.subplot(1, 2, 2)
#     x_vals_generated = np.linspace(0, 5, 50)  # 50 points to match generator output
#     for i in range(n_samples):
#         plt.plot(x_vals_generated, fake_samples[i].numpy(), label=f'Generated Sample {i+1}')
#     plt.title('GAN Generated Samples')
#     plt.xlabel('x')
#     plt.ylabel('sin(x)')
#     plt.legend()
#     plt.grid(True)
    
#     plt.tight_layout()
#     plt.show()
#     plt.savefig("gan.png",dpi=600)
    
    
# # After training, visualize results
# visualize_results(generator)