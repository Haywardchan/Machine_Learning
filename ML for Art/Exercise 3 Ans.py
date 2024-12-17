import torchvision
import torch
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset, DataLoader
import numpy
import torch.nn as nn
from torch.optim import Adam
import matplotlib.pyplot as plt

mnist_transform = transforms.Compose([transforms.ToTensor(),])

dataset_path = '~/dataset'

train_dataset = MNIST(dataset_path, transform=mnist_transform, train=True, download=True)

test_dataset = MNIST(dataset_path, transform=mnist_transform, train=False, download=True)

batch_size = 64
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Encoder, self).__init__()
        self.linear1 = nn.Linear(input_dim+10, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_out = nn.Linear(hidden_dim, latent_dim)
        self.var_out = nn.Linear(hidden_dim, latent_dim)
        self.ReLU = nn.ReLU()
        self.training = True
    
    def forward(self, x, labels):
        labels = torch.nn.functional.one_hot(labels, num_classes=10).float()
        x = torch.cat((x, labels), dim=1)
        x = self.ReLU(self.linear1(x))
        x = self.ReLU(self.linear2(x))
        mean = self.mean_out(x)
        log_var = self.var_out(x)
        return mean, log_var
    
class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.linear1 = nn.Linear(latent_dim+10, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)
        self.ReLU = nn.ReLU()

    def forward(self, x, labels):
        labels = torch.nn.functional.one_hot(labels, num_classes=10).float()
        x = torch.cat((x, labels), dim=1)
        x = self.ReLU(self.linear1(x))
        x = self.ReLU(self.linear2(x))
        x = torch.sigmoid(self.out(x))
        return x

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        hidden_dim = 256
        self.linear1 = nn.Linear(input_dim+10, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.ReLU = nn.ReLU()

    def forward(self, x, labels):
        labels = torch.nn.functional.one_hot(labels, num_classes=10).float()
        x = torch.cat((x, labels), dim=1)
        x = self.ReLU(self.linear1(x))
        x = self.ReLU(self.linear2(x))
        x = torch.sigmoid(self.out(x))
        return x
    
class Model(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Model, self).__init__()
        hidden_dim = 512
        self.Encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.Decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def reparameterization(self, mean, var):
        epsilon = torch.randn_like(var)
        z = mean + var*epsilon
        return z
    
    def forward(self, x, labels):
        mean, log_var = self.Encoder(x, labels)
        z =self.reparameterization(mean, torch.exp(0.5*log_var))
        x_hat = self.Decoder(z, labels)
        return x_hat, mean, log_var
    
    def decode(self, z, labels):
        x_hat = self.Decoder(z, labels)
        return x_hat

class VAE_Loss(nn.Module):
    def __init__(self):
        super(VAE_Loss, self).__init__()

    def forward(self, x, x_hat, mean, log_var):
        reproduction_loss = nn.functional.binary_cross_entropy(x_hat, x, reduction='sum')
        KLD = -0.5*torch.sum(1+log_var-mean.pow(2)-log_var.exp())
        return reproduction_loss + KLD
    
input_dim = 784
latent_dim = 200

loss_func_g = VAE_Loss()
loss_func_d = nn.BCELoss()

model_g = Model(input_dim=input_dim,latent_dim=latent_dim)
model_d = Discriminator(input_dim=input_dim)

optimizer_g = Adam(model_g.parameters())
optimizer_d = Adam(model_d.parameters())


model_g.train()
model_d.train()

n_epoch = 10



for epoch in range(n_epoch):
    overall_loss_g = 0
    overall_loss_d = 0

    for (x, label) in train_loader:
        x = torch.reshape(x,(-1,input_dim))
        x_hat, mean, log_var = model_g(x,label)

        loss_g = loss_func_g(x, x_hat, mean, log_var)
        optimizer_g.zero_grad()
        loss_g.backward()
        optimizer_g.step()

        pred_real = model_d(x,label)
        pred_fake = model_d(x_hat.detach(),label)

        labels_real = torch.ones(x.size(0),1)
        labels_fake = torch.zeros(x.size(0),1)

        loss_d = (loss_func_d(pred_real,labels_real)+loss_func_d(pred_fake,labels_fake))/2
        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()




        overall_loss_g += loss_g.item()
        overall_loss_d += loss_d.item()

    overall_loss_g = overall_loss_g/len(train_loader)
    overall_loss_d = overall_loss_d/len(train_loader)

    print("Epoch", epoch + 1, ",Average Loss G: ", overall_loss_g, ",Average Loss D: ", overall_loss_d)







batch_size = 8
with torch.no_grad():
    noise = torch.randn(batch_size, latent_dim)
    label  = torch.zeros(batch_size).long()+9
    generated_images = model_g.decode(noise, label)



def show_image(x, idx):
    x = x.view(batch_size, 28, 28)
    fig = plt.figure()
    plt.imshow(x[idx].cpu().numpy())
    plt.show()

show_image(generated_images, 3)