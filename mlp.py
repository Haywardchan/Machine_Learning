import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim


class Concrete_Img(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.neg_path = os.path.join(root_dir, 'Negative_img')
        self.pos_path = os.path.join(root_dir, 'Positive_img')
        self.neg_images = [os.path.join(self.neg_path, img) for img in os.listdir(self.neg_path)]
        self.pos_images = [os.path.join(self.pos_path, img) for img in os.listdir(self.pos_path)]
        self.all_images = self.neg_images + self.pos_images
        self.labels = [0] * len(self.neg_images) + [1] * len(self.pos_images)
    
    def __len__(self):
        return len(self.all_images)
    
    def __getitem__(self, idx):
        img_path = self.all_images[idx]
        image = Image.open(img_path).convert('L')
        image = np.array(image)
        image = np.reshape(image, (-1, 30, 30))
        image = torch.from_numpy(image).float()

        label = self.labels[idx]
        return image, label
    

root_dir = 'C:/vscode/Emia 4110\ML for Engineering/Concrete_Crack_Images/'
concrete_dataset = Concrete_Img(root_dir)

train_size = int(0.8 * len(concrete_dataset))
val_size = int(0.1 * len(concrete_dataset))
test_size = len(concrete_dataset) - train_size - val_size
torch.manual_seed(0)

train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(concrete_dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_dataset, batch_size = 8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size = 8, shuffle=False)

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(30 * 30, 512)  # Adjust input size based on flattened image size
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 128)
        self.fc4 = nn.Linear(128, 1)  
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.fc4(x)
        return x 

criterion = nn.CrossEntropyLoss()

model = MLP()
optimizer = optim.Adam(model.parameters())


# training
num_epochs = 10
best_acc = 0

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch {epoch+1}/{num_epochs} - Training loss: {running_loss/len(train_loader)}')


    #validation
    model.eval()
    val_running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    print(f'Epoch {epoch+1}/{num_epochs} - Validation loss: {val_running_loss/len(val_loader)}')
    print(f'Epoch {epoch+1}/{num_epochs} - Validation accuracy: {100 * correct / total}%')

    acc = 100 * correct / total
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), 'best_model.pth')
        print(f'Model improved and saved with accuracy: {acc}%')