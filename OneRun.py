from torch.nn.modules.pooling import MaxPool2d
import torch
from PIL import Image
from pathlib import Path
import torch.utils.data
import torchvision
from torchvision.transforms import v2
import os
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import math

#-------------============== * DATA * ==============-------------#

transforms= v2.Compose([v2.ToImage(), #Converts PIL, tensors and ndarrays into TV Images
                        v2.Resize([160,280]), #resizes to a standard for CNN
                        v2.RandomHorizontalFlip(p=0.5),
                        v2.RandomRotation(degrees=15),
                        v2.ColorJitter(brightness=0.2, contrast=0.2),
                        v2.RandomErasing(p=0.2),
                        v2.ToDtype(torch.float32, scale=True), #converts the image to torch.float32 tensor
                        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]) #normalizes with mean of 0th arg and std of 1st arg

class Custom(torch.utils.data.Dataset):
  def __init__(self, image_dir, transform):
    self.stem_dir = image_dir[:str(image_dir).rfind("/")]
    self.image_dir = Path(image_dir)
    self.transform=transform
    self.images = [
        os.path.join(image_dir, iname) for iname in os.listdir(image_dir) if iname[0] != "."
    ] 
  def __len__(self):
    return len(self.images) #len
  def __getlabel__(self,id):
    pathToLabel = self.images[id]
    pathToLabel = pathToLabel[pathToLabel.rfind("/")+1:-4]
    pathToLabel = os.path.join(self.stem_dir,"labels", pathToLabel+".txt")
    try:
      with open(pathToLabel) as fileInput:
        label = fileInput.readline().strip()
      if label == "0":
        return 0
      else:
        return 1
    except FileNotFoundError:
      print("File not found: " + str(self.images[id]))
      return 0
  def __getitem__(self, id):
    if self.images[id][self.images[id].rfind("."):] != ".png":
      print("not png " + self.images[id])
      return self.transform(image), 0
    else:
      try:
        image = Image.open(self.images[id]).convert('RGB') #edit when outside colab because colab adds .ipynb folder
        img = self.transform(image)
        label = int(self.__getlabel__(id))
        return img, torch.tensor(label, dtype=torch.float32)
      except Exception as e: # Debug step for when images without corresponding labels would appear
        print("Unable to load; corrupt file; {e}")



file_input = input("Validation Image Path (example: /content/validation/images): ")
validation = Custom(file_input, transform=transforms)
file_input = input("Training Image Path (example: /content/training59/images): ")
customset = Custom(file_input, transform=transforms)
dataloader = DataLoader(customset, batch_size=32, shuffle=True, num_workers=0)
valloader = DataLoader(validation, batch_size=32, shuffle=True, num_workers=0)
print(customset.__len__())

'''counterZero = 0
counterOne = 0

for batchi, batchl in valloader:
  for i in batchl:
    if i == 0:
      counterZero+=1
    else:
      counterOne += 1

print(f"zeros: {counterZero}\nones: {counterOne}\nratio: {counterZero/counterOne}")''' #Used to count labels in validation set

#-------------============== * MODEL * ==============-------------#


#we already have the data tensors with dimensions of (n, c, h, w)
class model(nn.Module):
  def __init__(self, in_channels):
    super().__init__()
    self.feature_extraction = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.LeakyReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2), #80x140

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.LeakyReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2), #40x70

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(),
        nn.MaxPool2d(2, 2),#20x35
    )
    self.head = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(128*20*35, 128), #128 from conv layer and 20x35 from size
        nn.LeakyReLU(),
        nn.Linear(128, 1), #to one out
    )
  def forward(self, x):
    x = self.feature_extraction(x)
    x = self.head(x)
    return x

def focalLoss(x, y):
  if x.ndim==1:
    x.unsqueeze(1)
  if y.ndim==1:
    y.unsqueeze(1)
    x=x.view(-1)
    y=y.view(-1)
    #-a*(1-Pt)^g*log(Pt)
    alpha = 0.6*y+(0.4)*(1-y)
    gamma = 2
    probabilities = torch.sigmoid(x)
    p_t = probabilities * y + (1-probabilities) * (1-y)
    bce_l = torch.nn.functional.binary_cross_entropy_with_logits(x, y, reduction='none')
    modulating = (1-p_t)**gamma
    return (alpha*modulating*bce_l).mean()

bee = model(3)
bee.to(device='cuda')
loadBool = True if input("Load? (y/n) ") == 'y' else False
if loadBool:
  bee.load_state_dict(torch.load(input("Load File (example: /content/bee_weights.pt): "), weights_only=True, map_location=torch.device('mps')))
optimizer = torch.optim.Adam(bee.parameters(), lr=1e-4, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)


epochs = int(input("Epochs? Input zero epochs if you'd like to just test the weights "))
print("#----------============== * Initiating * ==============----------#\n")
#loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.22, device='mps')) #2.4 defined in the cited dataset but count returned 2.22
lowestLoss = 1
def val():
  global lowestLoss
  bee.eval()
  aggregateLoss=0
  counter = 0
  correct = 0
  total = 0
  foundCorrectly = 0
  positiveResult = 0
  for batch_images, batch_labels in valloader:
    with torch.inference_mode():
      batch_images = batch_images.to(device='cuda')
      batch_labels = batch_labels.to(device='cuda')
      move = bee.forward(batch_images)
      loss = focalLoss(move, batch_labels)
      aggregateLoss += loss
      counter+=1
      j=0
      preds = (torch.sigmoid(move).squeeze(dim=1) >= 0.45).float()
      correct += (preds == batch_labels).sum().item()
      for i in batch_labels:
        if preds[j] == 1:
          positiveResult += 1
          if i == 1:
            foundCorrectly += 1
        j+=1
      total += batch_labels.size(0)
  averageLoss = aggregateLoss/counter
  scheduler.step(averageLoss)
  if averageLoss<lowestLoss:
      print("## Saving Run ##")
      torch.save(bee.state_dict(), "bee_lowest.pt")
      lowestLoss = averageLoss
  print(f"Total Positive: {positiveResult}\nTotal Infected (VAL): {451}\nTotal Found Correct: {foundCorrectly}\nRatio: {foundCorrectly/(451)}")
  print(f"Validation Loss: {averageLoss.item()}\n")
  print(f"Validation Accuracy: {correct / total * 100:.2f}%")

for epoch in range(epochs):
  for batch_images, batch_labels in dataloader:
    batch_images = batch_images.to(device='cuda')
    batch_labels = batch_labels.to(device='cuda')
    optimizer.zero_grad()
    move = bee.forward(batch_images)
    loss = focalLoss(move, batch_labels)
    loss.backward()
    optimizer.step()
  print(f"\nTraining Loss: {loss.item()}")
  val()
  print(f"\n#----------============== * Epoch {str(epoch+1)} complete * ==============----------#\n")

val() #Input zero epochs if you'd like to just test the weights

save = input("Save Results? ")
if save.lower() == "y":
  torch.save(bee.state_dict(), "bee_weights.pt")
