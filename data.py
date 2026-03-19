import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import warnings

warnings.filterwarnings("ignore")

mean = [0.4914, 0.4822, 0.4465]
std  = [0.2470, 0.2435, 0.2616]

def get_dataloaders(batch_size=32, val_split=0.1):
    # 1. 定義兩套不同的 Transforms
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # 2. 建立兩個 Dataset 物件 (指向相同路徑，但 transform 不同)
    full_train_ds = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    full_val_ds   = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_test)

    # 3. 手動切分索引
    dataset_size = len(full_train_ds)
    indices = torch.randperm(dataset_size).tolist() # 隨機打亂索引
    
    split = int(dataset_size * val_split)
    train_indices = indices[split:]
    val_indices   = indices[:split]

    # 4. 使用 Subset 封裝
    trainset = Subset(full_train_ds, train_indices) # 訓練集使用有 Augmentation 的 Dataset 分支
    valset   = Subset(full_val_ds, val_indices) # 驗證集使用乾淨的 Dataset 分支

    # 測試集
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    # 5. 封裝 DataLoader
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8)
    valloader   = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=2)
    testloader  = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    classes = ('plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    return trainloader, valloader, testloader, classes