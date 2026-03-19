import torch
from data import get_dataloaders
from model import SimpleCNN, ResNet18

def evaluate():
    # 1. 準備數據
    _, _, testloader, classes = get_dataloaders(batch_size=4)
    
    # 2. 加載模型架構與權重
    net = ResNet18(num_classes=10)
    net.load_state_dict(torch.load('./cifar_net.pth'))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device)
    net.eval() # 切換到評估模式

    correct = 0
    total = 0
    
    # 3. 推論 (不計算 Gradient)
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            
            outputs = net(images)
            # 取得分數最高的類別 index
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'Accuracy of the network on the 10000 test images: {accuracy:.2f} %')

if __name__ == '__main__':
    evaluate()