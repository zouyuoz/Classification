import torch
import torch.nn as nn
import torch.optim as optim
from data import get_dataloaders
from model import SimpleCNN, ResNet18

def train():
    # 1. 準備數據與模型
    trainloader, valloader, _, _ = get_dataloaders(batch_size=16)
    net = ResNet18(num_classes=10)

    # 檢查是否有 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device)
    print(f"Training on: {device}")

    # Load pre-trained weights if available
    # net.load_state_dict(torch.load('./cifar_net.pth'))

    # 2. 定義 Loss Function 和 Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    # 3. 訓練迴圈
    epochs = 100
    best_valid_loss = 9999.0
    
    for epoch in range(epochs):
        # 累積數值初始化
        cum_train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        cum_valid_loss = 0.0
        valid_correct = 0
        valid_total = 0

        # --- Training Phase ---
        net.train()
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            cum_train_loss += loss.item()
            
            # 計算 Training Accuracy
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # --- Validation Phase ---
        net.eval()
        with torch.no_grad():
            for inputs, labels in valloader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = net(inputs)
                loss = criterion(outputs, labels)
                cum_valid_loss += loss.item()
                
                # 計算 Validation Accuracy
                _, predicted = torch.max(outputs.data, 1)
                valid_total += labels.size(0)
                valid_correct += (predicted == labels).sum().item()

        # 計算平均值
        avg_train_loss = cum_train_loss / len(trainloader)
        avg_train_acc = 100 * train_correct / train_total
        avg_valid_loss = cum_valid_loss / len(valloader)
        avg_valid_acc = 100 * valid_correct / valid_total

        print(f'[{epoch + 1:03}] '
              f'Loss: {avg_train_loss:.4f} | Acc: {avg_train_acc:.2f}% | '
              f'Val_Loss: {avg_valid_loss:.4f} | Val_Acc: {avg_valid_acc:.2f}%', end='')

        # Save Best Model
        weighted_metric = (avg_valid_loss + (2.73 * (1 - avg_valid_acc))) / 2
        if weighted_metric < best_valid_loss:
            best_valid_loss = weighted_metric
            torch.save(net.state_dict(), './cifar_net.pth')
            print(f" *")
        else: print()

    print('Finished Training')

if __name__ == '__main__':
    train()