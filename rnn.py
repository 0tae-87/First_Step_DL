import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

# ✅ device 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ✅ 데이터 전처리
transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (0.5,))
])

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# ✅ RNN 모델 정의
class RNNClassifier(nn.Module):
    def __init__(self, input_size=28, hidden_size=128, num_layers=1, num_classes=10):
        super(RNNClassifier, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: [batch, 1, 28, 28] → remove channel
        x = x.squeeze(1)  # → [batch, 28, 28]
        out, _ = self.rnn(x)  # out: [batch, 28, hidden_size]
        out = out[:, -1, :]   # 마지막 timestep 출력만 사용 (many-to-one)
        out = self.fc(out)    # → [batch, 10]
        return out

# ✅ 모델 초기화
model = RNNClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# ✅ 학습 루프
num_epochs = 1
for epoch in range(num_epochs):
    start_time = time.time()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        output = model(images)
        loss = loss_fn(output, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(output, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    end_time = time.time()
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    epoch_time = end_time - start_time

    print(f"[RNN] Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%, Time = {epoch_time:.2f}s")
