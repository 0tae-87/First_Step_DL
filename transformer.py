import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import math, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 데이터 전처리
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# Positional Encoding (sin/cos 방식)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=28):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)  # shape: [1, max_len, d_model]

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].to(x.device)
        return x

# Transformer 기반 모델
class TransformerClassifier(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=2, num_classes=10):
        super().__init__()
        self.embedding = nn.Linear(28, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = x.squeeze(1)  # [B, 28, 28]
        x = self.embedding(x)  # [B, 28, d_model]
        x = self.pos_encoder(x)  # positional encoding 추가
        x = x.permute(1, 0, 2)  # [SeqLen, Batch, Dim] ← Transformer 입력 형태
        out = self.transformer_encoder(x)  # [28, B, D]
        out = out.mean(dim=0)  # 전체 시퀀스 평균 → [B, D]
        return self.fc(out)

# 모델, 옵티마이저, 손실 함수
model = TransformerClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# 학습
num_epochs = 1
for epoch in range(num_epochs):
    start = time.time()
    total_loss, correct, total = 0, 0, 0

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

    avg_loss = total_loss / len(train_loader)
    acc = 100 * correct / total
    t = time.time() - start
    print(f"[Transformer] Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {acc:.2f}%, Time = {t:.2f}s")
