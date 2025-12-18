import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import time
import matplotlib.pyplot as plt

# ✅ 사용자 정의 Mish
class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

# ✅ 데이터셋 로드
transform = transforms.ToTensor()
trainset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

# ✅ 공통 모델 구조 (활성화 함수만 다르게 주입)
class SimpleMLP(nn.Module):
    def __init__(self, activation_fn):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(784, 256)
        self.act = activation_fn
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x

# ✅ 비교할 활성화 함수 목록
activation_list = {
    "ReLU": nn.ReLU(),
    "LeakyReLU": nn.LeakyReLU(),
    "Swish": nn.SiLU(),
    "GELU": nn.GELU(),
    "Mish": Mish(),
    "SELU": nn.SELU()
}

# ✅ 결과 저장용 딕셔너리
results = {}

# ✅ 학습 및 평가 함수
def train_and_evaluate(act_name, act_fn, device="cuda"):
    model = SimpleMLP(act_fn).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epoch_list = []
    acc_list = []
    start_time = time.time()

    for epoch in range(1, 11):  # epoch 1~10
        model.train()
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 🔹 평가
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        epoch_list.append(epoch)
        acc_list.append(acc)

    elapsed_time = time.time() - start_time
    results[act_name] = {"acc": acc_list, "time": elapsed_time}
    print(f"{act_name:10s} | Final Acc: {acc_list[-1]*100:.2f}% | Time: {elapsed_time:.2f}s")

# ✅ 모든 활성화 함수에 대해 실행
device = "cuda" if torch.cuda.is_available() else "cpu"
for name, fn in activation_list.items():
    train_and_evaluate(name, fn, device=device)

# ✅ 시각화: 정확도 & 학습 시간
plt.figure(figsize=(12, 5))

# 🔹 정확도 그래프
plt.subplot(1, 2, 1)
for k in results:
    plt.plot(range(1, 11), [a*100 for a in results[k]['acc']], label=k)
plt.title("Test Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.legend()

# 🔹 학습 시간 바 그래프
plt.subplot(1, 2, 2)
names = list(results.keys())
times = [results[k]['time'] for k in names]
plt.bar(names, times, color='skyblue')
plt.title("Training Time (10 Epochs)")
plt.ylabel("Time (s)")
plt.grid(axis='y')

plt.tight_layout()
plt.show()
