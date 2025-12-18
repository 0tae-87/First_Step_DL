import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Beale function & gradient
def beale(xy):
    x, y = xy
    return (1.5 - x + x*y)**2 + (2.25 - x + x*y**2)**2 + (2.625 - x + x*y**3)**2

def beale_grad(xy):
    x, y = xy
    dx = (2*(1.5 - x + x*y)*(-1 + y)
        + 2*(2.25 - x + x*y**2)*(-1 + y**2)
        + 2*(2.625 - x + x*y**3)*(-1 + y**3))
    dy = (2*(1.5 - x + x*y)*(x)
        + 2*(2.25 - x + x*y**2)*(2*x*y)
        + 2*(2.625 - x + x*y**3)*(3*x*y**2))
    return np.array([dx, dy])

# Optimizer base class
class OptimizerBase:
    def __init__(self, name): self.name = name
    def reset(self, x0): self.x = np.array(x0, dtype=np.float64); self.history = [self.x.copy()]; self.losses = [beale(x0)]
    def step(self, grad): pass

# Optimizers
class SGD(OptimizerBase):
    def __init__(self, lr=0.001): super().__init__("SGD"); self.lr = lr
    def step(self, grad): self.x -= self.lr * grad; self.history.append(self.x.copy()); self.losses.append(beale(self.x))

class Momentum(OptimizerBase):
    def __init__(self, lr=0.001, momentum=0.9):
        super().__init__("Momentum"); self.lr = lr; self.momentum = momentum; self.v = np.zeros(2)
    def step(self, grad):
        self.v = self.momentum * self.v - self.lr * grad
        self.x += self.v
        self.history.append(self.x.copy())
        self.losses.append(beale(self.x))

class RMSProp(OptimizerBase):
    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        super().__init__("RMSProp"); self.lr = lr; self.beta = beta; self.eps = eps; self.s = np.zeros(2)
    def step(self, grad):
        self.s = self.beta * self.s + (1 - self.beta) * grad**2
        self.x -= self.lr * grad / (np.sqrt(self.s) + self.eps)
        self.history.append(self.x.copy())
        self.losses.append(beale(self.x))

class Adam(OptimizerBase):
    def __init__(self, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__("Adam")
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m, self.v = np.zeros(2), np.zeros(2); self.t = 0
    def step(self, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad ** 2)
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        self.x -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        self.history.append(self.x.copy())
        self.losses.append(beale(self.x))

class Adagrad(OptimizerBase):
    def __init__(self, lr=0.05, eps=1e-8): super().__init__("Adagrad"); self.lr, self.eps = lr, eps; self.g2 = np.zeros(2)
    def step(self, grad):
        self.g2 += grad ** 2
        self.x -= self.lr * grad / (np.sqrt(self.g2) + self.eps)
        self.history.append(self.x.copy())
        self.losses.append(beale(self.x))

# 초기 설정
optimizers = [SGD(), Momentum(), RMSProp(), Adam(), Adagrad()]
init = [1.4, 1.8]  # ✅ 고정된 시작점
steps = 1000

for opt in optimizers:
    opt.reset(init)
    for _ in range(steps):
        grad = beale_grad(opt.x)
        opt.step(grad)

# Plot layout 설정
fig, (ax_main, ax_loss) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [2, 1]})

# 등고선 플롯
x = np.linspace(-4.5, 4.5, 400)
y = np.linspace(-4.5, 4.5, 400)
X, Y = np.meshgrid(x, y)
Z = beale([X, Y])

cp = ax_main.contour(X, Y, Z, levels=np.logspace(-0.5, 4, 35), cmap='viridis')
ax_main.plot(3, 0.5, 'r*', markersize=15, label='Global Minimum')

lines = [ax_main.plot([], [], label=opt.name)[0] for opt in optimizers]
points = [ax_main.plot([], [], 'o')[0] for _ in optimizers]

# step 수 표시 (figure 텍스트로 따로)
step_display = fig.text(0.5, 0.05, '', ha='center', fontsize=12)

# loss plot 초기화
loss_lines = [ax_loss.plot([], [], label=opt.name)[0] for opt in optimizers]
ax_loss.set_xlim(0, steps)
ax_loss.set_ylim(0, max(max(opt.losses) for opt in optimizers)*1.1)
ax_loss.set_title("Loss Curve")
ax_loss.set_xlabel("Step")
ax_loss.set_ylabel("Loss")
ax_loss.legend()
ax_main.set_xlim(-2.5, 4.5)
ax_main.set_ylim(-0.5, 3.0)
ax_main.set_title("Optimizer Paths on Beale Function")
ax_main.set_xlabel("x")
ax_main.set_ylabel("y")
ax_main.legend()

# 프레임별 업데이트
def update(frame):
    step_display.set_text(f"Step {frame+1}/{steps}")
    for i, opt in enumerate(optimizers):
        history = np.array(opt.history)
        losses = opt.losses
        if frame < len(history):
            lines[i].set_data(history[:frame+1, 0], history[:frame+1, 1])
            points[i].set_data([history[frame, 0]], [history[frame, 1]])
            points[i].set_color(lines[i].get_color())  # ✅ 경로와 색 일치
            loss_lines[i].set_data(range(frame+1), losses[:frame+1])
    return lines + points + loss_lines + [step_display]

# 애니메이션 실행
ani = FuncAnimation(
    fig, update, frames=steps,
    interval=100, blit=False,
    repeat=True, repeat_delay=5000  # ✅ 5초 대기 후 반복
)

plt.tight_layout()
plt.show()
