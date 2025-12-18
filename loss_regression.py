import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(6, 5))

# Error range
e = np.linspace(-5, 5, 400)
delta = 2

# Loss functions
mse = e**2
mae = np.abs(e)
huber = np.where(np.abs(e) < delta,
                 0.5 * e**2,
                 delta * (np.abs(e) - 0.5 * delta))

# Plot
ax.plot(e, mse, label='MSE', color='blue')
ax.plot(e, mae, label='MAE', color='orange')
ax.plot(e, huber, label=f'Huber (delta={delta})', color='green')

# Vertical lines to show transition points
ax.axvline(x=-delta, color='gray', linestyle='--', label='Transition Point')
ax.axvline(x=delta, color='gray', linestyle='--')

ax.set_title('Huber Loss vs MSE & MAE')
ax.set_xlabel('Error (y - y_pred)')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()
