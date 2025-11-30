import numpy as np
import matplotlib.pyplot as plt

# Parameters
a = 0.7
b = 0.75
tau = 12.5
R = 1
I_ext = 0.265

k = 0.35       # coupling strength where k < 0.5, which would mean that the coupled are practically synchronized)
noise = 0.02     # noise intensity, you can choose to change this variable to see changes, choose values between 0.005 and 0.03.
T = 1000
dt = 0.01
N = int(T/dt)

# Time array
t = np.linspace(0, T, N)

# Initializing array
v1 = np.zeros(N)
w1 = np.zeros(N)
v2 = np.zeros(N)
w2 = np.zeros(N)

# Initial conditions
v1[0] = -1
w1[0] = -0.4
v2[0] = 1.2
w2[0] = -0.625

# Brownian increments, they are not related to one another
dB1 = np.sqrt(dt) * np.random.randn(N)
dB2 = np.sqrt(dt) * np.random.randn(N)

# Euler-Maruyama method
for i in range(N-1):

#Neuron 1
    dv1 = v1[i] - v1[i]**3/3 - w1[i] + R*I_ext + k*(v2[i] - v1[i])
    dw1 = (v1[i] + a - b*w1[i]) / tau

    v1[i+1] = v1[i] + dv1 * dt
    w1[i+1] = w1[i] + dw1 * dt + noise * dB1[i]

#Neuron 2
    dv2 = v2[i] - v2[i]**3/3 - w2[i] + R*I_ext + k*(v1[i] - v2[i])
    dw2 = (v2[i] + a - b*w2[i]) / tau

    v2[i+1] = v2[i] + dv2 * dt
    w2[i+1] = w2[i] + dw2 * dt + noise * dB2[i]


# Plotting
plt.figure(figsize=(10,5))
plt.subplot(2,1,1)
plt.plot(t, v1, label="v1(t)")
plt.plot(t, v2, label="v2(t)", alpha=0.8)
plt.xlabel("Time (s)")
plt.ylabel("Activator v (mV)")
plt.legend()
plt.grid()

plt.subplot(2,1,2)
plt.plot(t, w1, label="w1(t)")
plt.plot(t, w2, label="w2(t)", alpha=0.8)
plt.xlabel("Time (s)")
plt.ylabel("Inhibitor w (mV)")

plt.legend()
plt.grid()
plt.show()
