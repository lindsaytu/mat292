import numpy as np
import matplotlib.pyplot as plt

# Parameters
a = 0.7
b = 0.75
tau = 12.5
R = 1
I_ext = 0.265

noise = 0.02      # noise intensity, you can choose to change this variable to see changes, choose values between 0.005 and 0.03.
T = 1000
dt = 0.01
N = int(T/dt)

# Time array
t = np.linspace(0, T, N)

# Initializing the arrays
v = np.zeros(N)
w = np.zeros(N)

#Initial values
v[0] = -1
w[0] = -0.4

# Brownian increments
dB = np.sqrt(dt) * np.random.randn(N)


# Euler-Maruyama method
for i in range(N-1):
    dv = v[i] - v[i]**3/3 - w[i] + R*I_ext
    dw = (v[i] + a - b*w[i]) / tau

    v[i+1] = v[i] + dv * dt
    w[i+1] = w[i] + dw * dt + noise * dB[i]

# Plotting
plt.figure(figsize=(10,5))
plt.subplot(2,1,1)
plt.plot(t, v)
plt.xlabel("Time (s)")
plt.ylabel("Activator v (mV)")
plt.grid()

plt.subplot(2,1,2)
plt.plot(t, w)
plt.xlabel("Time (s)")
plt.ylabel("Inhibitor w (mV)")
plt.grid()
plt.show()
