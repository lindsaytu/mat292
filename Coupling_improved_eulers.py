import numpy as np
import matplotlib.pyplot as plt

# Parameters from the original equation
a = 0.7
b = 0.75
tau = 12.5
R = 1
I_ext = 0.265
k = 2  # coupling strength of the new equation (based on research you can also change this variable; where k < 0.5, which would mean that the coupled are practically synchronized)

T = 200
dt = 0.01
N = int(T/dt)
t = np.linspace(0, T, N)

# Initialize arrays
v1 = np.zeros(N)
w1 = np.zeros(N)
v2 = np.zeros(N)
w2 = np.zeros(N)

# Initial values (Both initial values were selected based on research, but you can change to see some changes on the graphs as long as -2< v1 or v2 < 2 and )
v1[0] = -1.0
w1[0] = -0.4
v2[0] = 1.2
w2[0] = 0

# Functions
def f(v, w, v_other):
    return v - v**3/3 - w + R*I_ext + k*(v_other - v)

def g(v, w):
    return (v + a - b*w) / tau

# Improved Euler
for i in range(N-1):

    # Euler step
    v1_p = v1[i] + f(v1[i], w1[i], v2[i]) * dt
    w1_p = w1[i] + g(v1[i], w1[i]) * dt

    v2_p = v2[i] + f(v2[i], w2[i], v1[i]) * dt
    w2_p = w2[i] + g(v2[i], w2[i]) * dt

    # Improved Euler step
    v1[i+1] = v1[i] + 0.5*(f(v1[i], w1[i], v2[i]) + f(v1_p, w1_p, v2_p)) * dt
    w1[i+1] = w1[i] + 0.5*(g(v1[i], w1[i]) + g(v1_p, w1_p)) * dt

    v2[i+1] = v2[i] + 0.5*(f(v2[i], w2[i], v1[i]) + f(v2_p, w2_p, v1_p)) * dt
    w2[i+1] = w2[i] + 0.5*(g(v2[i], w2[i]) + g(v2_p, w2_p)) * dt


# Plot results
plt.figure(figsize=(10,6))
plt.subplot(2,1,1)
plt.plot(t, v1, label="v1(t)")
plt.plot(t, v2, '--', label="v2(t)")
plt.xlabel("Time")
plt.ylabel("Activator v (mV)")
plt.title("Coupled FitzHugh-Nagumo using Improved Euler")
plt.legend()
plt.grid()

plt.subplot(2,1,2)
plt.plot(t, w1, label="w1(t)")
plt.plot(t, w2, '--', label="w2(t)")
plt.xlabel("Time")
plt.ylabel("Inhibitor w (mV)") #change this name
plt.legend()
plt.grid()

plt.show()

