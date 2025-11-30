import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters
a = 0.7
b = 0.75
tau = 12.5
R = 1
I_ext = 0.265
k = 2   # coupling strength, you can change the values to see how they impact the coupling, values above 0.5 just show really strong coupling.

#Function with the coupled terms added to it
def Coupled(t, X):
    v1, w1, v2, w2 = X

    dv1 = v1 - v1**3/3 - w1 + R*I_ext + k * (v2 - v1)
    dw1 = (v1 + a - b*w1) / tau

    dv2 = v2 - v2**3/3 - w2 + R*I_ext + k * (v1 - v2)
    dw2 = (v2 + a - b*w2) / tau

    return [dv1, dw1, dv2, dw2]

# Initial conditions
v1_0 = -1
w1_0 = -0.4
v2_0 = 1.2
w2_0 = 0

X0 = [v1_0, w1_0, v2_0, w2_0]

# Time span
time_interval = (0, 200)
time_eval = np.linspace(*time_interval, 5000)

# Solving the system of equations with the built in the subpackage scipy.integrate
sol = solve_ivp(Coupled, time_interval, X0, t_eval=time_eval, method='RK45')


# Plotting v1 and v2  as a function of time in one plot and w1 and w2 as a function of time in another
plt.figure(figsize=(10,5))
plt.subplot(2,1,1)
plt.plot(sol.t, sol.y[0], label='v1(t)')
plt.plot(sol.t, sol.y[2], label='v2(t)', linestyle='--')
plt.xlabel('Time (t)')
plt.ylabel('v (mV)')
plt.title('Coupled FitzHugh-Nagumo Neurons')
plt.grid()
plt.legend()

plt.subplot(2,1,2)
plt.plot(sol.t, sol.y[1], label='w1(t)')
plt.plot(sol.t, sol.y[3], label='w2(t)', linestyle='--')
plt.xlabel('Time (t)')
plt.ylabel('w (mV)')
plt.grid()
plt.legend()

plt.show()

