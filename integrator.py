def rk4_step(f, t, y, dt, *args, **kwargs):
    k1 = f(t, y, *args, **kwargs)
    k2 = f(t + dt/2, y + dt*k1/2, *args, **kwargs)
    k3 = f(t + dt/2, y + dt*k2/2, *args, **kwargs)
    k4 = f(t + dt, y + dt*k3, *args, **kwargs)
    return y + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0