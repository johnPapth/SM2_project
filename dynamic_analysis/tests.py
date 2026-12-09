import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from .trajectory import foot_trajectory
from .leg_3d import Leg3D


def update_leg(frame, cords, artist):
    current = cords[frame]
    xs, ys, zs = current[:, 0], current[:, 1], current[:, 2]
    artist.set_data_3d(xs,ys,zs)
    return (artist,)

def single_leg_test():
    v = 0.75 #m/s
    l1=0.1
    l2=0.4
    l3=0.4
    z0 = 0.85*(l2+l3) #Standing height
    leg1 = Leg3D(leg="right",l1=l1,l2=l2,l3=l3)
    T = 0.5
    beta = 0.5
    H = 0.1
    N = 200
    max_phi = 2
    phis = np.linspace(0,max_phi,N,endpoint=False)
    targets = np.empty((N, 3))
    thetas = np.empty((N, 3))
    coordinates = np.empty((N, 4 ,3))
    total_time = max_phi*T
    dt = total_time/N
    t = phis * T
    max_error=0

    for i in range(N):
        targets[i] = foot_trajectory(phi=phis[i],v=v,z0=z0,y0=leg1.leg*leg1.l1, T=T, H=H,beta=beta)
        thetas[i] = leg1.inverse_kinematics(targets[i])
        coordinates[i] = leg1.forward_kinematics(thetas[i])
        max_error = max(np.linalg.norm(targets[i] - coordinates[i][3]),max_error)


    tolerance = 10**-10
    assert max_error < tolerance, f"Max error ({max_error}) exceeded limit: ({tolerance})"

    thetas_unwrapped = np.unwrap(thetas,axis=0)
    thetas_dot = np.gradient(thetas_unwrapped , dt, axis=0)
    thetas_dot_dot = np.gradient(thetas_dot, dt, axis=0)
    fig_thetas, (ax1,ax2) = plt.subplots(2,1,figsize=(8,6),sharex=True)
    ax1.plot(t, thetas_dot)
    ax1.set_ylabel("Theta dot (rad/s)")
    ax1.legend(["theta1","theta2","theta3"])
    ax2.plot(t, thetas_dot_dot)
    ax2.set_ylabel("Theta dot dot (rad/s^2)")
    ax2.set_xlabel("Time t (s)")
    ax2.legend(["theta1","theta2","theta3"])



    fig_leg, ax = plt.subplots(subplot_kw={"projection": "3d"}) 
    ax.set_box_aspect([1,1,1])
    (artist,) = ax.plot([], [], [], marker="o")
    ax.set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5), zlim=(-1, 0))
    ax.plot(targets[:,0], targets[:,1], targets[:,2], linestyle="--", alpha=0.5)


    X, Y = np.meshgrid([-0.5, 0.5], [-0.5, 0.5])
    Z = np.full_like(X, -z0, dtype=float)
    ax.plot_surface(X, Y, Z, alpha=0.2, color="black")


    anim = FuncAnimation(fig_leg, update_leg, frames=N, fargs=(coordinates, artist), interval=17, blit=False)
    plt.show()
    return