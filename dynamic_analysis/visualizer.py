import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def update_quad(frame, cords, artists):
    current = cords[frame]
    for artist,cord in zip(artists,current):
        xs, ys, zs = cord[:, 0],cord[:, 1], cord[:, 2]
        artist.set_data_3d(xs,ys,zs)
    return tuple(artists)


def quad_visualizer(targets, coordinates , L , W, z0, dt):
    N = targets.shape[0]
    if not isinstance(targets,np.ndarray) or targets.shape != (N, 4, 3):
        raise ValueError("Incorrect 'targets' input")
    if not isinstance(coordinates,np.ndarray) or coordinates.shape != (N, 4 ,4, 3):
        raise ValueError("Incorrect 'coordinates' input")

    
    delta_t_display=33.3 #30FPS
    k = delta_t_display/(1000*dt)


    fig_quad, ax = plt.subplots(subplot_kw={"projection": "3d"}) 
    ax.set_box_aspect([1,1,1])

    artists = [ax.plot([], [], [], marker="o")[0] for _ in range(4)]
    ax.set(xlim=(-L,L), ylim=(-L,L), zlim=(-L,L))
    for leg_idx in range(4):
        ax.plot(targets[:,leg_idx,0], targets[:,leg_idx,1], targets[:,leg_idx,2], linestyle="--", alpha=0.8)
    

    X_ground, Y_ground = np.meshgrid([-L,L], [W, -W])
    Z_ground = np.full_like(X_ground, -z0, dtype=float)
    ax.plot_surface(X_ground, Y_ground, Z_ground, alpha=0.7, color="white")
    X_quad, Y_quad = np.meshgrid([-L/2,L/2], [W/2, -W/2])
    Z_quad = np.full_like(X_quad, 0, dtype=float)
    ax.plot_surface(X_quad, Y_quad, Z_quad, alpha=1, color="grey")
    
    active_frames = np.arange(0, N, max(1,int(round(k))))
    
    return FuncAnimation(fig_quad, update_quad, frames=active_frames, fargs=(coordinates, artists), interval=delta_t_display, blit=False)


def taus_plots(taus,t,leg_idx=0):
    fig, axes = plt.subplots(3,1,figsize=(8,6),sharex=True,tight_layout=True) 
    axes[2].set_xlabel("Time t (s)")
    rmss = np.sqrt(np.mean(taus[:,leg_idx,:]**2,axis=0))
    max_ids = np.argmax(np.abs(taus[:,leg_idx,:]),axis=0)
    for i in range(3):
        axes[i].plot(t, taus[:,leg_idx,i])
        axes[i].set_ylabel(f"Torque {i+1} (Nm)")
        axes[i].grid(True, alpha=0.3)
        axes[i].axhline(taus[max_ids[i],leg_idx,i], color="r", linestyle="--", linewidth=1, label=f"Max: {taus[max_ids[i],leg_idx,i]:.1f} Nm")
        axes[i].axhline(rmss[i], color="g", linestyle="--", linewidth=1, label=f"RMS: {rmss[i]:.1f} Nm")
        axes[i].legend()
        

    
    fig.suptitle(f"Joint (reducer outputs) Torques Over Time (Leg: {leg_idx})", fontsize=14, fontweight="bold")

def taus_omegas_plots(taus,omegas,leg_idx=0):
    fig, axes = plt.subplots(3,1,figsize=(8,6),tight_layout=True) 
    omegas = omegas*30/np.pi

    for i in range(3):
        axes[i].plot(np.abs(omegas[:,leg_idx,i]),np.abs( taus[:,leg_idx,i]))
        axes[i].set_ylabel(f"Torque {i+1} (Nm)")
        axes[i].set_xlabel(f"Omega {i+1} (RPM)")
        axes[i].grid(True, alpha=0.3)

    
    fig.suptitle(f"Joint taus vs omegas (Leg: {leg_idx})", fontsize=14, fontweight="bold")

def omega_plots(omegas,t,leg_idx=0):
    omegas = omegas*30/np.pi
    fig, axes = plt.subplots(3,1,figsize=(8,6),sharex=True,tight_layout=True) 
    axes[2].set_xlabel("Time t (s)")
    rmss = np.sqrt(np.mean(omegas[:,leg_idx,:]**2,axis=0))
    max_ids = np.argmax(np.abs(omegas[:,leg_idx,:]),axis=0)
    for i in range(3):
        axes[i].plot(t, omegas[:,leg_idx,i])
        axes[i].set_ylabel(f"Omega {i+1} (RPM)")
        axes[i].grid(True, alpha=0.3)
        axes[i].axhline(omegas[max_ids[i],leg_idx,i], color="r", linestyle="--", linewidth=1, label=f"Max: {omegas[max_ids[i],leg_idx,i]:.1f} RPM")
        axes[i].axhline(rmss[i], color="g", linestyle="--", linewidth=1, label=f"RMS: {rmss[i]:.1f} RPM")
        axes[i].legend()
        

    
    fig.suptitle(f"Joint omegas Over Time (Leg: {leg_idx})", fontsize=14, fontweight="bold")