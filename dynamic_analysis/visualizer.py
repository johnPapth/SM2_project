import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def update_quad(frame, cords, artists):
    current = cords[frame]
    for artist,cord in zip(artists,current):
        xs, ys, zs = cord[:, 0],cord[:, 1], cord[:, 2]
        artist.set_data_3d(xs,ys,zs)
    return tuple(artists)


def quad_visualizer(targets, cordinates , L , W, z0, dt):
    N = targets.shape[0]
    if not isinstance(targets,np.ndarray) or targets.shape != (N, 4, 3):
        raise ValueError("Incorrect 'targets' input")
    if not isinstance(cordinates,np.ndarray) or cordinates.shape != (N, 4 ,4, 3):
        raise ValueError("Incorrect 'cordinates' input")

    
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
    
    return FuncAnimation(fig_quad, update_quad, frames=active_frames, fargs=(cordinates, artists), interval=delta_t_display, blit=False)


def torques():
    fig, axes = plt.subplots(1,4) 
    axes[0].plot()
    return
