import matplotlib.pyplot as plt
import numpy as np
from geometry_tools import rot_matrix_y
from visualizer import omega_plots, quad_visualizer, taus_omegas_plots, taus_plots
from quadruped import Quadruped
from trajectory import gait_planner

#AXIS CONVENTION: +x forward, +y left, +z up

def dynamics_info(v=0.75, l1=0.1, l2=0.4, l3=0.4, W=0.60, L=1.0, z0=None, T=0.5, beta=0.5, H=0.1, N=200,mode='straight line walk'):
    z0 = 0.85*(l2+l3) #Standing height
    quad = Quadruped(W=W,L=L,l1=l1,l2=l2,l3=l3,knee_signs=(1,1,1,1))
    max_phi = 1
    phis = np.linspace(0,max_phi,N,endpoint=False)
    targets = np.empty((N,4, 3))
    thetas = np.empty((N,4, 3))
    contacts = np.empty((N,4),dtype=bool)
    cordinates = np.empty((N,4, 4 ,3))
    total_time = max_phi*T
    dt = total_time/N
    t = phis * T
    for i in range(N):
        targets[i],contacts[i] = gait_planner(gait='trot',phi=phis[i],v=v,z0=z0,y0=quad.l1, T=T, H=H,beta=beta,hip_offsets=quad.hip_offsets)
        thetas[i] = quad.inverse_kinematics(targets[i])
        cordinates[i] = quad.forward_kinematics(thetas[i])

    thetas_unwrapped = np.unwrap(thetas,axis=0)
    thetas_dot = np.gradient(thetas_unwrapped , dt, axis=0)
    thetas_dot_dot = np.gradient(thetas_dot, dt, axis=0)
    
    taus = np.empty((N, 4, 3))
    forces = np.empty((N,4,3,3))
    moments = np.empty((N,4,3,3))
    if mode == 'straight line walk':
        gravity = np.array([0,0,-9.81])
    elif mode == 'walk on slope':
        gravity = rot_matrix_y(np.deg2rad(15)) @ np.array([0,0,-9.81])
        
    for i in range(N):
        taus[i], forces[i], moments[i] = quad.inverse_dynamics(contacts=contacts[i], thetas=thetas[i], thetas_dot=thetas_dot[i], thetas_dot_dot=thetas_dot_dot[i],gravity=gravity)

    foot_errors = np.linalg.norm(targets - cordinates[:, :, 3, :], axis=-1)  # shape (N, 4)
    max_error = np.max(foot_errors)

    tolerance = 10**-10
    assert max_error < tolerance, f"Max error ({max_error}) exceeded limit: ({tolerance})"

    return (taus,forces,moments, thetas_dot, t, cordinates, targets, W, L, z0, dt)

if __name__ == '__main__':
    taus, forces, moments, thetas_dot, t, cordinates, targets, W, L, z0, dt = dynamics_info()
   
    taus_plots(taus=taus,t=t)
    taus_omegas_plots(taus=taus,omegas=thetas_dot)
    omega_plots(omegas=thetas_dot,t=t)
    anim = quad_visualizer(cordinates=cordinates,targets=targets,W=W,dt=dt,L=L,z0=z0)
    plt.show()


    
