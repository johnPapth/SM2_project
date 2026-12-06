import matplotlib.pyplot as plt
import numpy as np
from visualizer import omega_plots, quad_visualizer, taus_omegas_plots, taus_plots
from quadruped import Quadruped
from trajectory import gait_planner

#AXIS CONVENTION: +x forward, +y left, +z up



if __name__ == '__main__':
    v = 0.75 #m/s
    l1=0.1
    l2=0.4
    l3=0.4
    W=0.60
    L=1.0
    z0 = 0.85*(l2+l3) #Standing height
    quad = Quadruped(W=W,L=L,l1=l1,l2=l2,l3=l3,knee_signs=(1,1,1,1))
    T = 0.5
    beta = 0.5
    H = 0.1
    N = 200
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
    for i in range(N):
        taus[i], forces[i], moments[i] = quad.inverse_dynamics(contacts=contacts[i], thetas=thetas[i], thetas_dot=thetas_dot[i], thetas_dot_dot=thetas_dot_dot[i])

    foot_errors = np.linalg.norm(targets - cordinates[:, :, 3, :], axis=-1)  # shape (N, 4)
    max_error = np.max(foot_errors)

    tolerance = 10**-10
    assert max_error < tolerance, f"Max error ({max_error}) exceeded limit: ({tolerance})"

   
    taus_plots(taus=taus,t=t)
    taus_omegas_plots(taus=taus,omegas=thetas_dot)
    omega_plots(omegas=thetas_dot,t=t)
    anim = quad_visualizer(cordinates=cordinates,targets=targets,W=W,dt=dt,L=L,z0=z0)
    plt.show()


    
