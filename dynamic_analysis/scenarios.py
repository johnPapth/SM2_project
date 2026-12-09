import matplotlib.pyplot as plt
import numpy as np
from .geometry_tools import rot_matrix_y
from .visualizer import omega_plots, quad_visualizer, taus_omegas_plots, taus_plots
from .quadruped import Quadruped
from .trajectory import elevate, gait_planner, stair_single_leg_climber
from typing import NamedTuple


class Simulation_results(NamedTuple):
    # (N,4,3) -> (time_step,leg,scalar value per joint) (taus,thetas_dot)
    # (N,4,3) -> (time_step,leg,3d foot coords) (targets)
    # (N,4,4,3) -> (time_step,leg,joints+foot,3d cords)
    # (N,4,3,3) -> (time_step,leg,joint,3d value per joint)
    taus: np.ndarray #[Nm] shape (N,4,3) 
    forces: np.ndarray #[N] shape (N,4,3,3) (body frame)
    moments: np.ndarray #[Nm] shape (N,4,3,3) (body frame)
    thetas_dot: np.ndarray #[rad/s]  shape (N,4,3) 
    t: np.ndarray #[s]  shape (N) 
    coordinates: np.ndarray #[m] shape (N,4,4,3) 
    targets: np.ndarray #[m] shape (N,4,3) 
    W: float #[m]
    L: float #[m]
    z0: float #[m]
    dt: float #[s]

#AXIS CONVENTION: +x forward, +y left, +z up

def _run_scenario(targets_contacts,gravity = None, l1=0.1, l2=0.4, l3=0.4, W=0.60, L=1.0, T=1, N=200):
    if gravity is None: 
        gravity = np.array([0,0,-9.81])
    z0 = 0.85*(l2+l3) #Standing height
    quad = Quadruped(W=W,L=L,l1=l1,l2=l2,l3=l3,knee_signs=(1,1,1,1))
    max_phi = 1
    phis = np.linspace(0,max_phi,N,endpoint=False)
    targets = np.empty((N,4, 3))
    thetas = np.empty((N,4, 3))
    contacts = np.empty((N,4),dtype=bool)
    acceleration = np.zeros((N,3))
    coordinates = np.empty((N,4, 4 ,3))
    total_time = max_phi*T
    dt = total_time/N
    t = phis * T
    for i in range(N):
        targets[i],contacts[i],acceleration[i] = targets_contacts(i,phis,quad,z0)
        thetas[i] = quad.inverse_kinematics(targets[i])
        coordinates[i] = quad.forward_kinematics(thetas[i])

    thetas_unwrapped = np.unwrap(thetas,axis=0)
    thetas_dot = np.gradient(thetas_unwrapped , dt, axis=0)
    thetas_dot_dot = np.gradient(thetas_dot, dt, axis=0)
    
    taus = np.empty((N, 4, 3))
    forces = np.empty((N,4,3,3))
    moments = np.empty((N,4,3,3))
        
    for i in range(N):
        taus[i], forces[i], moments[i] = quad.inverse_dynamics(contacts=contacts[i], thetas=thetas[i], thetas_dot=thetas_dot[i], thetas_dot_dot=thetas_dot_dot[i],gravity=gravity-acceleration[i])

    foot_errors = np.linalg.norm(targets - coordinates[:, :, 3, :], axis=-1)  # shape (N, 4)
    max_error = np.max(foot_errors)

    tolerance = 10**-10
    assert max_error < tolerance, f"Max error ({max_error}) exceeded limit: ({tolerance})"
    
    return Simulation_results(taus=taus,forces=forces,moments=moments,thetas_dot= thetas_dot,t= t,coordinates= coordinates,targets= targets,W= W,L= L,z0= z0,dt= dt)

#=====SCENARIOS=====
# leg_idx = 0,1,2,3 -> FL,FR,RL,RR
# Joints, 0->hip abduction/adduction, 1->hip flexion/extension, 2-> knee flexion/extension

# The highlighted scenarios return a Simulation_results object including information on all 4 legs of the quadruped as well as basic dimensions
# Worth noting that in trot_walk and elevation loads are distributed evenly amongst the 4 legs, whereas in trot_walk_incline and staircase legs of leg_idx=2,3 and leg_idx=0 receive "Critical loads" respectively.

def trot_walk(v=0.75, l1=0.1, l2=0.4, l3=0.4, W=0.60, L=1.0, T=0.5, beta=0.5, H=0.1, N=200):
    return _run_scenario(
        targets_contacts=lambda i,phis,quad,z0: gait_planner(gait='trot',phi=phis[i],v=v,z0=z0,y0=quad.l1, T=T, H=H,beta=beta,hip_offsets=quad.hip_offsets),
         l1=l1, l2=l2, l3=l3, W=W, L=L, T=T, N=N
    )

def trot_walk_incline(v=0.75, l1=0.1, l2=0.4, l3=0.4, W=0.60, L=1.0, T=0.5, beta=0.5, H=0.1, N=200,slope=15):
    return _run_scenario(
        targets_contacts=lambda i,phis,quad,z0: gait_planner(gait='trot',phi=phis[i],v=v,z0=z0,y0=quad.l1, T=T, H=H,beta=beta,hip_offsets=quad.hip_offsets),
        gravity = rot_matrix_y(np.deg2rad(slope)) @ np.array([0,0,-9.81]),
        l1=l1, l2=l2, l3=l3, W=W, L=L, T=T, N=N
    )
def elevation(l1=0.1, l2=0.4, l3=0.4, W=0.60, L=1.0, T=1, N=200,start_height=0.2):
    return _run_scenario(
        targets_contacts=lambda i,phis,quad,z0: elevate(phi=phis[i],z0=z0,y0=quad.l1, T=T,h0=start_height,hip_offsets=quad.hip_offsets),
        l1=l1, l2=l2, l3=l3, W=W, L=L, T=T, N=N
    )
def staircase(l1=0.1, l2=0.4, l3=0.4, W=0.60, L=1.0, T=1, N=200,step_height=0.2):
    return _run_scenario(
        targets_contacts=lambda i,phis,quad,z0: stair_single_leg_climber(phi=phis[i],z0=z0,y0=quad.l1,h0=z0-step_height,hip_offsets=quad.hip_offsets),
        l1=l1, l2=l2, l3=l3, W=W, L=L, T=T, N=N
    )

if __name__ == '__main__':
    trot_walk_results = trot_walk()
    trot_walk_incline_results = trot_walk_incline()
    elevation_results = elevation()
    staircase_results = staircase()

    taus_plots(taus=trot_walk_results.taus,t=trot_walk_results.t,leg_idx=0)
    taus_omegas_plots(taus=trot_walk_results.taus,omegas=trot_walk_results.thetas_dot,leg_idx=0)
    omega_plots(omegas=trot_walk_results.thetas_dot,t=trot_walk_results.t,leg_idx=0)
    anim = quad_visualizer(coordinates=trot_walk_results.coordinates,targets=trot_walk_results.targets,W=trot_walk_results.W,dt=trot_walk_results.dt,L=trot_walk_results.L,z0=trot_walk_results.z0)
    plt.show()


    
