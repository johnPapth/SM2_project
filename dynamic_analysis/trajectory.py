import numpy as np

_BEZIER_M = np.array([
            [  1,   0,   0,   0,   0,   0,  0],
            [ -6,   6,   0,   0,   0,   0,  0],
            [ 15, -30,  15,   0,   0,   0,  0],
            [-20,  60, -60,  20,   0,   0,  0],
            [ 15, -60,  90, -60,  15,   0,  0],
            [ -6,  30, -60,  60, -30,   6,  0],
            [  1,  -6,  15, -20,  15,  -6,  1]
        ], dtype=float)

_GAIT_PHASES = {"trot": (0.0, 0.5, 0.5, 0.0)}

#phi = t/T mod 1
def foot_trajectory(phi = 0,v = 0.75, T = 0.6, beta = 0.5, H = 0.1, z0 = 0.68, y0 = 0.1):
    if not np.isfinite(phi):
        raise ValueError("Phi is not a number")
    phi = phi % 1
    if phi == 1: 
        phi = 0
    if beta <= 0 or beta >=1:
        raise ValueError(f"Beta is out of bounds beta:{beta}")
    if T <= 0:
        raise ValueError(f"T is out of bounds T:{T}")
    
    
    L = v*beta*T #step length
    if phi>=beta:
        contact = False
        s_swing = (phi-beta)/(1-beta)
        T_swing = (1-beta)*T
        #Control Points
        P0 = np.array([0,0])
        P1 = np.array([-v*T_swing/6,0])
        P2 = np.array([-v*T_swing/3,0])
        P3 = np.array([L/2,16*H/5])
        P4 = np.array([L+v*T_swing/3,0])
        P5 = np.array([L+v*T_swing/6,0])
        P6 = np.array([L,0])
        P_i = np.array([P0,P1,P2,P3,P4,P5,P6])
        S = np.array([s_swing**k for k in range(7)])
        local_cords = S @ _BEZIER_M @ P_i
    else:
        contact = True
        s_stance = phi / beta
        local_cords = np.array([-s_stance*L + L,0])
    normalized_cords = np.array([local_cords[0],0,local_cords[1]]) + np.array([-L/2,y0,-z0])
    return (normalized_cords,contact)


def gait_planner(hip_offsets,gait = 'trot',phi=0,v = 0.75, T = 0.6, beta = 0.5, H = 0.1, z0 = 0.68, y0 = 0.1):
    if gait not in _GAIT_PHASES:
        raise NotImplementedError("Only trot is available for now.")
    if hip_offsets.shape != (4,3):
        raise ValueError("Incorrect hip_offsets shape.")
    phases = _GAIT_PHASES[gait]
    y0_signs = (1,-1,1,-1)
    targets = np.empty((4,3))
    contacts = np.empty(4,dtype=bool)
    for i in range(4):
        targets[i],contacts[i] = foot_trajectory(phi=phi+phases[i],v=v,z0=z0,y0=y0_signs[i]*y0, T=T, H=H,beta=beta)
    return (targets+hip_offsets,contacts,np.zeros(3))

def elevate(hip_offsets,phi,T,z0,h0=0.2, y0 = 0.1):
    if T <= 0:
        raise ValueError(f"T is out of bounds T:{T}")
    if hip_offsets.shape != (4,3):
        raise ValueError("Incorrect hip_offsets shape.")
    if not np.isfinite(phi):
        raise ValueError("Phi is not a number")
    if phi <0 or phi > 1: 
        raise ValueError("Phi must be between 0 and 1.")

    y0_signs = (1,-1,1,-1)
    targets = np.empty((4,3))
    contacts = np.ones(4,dtype=bool)
    P_i = np.array([h0,h0,h0,(h0+z0)/2,z0,z0,z0])
    S = np.array([phi**k for k in range(7)])
    S_dot_dot = np.array([0,0,2,6*phi,12*phi**2,20*phi**3,30*phi**4])
    local_cords = S @ _BEZIER_M @ P_i
    acceleration = (S_dot_dot @ _BEZIER_M @ P_i) / T**2
    for i in range(4):
        targets[i] =  np.array([0,y0_signs[i]*y0,-local_cords]) +hip_offsets[i]
    return  (targets,contacts,np.array([0,0,acceleration]))


def stair_single_leg_climber(hip_offsets,phi,z0,h0=0.4, y0 = 0.1): #h0 is the height from the frame to the staircase
    if hip_offsets.shape != (4,3):
        raise ValueError("Incorrect hip_offsets shape.")
    if not np.isfinite(phi):
        raise ValueError("Phi is not a number")
    if phi <0 or phi > 1: 
        raise ValueError("Phi must be between 0 and 1.")
    x_end = h0/2
    y0_signs = (1,-1,1,-1)
    targets = np.empty((4,3))
    contacts = np.array([1,0,1,1],dtype=bool)
    P0 = np.array([0,z0])
    P1 = np.array([0,z0])
    P2 = np.array([0,z0])
    P3 = np.array([-x_end/2,0.2*h0])
    P4 = np.array([x_end,h0])
    P5 = np.array([x_end,h0])
    P6 = np.array([x_end,h0])
    P_i = np.array([P0,P1,P2,P3,P4,P5,P6])
    S = np.array([phi**k for k in range(7)])
    critical_leg_local_cords = S @ _BEZIER_M @ P_i

    z_leg_cords_local = np.array([-h0,-critical_leg_local_cords[1],-z0,-z0])
    x_leg_cords_local = np.array([x_end,critical_leg_local_cords[0],0,0])
    for i in range(4):
        targets[i] =  np.array([x_leg_cords_local[i],y0_signs[i]*y0,z_leg_cords_local[i]]) + hip_offsets[i]
        
    return  (targets,contacts,np.zeros(3))