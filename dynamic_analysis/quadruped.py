import numpy as np

from leg_3d import Leg3D


class Quadruped:
    #width of frame W
    #Legth of frame L
    def __init__(self,W=0.60,L=1.0,l1:float=0.1,l2:float=0.4,l3:float=0.4,knee_signs=(1,1,1,1),M_core=35,mu_s=0.6):
        if W<=0 or L <= 0:
            raise ValueError("Legth/Width cannot be negative or zero.")
        if len(knee_signs)!=4 or any(x not in (1, -1) for x in knee_signs):
            raise ValueError("Invalid knee_signs configuration.")
        self.W = W
        self.L = L
        self.knee_signs = knee_signs 
        self.l1 = l1
        self.hip_offsets = np.array([
            [L/2,W/2,0], #FL
            [L/2,-W/2,0], #FR
            [-L/2,W/2,0], #RL
            [-L/2,-W/2,0], #RR
        ])
        self.legs = (
            Leg3D(leg='left',l1=l1,l2=l2,l3=l3), #FL
            Leg3D(leg='right',l1=l1,l2=l2,l3=l3), #FR
            Leg3D(leg='left',l1=l1,l2=l2,l3=l3), #RL
            Leg3D(leg='right',l1=l1,l2=l2,l3=l3), #RR
        )
        self.M_core = M_core 
        self.mu_s = mu_s #ground max static friction

    def forward_kinematics(self,thetas):
        if thetas.shape != (4, 3): raise ValueError("Wrong thetas shape")
        return np.array([self.legs[i].forward_kinematics(thetas[i])+self.hip_offsets[i] for i in range(4)]) 

    def inverse_kinematics(self,targets):
        if targets.shape != (4,3): raise ValueError("Wrong targets shape")
        local_targets = targets - self.hip_offsets
        return np.array([self.legs[i].inverse_kinematics(local_targets[i],self.knee_signs[i]) for i in range(4)]) 

    def inverse_dynamics(self,contacts,thetas,thetas_dot,thetas_dot_dot,gravity=np.array([0,0,-9.81])):
        if contacts.shape != (4,): raise ValueError("Wrong contacts shape")
        forward_pass = [self.legs[i].forward_pass(thetas[i], thetas_dot[i], thetas_dot_dot[i]) for i in range(4)]
        
        grounded_legs = contacts.sum()
        if grounded_legs != 0:
            links_inertia = legs_mass = 0
            for i in range(4):
                links_inertia += self.legs[i].m1*forward_pass[i][5] + self.legs[i].m2*forward_pass[i][13] + self.legs[i].m3*forward_pass[i][21]
                legs_mass += self.legs[i].m1+self.legs[i].m2+self.legs[i].m3
            F_grf_x = links_inertia[0] - (self.M_core+legs_mass)*gravity[0]
            F_grf_y = links_inertia[1] - (self.M_core+legs_mass)*gravity[1]
            F_grf_z = links_inertia[2] - (self.M_core+legs_mass)*gravity[2]
            F_grf = contacts[:, None] * np.array([F_grf_x, F_grf_y, F_grf_z] ) / grounded_legs
        else:
            F_grf = np.zeros((4,3,))

        
        fs_max = self.mu_s * F_grf[:, 2]
        fs = np.sqrt(F_grf[:, 0]**2 + F_grf[:, 1]**2)
        if np.any(fs > fs_max):
            print("Friction limit exceeded. The robot would slip.")

        
        taus = np.empty((4, 3))
        forces = np.empty((4,3,3))
        moments = np.empty((4,3,3))
        for i in range(4):
            taus[i],forces[i],moments[i] = self.legs[i].inverse_dynamics(F_grf=F_grf[i],forward_pass=forward_pass[i],gravity=gravity)

        return (taus, forces, moments)
