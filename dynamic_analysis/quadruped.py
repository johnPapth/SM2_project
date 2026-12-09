import numpy as np

from .leg_3d import Leg3D


class Quadruped:
    #width of frame W
    #Legth of frame L
    def __init__(self,W=0.60,L=1.0,l1:float=0.1,l2:float=0.4,l3:float=0.4,knee_signs=(1,1,1,1),M_core=35,mu_s=0.6,leg_m1:float=0.4,leg_m2:float=0.4,leg_m3:float=0.4):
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
            Leg3D(leg='left',l1=l1,l2=l2,l3=l3,m1=leg_m1,m2=leg_m2,m3=leg_m3), #FL
            Leg3D(leg='right',l1=l1,l2=l2,l3=l3,m1=leg_m1,m2=leg_m2,m3=leg_m3), #FR
            Leg3D(leg='left',l1=l1,l2=l2,l3=l3,m1=leg_m1,m2=leg_m2,m3=leg_m3), #RL
            Leg3D(leg='right',l1=l1,l2=l2,l3=l3,m1=leg_m1,m2=leg_m2,m3=leg_m3), #RR
        )
        self.legs_mass = sum((leg.m1 + leg.m2 + leg.m3) for leg in self.legs)
        self.M_core = M_core 
        self.mu_s = mu_s #ground max static friction

    def forward_kinematics(self,thetas):
        if thetas.shape != (4, 3): raise ValueError("Wrong thetas shape")
        return np.array([self.legs[i].forward_kinematics(thetas[i])+self.hip_offsets[i] for i in range(4)]) 

    def inverse_kinematics(self,targets):
        if targets.shape != (4,3): raise ValueError("Wrong targets shape")
        local_targets = targets - self.hip_offsets
        return np.array([self.legs[i].inverse_kinematics(local_targets[i],self.knee_signs[i]) for i in range(4)]) 

    def inverse_dynamics(self,contacts,thetas,thetas_dot,thetas_dot_dot,gravity):
        if contacts.shape != (4,): 
            raise ValueError("Wrong contacts shape")
        
        forward_pass = [self.legs[i].forward_pass(thetas[i], thetas_dot[i], thetas_dot_dot[i]) for i in range(4)]
        grounded_legs = contacts.sum()

        if grounded_legs != 0:
            links_inertia = sum(self.legs[i].m1*forward_pass[i].aG1 + self.legs[i].m2*forward_pass[i].aG2 + self.legs[i].m3*forward_pass[i].aG3 for i in range(4))
            F_grf_x = links_inertia[0] - (self.M_core+self.legs_mass)*gravity[0]
            F_grf_y = links_inertia[1] - (self.M_core+self.legs_mass)*gravity[1]
            F_grf_z = links_inertia[2] - (self.M_core+self.legs_mass)*gravity[2]
            n_front = contacts[0].astype(int) + contacts[1].astype(int)
            n_rear = contacts[2].astype(int) + contacts[3].astype(int)
            if n_front > 0 and n_rear > 0:
                link_moments_to_frame = np.zeros((3,))
                for i in range(4):
                    l1_center = self.hip_offsets[i]+forward_pass[i].rG1
                    l2_center = self.hip_offsets[i]+forward_pass[i].rJ1 + forward_pass[i].rG2
                    l3_center = self.hip_offsets[i]+forward_pass[i].rJ1 + forward_pass[i].rJ2 + forward_pass[i].rG3
                    link_moments_to_frame += np.cross(l1_center, self.legs[i].m1 * gravity) + np.cross(l2_center, self.legs[i].m2 * gravity) + np.cross(l3_center, self.legs[i].m3 * gravity)

                r_FL = contacts[0] * (self.hip_offsets[0]+forward_pass[0].rJ1 + forward_pass[0].rJ2 + forward_pass[0].rJ3)
                r_FR = contacts[1] * (self.hip_offsets[1]+forward_pass[1].rJ1 + forward_pass[1].rJ2 + forward_pass[1].rJ3)
                r_F = (r_FL + r_FR) / n_front

                r_RL = contacts[2] * (self.hip_offsets[2]+forward_pass[2].rJ1 + forward_pass[2].rJ2 + forward_pass[2].rJ3)
                r_RR = contacts[3] * (self.hip_offsets[3]+forward_pass[3].rJ1 + forward_pass[3].rJ2 + forward_pass[3].rJ3)
                r_R = (r_RL + r_RR) / n_rear
                
                if F_grf_z<=0:
                    raise ValueError("Negative F_grf_z")
                
                x = F_grf_x/F_grf_z
                a = (r_F[2]*x - r_F[0])
                b = (r_R[2]*x - r_R[0])

                if a==b:
                    raise ValueError("Division by 0. (a - b = 0)")
                
                F_RZ = (a*F_grf_z + link_moments_to_frame[1])/(a - b)
                F_FZ = F_grf_z - F_RZ
                F_FX = F_FZ * x
                F_RX = F_RZ * x
                
                F_grf_FL = contacts[0]*np.array([F_FX/n_front, 0,F_FZ/n_front],)
                F_grf_FR = contacts[1]*np.array([F_FX/n_front, 0,F_FZ/n_front],)
            
                F_grf_RL = contacts[2]*np.array([F_RX/n_rear, 0,F_RZ/n_rear],)
                F_grf_RR = contacts[3]*np.array([F_RX/n_rear, 0,F_RZ/n_rear],)
                
                F_grf = np.array([F_grf_FL,F_grf_FR,F_grf_RL,F_grf_RR])

            else:
                F_grf = contacts[:, None] * np.array([F_grf_x, F_grf_y, F_grf_z] ) / grounded_legs
            


            
        else:
            F_grf = np.zeros((4,3,))

        
        fs_max = self.mu_s * F_grf[:, 2]
        if np.any(F_grf[:,2] < 0):
            raise ValueError("Negative F_grf")
        fs = np.sqrt(F_grf[:, 0]**2 + F_grf[:, 1]**2)
        if np.any(fs > fs_max):
            print("Friction limit exceeded. The robot would slip.")

        
        taus = np.empty((4, 3))
        forces = np.empty((4,3,3))
        moments = np.empty((4,3,3))
        for i in range(4):
            taus[i],forces[i],moments[i] = self.legs[i].inverse_dynamics(F_grf=F_grf[i],forward_pass=forward_pass[i],gravity=gravity)

        return (taus, forces, moments)
