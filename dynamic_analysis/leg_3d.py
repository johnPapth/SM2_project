import numpy as np
from .geometry_tools import rot_matrix_x, rot_matrix_y
from typing import NamedTuple

class Forward_pass(NamedTuple): 
    rot1: np.ndarray
    u1: np.ndarray
    omega1: np.ndarray
    alpha1: np.ndarray
    aJ1: np.ndarray
    aG1: np.ndarray
    rJ1: np.ndarray
    rG1: np.ndarray
    rot12: np.ndarray
    u2: np.ndarray
    omega2: np.ndarray
    alpha2: np.ndarray
    aJ2: np.ndarray
    aG2: np.ndarray
    rJ2: np.ndarray
    rG2: np.ndarray
    rot123: np.ndarray
    u3: np.ndarray
    omega3: np.ndarray
    alpha3: np.ndarray
    aJ3: np.ndarray
    aG3: np.ndarray
    rJ3: np.ndarray
    rG3: np.ndarray

class Leg3D:
    def __init__(self,leg:str,l1:float=0.1,l2:float=0.4,l3:float=0.4,m1:float=0.4,m2:float=0.4,m3:float=0.4,r1:float=0.03,r2:float=0.03,r3:float=0.03):
        if leg == "left":
            self.leg = 1
        elif leg == "right":
            self.leg = -1
        else:
            raise ValueError("Invalid leg. Expected 'left' or 'right'.")
        if l1 < 0 or l2<=0 or l3<=0:
            raise ValueError("Leg link lengths cannot be negative.")
        if m1 < 0 or m2<0 or m3<0:
            raise ValueError("Leg link masses cannot be negative.")
        if r1 < 0 or r2<0 or r3<0:
            raise ValueError("Leg link radiuses cannot be negative.")
        
        self.l1 = l1  #Hip abduction offset
        self.l2 = l2  #Thigh length
        self.l3 = l3  #Shank length
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        
        self.r1_local = np.array([0,self.leg*self.l1,0])
        self.r2_local = np.array([self.l2,0,0])
        self.r3_local= np.array([self.l3,0,0])

        I_1_xx = I_1_zz = self.m1 * (3*self.r1**2 + self.l1**2) / 12
        I_1_yy = self.m1 * self.r1**2 /2 
        I_2_yy = I_2_zz = self.m2 * (3*self.r2**2 + self.l2**2) / 12
        I_2_xx = self.m2 * self.r2**2 /2 
        I_3_yy = I_3_zz = self.m3 * (3*self.r3**2 + self.l3**2) / 12
        I_3_xx = self.m3 * self.r3**2 /2 

        self.I_G1_local = np.array([[I_1_xx,0,0],[0,I_1_yy,0],[0,0,I_1_zz]])
        self.I_G2_local = np.array([[I_2_xx,0,0],[0,I_2_yy,0],[0,0,I_2_zz]])
        self.I_G3_local = np.array([[I_3_xx,0,0],[0,I_3_yy,0],[0,0,I_3_zz]])

    def forward_kinematics(self,thetas):
        theta1 = thetas[0]
        theta2 = thetas[1]
        theta3 = thetas[2]
        rot1 = rot_matrix_x(theta1)
        rot2 = rot_matrix_y(theta2)
        rot3 = rot_matrix_y(theta3)
        rot12 = rot1 @ rot2
        r1_local_leg = rot1 @ self.r1_local
        r2_local_leg  = r1_local_leg + rot12 @ self.r2_local
        r3_local_leg = r2_local_leg + (rot12 @ rot3) @ self.r3_local
        return np.array([[0,0,0],r1_local_leg,r2_local_leg,r3_local_leg])

    def inverse_kinematics(self,target,knee_sign:int = 1): 
        if knee_sign not in (-1,1):
            raise ValueError("Invalid knee_sign (valid: 1,-1)")
        x = target[0]
        y = target[1]
        z = target[2]
        eps = 1e-9
        subroot = y**2 + z**2 - self.l1**2
        if subroot < -eps:
            raise ValueError("Out of reach foot coordinates")
        clamped_subroot = np.maximum(subroot, 0.0)
        theta1 = np.arctan2(z,y) + np.arctan2(np.sqrt(clamped_subroot),self.leg*self.l1)
        z_rotated = - y * np.sin(theta1) + z * np.cos(theta1)
        r_sq = x**2 + z_rotated**2
        if r_sq < eps:
            raise ValueError("r_sq is too small, infinite solutions because of joint alignment")
        C = (self.l3**2 - self.l2**2 - r_sq) / (2* self.l2)
    
        subroot = r_sq - C**2
        if subroot< -eps:
            raise ValueError("Out of reach foot coordinates, or too close")
        clamped_subroot = np.maximum(subroot, 0.0)
        theta2 = np.arctan2(x,z_rotated) + np.arctan2(C, knee_sign*np.sqrt(clamped_subroot)) 
        theta3 = np.arctan2(-z_rotated - self.l2 * np.sin(theta2), x - self.l2 * np.cos(theta2)) - theta2
        thetas = np.array([theta1,theta2,theta3])
        thetas_normalized = (thetas + np.pi) % (2 * np.pi) - np.pi
        return thetas_normalized

    def forward_pass(self,thetas, thetas_dot, thetas_dot_dot):
        theta1 = thetas[0]
        theta2 = thetas[1]
        theta3 = thetas[2]
        theta1_dot = thetas_dot[0]
        theta2_dot = thetas_dot[1]
        theta3_dot = thetas_dot[2]
        theta1_dot_dot = thetas_dot_dot[0]
        theta2_dot_dot = thetas_dot_dot[1]
        theta3_dot_dot = thetas_dot_dot[2]


        rot1 = rot_matrix_x(theta1)
        rot2 = rot_matrix_y(theta2)
        rot3 = rot_matrix_y(theta3)
        rot12 = rot1 @ rot2
        rot123 = rot12 @ rot3 
        u1_loc = np.array([1,0,0])
        u2_loc = np.array([0,1,0])
        u3_loc = np.array([0,1,0])
        u1 = u1_loc
        u2 = rot1 @ u2_loc
        u3 = rot12 @ u3_loc

        omega1 = u1 * theta1_dot
        omega2 = omega1 + u2 * theta2_dot
        omega3 = omega2 + u3 * theta3_dot

        alpha1 = u1 * theta1_dot_dot
        alpha2 = alpha1 + np.cross(omega1,u2) * theta2_dot + u2 * theta2_dot_dot
        alpha3 = alpha2 + np.cross(omega2,u3) * theta3_dot + u3 * theta3_dot_dot

        r1_local_leg = rot1 @ self.r1_local
        r2_local_leg  = r1_local_leg + rot12 @ self.r2_local
        r3_local_leg = r2_local_leg + (rot12 @ rot3) @ self.r3_local

        rJ1 = r1_local_leg
        rG1 = r1_local_leg/2
        rJ2 = r2_local_leg-r1_local_leg
        rG2 = (r2_local_leg-r1_local_leg)/2
        rJ3 = r3_local_leg-r2_local_leg
        rG3 = (r3_local_leg-r2_local_leg)/2

        aJ1 = np.cross(alpha1,rJ1) + np.cross(omega1 , ( np.cross(omega1,rJ1)))

        aG1 = np.cross(alpha1,rG1) + np.cross(omega1 , ( np.cross(omega1,rG1)))

        aJ2 = aJ1 + np.cross(alpha2,rJ2) + np.cross(omega2 , np.cross(omega2 ,rJ2))

        aG2 = aJ1 + np.cross(alpha2,rG2) + np.cross(omega2 , np.cross(omega2 ,rG2))

        aJ3 = aJ2 + np.cross(alpha3,rJ3) + np.cross(omega3 , np.cross(omega3 ,rJ3))

        aG3 = aJ2 + np.cross(alpha3,rG3) + np.cross(omega3 , np.cross(omega3 ,rG3))
        
        return Forward_pass(
            rot1=rot1,
            u1=u1,
            omega1=omega1,
            alpha1=alpha1,
            aJ1=aJ1,
            aG1=aG1,
            rJ1=rJ1,
            rG1=rG1,
            rot12=rot12,
            u2=u2,
            omega2=omega2,
            alpha2=alpha2,
            aJ2=aJ2,
            aG2=aG2,
            rJ2=rJ2,
            rG2=rG2,
            rot123=rot123,
            u3=u3,
            omega3=omega3,
            alpha3=alpha3,
            aJ3=aJ3,
            aG3=aG3,
            rJ3=rJ3,
            rG3=rG3,
        )


    def inverse_dynamics(self,F_grf,forward_pass,gravity):
        if gravity is None: 
                gravity = np.array([0,0,-9.81])
                
        rot1,u1,omega1,alpha1,aJ1,aG1,rJ1,rG1,rot2,u2,omega2,alpha2,aJ2,aG2,rJ2,rG2,rot3,u3,omega3,alpha3,aJ3,aG3,rJ3,rG3 = forward_pass
        I_G1 = rot1 @ self.I_G1_local @ rot1.T
        I_G2 = rot2 @ self.I_G2_local @ rot2.T
        I_G3 = rot3 @ self.I_G3_local @ rot3.T
        g = gravity

        F_23 = self.m3*aG3 - self.m3*g - F_grf
        M_23 = I_G3 @ alpha3 + np.cross(omega3, I_G3 @ omega3) - np.cross(rJ3 - rG3,F_grf) -  np.cross(-rG3,F_23)
        F_32 = - F_23
        M_32 = - M_23

        F_12 = self.m2 * aG2 - self.m2*g - F_32
        M_12 = I_G2 @ alpha2 + np.cross(omega2, I_G2 @ omega2) - np.cross(rJ2 - rG2,F_32) -  np.cross(-rG2,F_12) - M_32
        F_21 = -F_12
        M_21 = -M_12

        F_b1 = self.m1 * aG1 - self.m1*g - F_21
        M_b1 = I_G1 @ alpha1 + np.cross(omega1, I_G1 @ omega1) - np.cross(rJ1 - rG1,F_21) -  np.cross(- rG1,F_b1) - M_21
       
        T1 = u1 @ M_b1
        T2 = u2 @ M_12
        T3 = u3 @ M_23

        taus = np.array([T1,T2,T3])
        forces = np.array([F_b1,F_12,F_23])
        moments = np.array([M_b1,M_12,M_23])
        return (taus,forces,moments)