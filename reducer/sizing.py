import math
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import NamedTuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from dynamic_analysis.scenarios import (
        Simulation_results,
        trot_walk,
        trot_walk_incline,
        elevation,
        staircase,
    )
except ImportError:
    from scenarios import (
        Simulation_results,
        trot_walk,
        trot_walk_incline,
        elevation,
        staircase,
    )


# ==============================================================================
# 1. ΔΟΜΕΣ ΔΕΔΟΜΕΝΩΝ (DATA STRUCTURES)
# ==============================================================================

class MotorSpec(NamedTuple):
    name: str
    T_nom: float        # [Nm] Συνεχής ονομαστική ροπή κινητήρα
    T_peak: float       # [Nm] Μέγιστη ροπή αιχμής κινητήρα
    n_max: float        # [RPM] Μέγιστες επιτρεπόμενες στροφές κινητήρα
    J_m: float          # [kg*m^2] Ροπή αδράνειας δρομέα
    D_outer: float      # [mm] Εξωτερική διάμετρος στάτη
    L_motor: float      # [mm] Αξονικό μήκος κινητήρα
    d_shaft_m: float    # [mm] Διάμετρος άξονα/προσαρμογέα κινητήρα


class JointLoadSummary(NamedTuple):
    joint_idx: int
    joint_name: str
    T_out_peak: float
    T_out_rms_thermal: float
    T_out_eq_fatigue: float
    n_out_max: float
    n_out_rms: float
    w_out_max: float
    w_out_rms: float
    T_swing_peak: float
    theta_ddot_max: float
    J_leg: float
    F_ext_r: float
    F_ext_a: float
    M_ext: float
    t_cycle: np.ndarray
    taus_cycle: np.ndarray
    omegas_rpm_cycle: np.ndarray


class ReducerDesignResult(NamedTuple):
    loads: JointLoadSummary
    motor: MotorSpec
    i_min_feasible: float
    i_max_feasible: float
    z_S: int
    z_P: int
    z_R: int
    N_p: int
    i_ratio: float
    x_S: float
    x_P: float
    x_R: float
    m: float
    b: int
    a_w: float
    clearance_planets: float
    d_S: float
    d_bS: float
    d_aS: float
    d_fS: float
    d_P: float
    d_bP: float
    d_aP: float
    d_fP: float
    d_R: float
    d_bR: float
    d_aR: float
    d_fR: float
    eps_SP: float
    eps_PR: float
    eta: float
    J_refl: float
    inertia_ratio_pct: float
    T_m_rms: float
    T_m_peak: float
    n_m_max: float
    sigma_F_S: float
    sigma_FP_S: float
    sigma_F_P: float
    sigma_FP_P: float
    sigma_F_R: float
    sigma_FP_R: float
    sigma_H_SP: float
    sigma_HP_SP: float
    sigma_H_PR: float
    sigma_HP_PR: float
    sigma_F_static: float
    d_in: float
    sun_is_pinion_shaft: bool
    d_pin: float
    D_bore_planet: float
    s_rim_planet: float
    C_req_planet_kN: float
    s_ring_wall: float
    D_ring_out: float
    N_bolts: int
    d_bolt: int
    D_bolt_pcd: float
    D_carrier: float
    t_cheek: float
    d_crb_inner: float
    d_crb_pitch: float
    B_crb: float
    C_req_crb_kN: float
    t_housing: float
    D_actuator_out: float
    L_reducer: float
    L_total_actuator: float
    mass_reducer: float
    mass_breakdown: tuple[float, float, float, float, float]
    plastic_comparison: dict


# ==============================================================================
# 2. ΣΤΑΘΕΡΕΣ ΑΠΟΣΤΟΛΗΣ, ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ ΚΙΝΗΤΗΡΩΝ & ΥΛΙΚΑ
# ==============================================================================

DUTY_CYCLE = {
    "flat": 0.70,   # 70% ευθεία βάδιση
    "slope": 0.15,  # 15% κλίση 15°
    "step": 0.05,   # 5% σκαλοπάτι 200 mm
    "stand": 0.10,  # 10% στάση επιθεώρησης (ω = 0)
}

L_H_TOTAL = 2 * (180.0 / 60.0) * 365 * 5  # 10.950 ώρες λειτουργίας (5 έτη)

# Τεχνικά χαρακτηριστικά κινητήρων ανά άρθρωση (από datasheet):
MOTORS_BY_JOINT = {
    "Hip Abduction/Adduction": MotorSpec(
        name="TQ-RoboDrive ILM 85x26 (48V)",
        T_nom=2.90,
        T_peak=9.37,
        n_max=1560.0,
        J_m=1.06e-4,
        D_outer=85.0,
        L_motor=40.3,
        d_shaft_m=12.0,
    ),
    "Hip Flexion/Extension": MotorSpec(
        name="TQ-RoboDrive ILM 85x26 (48V)",
        T_nom=2.90,
        T_peak=9.37,
        n_max=1560.0,
        J_m=1.06e-4,
        D_outer=85.0,
        L_motor=40.3,
        d_shaft_m=12.0,
    ),
    "Knee Flexion/Extension": MotorSpec(
        name="Kollmorgen TBM2G-11519 / ILM 115x25 (48V)",
        T_nom=4.35,
        T_peak=11.50,
        n_max=2200.0,
        J_m=2.60e-4,
        D_outer=115.0,
        L_motor=37.0,
        d_shaft_m=14.0,
    ),
}

DEFAULT_MOTOR = MOTORS_BY_JOINT["Hip Flexion/Extension"]

MAT_STEEL = {
    "name": "16MnCr5 (60 HRC)",
    "sigma_F_lim": 430.0,   # [MPa] ISO 6336-5
    "sigma_H_lim": 1500.0,  # [MPa] ISO 6336-5
    "sigma_yield": 850.0,   # [MPa]
    "rho": 7850.0,          # [kg/m^3]
    "E": 206000.0,          # [MPa]
    "nu": 0.30,
}

MAT_RING = {
    "sigma_F_lim": 380.0,
    "sigma_H_lim": 1250.0,
    "sigma_yield": 750.0,
    "rho": 7850.0,
}

MAT_SHAFT = {
    "tau_allow": 140.0,
    "sigma_b_allow": 220.0,
    "p_allow": 100.0,
    "rho": 7850.0,
}

MAT_ALU = {
    "sigma_yield": 505.0,   # Al 7075-T6
    "tau_allow": 110.0,
    "p_allow": 90.0,
    "rho": 2810.0,
}


# ==============================================================================
# 3. ΜΑΘΗΜΑΤΙΚΕΣ ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ
# ==============================================================================

def _inv_func(alpha_rad: float) -> float:
    return math.tan(alpha_rad) - alpha_rad


def _solve_alpha_w(inv_target: float, alpha_0_rad: float) -> float:
    aw = alpha_0_rad
    for _ in range(50):
        f = math.tan(aw) - aw - inv_target
        df = math.tan(aw) ** 2
        if abs(df) < 1e-12:
            break
        aw -= f / df
    return aw


def _lewis_yfa_ysa(z_eq: int, x: float) -> float:
    """
    Ακριβής υπολογισμός Y_Fa * Y_Sa κατά ISO 6336-3 (Μέθοδος B, φόρτιση στην κορυφή).
    """
    alpha_n = math.radians(20.0)
    h_aP0_star = 1.25
    rho_fP0_star = 0.38
    da_star = z_eq + 2.0 * (1.0 + x)

    G_star = rho_fP0_star - h_aP0_star + x
    E_star = (math.pi / 4.0) + h_aP0_star * math.tan(alpha_n) - rho_fP0_star * (1.0 + math.sin(alpha_n)) / math.cos(alpha_n)
    H_star = (2.0 / z_eq) * (math.pi / 2.0 - E_star) - (math.pi / 3.0)

    # Επίλυση της υπερβατικής εξίσωσης για τη γωνία θ της εφαπτομένης 30°
    theta = math.pi / 6.0
    for _ in range(60):
        f = theta - (2.0 * G_star / z_eq) * math.tan(theta) + H_star
        df = 1.0 - (2.0 * G_star / z_eq) / (math.cos(theta) ** 2)
        theta -= f / df

    s_Fn_star = z_eq * math.sin(math.pi / 3.0 - theta) - math.sqrt(3.0) * (G_star / math.cos(theta) - rho_fP0_star)
    rho_F_star = rho_fP0_star + (2.0 * (G_star ** 2)) / (math.cos(theta) * (z_eq * (math.cos(theta) ** 2) - 2.0 * G_star))

    cos_alpha_an = min(0.9999, (z_eq * math.cos(alpha_n)) / da_star)
    alpha_an = math.acos(cos_alpha_an)
    psi_an = (math.pi + 4.0 * x * math.tan(alpha_n)) / (2.0 * z_eq) + _inv_func(alpha_n) - _inv_func(alpha_an)
    alpha_Fan = alpha_an - psi_an

    h_Fa_star = 0.5 * (
        (math.cos(psi_an) - math.sin(psi_an) * math.tan(alpha_Fan)) * da_star
        - z_eq * math.cos(math.pi / 3.0 - theta)
        - (G_star / math.cos(theta) - rho_fP0_star)
    )

    L_a = s_Fn_star / h_Fa_star
    q_s = s_Fn_star / (2.0 * rho_F_star)

    Y_Fa = (6.0 * h_Fa_star * math.cos(alpha_Fan)) / ((s_Fn_star ** 2) * math.cos(alpha_n))
    Y_Sa = (1.2 + 0.13 * L_a) * (q_s ** (1.0 / (1.21 + 2.3 / L_a)))

    return Y_Fa * Y_Sa


# ==============================================================================
# 4. ΕΞΑΓΩΓΗ ΦΟΡΤΙΩΝ ΑΠΟ ΤΗΝ ΠΡΟΣΟΜΟΙΩΣΗ (scenarios.py)
# ==============================================================================

def extract_joint_loads(
    trot_res: Simulation_results,
    incline_res: Simulation_results,
    stair_res: Simulation_results,
    stand_res: Simulation_results,
    duty_cycle: dict[str, float] | None = None,
    l1: float = 0.1,
    l2: float = 0.4,
    l3: float = 0.4,
    m1: float = 0.4,
    m2: float = 0.4,
    m3: float = 0.4,
) -> list[JointLoadSummary]:
    if duty_cycle is None:
        duty_cycle = DUTY_CYCLE

    scenarios = {
        "flat": trot_res,
        "slope": incline_res,
        "step": stair_res,
        "stand": stand_res,
    }

    joint_names = (
        "Hip Abduction/Adduction",
        "Hip Flexion/Extension",
        "Knee Flexion/Extension",
    )

    N_trot = trot_res.t.shape[0]
    swing_slice = slice(N_trot // 2, N_trot)
    trot_thetas_dd = np.gradient(trot_res.thetas_dot, trot_res.dt, axis=0)

    summaries: list[JointLoadSummary] = []

    for j in range(3):
        T_peaks, T_rmss, n_maxs, n_rmss = {}, {}, {}, {}
        F_r_list, F_a_list, M_tilt_list = [], [], []

        for key, res in scenarios.items():
            taus_j = res.taus[:, :, j]
            omegas_rpm_j = np.abs(res.thetas_dot[:, :, j]) * 30.0 / np.pi

            T_peaks[key] = float(np.max(np.abs(taus_j)))
            T_rmss[key] = float(np.max(np.sqrt(np.mean(taus_j ** 2, axis=0))))

            if key == "stand":
                n_maxs[key] = 0.0
                n_rmss[key] = 0.0
            else:
                n_maxs[key] = float(np.max(omegas_rpm_j))
                n_rmss[key] = float(np.max(np.sqrt(np.mean(omegas_rpm_j ** 2, axis=0))))

            F_vec = res.forces[:, :, j, :]
            M_vec = res.moments[:, :, j, :]

            if j == 0:
                F_a = np.abs(F_vec[:, :, 0])
                F_r = np.sqrt(F_vec[:, :, 1] ** 2 + F_vec[:, :, 2] ** 2)
            else:
                F_a = np.abs(F_vec[:, :, 1])
                F_r = np.sqrt(F_vec[:, :, 0] ** 2 + F_vec[:, :, 2] ** 2)

            M_norm_sq = np.sum(M_vec ** 2, axis=-1)
            M_tilt = np.sqrt(np.maximum(0.0, M_norm_sq - taus_j ** 2))

            F_r_list.append(float(np.max(F_r)))
            F_a_list.append(float(np.max(F_a)))
            M_tilt_list.append(float(np.max(M_tilt)))

        T_out_peak = max(T_peaks.values())
        n_out_max = max(n_maxs.values())
        w_out_max = n_out_max * np.pi / 30.0

        n_out_rms = float(np.sqrt(sum(duty_cycle[k] * (n_rmss[k] ** 2) for k in ("flat", "slope", "step"))))
        w_out_rms = n_out_rms * np.pi / 30.0

        T_out_rms_thermal = float(np.sqrt(sum(duty_cycle[k] * (T_rmss[k] ** 2) for k in ("flat", "slope", "step", "stand"))))

        num_eq = sum(duty_cycle[k] * n_rmss[k] * (T_rmss[k] ** 3) for k in ("flat", "slope", "step"))
        den_eq = sum(duty_cycle[k] * n_rmss[k] for k in ("flat", "slope", "step"))
        T_out_eq_fatigue = float((num_eq / den_eq) ** (1.0 / 3.0)) if den_eq > 0 else T_out_rms_thermal

        T_swing_peak = float(np.max(np.abs(trot_res.taus[swing_slice, 0, j])))
        theta_ddot_max = float(np.max(np.abs(trot_thetas_dd[swing_slice, 0, j])))

        if theta_ddot_max > 1e-3:
            J_leg = T_swing_peak / theta_ddot_max
        else:
            z_cm2 = 0.25 * trot_res.z0
            z_cm3 = 0.75 * trot_res.z0
            J_leg = float(
                m1 * (l1 ** 2) / 3.0
                + m2 * (l1 ** 2 + z_cm2 ** 2)
                + m3 * (l1 ** 2 + z_cm3 ** 2)
            )

        t_cycle = np.asarray(trot_res.t, dtype=float)
        taus_cycle = np.asarray(trot_res.taus[:, 0, j], dtype=float)
        omegas_rpm_cycle = np.asarray(trot_res.thetas_dot[:, 0, j] * 30.0 / np.pi, dtype=float)

        summaries.append(JointLoadSummary(
            joint_idx=j,
            joint_name=joint_names[j],
            T_out_peak=T_out_peak,
            T_out_rms_thermal=T_out_rms_thermal,
            T_out_eq_fatigue=T_out_eq_fatigue,
            n_out_max=n_out_max,
            n_out_rms=n_out_rms,
            w_out_max=w_out_max,
            w_out_rms=w_out_rms,
            T_swing_peak=T_swing_peak,
            theta_ddot_max=theta_ddot_max,
            J_leg=J_leg,
            F_ext_r=max(F_r_list),
            F_ext_a=max(F_a_list),
            M_ext=max(M_tilt_list),
            t_cycle=t_cycle,
            taus_cycle=taus_cycle,
            omegas_rpm_cycle=omegas_rpm_cycle,
        ))

    return summaries


def _merge_joint_loads_envelope(
    load_a: JointLoadSummary,
    load_b: JointLoadSummary,
    combined_name: str = "Hip Unified (Abduction/Adduction & Flexion/Extension)",
) -> JointLoadSummary:
    """
    Δημιουργεί τον περιβάλλοντα φάκελο φορτίων (worst-case envelope) των 2 πρώτων αρθρώσεων
    ώστε να σχεδιαστεί ένας κοινός/τυποποιημένος μειωτήρας και για τις δύο.
    """
    return JointLoadSummary(
        joint_idx=load_a.joint_idx,
        joint_name=combined_name,
        T_out_peak=max(load_a.T_out_peak, load_b.T_out_peak),
        T_out_rms_thermal=max(load_a.T_out_rms_thermal, load_b.T_out_rms_thermal),
        T_out_eq_fatigue=max(load_a.T_out_eq_fatigue, load_b.T_out_eq_fatigue),
        n_out_max=max(load_a.n_out_max, load_b.n_out_max),
        n_out_rms=max(load_a.n_out_rms, load_b.n_out_rms),
        w_out_max=max(load_a.w_out_max, load_b.w_out_max),
        w_out_rms=max(load_a.w_out_rms, load_b.w_out_rms),
        T_swing_peak=max(load_a.T_swing_peak, load_b.T_swing_peak),
        theta_ddot_max=max(load_a.theta_ddot_max, load_b.theta_ddot_max),
        J_leg=min(load_a.J_leg, load_b.J_leg),
        F_ext_r=max(load_a.F_ext_r, load_b.F_ext_r),
        F_ext_a=max(load_a.F_ext_a, load_b.F_ext_a),
        M_ext=max(load_a.M_ext, load_b.M_ext),
        t_cycle=load_b.t_cycle,
        taus_cycle=load_b.taus_cycle,
        omegas_rpm_cycle=load_b.omegas_rpm_cycle,
    )


# ==============================================================================
# 5. ΑΝΑΛΥΣΗ ΠΛΑΣΤΙΚΩΝ ΟΔΟΝΤΩΤΩΝ ΤΡΟΧΩΝ (VDI 2736 & CERN LHC)
# ==============================================================================

def _analyze_plastic_gears_vdi2736(
    T_eq: float,
    z_S: int,
    z_P: int,
    z_R: int,
    N_p: int,
    D_act_out: float,
    steel_mass_kg: float,
    steel_b_mm: int,
    steel_L_mm: float,
) -> dict:
    polymers = {
        "POM (Delrin / Ακετάλη)": {
            "rho": 1410.0,
            "E_MPa": 2800.0,
            "nu": 0.35,
            "sigma_Flim": 28.0,
            "sigma_Hlim": 42.0,
            "mu_m": 0.13,
            "rad_status": "ΑΠΟΡΡΙΠΤΕΤΑΙ (Ευθραυστότητα > 10^4 Gy στο τούνελ LHC)",
        },
        "PEEK (Victrex 450G)": {
            "rho": 1320.0,
            "E_MPa": 3600.0,
            "nu": 0.36,
            "sigma_Flim": 50.0,
            "sigma_Hlim": 78.0,
            "mu_m": 0.11,
            "rad_status": "ΑΝΘΕΚΤΙΚΟ ΣΕ ΑΚΤΙΝΟΒΟΛΙΑ (< 10^7 Gy), αλλά ογκώδες/θερμό",
        },
    }

    u_SP = z_P / z_S
    i_ratio = 1.0 + (z_R / z_S)
    K_gamma = 1.15 if N_p == 3 else 1.20
    results = {}

    for name, mat in polymers.items():
        E_red = mat["E_MPa"] / (1.0 - mat["nu"] ** 2)
        Z_E = math.sqrt(0.175 * E_red)
        Z_H, Z_eps = 2.50, 0.88

        sigma_FP_P = (mat["sigma_Flim"] * 0.75) / 1.50
        sigma_HP_SP = mat["sigma_Hlim"] / 1.30

        chosen = None
        for m in (0.8, 1.0, 1.25, 1.5, 2.0):
            d_S, d_P, d_R = m * z_S, m * z_P, m * z_R
            T_S_eq = T_eq / (0.94 * i_ratio)
            F_t = (2000.0 * T_S_eq) / (d_S * N_p) * K_gamma

            b_req_F = (F_t * 2.25 * 1.65 * 1.35) / (m * sigma_FP_P)
            b_req_H = (F_t / d_S) * ((u_SP + 1.0) / u_SP) * 1.35 * ((Z_H * Z_E * Z_eps) / sigma_HP_SP) ** 2
            b_req = math.ceil(max(b_req_F, b_req_H))

            if b_req <= 4.0 * d_S and d_R <= D_act_out * 1.15:
                chosen = (m, b_req, d_S, d_P, d_R, F_t)
                break

        if chosen is None:
            m = 1.0
            d_S, d_P, d_R = m * z_S, m * z_P, m * z_R
            T_S_eq = T_eq / (0.94 * i_ratio)
            F_t = (2000.0 * T_S_eq) / (d_S * N_p) * K_gamma
            b_req_F = (F_t * 2.25 * 1.65 * 1.35) / (m * sigma_FP_P)
            b_req_H = (F_t / d_S) * ((u_SP + 1.0) / u_SP) * 1.35 * ((Z_H * Z_E * Z_eps) / sigma_HP_SP) ** 2
            b_req = math.ceil(max(b_req_F, b_req_H))
            chosen = (m, b_req, d_S, d_P, d_R, F_t)

        m, b_pl, d_S, d_P, d_R, F_t = chosen
        sigma_F_P = (F_t / (b_pl * m)) * 2.25 * 1.65 * 1.35
        sigma_H_SP = Z_H * Z_E * Z_eps * math.sqrt((F_t / (b_pl * d_S)) * ((u_SP + 1.0) / u_SP) * 1.35)

        eps_SP, eps_PR = 1.55, 1.95
        psi_SP = math.pi * mat["mu_m"] * (1.0 / z_S + 1.0 / z_P) * eps_SP
        psi_PR = math.pi * mat["mu_m"] * (1.0 / z_P - 1.0 / z_R) * eps_PR
        eta_pl = 1.0 - (z_R / (z_S + z_R)) * (psi_SP + psi_PR) - 0.012

        delta_b = max(0.0, b_pl - steel_b_mm)
        L_pl_mm = steel_L_mm + delta_b
        vol_gears_m3 = (math.pi / 4.0) * (d_S ** 2 + N_p * d_P ** 2 + ((d_R + 6 * m) ** 2 - d_R ** 2)) * b_pl * 1e-9
        mass_gears_pl = vol_gears_m3 * mat["rho"]
        extra_housing_mass = (math.pi / 4.0) * (
            (D_act_out ** 2 - (D_act_out - 8.0) ** 2) * 1e-9 * 2810.0 + N_p * (6.0 ** 2) * 1e-9 * 7850.0
        ) * delta_b
        total_mass_pl = (steel_mass_kg * 0.72) + mass_gears_pl + extra_housing_mass

        results[name] = {
            "m_mm": m,
            "b_mm": b_pl,
            "sigma_F_P": sigma_F_P,
            "sigma_FP_P": sigma_FP_P,
            "sigma_H_SP": sigma_H_SP,
            "sigma_HP_SP": sigma_HP_SP,
            "eta": eta_pl,
            "L_red_mm": L_pl_mm,
            "mass_kg": total_mass_pl,
            "rad_status": mat["rad_status"],
        }

    return results


# ==============================================================================
# 6. ΑΞΙΟΛΟΓΗΣΗ ΥΠΟΨΗΦΙΟΥ & ΒΕΛΤΙΣΤΟΠΟΙΗΣΗ ΛΟΓΟΥ ΜΕΤΑΔΟΣΗΣ (ISO 6336 & CAD)
# ==============================================================================

def _evaluate_candidate_reducer(
    loads: JointLoadSummary,
    z_S: int,
    z_P: int,
    N_p: int,
    K_A: float,
    motor: MotorSpec,
    i_min_feasible: float,
    i_max_feasible: float,
    L_h_total: float = L_H_TOTAL,
) -> ReducerDesignResult | None:
    """Αξιολογεί έναν συγκεκριμένο συνδυασμό (z_S, z_P, N_p) κατά ISO 6336 & CAD."""
    z_R = z_S + 2 * z_P
    if (z_S + z_R) % N_p != 0:
        return None

    i_ratio = 1.0 + (z_R / z_S)
    J_refl = (i_ratio ** 2) * motor.J_m
    inertia_ratio_pct = (J_refl / loads.J_leg) * 100.0
    n_m_max = loads.n_out_max * i_ratio
    if n_m_max > motor.n_max:
        return None

    alpha_0 = math.radians(20.0)
    x_S_min = max(0.0, (17.0 - z_S) / 17.0)
    x_S = round(max(0.25, x_S_min + 0.15), 2)
    x_P = -x_S
    x_R = -x_S

    inv_aw_SP = _inv_func(alpha_0) + 2 * math.tan(alpha_0) * ((x_S + x_P) / (z_S + z_P))
    alpha_w_SP = _solve_alpha_w(inv_aw_SP, alpha_0)
    inv_aw_PR = _inv_func(alpha_0) + 2 * math.tan(alpha_0) * ((x_R - x_P) / (z_R - z_P))
    alpha_w_PR = _solve_alpha_w(inv_aw_PR, alpha_0)

    K_gamma = 1.15 if N_p == 3 else 1.20
    K_v = 1.05
    K_Fb, K_Fa = 1.15, 1.05
    K_Hb, K_Ha = 1.20, 1.05
    S_F_min, S_H_min = 1.40, 1.15
    Y_NT, Z_NT = 0.90, 0.92

    sigma_FP_S = (MAT_STEEL["sigma_F_lim"] * Y_NT) / S_F_min
    sigma_FP_P = (MAT_STEEL["sigma_F_lim"] * 0.70 * Y_NT) / S_F_min
    sigma_FP_R = (MAT_RING["sigma_F_lim"] * Y_NT) / S_F_min
    sigma_HP_SP = (MAT_STEEL["sigma_H_lim"] * Z_NT) / S_H_min
    sigma_HP_PR = (MAT_RING["sigma_H_lim"] * Z_NT) / S_H_min

    Z_E = math.sqrt(1.0 / (math.pi * (2 * (1 - MAT_STEEL["nu"] ** 2) / MAT_STEEL["E"])))
    Z_H_SP = math.sqrt(2.0 / (math.cos(alpha_0) ** 2 * math.tan(alpha_w_SP)))
    Z_H_PR = math.sqrt(2.0 / (math.cos(alpha_0) ** 2 * math.tan(alpha_w_PR)))

    best = None
    for m in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0):
        d_S, d_P, d_R = m * z_S, m * z_P, m * z_R
        d_bS, d_bP, d_bR = d_S * math.cos(alpha_0), d_P * math.cos(alpha_0), d_R * math.cos(alpha_0)
        a_w = m * ((z_S + z_P) / 2.0) * (math.cos(alpha_0) / math.cos(alpha_w_SP))

        d_aS = d_S + 2 * m * (1.0 + x_S)
        d_fS = d_S - 2 * m * (1.25 - x_S)
        d_aP = d_P + 2 * m * (1.0 + x_P)
        d_fP = d_P - 2 * m * (1.25 - x_P)
        d_aR = d_R - 2 * m * (1.0 - x_R)
        d_fR = d_R + 2 * m * (1.25 + x_R)

        clearance_planets = 2 * a_w * math.sin(math.pi / N_p) - d_aP
        if clearance_planets < 1.0:
            continue

        eps_SP = (
            math.sqrt((d_aS / 2) ** 2 - (d_bS / 2) ** 2)
            + math.sqrt((d_aP / 2) ** 2 - (d_bP / 2) ** 2)
            - a_w * math.sin(alpha_w_SP)
        ) / (math.pi * m * math.cos(alpha_0))

        eps_PR = (
            math.sqrt((d_aP / 2) ** 2 - (d_bP / 2) ** 2)
            - math.sqrt((d_aR / 2) ** 2 - (d_bR / 2) ** 2)
            + a_w * math.sin(alpha_w_PR)
        ) / (math.pi * m * math.cos(alpha_0))

        if eps_SP < 1.2 or eps_PR < 1.2:
            continue

        # Ακριβής βαθμός απόδοσης του συγκεκριμένου συνδυασμού
        mu_m = 0.05
        psi_SP = math.pi * mu_m * (1.0 / z_S + 1.0 / z_P) * eps_SP
        psi_PR = math.pi * mu_m * (1.0 / z_P - 1.0 / z_R) * eps_PR
        eta_calc = 1.0 - (z_R / (z_S + z_R)) * (psi_SP + psi_PR) - 0.012

        # Έλεγχος κινητήρα με τον πραγματικό βαθμό απόδοσης
        T_m_rms = loads.T_out_rms_thermal / (eta_calc * i_ratio)
        T_m_peak = loads.T_out_peak / (eta_calc * i_ratio)
        if T_m_rms > motor.T_nom or T_m_peak > motor.T_peak:
            continue

        T_S_eq = loads.T_out_eq_fatigue / (eta_calc * i_ratio)
        T_S_peak = T_m_peak
        n_S_rms = loads.n_out_rms * i_ratio

        Y_eps_SP = 0.25 + 0.75 / eps_SP
        Y_eps_PR = 0.25 + 0.75 / eps_PR
        Z_eps_SP = math.sqrt((4.0 - eps_SP) / 3.0)
        Z_eps_PR = math.sqrt((4.0 - eps_PR) / 3.0)

        Y_FaSa_S = _lewis_yfa_ysa(z_S, x_S)
        Y_FaSa_P = _lewis_yfa_ysa(z_P, x_P)
        Y_FaSa_R = _lewis_yfa_ysa(z_R, -x_R) * 0.90

        F_t_eq = (2000.0 * T_S_eq) / (d_S * N_p)
        F_t_peak = (2000.0 * T_S_peak) / (d_S * N_p)
        u_SP = z_P / z_S
        u_PR = z_R / z_P

        for b_mm in range(max(7, int(math.ceil(7 * m))), int(math.ceil(22 * m)) + 1):
            sigma_F_S = (F_t_eq / (b_mm * m)) * Y_FaSa_S * Y_eps_SP * K_A * K_gamma * K_v * K_Fb * K_Fa
            sigma_F_P = (F_t_eq / (b_mm * m)) * Y_FaSa_P * Y_eps_SP * K_A * K_gamma * K_v * K_Fb * K_Fa
            sigma_F_R = (F_t_eq / (b_mm * m)) * Y_FaSa_R * Y_eps_PR * K_A * K_gamma * K_v * K_Fb * K_Fa

            sigma_H_SP = Z_H_SP * Z_E * Z_eps_SP * math.sqrt(
                (F_t_eq / (b_mm * d_S)) * ((u_SP + 1.0) / u_SP) * K_A * K_gamma * K_v * K_Hb * K_Ha
            )
            sigma_H_PR = Z_H_PR * Z_E * Z_eps_PR * math.sqrt(
                (F_t_eq / (b_mm * d_P)) * ((u_PR - 1.0) / u_PR) * K_A * K_gamma * K_v * K_Hb * K_Ha
            )
            sigma_F_static = sigma_F_S * (F_t_peak / F_t_eq)

            if not (
                sigma_F_S <= sigma_FP_S
                and sigma_F_P <= sigma_FP_P
                and sigma_F_R <= sigma_FP_R
                and sigma_H_SP <= sigma_HP_SP
                and sigma_H_PR <= sigma_HP_PR
                and sigma_F_static <= MAT_STEEL["sigma_yield"] / 1.25
            ):
                continue

            d_in_torsion = ((16.0 * T_S_peak * 1000.0) / (math.pi * MAT_SHAFT["tau_allow"])) ** (1.0 / 3.0)
            d_in = float(max(math.ceil(d_in_torsion), motor.d_shaft_m))
            sun_is_pinion_shaft = ((d_fS - d_in) / 2.0) < (2.2 * m)

            F_pin_peak = 2.0 * F_t_peak
            F_pin_eq = 2.0 * F_t_eq
            d_pin_shear = math.sqrt((2.0 * F_pin_peak) / (math.pi * MAT_SHAFT["tau_allow"]))
            M_b_pin = (F_pin_peak * (b_mm + 5.0)) / 8.0
            d_pin_bend = ((32.0 * M_b_pin) / (math.pi * MAT_SHAFT["sigma_b_allow"])) ** (1.0 / 3.0)
            d_pin = float(max(6, math.ceil(max(d_pin_shear, d_pin_bend))))

            n_P_rel = (n_S_rms / i_ratio) * (z_R / z_P)
            C_req_planet_kN = (F_pin_eq * ((60.0 * max(1.0, n_P_rel) * L_h_total) / 1e6) ** 0.3) / 1000.0
            H_needle = 2.5 if d_pin <= 10 else 3.0
            D_bore_planet = d_pin + 2.0 * H_needle

            s_rim_planet = (d_fP - D_bore_planet) / 2.0
            if s_rim_planet < 2.5 * m:
                continue

            s_ring_wall = round(max(2.5 * m, 1.8), 2)
            D_ring_out = float(math.ceil(d_fR + 2.0 * s_ring_wall))

            T_ring_peak = loads.T_out_peak * (z_R / (z_S + z_R))
            N_bolts = 8
            d_bolt = max(4, math.ceil(math.sqrt((8.0 * T_ring_peak * 1000.0) / (math.pi * N_bolts * D_ring_out * 180.0))))
            D_bolt_pcd = D_ring_out + 2.5 * d_bolt

            D_carrier = float(math.ceil(2.0 * a_w + 3.5 * d_pin))
            t_cheek = round(max(4.5, 0.75 * d_pin), 1)

            d_crb_inner = D_carrier
            d_crb_pitch = d_crb_inner + 9.0
            P_eq_crb = 1.0 * (loads.F_ext_r + (2000.0 * loads.M_ext / d_crb_pitch)) + 1.5 * loads.F_ext_a
            C_req_crb_kN = (P_eq_crb * ((60.0 * max(1.0, loads.n_out_rms) * L_h_total) / 1e6) ** 0.3) / 1000.0
            B_crb = 8.0 if d_crb_pitch < 90.0 else 9.0

            t_housing = 3.5
            D_actuator_out = float(max(motor.D_outer, math.ceil(D_ring_out + 2.0 * t_housing + 4.0)))

            t_backplate = 4.0
            t_front_cap = 3.5
            c_axial = 1.2
            L_reducer = round(t_backplate + t_cheek + c_axial + b_mm + c_axial + t_cheek + B_crb + t_front_cap, 1)
            L_total_actuator = round(L_reducer + motor.L_motor, 1)

            m_sun = (math.pi / 4.0) * (((d_S ** 2 - (0 if sun_is_pinion_shaft else d_in ** 2)) / 1e6)) * (b_mm / 1000.0) * MAT_STEEL["rho"]
            m_shaft = (math.pi / 4.0) * ((d_in ** 2) / 1e6) * ((b_mm + t_cheek + t_backplate + 6.0) / 1000.0) * MAT_SHAFT["rho"]
            m_planets = N_p * (math.pi / 4.0) * (((d_P ** 2 - D_bore_planet ** 2) / 1e6)) * (b_mm / 1000.0) * MAT_STEEL["rho"]
            m_pins = N_p * (math.pi / 4.0) * ((d_pin ** 2) / 1e6) * ((b_mm + 2 * t_cheek + 2 * c_axial) / 1000.0) * MAT_SHAFT["rho"]
            m_ring = (math.pi / 4.0) * (((D_ring_out ** 2 - d_R ** 2) / 1e6)) * (b_mm / 1000.0) * MAT_RING["rho"]
            m_carrier = 2 * (math.pi / 4.0) * (((D_carrier ** 2 - (d_in + 4) ** 2) / 1e6)) * (t_cheek / 1000.0) * MAT_ALU["rho"]
            m_housing = (math.pi / 4.0) * (((D_actuator_out ** 2 - (D_ring_out + 1.0) ** 2) / 1e6)) * (L_reducer / 1000.0) * MAT_ALU["rho"]
            m_bearings = (math.pi * d_crb_pitch * (B_crb * B_crb) / 1e9) * 7800.0 + N_p * (
                math.pi * (d_pin + H_needle) * H_needle * b_mm / 1e9
            ) * 7800.0
            mass_reducer = m_sun + m_shaft + m_planets + m_pins + m_ring + m_carrier + m_housing + m_bearings

            best = (
                m, b_mm, a_w, clearance_planets,
                d_S, d_bS, d_aS, d_fS, d_P, d_bP, d_aP, d_fP, d_R, d_bR, d_aR, d_fR,
                eps_SP, eps_PR, eta_calc, T_m_rms, T_m_peak,
                sigma_F_S, sigma_F_P, sigma_F_R, sigma_H_SP, sigma_H_PR, sigma_F_static,
                d_in, sun_is_pinion_shaft, d_pin, D_bore_planet, s_rim_planet, C_req_planet_kN,
                s_ring_wall, D_ring_out, N_bolts, d_bolt, D_bolt_pcd,
                D_carrier, t_cheek, d_crb_inner, d_crb_pitch, B_crb, C_req_crb_kN,
                t_housing, D_actuator_out, L_reducer, L_total_actuator, mass_reducer,
                (m_sun + m_shaft, m_planets + m_pins, m_ring, m_carrier + m_housing, m_bearings),
            )
            break
        if best is not None:
            break

    if best is None:
        return None

    (
        m, b_mm, a_w, clearance_planets,
        d_S, d_bS, d_aS, d_fS, d_P, d_bP, d_aP, d_fP, d_R, d_bR, d_aR, d_fR,
        eps_SP, eps_PR, eta_calc, T_m_rms, T_m_peak,
        sigma_F_S, sigma_F_P, sigma_F_R, sigma_H_SP, sigma_H_PR, sigma_F_static,
        d_in, sun_is_pinion_shaft, d_pin, D_bore_planet, s_rim_planet, C_req_planet_kN,
        s_ring_wall, D_ring_out, N_bolts, d_bolt, D_bolt_pcd,
        D_carrier, t_cheek, d_crb_inner, d_crb_pitch, B_crb, C_req_crb_kN,
        t_housing, D_actuator_out, L_reducer, L_total_actuator, mass_reducer,
        mass_breakdown,
    ) = best

    return ReducerDesignResult(
        loads=loads,
        motor=motor,
        i_min_feasible=i_min_feasible,
        i_max_feasible=i_max_feasible,
        z_S=z_S,
        z_P=z_P,
        z_R=z_R,
        N_p=N_p,
        i_ratio=i_ratio,
        x_S=x_S,
        x_P=x_P,
        x_R=x_R,
        m=m,
        b=b_mm,
        a_w=a_w,
        clearance_planets=clearance_planets,
        d_S=d_S,
        d_bS=d_bS,
        d_aS=d_aS,
        d_fS=d_fS,
        d_P=d_P,
        d_bP=d_bP,
        d_aP=d_aP,
        d_fP=d_fP,
        d_R=d_R,
        d_bR=d_bR,
        d_aR=d_aR,
        d_fR=d_fR,
        eps_SP=eps_SP,
        eps_PR=eps_PR,
        eta=eta_calc,
        J_refl=J_refl,
        inertia_ratio_pct=inertia_ratio_pct,
        T_m_rms=T_m_rms,
        T_m_peak=T_m_peak,
        n_m_max=n_m_max,
        sigma_F_S=sigma_F_S,
        sigma_FP_S=sigma_FP_S,
        sigma_F_P=sigma_F_P,
        sigma_FP_P=sigma_FP_P,
        sigma_F_R=sigma_F_R,
        sigma_FP_R=sigma_FP_R,
        sigma_H_SP=sigma_H_SP,
        sigma_HP_SP=sigma_HP_SP,
        sigma_H_PR=sigma_H_PR,
        sigma_HP_PR=sigma_HP_PR,
        sigma_F_static=sigma_F_static,
        d_in=d_in,
        sun_is_pinion_shaft=sun_is_pinion_shaft,
        d_pin=d_pin,
        D_bore_planet=D_bore_planet,
        s_rim_planet=s_rim_planet,
        C_req_planet_kN=C_req_planet_kN,
        s_ring_wall=s_ring_wall,
        D_ring_out=D_ring_out,
        N_bolts=N_bolts,
        d_bolt=d_bolt,
        D_bolt_pcd=D_bolt_pcd,
        D_carrier=D_carrier,
        t_cheek=t_cheek,
        d_crb_inner=d_crb_inner,
        d_crb_pitch=d_crb_pitch,
        B_crb=B_crb,
        C_req_crb_kN=C_req_crb_kN,
        t_housing=t_housing,
        D_actuator_out=D_actuator_out,
        L_reducer=L_reducer,
        L_total_actuator=L_total_actuator,
        mass_reducer=mass_reducer,
        mass_breakdown=mass_breakdown,
        plastic_comparison={},
    )


def optimize_joint_reducer(
    loads: JointLoadSummary,
    K_A: float,
    motor: MotorSpec,
    L_h_total: float = L_H_TOTAL,
) -> ReducerDesignResult:
    """
    Βρίσκει τον ΒΕΛΤΙΣΤΟ λόγο μετάδοσης i* και τον βέλτιστο συνδυασμό (z_S, z_P, z_R, N_p, m, b)
    με βάση τα φορτία της άρθρωσης και τα χαρακτηριστικά του κινητήρα.
    """
    eta_est = 0.96
    i_req_rms = loads.T_out_rms_thermal / (eta_est * motor.T_nom)
    i_req_peak = loads.T_out_peak / (eta_est * motor.T_peak)
    i_min = max(3.0, i_req_rms, i_req_peak)

    i_lim_speed = (motor.n_max / loads.n_out_max) if loads.n_out_max > 1e-3 else 11.0
    i_lim_inertia = math.sqrt((2.20 * loads.J_leg) / motor.J_m)
    i_max = min(11.0, i_lim_speed, i_lim_inertia)

    if i_min > i_max:
        raise RuntimeError(
            f"[{loads.joint_name}] Δεν υπάρχει εφικτός λόγος μετάδοσης (i_min={i_min:.2f} > i_max={i_max:.2f}). "
            f"Χρειάζεται κινητήρας με μεγαλύτερη ροπή (T_nom >= {loads.T_out_rms_thermal/(0.96*i_max):.2f} Nm "
            f"ή T_peak >= {loads.T_out_peak/(0.96*i_max):.2f} Nm)."
        )

    best_candidate: ReducerDesignResult | None = None
    best_cost = float("inf")

    for N_p in (3, 4):
        for z_S in range(13, 27):
            z_P_min = max(18, math.ceil(((i_min - 1.0) * z_S) / 2.0))
            z_P_max = min(70, math.floor(((i_max - 1.0) * z_S) / 2.0))
            for z_P in range(z_P_min, z_P_max + 1):
                cand = _evaluate_candidate_reducer(
                    loads=loads,
                    z_S=z_S,
                    z_P=z_P,
                    N_p=N_p,
                    K_A=K_A,
                    motor=motor,
                    i_min_feasible=i_min,
                    i_max_feasible=i_max,
                    L_h_total=L_h_total,
                )
                if cand is None:
                    continue

                overhang_mm = max(0.0, (cand.D_ring_out + 2.0 * cand.t_housing + 4.0) - motor.D_outer)
                motor_load_util = max(cand.T_m_rms / motor.T_nom, cand.T_m_peak / motor.T_peak)
                inertia_norm = cand.J_refl / loads.J_leg

                cost = (
                    1.00 * cand.mass_reducer
                    + 0.035 * overhang_mm
                    + 0.12 * inertia_norm
                    + 0.20 * (motor_load_util ** 2)
                )

                if cost < best_cost:
                    best_cost = cost
                    best_candidate = cand

    if best_candidate is None:
        raise RuntimeError(f"Δεν βρέθηκε έγκυρος βέλτιστος μειωτήρας ISO 6336 για το {loads.joint_name}.")

    plastic_comp = _analyze_plastic_gears_vdi2736(
        T_eq=loads.T_out_eq_fatigue,
        z_S=best_candidate.z_S,
        z_P=best_candidate.z_P,
        z_R=best_candidate.z_R,
        N_p=best_candidate.N_p,
        D_act_out=best_candidate.D_actuator_out,
        steel_mass_kg=best_candidate.mass_reducer,
        steel_b_mm=best_candidate.b,
        steel_L_mm=best_candidate.L_reducer,
    )

    return best_candidate._replace(plastic_comparison=plastic_comp)


def size_all_reducers(
    trot_res: Simulation_results,
    incline_res: Simulation_results,
    stair_res: Simulation_results,
    stand_res: Simulation_results,
    duty_cycle: dict[str, float] | None = None,
    L_h_total: float = L_H_TOTAL,
) -> list[ReducerDesignResult]:
    joint_loads = extract_joint_loads(
        trot_res=trot_res,
        incline_res=incline_res,
        stair_res=stair_res,
        stand_res=stand_res,
        duty_cycle=duty_cycle,
    )

    # Συντελεστής εφαρμογής/κρούσης K_A ανά άρθρωση (ISO 6336)
    K_A_by_joint = (1.25, 1.25, 1.30)

    # 1. Κοινός / Τυποποιημένος μειωτήρας για τις 2 πρώτες αρθρώσεις (Hip Abd/Add & Hip Flex/Ext)
    hip_envelope = _merge_joint_loads_envelope(joint_loads[0], joint_loads[1])
    mot_hip = MOTORS_BY_JOINT[joint_loads[0].joint_name]
    K_A_hip = max(K_A_by_joint[0], K_A_by_joint[1])
    hip_unified_reducer = optimize_joint_reducer(hip_envelope, K_A_hip, mot_hip, L_h_total)

    # Αντιστοίχιση του ίδιου ακριβώς μειωτήρα και στις 2 πρώτες αρθρώσεις
    res_hip_abd = hip_unified_reducer._replace(loads=joint_loads[0])
    res_hip_flex = hip_unified_reducer._replace(loads=joint_loads[1])

    # 2. Ανεξάρτητος μειωτήρας για την 3η άρθρωση (Knee Flexion/Extension)
    mot_knee = MOTORS_BY_JOINT[joint_loads[2].joint_name]
    res_knee = optimize_joint_reducer(joint_loads[2], K_A_by_joint[2], mot_knee, L_h_total)

    return [res_hip_abd, res_hip_flex, res_knee]


# ==============================================================================
# 7. ΕΚΤΥΠΩΣΗ ΑΝΑΦΟΡΑΣ & ΔΙΑΓΡΑΜΜΑΤΑ (FIGURES 1, 2 & 3)
# ==============================================================================

def print_full_report(results: list[ReducerDesignResult]) -> None:
    print(f"Συνολικές ώρες λειτουργίας αποστολής (5 έτη): L_h = {L_H_TOTAL:,.0f} h\n")

    tags = (
        "[ΚΟΙΝΟΣ ΜΕΙΩΤΗΡΑΣ ΙΣΧΙΟΥ K1 & K2 - 8 ΤΕΜ.]",
        "[ΚΟΙΝΟΣ ΜΕΙΩΤΗΡΑΣ ΙΣΧΙΟΥ K1 & K2 - 8 ΤΕΜ.]",
        "[ΜΕΙΩΤΗΡΑΣ ΓΟΝΑΤΟΥ K3 - 4 ΤΕΜ.]",
    )

    for idx, r in enumerate(results):
        ld, mot = r.loads, r.motor
        print("=" * 94)
        print(f"ΒΕΛΤΙΣΤΟΠΟΙΗΜΕΝΗ ΔΙΑΣΤΑΣΙΟΛΟΓΗΣΗ ΜΕΙΩΤΗΡΑ: {ld.joint_name.upper()} {tags[idx]}")
        print("=" * 94)

        print("[1] ΒΕΛΤΙΣΤΟΣ ΛΟΓΟΣ ΜΕΤΑΔΟΣΗΣ, ΦΟΡΤΙΑ ΑΠΟΣΤΟΛΗΣ & ΕΛΕΓΧΟΣ ΚΙΝΗΤΗΡΑ:")
        print(f"  • Κινητήρας Εισόδου: {mot.name} (D = {mot.D_outer:.0f} mm, L = {mot.L_motor:.1f} mm)")
        print(f"  • Εφικτό Διάστημα Λόγου: i ∈ [{r.i_min_feasible:.2f}, {r.i_max_feasible:.2f}]  -->  Βέλτιστος Λόγος i* = {r.i_ratio:.3f}")
        print(f"  • Βελτιστοποιημένα Δόντια: z_S = {r.z_S}, z_P = {r.z_P}, z_R = {r.z_R} (N_p = {r.N_p} πλανήτες)")
        print(f"  • Αδράνειες: J_leg = {ld.J_leg:.4f} kg*m^2 | J_refl = {r.J_refl:.5f} kg*m^2 ({r.inertia_ratio_pct:.1f}% του J_leg)")
        print(f"  • Ροπές Άρθρωσης: T_peak = {ld.T_out_peak:.2f} Nm | T_rms = {ld.T_out_rms_thermal:.2f} Nm | T_eq = {ld.T_out_eq_fatigue:.2f} Nm")
        print(f"  • Ταχύτητες Άρθρωσης: n_max = {ld.n_out_max:.1f} RPM ({ld.w_out_max:.2f} rad/s) | n_rms = {ld.n_out_rms:.1f} RPM")
        print(f"  • Εξωτερικά Φορτία Εδράνου: F_r = {ld.F_ext_r:.1f} N | F_a = {ld.F_ext_a:.1f} N | M_ext = {ld.M_ext:.2f} Nm")
        print(f"  • Έλεγχος Κινητήρα (Envelope): T_m,rms = {r.T_m_rms:.2f}/{mot.T_nom:.2f} Nm | T_m,peak = {r.T_m_peak:.2f}/{mot.T_peak:.2f} Nm | n_m,max = {r.n_m_max:.0f}/{mot.n_max:.0f} RPM")

        print("\n[2] ΕΛΕΓΧΟΙ ΑΝΤΟΧΗΣ ΧΑΛΥΒΑ (ISO 6336) & ΑΠΟΔΟΣΗΣ:")
        print(f"  • Υλικό: {MAT_STEEL['name']} | Module m = {r.m} mm | Πλάτος b = {r.b} mm | Απόδοση η = {r.eta*100:.2f}%")
        print(f"  • Βαθμοί επικάλυψης: ε_α(S-P) = {r.eps_SP:.2f} | ε_α(P-R) = {r.eps_PR:.2f}")
        print(f"  • Κάμψη πόδα: σ_F,S={r.sigma_F_S:.1f}/{r.sigma_FP_S:.0f} MPa | σ_F,P={r.sigma_F_P:.1f}/{r.sigma_FP_P:.0f} MPa | σ_F,R={r.sigma_F_R:.1f}/{r.sigma_FP_R:.0f} MPa")
        print(f"  • Pitting:    σ_H,SP={r.sigma_H_SP:.1f}/{r.sigma_HP_SP:.0f} MPa | σ_H,PR={r.sigma_H_PR:.1f}/{r.sigma_HP_PR:.0f} MPa")
        print(f"  • Στατικός έλεγχος αιχμής: σ_F,max = {r.sigma_F_static:.1f} <= {MAT_STEEL['sigma_yield']/1.25:.0f} MPa (OK)")

        print("\n[3] ΑΝΑΛΥΤΙΚΗ ΣΥΓΚΡΙΣΗ ΠΛΑΣΤΙΚΩΝ ΟΔΟΝΤΩΤΩΝ ΤΡΟΧΩΝ (VDI 2736 & CERN LHC):")
        for pname, p in r.plastic_comparison.items():
            print(f"  • {pname}: m = {p['m_mm']} mm, b = {p['b_mm']} mm | σ_F = {p['sigma_F_P']:.1f}/{p['sigma_FP_P']:.1f} MPa | "
                  f"σ_H = {p['sigma_H_SP']:.1f}/{p['sigma_HP_SP']:.1f} MPa | η = {p['eta']*100:.1f}% | L_red = {p['L_red_mm']:.1f} mm | Μάζα = {p['mass_kg']:.3f} kg")
            print(f"    -> Ακτινοβολία CERN: {p['rad_status']}")

        print("\n[4] ΥΠΟΛΟΓΙΣΜΕΝΕΣ ΔΙΑΣΤΑΣΕΙΣ ΓΙΑ SOLIDWORKS CAD (ΧΑΛΥΒΑΣ 16MnCr5):")
        print(f"  • Μεταξόνιο φορέα a_w = {r.a_w:.3f} mm | Διάκενο πλανητών = {r.clearance_planets:.2f} mm")
        print(f"  • Ήλιος (z={r.z_S}, x={r.x_S:+.2f}): d={r.d_S:.2f}, d_b={r.d_bS:.2f}, d_a={r.d_aS:.2f}, d_f={r.d_fS:.2f} mm {'[Μονοκόμματος με άξονα]' if r.sun_is_pinion_shaft else ''}")
        print(f"  • Πλανήτης x{r.N_p} (z={r.z_P}, x={r.x_P:+.2f}): d={r.d_P:.2f}, d_b={r.d_bP:.2f}, d_a={r.d_aP:.2f}, d_f={r.d_fP:.2f} mm")
        print(f"    -> Οπή ρουλεμάν D_bore = {r.D_bore_planet:.1f} mm | Πάχος στεφάνης δοντιού = {r.s_rim_planet:.2f} mm (>= {2.5*r.m:.2f} mm)")
        print(f"  • Στεφάνη (z={r.z_R}, x={r.x_R:+.2f}): d={r.d_R:.2f}, d_b={r.d_bR:.2f}, d_a(εσωτ)={r.d_aR:.2f}, d_f(εξωτ)={r.d_fR:.2f} mm")
        print(f"    -> Πάχος τοιχώματος s_R = {r.s_ring_wall:.2f} mm | D_R,out = {r.D_ring_out:.1f} mm | {r.N_bolts}xM{r.d_bolt} σε PCD {r.D_bolt_pcd:.1f} mm")
        print(f"  • Άξονας εισόδου d_in = {r.d_in:.1f} mm | Πείρος πλανήτη d_pin = {r.d_pin:.1f} mm (C_req,P >= {r.C_req_planet_kN:.2f} kN)")
        print(f"  • Φορέας πλανητών (Al 7075): D_carrier = {r.D_carrier:.1f} mm | Πάχος παρειάς t_cheek = {r.t_cheek:.1f} mm")
        print(f"  • Έδρανο Εξόδου (Crossed Roller): d_in = {r.d_crb_inner:.1f} mm, Pitch = {r.d_crb_pitch:.1f} mm, Πλάτος B = {r.B_crb:.1f} mm, C_req >= {r.C_req_crb_kN:.2f} kN")
        print(f"  • Εξωτερικό Κέλυφος: Πάχος t_h = {r.t_housing:.1f} mm | D_out = {r.D_actuator_out:.1f} mm | L_red = {r.L_reducer:.1f} mm | L_tot(με μοτέρ) = {r.L_total_actuator:.1f} mm")

        mb = r.mass_breakdown
        print(f"  • Μάζα 1 Μειωτήρα = {r.mass_reducer:.3f} kg (Ήλιος/Άξ:{mb[0]:.2f}, Πλαν/Πείρ:{mb[1]:.2f}, Στεφ:{mb[2]:.2f}, Αλουμ:{mb[3]:.2f}, Ρουλ:{mb[4]:.2f} kg)\n")

    hip_8_mass = 8.0 * results[0].mass_reducer
    knee_4_mass = 4.0 * results[2].mass_reducer
    total_reducers_12 = hip_8_mass + knee_4_mass

    print("=" * 94)
    print(f"ΜΑΖΑ 8x ΚΟΙΝΩΝ ΜΕΙΩΤΗΡΩΝ ΙΣΧΙΟΥ (K1 & K2):          {hip_8_mass:.2f} kg (8 x {results[0].mass_reducer:.3f} kg)")
    print(f"ΜΑΖΑ 4x ΜΕΙΩΤΗΡΩΝ ΓΟΝΑΤΟΥ (K3):                     {knee_4_mass:.2f} kg (4 x {results[2].mass_reducer:.3f} kg)")
    print(f"ΣΥΝΟΛΙΚΗ ΜΑΖΑ ΚΑΙ ΤΩΝ 12 ΜΕΙΩΤΗΡΩΝ (ΧΑΛΥΒΑΣ 16MnCr5): {total_reducers_12:.2f} kg")
    print("=" * 94)


def plot_joint_profiles(results: list[ReducerDesignResult]) -> None:
    """Δημιουργεί τα διαγράμματα Figure 1 (Ροπές) & Figure 2 (Γωνιακές Ταχύτητες) στον κύκλο βάδισης."""
    t = results[0].loads.t_cycle
    t_mid = 0.5 * (t[0] + t[-1])

    # --- FIGURE 1: Ροπές Εξόδου Αρθρώσεων (Joint Torques Over Time) ---
    fig1, axes1 = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, tight_layout=True)
    for j, r in enumerate(results):
        tau = r.loads.taus_cycle
        idx_max = int(np.argmax(np.abs(tau)))
        tau_peak_val = float(tau[idx_max])
        tau_rms_val = float(np.sqrt(np.mean(tau ** 2)))

        axes1[j].axvspan(t[0], t_mid, color="#e8f4f8", alpha=0.5, label="Stance Phase" if j == 0 else "")
        axes1[j].axvspan(t_mid, t[-1], color="#fdf2e9", alpha=0.5, label="Swing Phase" if j == 0 else "")
        axes1[j].plot(t, tau, color="#1f77b4", linewidth=1.8, label=f"Torque {j+1} ({r.loads.joint_name})")
        axes1[j].axhline(tau_peak_val, color="r", linestyle="--", linewidth=1.1, label=f"Max: {tau_peak_val:.2f} Nm")
        axes1[j].axhline(tau_rms_val, color="g", linestyle="--", linewidth=1.1, label=f"RMS: {tau_rms_val:.2f} Nm")
        axes1[j].set_ylabel("Torque [Nm]")
        axes1[j].grid(True, alpha=0.35)
        axes1[j].legend(loc="upper right", fontsize=8)

    axes1[-1].set_xlabel("Time [s]")
    fig1.suptitle("Joint Torques Over Time (Flat Trot Walk - Leg 0)", fontsize=12, fontweight="bold")

    # --- FIGURE 2: Γωνιακές Ταχύτητες Εξόδου (Joint Angular Velocities Over Time) ---
    fig2, axes2 = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, tight_layout=True)
    for j, r in enumerate(results):
        omega_rpm = r.loads.omegas_rpm_cycle
        idx_max = int(np.argmax(np.abs(omega_rpm)))
        omega_peak_val = float(omega_rpm[idx_max])
        omega_rms_val = float(np.sqrt(np.mean(omega_rpm ** 2)))

        axes2[j].axvspan(t[0], t_mid, color="#e8f4f8", alpha=0.5, label="Stance Phase" if j == 0 else "")
        axes2[j].axvspan(t_mid, t[-1], color="#fdf2e9", alpha=0.5, label="Swing Phase" if j == 0 else "")
        axes2[j].plot(t, omega_rpm, color="#ff7f0e", linewidth=1.8, label=f"Omega {j+1} ({r.loads.joint_name})")
        axes2[j].axhline(omega_peak_val, color="r", linestyle="--", linewidth=1.1, label=f"Max: {omega_peak_val:.1f} RPM")
        axes2[j].axhline(omega_rms_val, color="g", linestyle="--", linewidth=1.1, label=f"RMS: {omega_rms_val:.1f} RPM")
        axes2[j].set_ylabel("Angular Velocity [RPM]")
        axes2[j].grid(True, alpha=0.35)
        axes2[j].legend(loc="upper right", fontsize=8)

    axes2[-1].set_xlabel("Time [s]")
    fig2.suptitle("Joint Angular Velocities Over Time (Flat Trot Walk - Leg 0)", fontsize=12, fontweight="bold")


def reducer_summary_plots(results: list[ReducerDesignResult]) -> None:
    plot_joint_profiles(results)

    labels = ["Hip Abd/Add\n(Common)", "Hip Flex/Ext\n(Common)", "Knee Flex/Ext"]
    x = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), tight_layout=True)

    # 1. Περιθώρια Αντοχής Χάλυβα (ISO 6336)
    bend_sun = [r.sigma_F_S / r.sigma_FP_S for r in results]
    bend_planet = [r.sigma_F_P / r.sigma_FP_P for r in results]
    pitting = [r.sigma_H_SP / r.sigma_HP_SP for r in results]

    axes[0].bar(x - width, bend_sun, width, label="Bending Sun ($\\sigma_F / \\sigma_{FP}$)")
    axes[0].bar(x, bend_planet, width, label="Bending Planet ($\\sigma_F / \\sigma_{FP}$)")
    axes[0].bar(x + width, pitting, width, label="Pitting ($\\sigma_H / \\sigma_{HP}$)")
    axes[0].axhline(1.0, color="r", linestyle="--", linewidth=1.2, label="Limit (1.0)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Stress Utilization Ratio [-]")
    axes[0].set_title("ISO 6336 Steel Safety Margins")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 2. Μάζα Μειωτήρων ανά Άρθρωση (x4 πόδια)
    red_masses_4 = [4.0 * r.mass_reducer for r in results]
    axes[1].bar(x, red_masses_4, width=0.45, color="steelblue")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Reducer Mass for 4 Legs [kg]")
    axes[1].set_title("Reducer Mass Breakdown (x4 Legs)")
    axes[1].grid(True, alpha=0.3)
    for idx, val in enumerate(red_masses_4):
        axes[1].text(idx, val + 0.08, f"{val:.2f} kg", ha="center", fontsize=9, fontweight="bold")

    # 3. Σύγκριση Πλάτους Δοντιών Χάλυβα vs Πλαστικών (VDI 2736)
    b_steel = [r.b for r in results]
    b_peek = [r.plastic_comparison["PEEK (Victrex 450G)"]["b_mm"] for r in results]
    b_pom = [r.plastic_comparison["POM (Delrin / Ακετάλη)"]["b_mm"] for r in results]

    axes[2].bar(x - width, b_steel, width, label="Steel 16MnCr5", color="#008080")
    axes[2].bar(x, b_peek, width, label="PEEK (VDI 2736)", color="#ff8c00")
    axes[2].bar(x + width, b_pom, width, label="POM (VDI 2736)", color="#cd5c5c")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Required Face Width b [mm]")
    axes[2].set_title("Steel vs. Plastic Gear Width (VDI 2736)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle("Planetary Reducer Sizing & Material Trade-off", fontsize=13, fontweight="bold")


if __name__ == "__main__":
    trot_res = trot_walk()
    inc_res = trot_walk_incline()
    st_res = staircase()
    el_res = elevation()
    res_list = size_all_reducers(trot_res, inc_res, st_res, el_res)
    print_full_report(res_list)
    reducer_summary_plots(res_list)
    plt.show()

