# ΥΠΟΛΟΓΙΣΜΟΙ ΚΑΙ ΕΠΙΛΟΓΗ ΗΛΕΚΤΡΟΚΙΝΗΤΗΡΩΝ

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamic_analysis.scenarios import trot_walk, trot_walk_incline, elevation, staircase


M_SIM_TOTAL = 39.8
U_BUS = 48.0
T_AMB_MAX = 30.0
T_WINDING_MAX = 120.0
T_MISSION_HOURS = 3.0
L_H_TOTAL = 2 * T_MISSION_HOURS * 365 * 5

I_GEARBOX = np.array([10.154, 10.154, 10.500])
ETA_GEARBOX = np.array([0.9646, 0.9646, 0.9682])

DUTY_WEIGHTS = {
    'flat': 0.70,
    'slope': 0.15,
    'step': 0.05,
    'stand': 0.10
}

JOINTS = ['K1 (HAA)', 'K2 (HFE)', 'K3 (KFE)']


sim_data = {
    'flat': trot_walk(),
    'slope': trot_walk_incline(),
    'step': staircase(),
    'stand': elevation()
}

scen_T_rms = {}
scen_T_peak = {}
scen_n_max = {}
scen_n_rms = {}
scen_P_avg = {}

for name, res in sim_data.items():
    taus = res.taus
    omegas_rad = res.thetas_dot
    omegas_rpm = np.abs(omegas_rad) * (30.0 / np.pi)
    power = np.abs(taus * omegas_rad)

    t_rms, t_pk, n_mx, n_rm, p_av = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for j in range(3):
        rms_legs = np.sqrt(np.mean(taus[:, :, j] ** 2, axis=0))
        worst_leg = int(np.argmax(rms_legs))

        t_rms[j] = rms_legs[worst_leg]
        t_pk[j] = np.max(np.abs(taus[:, :, j]))
        if name == 'stand':
            n_mx[j] = 0.0
            n_rm[j] = 0.0
            p_av[j] = 0.0
        else:
            n_mx[j] = np.max(omegas_rpm[:, :, j])
            n_rm[j] = np.max(np.sqrt(np.mean(omegas_rpm[:, :, j] ** 2, axis=0)))
            p_av[j] = np.mean(power[:, worst_leg, j])

    scen_T_rms[name] = t_rms
    scen_T_peak[name] = t_pk
    scen_n_max[name] = n_mx
    scen_n_rms[name] = n_rm
    scen_P_avg[name] = p_av

T_out_rms = np.sqrt(sum(DUTY_WEIGHTS[s] * scen_T_rms[s] ** 2 for s in sim_data))
T_out_peak = np.max(list(scen_T_peak.values()), axis=0)
n_out_max = np.max(list(scen_n_max.values()), axis=0)
n_out_rms = np.sqrt(sum(DUTY_WEIGHTS[s] * scen_n_rms[s] ** 2 for s in ('flat', 'slope', 'step')))
P_out_avg = sum(DUTY_WEIGHTS[s] * scen_P_avg[s] for s in ('flat', 'slope', 'step'))


T_m_rms = T_out_rms / (I_GEARBOX * ETA_GEARBOX)
T_m_peak = T_out_peak / (I_GEARBOX * ETA_GEARBOX)
n_m_max = n_out_max * I_GEARBOX
n_m_rms = n_out_rms * I_GEARBOX
P_m_avg = P_out_avg / ETA_GEARBOX


MOTOR_CATALOG = [
    {'model': 'TQ-RoboDrive ILM70x18',  'Pr': 277, 'Tr': 1.25, 'Tmax': 4.15,  'nmax': 2110, 'Ir': 6.7,  'kT': 0.188, 'RTT': 0.520, 'Dout': 70,  'Din': 41, 'Lax': 31.3, 'mass': 0.36, 'J': 0.31e-4, 'R_th': 2.20},
    {'model': 'TQ-RoboDrive ILM85x13',  'Pr': 443, 'Tr': 1.44, 'Tmax': 4.66,  'nmax': 2938, 'Ir': 10.8, 'kT': 0.134, 'RTT': 0.220, 'Dout': 85,  'Din': 52, 'Lax': 27.3, 'mass': 0.40, 'J': 0.61e-4, 'R_th': 1.95},
    {'model': 'TQ-RoboDrive ILM85x23',  'Pr': 465, 'Tr': 2.57, 'Tmax': 8.30,  'nmax': 1728, 'Ir': 11.3, 'kT': 0.229, 'RTT': 0.340, 'Dout': 85,  'Din': 52, 'Lax': 37.3, 'mass': 0.62, 'J': 1.05e-4, 'R_th': 1.55},
    {'model': 'TQ-RoboDrive ILM85x26',  'Pr': 470, 'Tr': 2.90, 'Tmax': 9.37,  'nmax': 1560, 'Ir': 11.5, 'kT': 0.253, 'RTT': 0.320, 'Dout': 85,  'Din': 52, 'Lax': 40.3, 'mass': 0.67, 'J': 1.20e-4, 'R_th': 1.45},
    {'model': 'TQ-RoboDrive ILM115x25', 'Pr': 570, 'Tr': 3.90, 'Tmax': 12.70, 'nmax': 1400, 'Ir': 14.1, 'kT': 0.281, 'RTT': 0.140, 'Dout': 115, 'Din': 74, 'Lax': 39.5, 'mass': 1.07, 'J': 3.30e-4, 'R_th': 1.15},
    {'model': 'TQ-RoboDrive ILM115x50', 'Pr': 790, 'Tr': 7.40, 'Tmax': 24.40, 'nmax': 1150, 'Ir': 26.6, 'kT': 0.281, 'RTT': 0.056, 'Dout': 115, 'Din': 74, 'Lax': 64.5, 'mass': 1.94, 'J': 6.60e-4, 'R_th': 0.85},
]


def select_motor(t_rms_req, t_peak_req, n_max_req, n_rms_req):
    for m in MOTOR_CATALOG:
        i_rms_t = t_rms_req / m['kT']
        ke_t = (2.0 / np.sqrt(3.0)) * m['kT']
        u_req = ke_t * (n_max_req * 2 * np.pi / 60.0) + (np.sqrt(3.0) / 2.0) * i_rms_t * m['RTT']
        p_loss = 0.75 * (i_rms_t ** 2) * m['RTT'] + 0.03 * m['Pr'] * (n_rms_req / m['nmax'])
        t_wind = T_AMB_MAX + p_loss * m['R_th']

        if (m['Tr'] >= t_rms_req and
            m['Tmax'] >= 1.10 * t_peak_req and
            m['nmax'] >= 1.15 * n_max_req and
            u_req <= U_BUS and
            t_wind <= T_WINDING_MAX):
            return m
    raise RuntimeError("Δεν βρέθηκε κατάλληλος κινητήρας στον κατάλογο.")


motor_hip = select_motor(max(T_m_rms[0], T_m_rms[1]), max(T_m_peak[0], T_m_peak[1]), max(n_m_max[0], n_m_max[1]), max(n_m_rms[0], n_m_rms[1]))
motor_knee = select_motor(T_m_rms[2], T_m_peak[2], n_m_max[2], n_m_rms[2])
motors = [motor_hip, motor_hip, motor_knee]

I_rms = np.array([T_m_rms[j] / motors[j]['kT'] for j in range(3)])
I_peak = np.array([T_m_peak[j] / motors[j]['kT'] for j in range(3)])
P_loss_joints = np.array([
    0.75 * (I_rms[j] ** 2) * motors[j]['RTT'] + 0.03 * motors[j]['Pr'] * (n_m_rms[j] / motors[j]['nmax'])
    for j in range(3)
])
T_winding = np.array([T_AMB_MAX + P_loss_joints[j] * motors[j]['R_th'] for j in range(3)])

P_elec_12 = 4.0 * np.sum(P_m_avg + P_loss_joints)
P_total_avg = P_elec_12 + 70.0
E_batt_Wh = (P_total_avg * T_MISSION_HOURS) / 0.85
m_batt_kg = E_batt_Wh / 180.0
m_motors_12 = 8.0 * motor_hip['mass'] + 4.0 * motor_knee['mass']


print("\n" + "=" * 76)
print("  ΕΠΙΛΕΓΜΕΝΟΙ ΚΙΝΗΤΗΡΕΣ (ΕΝΙΑΙΑ ΣΕΙΡΑ TQ-RoboDrive ILM, 48V)")
print("=" * 76)
print(f"Μάζα μοντέλου: {M_SIM_TOTAL:.1f} kg | Διάρκεια ζωής: L_h = {L_H_TOTAL:,.0f} h")
print(f"  • Ισχίο K1 & K2 (8 τεμ.) : {motor_hip['model']} (i = {I_GEARBOX[0]:.3f}, η = {ETA_GEARBOX[0]*100:.2f}%)")
print(f"  • Γόνατο K3     (4 τεμ.) : {motor_knee['model']} (i = {I_GEARBOX[2]:.3f}, η = {ETA_GEARBOX[2]*100:.2f}%)\n")

print(f"{'Άρθρωση':<10s} | {'Μοντέλο':<11s} | {'Tm,rms [Nm]':>11s} | {'Tm,pk [Nm]':>10s} | {'n_max [rpm]':>11s} | {'Θερμ. @30°C':>11s}")
print("-" * 76)
for j in range(3):
    short_name = motors[j]['model'].replace('TQ-RoboDrive ', '')
    print(f"{JOINTS[j]:<10s} | {short_name:<11s} | {T_m_rms[j]:11.2f} | {T_m_peak[j]:10.2f} | {n_m_max[j]:11.0f} | {T_winding[j]:9.1f} °C")
print("-" * 76)

print("\nΣυντελεστές Ασφαλείας ανά Άρθρωση (Συνεχής Ροπή / Αιχμή / Στροφές):")
for j in range(3):
    sf_rms = motors[j]['Tr'] / T_m_rms[j]
    sf_pk = motors[j]['Tmax'] / T_m_peak[j]
    sf_sp = f"{motors[j]['nmax'] / n_m_max[j]:.2f}" if n_m_max[j] > 0 else "∞"
    print(f"  • {JOINTS[j]}: SF_rms = {sf_rms:.2f} | SF_peak = {sf_pk:.2f} | SF_speed = {sf_sp}")

print("\nΔιαστάσεις & Μάζα (για σχεδιασμό μειωτήρα/περιβλήματος):")
print(f"  • {motor_hip['model']} (x8)  : Ø{motor_hip['Dout']} / Ø{motor_hip['Din']} mm, L = {motor_hip['Lax']} mm, m = {motor_hip['mass']:.2f} kg")
print(f"  • {motor_knee['model']} (x4) : Ø{motor_knee['Dout']} / Ø{motor_knee['Din']} mm, L = {motor_knee['Lax']} mm, m = {motor_knee['mass']:.2f} kg")
print(f"  • Συνολική μάζα 12 κινητήρων     : {m_motors_12:.2f} kg")

print("\nΕνέργεια & Περιβάλλον CERN LHC:")
print(f"  • Μέση ισχύς (12 κιν. + ηλ/νικά) : {P_total_avg:.1f} W")
print(f"  • Μπαταρία για 180 min           : {E_batt_Wh:.0f} Wh ({E_batt_Wh/U_BUS:.1f} Ah @48V, ~{m_batt_kg:.1f} kg)")
print("  • Ψύξη & Ακτινοβολία             : Παθητική ψύξη (IP65, χωρίς ανεμιστήρα),")
print("                                     εποξειδική μόνωση (χωρίς PTFE), Resolver/Hall.")
print("=" * 76)


plt.rcParams['font.size'] = 10

for m_sel, j_indices, title_lbl in [
    (motor_hip, [0, 1], f"Φάκελος Λειτουργίας Ισχίου (K1 & K2): {motor_hip['model']} (48 V)"),
    (motor_knee, [2], f"Φάκελος Λειτουργίας Γονάτου (K3): {motor_knee['model']} (48 V)")
]:
    fig, ax = plt.subplots(figsize=(8.0, 5.0), facecolor='w')
    n_vec = np.linspace(0, m_sel['nmax'], 200)
    ke = (2.0 / np.sqrt(3.0)) * m_sel['kT']
    I_lim = np.maximum(0.0, (U_BUS - ke * (n_vec * 2 * np.pi / 60.0)) / ((np.sqrt(3.0) / 2.0) * m_sel['RTT']))
    T_lim = np.minimum(m_sel['Tmax'], m_sel['kT'] * I_lim)

    ax.fill_between(n_vec, 0, np.minimum(m_sel['Tr'], T_lim), color='#d4edda', alpha=0.7, label='Ζώνη Συνεχούς Λειτουργίας')
    ax.fill_between(n_vec, np.minimum(m_sel['Tr'], T_lim), T_lim, color='#cce5ff', alpha=0.6, label='Ζώνη Στιγμιαίας Αιχμής (48 V)')
    ax.plot(n_vec, T_lim, color='#004085', linewidth=2.0)
    ax.axhline(m_sel['Tr'], color='#155724', linestyle='--', linewidth=1.8)

    ax.scatter(n_m_rms[j_indices], T_m_rms[j_indices], color='#155724', s=80, zorder=5, label='Απαίτηση RMS')
    ax.scatter(n_m_max[j_indices], T_m_peak[j_indices], color='#c82333', marker='^', s=95, zorder=5, label='Απαίτηση Peak')

    for j in j_indices:
        ax.annotate(f"K{j+1}", (n_m_rms[j], T_m_rms[j]), xytext=(8, 6), textcoords='offset points', fontweight='bold', color='#155724')
        ax.annotate(f"K{j+1}", (n_m_max[j], T_m_peak[j]), xytext=(8, 4), textcoords='offset points', fontweight='bold', color='#c82333')

    ax.set_title(title_lbl, fontweight='bold')
    ax.set_xlabel('Στροφές Κινητήρα [rpm]', fontweight='bold')
    ax.set_ylabel('Ροπή Κινητήρα [Nm]', fontweight='bold')
    ax.set_xlim(0, m_sel['nmax'] * 1.08)
    ax.set_ylim(0, m_sel['Tmax'] * 1.15)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=8.5, frameon=True)
    fig.tight_layout()


x = np.arange(3)
w = 0.35
Tr_limits = np.array([m['Tr'] for m in motors])
Tmax_limits = np.array([m['Tmax'] for m in motors])

fig3, ax_l = plt.subplots(figsize=(7.5, 4.8), facecolor='w')
b1_req = ax_l.bar(x - w/2, T_m_rms, width=w, color='#337ab7', label='Απαίτηση (Mission RMS)')
b1_lim = ax_l.bar(x + w/2, Tr_limits, width=w, color='#a8d5ba', edgecolor='#155724', label='Όριο Κινητήρα (Tr)')
ax_l.set_xticks(x)
ax_l.set_xticklabels(JOINTS, fontweight='bold')
ax_l.set_title('Συνεχής Ροπή (Mission RMS vs Tr)', fontweight='bold')
ax_l.set_ylabel('Ροπή στον Άξονα Κινητήρα [Nm]', fontweight='bold')
ax_l.set_ylim(0, np.max(Tr_limits) * 1.22)
ax_l.grid(True, axis='y', linestyle=':', alpha=0.5)
ax_l.legend(loc='upper left', fontsize=8.5)
for bars in (b1_req, b1_lim):
    for bar in bars:
        h = bar.get_height()
        ax_l.text(bar.get_x() + bar.get_width()/2, h + 0.08, f"{h:.2f}", ha='center', fontsize=8.5, fontweight='bold')
fig3.tight_layout()

fig4, ax_r = plt.subplots(figsize=(7.5, 4.8), facecolor='w')
b2_req = ax_r.bar(x - w/2, T_m_peak, width=w, color='#d9534f', label='Απαίτηση (Global Peak)')
b2_lim = ax_r.bar(x + w/2, Tmax_limits, width=w, color='#f8d7da', edgecolor='#c82333', label='Όριο Κινητήρα (Tmax)')
ax_r.set_xticks(x)
ax_r.set_xticklabels(JOINTS, fontweight='bold')
ax_r.set_title('Μέγιστη Ροπή Αιχμής (Peak vs Tmax)', fontweight='bold')
ax_r.set_ylabel('Ροπή στον Άξονα Κινητήρα [Nm]', fontweight='bold')
ax_r.set_ylim(0, np.max(Tmax_limits) * 1.22)
ax_r.grid(True, axis='y', linestyle=':', alpha=0.5)
ax_r.legend(loc='upper left', fontsize=8.5)
for bars in (b2_req, b2_lim):
    for bar in bars:
        h = bar.get_height()
        ax_r.text(bar.get_x() + bar.get_width()/2, h + 0.25, f"{h:.2f}", ha='center', fontsize=8.5, fontweight='bold')
fig4.tight_layout()

plt.show()