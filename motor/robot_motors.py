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

I_GEARBOX = 18.0
ETA_GEARBOX = 0.90

DUTY_WEIGHTS = {
    'trot_walk': 0.65,
    'trot_walk_incline': 0.15,
    'staircase': 0.05,
    'elevation': 0.05,
    'static_inspect': 0.10
}

SF_MIN = 1.15
JOINTS = ['K1 (HAA)', 'K2 (HFE)', 'K3 (KFE)']


sim_data = {
    'trot_walk': trot_walk(),
    'trot_walk_incline': trot_walk_incline(),
    'elevation': elevation(),
    'staircase': staircase()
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
        n_mx[j] = np.max(omegas_rpm[:, :, j])
        n_rm[j] = np.sqrt(np.mean(omegas_rpm[:, worst_leg, j] ** 2))
        p_av[j] = np.mean(power[:, worst_leg, j])

    scen_T_rms[name] = t_rms
    scen_T_peak[name] = t_pk
    scen_n_max[name] = n_mx
    scen_n_rms[name] = n_rm
    scen_P_avg[name] = p_av

T_static = np.max(np.abs(sim_data['elevation'].taus[-1, :, :]), axis=0)

T_out_rms = np.sqrt(
    DUTY_WEIGHTS['trot_walk'] * scen_T_rms['trot_walk'] ** 2
    + DUTY_WEIGHTS['trot_walk_incline'] * scen_T_rms['trot_walk_incline'] ** 2
    + DUTY_WEIGHTS['staircase'] * scen_T_rms['staircase'] ** 2
    + DUTY_WEIGHTS['elevation'] * scen_T_rms['elevation'] ** 2
    + DUTY_WEIGHTS['static_inspect'] * T_static ** 2
)
T_out_peak = np.max(list(scen_T_peak.values()), axis=0)
n_out_max = np.max(list(scen_n_max.values()), axis=0)
n_out_rms = np.sqrt(sum(DUTY_WEIGHTS[s] * scen_n_rms[s] ** 2 for s in sim_data))
P_out_avg = sum(DUTY_WEIGHTS[s] * scen_P_avg[s] for s in sim_data)


T_m_rms = T_out_rms / (I_GEARBOX * ETA_GEARBOX)
T_m_peak = T_out_peak / (I_GEARBOX * ETA_GEARBOX)
n_m_max = n_out_max * I_GEARBOX
n_m_rms = n_out_rms * I_GEARBOX
P_m_avg = P_out_avg / ETA_GEARBOX

crit_j = int(np.argmax(T_m_rms))
T_rms_design = np.max(T_m_rms)
T_peak_design = np.max(T_m_peak)
n_max_design = np.max(n_m_max)


MOTOR_CATALOG = [
    {'model': 'TQ-RoboDrive ILM70x18',  'Pr': 277, 'Tr': 1.25, 'Tmax': 4.15,  'nmax': 2110, 'Ir': 6.7,  'kT': 0.188, 'RTT': 0.520, 'Dout': 70,  'Din': 41, 'Lax': 31.3, 'mass': 0.36, 'J': 0.31e-4, 'R_th': 2.20},
    {'model': 'TQ-RoboDrive ILM85x13',  'Pr': 443, 'Tr': 1.44, 'Tmax': 4.66,  'nmax': 2938, 'Ir': 10.8, 'kT': 0.134, 'RTT': 0.220, 'Dout': 85,  'Din': 52, 'Lax': 27.3, 'mass': 0.40, 'J': 0.61e-4, 'R_th': 1.95},
    {'model': 'TQ-RoboDrive ILM85x23',  'Pr': 465, 'Tr': 2.57, 'Tmax': 8.30,  'nmax': 1728, 'Ir': 11.3, 'kT': 0.229, 'RTT': 0.340, 'Dout': 85,  'Din': 52, 'Lax': 37.3, 'mass': 0.62, 'J': 1.05e-4, 'R_th': 1.55},
    {'model': 'TQ-RoboDrive ILM85x26',  'Pr': 470, 'Tr': 2.90, 'Tmax': 9.37,  'nmax': 1560, 'Ir': 11.5, 'kT': 0.253, 'RTT': 0.320, 'Dout': 85,  'Din': 52, 'Lax': 40.3, 'mass': 0.67, 'J': 1.20e-4, 'R_th': 1.45},
    {'model': 'TQ-RoboDrive ILM115x25', 'Pr': 570, 'Tr': 3.90, 'Tmax': 12.70, 'nmax': 1400, 'Ir': 14.1, 'kT': 0.281, 'RTT': 0.140, 'Dout': 115, 'Din': 74, 'Lax': 39.5, 'mass': 1.07, 'J': 3.30e-4, 'R_th': 1.15},
    {'model': 'TQ-RoboDrive ILM115x50', 'Pr': 790, 'Tr': 7.40, 'Tmax': 24.40, 'nmax': 1150, 'Ir': 26.6, 'kT': 0.281, 'RTT': 0.056, 'Dout': 115, 'Din': 74, 'Lax': 64.5, 'mass': 1.94, 'J': 6.60e-4, 'R_th': 0.85},
]

motor = None
for m in MOTOR_CATALOG:
    I_rms_test = T_rms_design / m['kT']
    ke_test = (2.0 / np.sqrt(3.0)) * m['kT']
    U_req = ke_test * (n_max_design * 2 * np.pi / 60.0) + (np.sqrt(3.0) / 2.0) * I_rms_test * m['RTT']
    P_loss = 0.75 * (I_rms_test ** 2) * m['RTT'] + 0.03 * m['Pr'] * (n_m_rms[crit_j] / m['nmax'])
    T_wind = T_AMB_MAX + P_loss * m['R_th']

    if (m['Tr'] >= SF_MIN * T_rms_design and
        m['Tmax'] >= SF_MIN * T_peak_design and
        m['nmax'] >= SF_MIN * n_max_design and
        U_req <= U_BUS and
        T_wind <= T_WINDING_MAX):
        motor = m
        break

if motor is None:
    raise RuntimeError("Δεν βρέθηκε κατάλληλος κινητήρας. Αυξήστε το I_GEARBOX.")

I_rms = T_m_rms / motor['kT']
I_peak = T_m_peak / motor['kT']
P_loss_joints = 0.75 * (I_rms ** 2) * motor['RTT'] + 0.03 * motor['Pr'] * (n_m_rms / motor['nmax'])
T_winding = T_AMB_MAX + P_loss_joints * motor['R_th']

P_elec_12 = 4.0 * np.sum(P_m_avg + P_loss_joints)
P_total_avg = P_elec_12 + 70.0
E_batt_Wh = (P_total_avg * T_MISSION_HOURS) / 0.85
m_batt_kg = E_batt_Wh / 180.0


print("\n" + "=" * 68)
print(f"  ΕΠΙΛΕΓΜΕΝΟΣ ΚΙΝΗΤΗΡΑΣ (12 ΙΔΙΟΙ): {motor['model']} (48V)")
print("=" * 68)
print(f"Μάζα μοντέλου: {M_SIM_TOTAL:.1f} kg | Μειωτήρας: i = {I_GEARBOX:.0f}:1 (η = {ETA_GEARBOX*100:.0f}%)\n")

print(f"{'Άρθρωση':<12s} | {'Tm,rms [Nm]':>11s} | {'Tm,pk [Nm]':>10s} | {'n_max [rpm]':>11s} | {'Θερμ. @30°C':>11s}")
print("-" * 68)
for j in range(3):
    print(f"{JOINTS[j]:<12s} | {T_m_rms[j]:11.2f} | {T_m_peak[j]:10.2f} | {n_m_max[j]:11.0f} | {T_winding[j]:9.1f} °C")
print("-" * 68)

print(f"\nΣυντελεστές Ασφαλείας (στη δυσμενέστερη άρθρωση {JOINTS[crit_j]}):")
print(f"  • Συνεχής Ροπή (Tr = {motor['Tr']:.2f} Nm)   : SF = {motor['Tr']/T_rms_design:.2f}")
print(f"  • Ροπή Αιχμής  (Tmax = {motor['Tmax']:.2f} Nm) : SF = {motor['Tmax']/T_peak_design:.2f}")
print(f"  • Στροφές      (nmax = {motor['nmax']:.0f} rpm): SF = {motor['nmax']/n_max_design:.2f}")

print(f"\nΔιαστάσεις & Μάζα (για σχεδιασμό μειωτήρα/περιβλήματος):")
print(f"  • Διάμετρος στάτη / οπής ρότορα : Ø{motor['Dout']} mm / Ø{motor['Din']} mm")
print(f"  • Αξονικό μήκος / Μάζα ανά κιν. : {motor['Lax']} mm / {motor['mass']:.2f} kg (12 κιν.: {12*motor['mass']:.2f} kg)")

print(f"\nΕνέργεια & Περιβάλλον CERN LHC:")
print(f"  • Μέση ισχύς (12 κιν. + ηλ/νικά): {P_total_avg:.1f} W")
print(f"  • Μπαταρία για 180 min          : {E_batt_Wh:.0f} Wh ({E_batt_Wh/U_BUS:.1f} Ah @48V, ~{m_batt_kg:.1f} kg)")
print("  • Ψύξη & Ακτινοβολία            : Παθητική ψύξη (IP65, χωρίς ανεμιστήρα),")
print("                                    εποξειδική μόνωση (χωρίς PTFE), Resolver/Hall.")
print("=" * 68)


plt.rcParams['font.size'] = 10

fig1, ax1 = plt.subplots(figsize=(8.5, 5.2), facecolor='w')

n_vec = np.linspace(0, motor['nmax'], 200)
ke = (2.0 / np.sqrt(3.0)) * motor['kT']
I_lim = np.maximum(0.0, (U_BUS - ke * (n_vec * 2 * np.pi / 60.0)) / ((np.sqrt(3.0) / 2.0) * motor['RTT']))
T_lim = np.minimum(motor['Tmax'], motor['kT'] * I_lim)

ax1.fill_between(n_vec, 0, np.minimum(motor['Tr'], T_lim), color='#d4edda', alpha=0.7, label='Ζώνη Συνεχούς Λειτουργίας (Ασφαλής Θερμικά)')
ax1.fill_between(n_vec, np.minimum(motor['Tr'], T_lim), T_lim, color='#cce5ff', alpha=0.6, label='Ζώνη Στιγμιαίας Αιχμής (48 V)')
ax1.plot(n_vec, T_lim, color='#004085', linewidth=2.2)
ax1.axhline(motor['Tr'], color='#155724', linestyle='--', linewidth=1.8)

ax1.scatter(n_m_rms, T_m_rms, color='#155724', s=80, zorder=5, label='Απαίτηση Συνεχούς Λειτουργίας (RMS)')
ax1.scatter(n_m_max, T_m_peak, color='#c82333', marker='^', s=95, zorder=5, label='Απαίτηση Μέγιστης Αιχμής (Peak)')

for j in range(3):
    ax1.annotate(f"K{j+1}", (n_m_rms[j], T_m_rms[j]), xytext=(8, 6), textcoords='offset points', fontweight='bold', color='#155724')
    ax1.annotate(f"K{j+1}", (n_m_max[j], T_m_peak[j]), xytext=(8, 4), textcoords='offset points', fontweight='bold', color='#c82333')

ax1.set_title(f"Έλεγχος Λειτουργίας Κινητήρα: {motor['model']}", fontweight='bold')
ax1.set_xlabel('Στροφές Κινητήρα [rpm]', fontweight='bold')
ax1.set_ylabel('Ροπή Κινητήρα [Nm]', fontweight='bold')
ax1.set_xlim(0, motor['nmax'] * 1.08)
ax1.set_ylim(0, motor['Tmax'] * 1.15)
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.legend(loc='upper right', frameon=True)
fig1.tight_layout()


fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10, 4.6), facecolor='w')

bars1 = ax_l.bar(JOINTS, T_m_rms, color=['#5bc0de', '#337ab7', '#025aa5'], width=0.5)
ax_l.axhline(motor['Tr'], color='#c82333', linestyle='--', linewidth=2.0, label=f"Όριο Κινητήρα: {motor['Tr']:.2f} Nm")
ax_l.set_title('Συνεχής Ροπή (Mission RMS)', fontweight='bold')
ax_l.set_ylabel('Ροπή στον Άξονα Κινητήρα [Nm]', fontweight='bold')
ax_l.set_ylim(0, motor['Tr'] * 1.25)
ax_l.grid(True, axis='y', linestyle=':', alpha=0.5)
ax_l.legend(loc='upper left')
for bar in bars1:
    h = bar.get_height()
    ax_l.text(bar.get_x() + bar.get_width()/2, h + 0.07, f"{h:.2f} Nm", ha='center', fontweight='bold')

bars2 = ax_r.bar(JOINTS, T_m_peak, color=['#f0ad4e', '#ec971f', '#d9534f'], width=0.5)
ax_r.axhline(motor['Tmax'], color='#c82333', linestyle='--', linewidth=2.0, label=f"Όριο Κινητήρα: {motor['Tmax']:.2f} Nm")
ax_r.set_title('Μέγιστη Ροπή Αιχμής (Global Peak)', fontweight='bold')
ax_r.set_ylabel('Ροπή στον Άξονα Κινητήρα [Nm]', fontweight='bold')
ax_r.set_ylim(0, motor['Tmax'] * 1.25)
ax_r.grid(True, axis='y', linestyle=':', alpha=0.5)
ax_r.legend(loc='upper left')
for bar in bars2:
    h = bar.get_height()
    ax_r.text(bar.get_x() + bar.get_width()/2, h + 0.20, f"{h:.2f} Nm", ha='center', fontweight='bold')

fig2.suptitle(f"Περιθώρια Ασφαλείας Κινητήρα ({motor['model']})", fontweight='bold', fontsize=12)
fig2.tight_layout()

plt.show()