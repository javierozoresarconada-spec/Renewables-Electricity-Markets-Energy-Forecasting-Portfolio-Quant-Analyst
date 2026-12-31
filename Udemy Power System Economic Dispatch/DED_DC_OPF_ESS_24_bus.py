################################################
# Date: 27/12/2026
# Author: Javier Ozores Arconada
# Course: Power System Economic Dispatch, storage & carbon modeling (BESS)

# %% OBJECTIVE
# Solve an economic dispatch with energy storage in a 24-bus grid.
################################################

################################################
# %% Import packages
################################################

from pyomo.environ import *
from math import pi
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
import warnings
import highspy
warnings.filterwarnings('ignore')

################################################
# %% INPUTS
################################################

# %% CONSTANTS:

Sbase = 100  # MVA
VOLL = 10000  # Value of lost load. €10,000 / MWh
VOLW = 50  # Value of wind curtailment €/MWh
eta_c = 0.95
eta_d = 0.9
storage_pos=1 # 1: ESS are included, 0: not included

# %% GENERATOR DATA

GD = {
    ('g1', 'Pmax'): 400,  # MW
    ('g1', 'Pmin'): 100,  # MW
    ('g1', 'b'): 5.47,  # €/MW
    ('g1', 'RU'): 47,  # MW/h
    ('g1', 'RD'): 47,  # MW/h

    ('g2', 'Pmax'): 400,
    ('g2', 'Pmin'): 100,
    ('g2', 'b'): 5.47,
    ('g2', 'RU'): 47,
    ('g2', 'RD'): 47,

    ('g3', 'Pmax'): 152,
    ('g3', 'Pmin'): 30.4,
    ('g3', 'b'): 13.32,
    ('g3', 'RU'): 14,
    ('g3', 'RD'): 14,

    ('g4', 'Pmax'): 152,
    ('g4', 'Pmin'): 30.4,
    ('g4', 'b'): 13.32,
    ('g4', 'RU'): 14,
    ('g4', 'RD'): 14,

    ('g5', 'Pmax'): 155,
    ('g5', 'Pmin'): 54.25,
    ('g5', 'b'): 16,
    ('g5', 'RU'): 21,
    ('g5', 'RD'): 21,

    ('g6', 'Pmax'): 155,
    ('g6', 'Pmin'): 54.25,
    ('g6', 'b'): 10.52,
    ('g6', 'RU'): 21,
    ('g6', 'RD'): 21,

    ('g7', 'Pmax'): 310,
    ('g7', 'Pmin'): 108.5,
    ('g7', 'b'): 10.52,
    ('g7', 'RU'): 21,
    ('g7', 'RD'): 21,

    ('g8', 'Pmax'): 350,
    ('g8', 'Pmin'): 140,
    ('g8', 'b'): 10.89,
    ('g8', 'RU'): 28,
    ('g8', 'RD'): 28,

    ('g9', 'Pmax'): 350,
    ('g9', 'Pmin'): 75,
    ('g9', 'b'): 20.7,
    ('g9', 'RU'): 49,
    ('g9', 'RD'): 49,

    ('g10', 'Pmax'): 591,
    ('g10', 'Pmin'): 206.85,
    ('g10', 'b'): 20.93,
    ('g10', 'RU'): 21,
    ('g10', 'RD'): 21,

    ('g11', 'Pmax'): 60,
    ('g11', 'Pmin'): 12,
    ('g11', 'b'): 26.11,
    ('g11', 'RU'): 7,
    ('g11', 'RD'): 7,

    ('g12', 'Pmax'): 300,
    ('g12', 'Pmin'): 0,
    ('g12', 'b'): 0,
    ('g12', 'RU'): 35,
    ('g12', 'RD'): 35,
}

# %% WIND AND LOAD AVAILABILITIES

#   w: wind availability/factor
#   d: load factor representing the demand availability

WD = {
    't1': {'w': 0.0786666666666667, 'd': 0.684511335492475},
    't2': {'w': 0.0866666666666667, 'd': 0.644122690036197},
    't3': {'w': 0.117333333333333, 'd': 0.61306915602972},
    't4': {'w': 0.258666666666667, 'd': 0.599733282530006},
    't5': {'w': 0.361333333333333, 'd': 0.588874071251667},
    't6': {'w': 0.566666666666667, 'd': 0.5980186702229},
    't7': {'w': 0.650666666666667, 'd': 0.5980186702229},
    't8': {'w': 0.566666666666667, 'd': 0.651743189178891},
    't9': {'w': 0.484, 'd': 0.706039245570585},
    't10': {'w': 0.548, 'd': 0.787007048961707},
    't11': {'w': 0.757333333333333, 'd': 0.839016955610593},
    't12': {'w': 0.710666666666667, 'd': 0.852733854067441},
    't13': {'w': 0.870666666666667, 'd': 0.870642027052772},
    't14': {'w': 0.932, 'd': 0.834254143646409},
    't15': {'w': 0.966666666666667, 'd': 0.816536483139646},
    't16': {'w': 1, 'd': 0.819394170318156},
    't17': {'w': 0.869333333333333, 'd': 0.874071251666984},
    't18': {'w': 0.665333333333333, 'd': 1},
    't19': {'w': 0.656 , 'd': 0.983615926843208},
    't20': {'w': 0.561333333333333, 'd': 0.936368832158506},
    't21': {'w': 0.565333333333333, 'd': 0.887597637645266},
    't22': {'w': 0.556, 'd': 0.809297008954087},
    't23': {'w': 0.724, 'd': 0.74585635359116},
    't24': {'w': 0.84, 'd': 0.733473042484283}
}

################################################
# %% MODEL
################################################

# Create the model
model=ConcreteModel()
model.name="multi-period ESS integrated DC-OPF"

# Define the time periods
t_hours = ['t1', 't2','t3','t4','t5','t6','t7','t8','t9','t10','t11','t12','t13','t14','t15','t16','t17','t18','t19',
           't20','t21','t22','t23','t24']
model.t=Set(initialize=t_hours)

# Define the bus bars
model.bus=RangeSet(1,24) # There are 24 buses
model.node=RangeSet(1,24) # There are 24 nodes

# Define the generators
list_gens=[f'g{i}' for i in range(1,13)]
model.Gen=Set(initialize=list_gens)

# Define the slack bus
model.slack=Set(initialize=[13]) # so a list with 1 value equal to 13

# Connection between generators:
#
# Whole Dict with all associations
GB={(bus, gen): 0 for bus in model.bus for gen in model.Gen} # Whole Dict with all associations
#
# Now we establish the node/bus for each generator
GB_data = {(18, 'g1'): 1,(21, 'g2'): 1,(1, 'g3'): 1,(2, 'g4'): 1,(15, 'g5'): 1,(16, 'g6'): 1,(23, 'g7'): 1,(23, 'g8'): 1,
    (7,  'g9'): 1,(13, 'g10'): 1,(15, 'g11'): 1,(22, 'g12'): 1,}
#
# Now update GB: 1:bus and generator are connected; 0: they are not
GB.update(GB_data)

# Demand per bus [MW]
BusData={bus: {'pd':0} for bus in model.bus} # Initialize it
BusDataFilled={
    1: {'pd': 108},
    2: {'pd': 97},
    3: {'pd': 180},
    4: {'pd': 74},
    5: {'pd': 71},
    6: {'pd': 136},
    7: {'pd': 125},
    8: {'pd': 171},
    9: {'pd': 175},
    10: {'pd': 195},
    13: {'pd': 265},
    14: {'pd': 194},
    15: {'pd': 317},
    16: {'pd': 100},
    18: {'pd': 333},
    19: {'pd': 181},
    20: {'pd': 128},
}
BusData.update(BusDataFilled)

# Wind capacity per bus [MW]
Wcap_data={bus:0 for bus in model.bus} # Initialize it
Wcap_data[8]=200
Wcap_data[19]=150
Wcap_data[21]=100

# SOCmax: Maximum State of Charge [MW]
SOCMax={bus:0 for bus in model.bus} # Initialize it
SOCMax[19]=200
SOCMax[21]=100

# SOC0: Initial State of Charge [MW]
SOC0={bus: 0.2*SOCMax[bus]/Sbase for bus in model.bus}

# Transmission lines: we define how buses are connected to each other
# x: reactance [per unit value]
# b: susceptance [per unit value]
# Limit: in [MVA], so if the power flows through the line, this is the limit due to the thermal limitations per line
branch_data = {
    (1, 2): {'x': 0.0139, 'b': 0.4611, 'Limit': 175},
    (1, 3): {'x': 0.2112, 'b': 0.0572, 'Limit': 175},
    (1, 5): {'x': 0.0845, 'b': 0.0229, 'Limit': 175},
    (2, 4): {'x': 0.1267, 'b': 0.0343, 'Limit': 175},
    (2, 6): {'x': 0.1920, 'b': 0.0520, 'Limit': 175},
    (3, 9): {'x': 0.1190, 'b': 0.0322, 'Limit': 175},
    (3, 24): {'x': 0.0839, 'b': 0.0000, 'Limit': 400},
    (4, 9): {'x': 0.1037, 'b': 0.0281, 'Limit': 175},
    (5, 10): {'x': 0.0883, 'b': 0.0239, 'Limit': 175},
    (6, 10): {'x': 0.0605, 'b': 2.4590, 'Limit': 175},
    (7, 8): {'x': 0.0614, 'b': 0.0166, 'Limit': 175},
    (8, 9): {'x': 0.1651, 'b': 0.0447, 'Limit': 175},
    (8, 10): {'x': 0.1651, 'b': 0.0447, 'Limit': 175},
    (9, 11): {'x': 0.0839, 'b': 0.0000, 'Limit': 400},
    (9, 12): {'x': 0.0839, 'b': 0.0000, 'Limit': 400},
    (10, 11): {'x': 0.0839, 'b': 0.0000, 'Limit': 400},
    (10, 12): {'x': 0.0839, 'b': 0.0000, 'Limit': 400},
    (11, 13): {'x': 0.0476, 'b': 0.0999, 'Limit': 500},
    (11, 14): {'x': 0.0418, 'b': 0.0879, 'Limit': 500},
    (12, 13): {'x': 0.0476, 'b': 0.0999, 'Limit': 500},
    (12, 23): {'x': 0.0966, 'b': 0.2030, 'Limit': 500},
    (13, 23): {'x': 0.0865, 'b': 0.1818, 'Limit': 500},
    (14, 16): {'x': 0.0389, 'b': 0.0818, 'Limit': 500},
    (15, 16): {'x': 0.0173, 'b': 0.0364, 'Limit': 500},
    (15, 21): {'x': 0.0245, 'b': 0.2060, 'Limit': 1000},
    (15, 24): {'x': 0.0519, 'b': 0.1091, 'Limit': 500},
    (16, 17): {'x': 0.0259, 'b': 0.0545, 'Limit': 500},
    (16, 19): {'x': 0.0231, 'b': 0.0485, 'Limit': 500},
    (17, 18): {'x': 0.0144, 'b': 0.0303, 'Limit': 500},
    (17, 22): {'x': 0.1053, 'b': 0.2212, 'Limit': 500},
    (18, 21): {'x': 0.0130, 'b': 0.1090, 'Limit': 1000},
    (19, 20): {'x': 0.0198, 'b': 0.1666, 'Limit': 1000},
    (20, 23): {'x': 0.0108, 'b': 0.0910, 'Limit': 1000},
    (21, 22): {'x': 0.0678, 'b': 0.1424, 'Limit': 500}
}

branch = {}
for bus in model.bus:
    for node in model.node:
        if (node, bus) in branch_data:
            branch[(bus, node)] = branch_data[ (node,bus) ]
branch.update(branch_data)

# Adding the bij in the branch data: bij = admittance
branch[(21,22)]['bij']=""
for (bus, node) in branch:
    branch[ (bus, node) ]['bij'] = 1/branch[bus, node]['x']

#%% BUS TO BUS CONNECTION
# This dictionary defines whether two buses are connected or not
conex={(bus,node):1 for (bus,node),row in branch.items() if row['Limit']}

################################################
# %% DECISION VARIABLES
################################################

# %% DELTA
# Delta (voltage angle per bus): we assume the voltage magnitude is 1
model.delta=Var(model.bus, model.t, bounds=(-pi/2,pi/2))

# %% DELTA AT SLACK BUS
# Delta at slack bus: the slack bus is the bus where the voltage angle is 0
for t in model.t:
    for slack in model.slack:
        model.delta[slack, t].fix(0)

# %% GENERATOR OUTPUT
def Pmin(model,gen,t):
    return GD[gen,'Pmin']/Sbase

def Pmax(model,gen,t):
    return GD[gen,'Pmax']/Sbase

model.Pg=Var(model.Gen,model.t,bounds=lambda m,gen,t:(Pmin(m,gen,t),Pmax(m,gen,t)))

# %% POWER FLOW
def Limit(model,bus, node, t):
    if (bus,node) in branch:
        lim=branch[bus, node]['Limit']/Sbase
        return (-lim,lim)
    else:
        return (0,0)

model.Pij=Var(model.bus,model.node, model.t, bounds=lambda m,b,n,t:Limit(m,b,n,t))

# %% WIND POWER PER UNIT
def Wcap_max(model,bus,t):
    return WD[t]['w']*Wcap_data[bus]/Sbase

model.Pw=Var(model.bus, model.t, bounds=lambda m,bus,t:(0,Wcap_max(m,bus,t)))

# %% WIND CURTAILMENT PER UNIT
model.pwc=Var(model.bus,model.t, bounds=lambda m,bus,t:(0,Wcap_max(m,bus,t)))

# %% SOC LIMITS PER UNIT
def SOC_bound(model, bus,t):
    return (0.2*SOCMax[bus]/Sbase,SOCMax[bus]/Sbase)

model.SOC=Var(model.bus,model.t,bounds=lambda m,b,t:SOC_bound(m,b,t))

# Assumption for SOC
for bus in model.bus:
    model.SOC[bus,'t24'].fix(SOC0[bus])

# %% CHARGE AND DISCHARGE OF STORAGE PER UNIT
model.Pc=Var(model.bus,model.t,bounds=lambda m,b,t: (0,0.2*SOCMax[b]/Sbase))
model.Pd=Var(model.bus,model.t,bounds=lambda m,b,t: (0,0.2*SOCMax[b]/Sbase))

# %% LOAD SHEDDING (Curtailed data)

def BusData_max(model, bus, t):
    return WD[t]['d']* BusData[bus]['pd'] / Sbase

model.lsh = Var(model.bus, model.t, bounds=lambda m, bus, t: (0, BusData_max(m, bus, t)))

################################################
# %% CONSTRAINTS
################################################
# Some of the constraints are already defined when defining the variables, as we limit using bounds inside Var

# %% SOC
def constESS_rule(model, bus, t):
    if SOCMax[bus] > 0:
        if t == 't1':  # First time period
            return model.SOC[bus, t] == SOC0[bus]+ model.Pc[bus,t]*eta_c-model.Pd[bus, t] / eta_d
        else:
            return model.SOC[bus,t]==model.SOC[bus,t_hours[t_hours.index(t)-1]] + model.Pc[bus,t]*eta_c-model.Pd[bus, t] / eta_d
    else:
        return Constraint.Skip

if storage_pos ==1:
    model.constESS = Constraint(model.bus, model.t, rule=constESS_rule)
else:
    pass

# %% RAMP UP
def constUP_rule(model, gen, t):
    if t == 't24':
        return Constraint.Skip
    return model.Pg[gen, t_hours[t_hours.index(t) + 1]] - model.Pg[gen, t] <= GD[gen,'RU'] / Sbase

model.const4 = Constraint(model.Gen, model.t, rule=constUP_rule)

# %% RAMP DOWN
def constDOWN_rule(model, gen, t):
    if t == 't1':
        return Constraint.Skip
    return model.Pg[gen, t_hours[t_hours.index(t) - 1]] - model.Pg[gen, t] <= GD[gen,'RD'] / Sbase

model.const5 = Constraint(model.Gen, model.t, rule=constDOWN_rule)

# %% WIND CURTAILMENT CONSTRAINT

def constwc_rule(model, bus, t):
    if Wcap_data[bus] > 0:
        return model.pwc[bus, t] == WD[t]['w'] * Wcap_data[bus] / Sbase - model.Pw[bus, t]
    else:
        return Constraint.Skip

model.constwc = Constraint(model.bus, model.t, rule=constwc_rule)

# %% DC POWER FLOW MODEL

def const1_rule(model, bus, node, t):
    if (bus, node) in branch:        #(bus, node) in conex:# and
        return model.Pij[bus, node, t] == branch[bus, node]['bij'] * (model.delta[bus, t] - model.delta[node, t])
    else:
        return Constraint.Skip

model.const1 = Constraint(model.bus, model.node, model.t, rule=const1_rule)

# %% POWER BALANCE: power in = power out

def const2_rule(model, bus, t):
    item_base = sum(model.Pg[gen, t] for gen in model.Gen if GB[bus, gen] == 1) - WD[t]['d'] * BusData[bus][
        'pd'] / Sbase

    if BusData[bus]['pd'] > 0:
        item_base += model.lsh[bus, t]  # load shedding

    if Wcap_data[bus] > 0:
        item_base += model.Pw[bus, t]  # output from wind unit

    if SOCMax[bus] > 0 and storage_pos == 1:
        item_base += model.Pd[bus, t] - model.Pc[bus, t]  # storage discharge - charge

    item_base += sum(model.Pij[bus, node, t] for node in model.node if (node, bus) in branch)

    return item_base == 0

model.const2 = Constraint(model.bus, model.t, rule= lambda m,b,t: const2_rule(m,b,t) )

################################################
# %% OBJECTIVE FUNCTION
################################################

def const3_rule(model):
    item1 = sum(model.Pg[gen, t] * GD[gen,'b'] * Sbase for t in model.t for gen in model.Gen) # Generation cost of 12 thermal power stations
    item2 = sum(VOLL*model.lsh[bus,t]*Sbase for t in model.t for bus in model.bus ) # Cost of load curtailment
    item3 = sum(VOLW*model.pwc[bus,t]*Sbase for t in model.t for bus in model.bus) # Cost of wind curtailment
    return item1 + item2 + item3

model.obj = Objective(expr=const3_rule, sense=minimize)

################################################
# %% SOLVE THE MODEL
################################################

#solver = SolverFactory('gurobi')
solver=SolverFactory('highs')
results = solver.solve(model)

# %% DELTA DATAFRAME
pd.set_option('display.max_columns', None)
delta_dic = {}
for bus in model.bus:
    delta_lst = []
    for t in model.t:
        delta_lst.append(model.delta[bus, t].value)
        delta_dic[bus] = delta_lst
df_delta = pd.DataFrame(delta_dic).fillna(0)

# %% STORAGE CHARGE (pc)
pc_dic = {}
for bus in model.bus:
    pc_lst = []
    for t in model.t:
        pc_lst.append(model.Pc[bus, t].value)
    pc_dic[bus] = pc_lst
df_pc = pd.DataFrame(pc_dic)

# %% WIND CURTAILMENT (pwc)
pwc_dic = {}
for bus in model.bus:
    pwc_lst = []
    for t in model.t:
        pwc_lst.append(model.pwc[bus, t].value)
    pwc_dic[bus] = pwc_lst
df_pwc = pd.DataFrame(pwc_dic)

# Total sum of wind curtailment for all buses and all times
df_pwc.sum().sum()

#%% STORAGE DISCHARGE (pd)
pd_dic = {}
for bus in model.bus:
    pd_lst = []
    for t in model.t:
        pd_lst.append(model.Pd[bus, t].value)
    pd_dic[bus] = pd_lst

df_pd = pd.DataFrame(pd_dic).fillna(0)

#%%
lsh_dic = {}
for bus in model.bus:
    lsh_lst = []
    for t in model.t:
        lsh_lst.append(model.lsh[bus, t].value)
    lsh_dic[bus] = lsh_lst
df_lsh = pd.DataFrame(lsh_dic).fillna(0)

# %% STATE OF CHARGE (SOC)
soc_dic = {}
for bus in model.bus:
    soc_lst = []
    for t in model.t:
        soc_lst.append(model.SOC[bus, t].value)
    soc_dic[bus] = soc_lst
df_soc = pd.DataFrame(soc_dic).fillna(0)

# %% POWER OF GENERATORS
pg_dic = {}
for gen in model.Gen:
    pg_lst = []
    for t in model.t:
        pg_lst.append(model.Pg[gen, t].value)
    pg_dic[gen] = pg_lst
df_pg = pd.DataFrame(pg_dic).fillna(0)

# %% POWER FLOW
p_columns = ['bus', 'node']
p_columns += [*range(1, 25)]
df_pij = pd.DataFrame(columns=p_columns)

# Now we add all the optimal power flows
pd.set_option('display.max_rows', None)
for bus in model.bus:
    for node in model.node:
        pij_lst = [bus, node]
        for t in model.t:
            pij_lst.append(model.Pij[bus,node, t].value)
        df_pij.loc[len(df_pij)] = pij_lst

################################################
# %% REPRESENTATION
################################################

# Charge, discharge and state of battery for 24h for bus 19
plt.figure(figsize=(10, 3))
plt.plot(t_hours, pd_dic[19], '-', label='Discharge(pu)')
plt.plot(t_hours, pc_dic[19], '-', label='Charge(pu)', linestyle='dashed')
plt.plot(t_hours, soc_dic[19], 'o-', color='orange', label='SOC(pu)')

plt.ylim([0,3])
plt.xlabel('Time (h)')
plt.title('ESS at bus 19')
xticks = range(1,25)
plt.xticks(t_hours, xticks)
plt.legend()
plt.grid()
plt.show()

# Generated power for all thermal generators (12) for each time (24h)
plt.figure(figsize=(20, 15))
for gen in model.Gen:
    plt.plot(t_hours, df_pg[gen], 'o-', label=gen)
plt.xlabel('Time (h)')
plt.ylabel('Pg,t (pu)')
plt.title('Pg,t vs Time')
plt.xticks(t_hours, xticks)
plt.legend()
plt.grid()
plt.show()

# Main results
print(f"Total wind curtailment for all buses and all times: {df_pwc.sum().sum()*Sbase:,.2f} MWh")
print(f"Generation cost of 12 power stations: {value(sum(model.Pg[gen, t] * GD[gen,'b'] * Sbase for t in model.t for gen in model.Gen)):,.2f} €")
print(f"Cost of load curtailment: {value(sum(VOLL*model.lsh[bus,t]*Sbase for t in model.t for bus in model.bus)):,.2f} €")
print(f"Cost of wind curtailment: {value(sum(VOLW*model.pwc[bus,t]*Sbase for t in model.t for bus in model.bus)):,.2f} €")
print(f"Total cost: {value(model.obj):,.2f} €")
