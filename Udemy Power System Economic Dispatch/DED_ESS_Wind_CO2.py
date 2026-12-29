################################################
# %% OBJECTIVE
# Solve an economic dispatch with energy storage in a 1-bus grid.
# The system has 4 power units + ESS
################################################

################################################
# %% Import packages
################################################

from pyomo.environ import *
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pyomo.opt import SolverFactory

################################################
# %% Input parameters
################################################

# Constants

SOC0 = 100 # Mwh , state of charge at the beginning
SOCmax=300 # MWh,  max state of charge or energy capacity
etac =0.95 # efficiency of charging
etad=0.9 # efficiency of discharging
VWC=50 # €, cost associated to lost of production due to wind curtailment

# Sets
t_hours=['t1','t2','t3','t4','t5','t6','t7','t8','t9','t10','t11','t12','t13','t14','t15','t16','t17','t18','t19','t20',
        't21','t22','t23','t24'] # time period
g_units=['p1','p2','p3','p4'] # the power system has 4 thermal power stations
type(t_hours)

# Constants (dictionary form)

# a [$/MW^2]: cost coefficient for a thermal unit
# b [$/MW]: cost coefficient for a thermal unit
# c [$]: cost coefficient for a thermal unit
# Pmin, Pmax [MW]: Min and Max output limits for a thermal unit
# RU, RD [MW]: Ramp up / Ramp dow rates for a thermal unit

gendata={
    ('p1','a'):0.12,
    ('p1','b'):14.80,
    ('p1','c'):89,
    ('p1', 'd'): 1.2,
    ('p1', 'e'): -5,
    ('p1', 'f'): 3,
    ('p1','Pmin'):28,
    ('p1','Pmax'):200,
    ('p1','RU0'):40,
    ('p1','RD0'):40,

    ('p2', 'a'): 0.17,
    ('p2', 'b'): 16.57,
    ('p2', 'c'): 83,
    ('p2', 'd'): 2.3,
    ('p2', 'e'): -4.24,
    ('p2', 'f'): 6.09,
    ('p2', 'Pmin'): 20,
    ('p2', 'Pmax'): 290,
    ('p2', 'RU0'): 30,
    ('p2', 'RD0'): 30,

    ('p3', 'a'): 0.15,
    ('p3', 'b'): 15.55,
    ('p3', 'c'): 100,
    ('p3', 'd'): 1.1,
    ('p3', 'e'): -2.15,
    ('p3', 'f'): 5.69,
    ('p3', 'Pmin'): 30,
    ('p3', 'Pmax'): 190,
    ('p3', 'RU0'): 30,
    ('p3', 'RD0'): 30,

    ('p4', 'a'): 0.19,
    ('p4', 'b'): 16.21,
    ('p4', 'c'): 70,
    ('p4', 'd'): 1.1,
    ('p4', 'e'): -3.99,
    ('p4', 'f'): 6.20,
    ('p4', 'Pmin'): 20,
    ('p4', 'Pmax'): 260,
    ('p4', 'RU0'): 50,
    ('p4', 'RD0'): 50,
}
# Demand data: power demand and nominal wind power
data = {
    ('t1', 'load'): 510, ('t1', 'wind'): 44.1,
    ('t2', 'load'): 530, ('t2', 'wind'): 48.5,
    ('t3', 'load'): 516, ('t3', 'wind'): 65.7,
    ('t4', 'load'): 510, ('t4', 'wind'): 144.9,
    ('t5', 'load'): 515, ('t5', 'wind'): 202.3,
    ('t6', 'load'): 544, ('t6', 'wind'): 317.3,
    ('t7', 'load'): 646, ('t7', 'wind'): 364.4,
    ('t8', 'load'): 686, ('t8', 'wind'): 317.3,
    ('t9', 'load'): 741, ('t9', 'wind'): 271,
    ('t10', 'load'): 734, ('t10', 'wind'): 306.9,
    ('t11', 'load'): 748, ('t11', 'wind'): 424.1,
    ('t12', 'load'): 760, ('t12', 'wind'): 398,
    ('t13', 'load'): 754, ('t13', 'wind'): 487.6,
    ('t14', 'load'): 700, ('t14', 'wind'): 521.9,
    ('t15', 'load'): 686, ('t15', 'wind'): 541.3,
    ('t16', 'load'): 720, ('t16', 'wind'): 560,
    ('t17', 'load'): 714, ('t17', 'wind'): 486.8,
    ('t18', 'load'): 761, ('t18', 'wind'): 372.6,
    ('t19', 'load'): 727, ('t19', 'wind'): 367.4,
    ('t20', 'load'): 714, ('t20', 'wind'): 314.3,
    ('t21', 'load'): 618, ('t21', 'wind'): 316.6,
    ('t22', 'load'): 584, ('t22', 'wind'): 311.4,
    ('t23', 'load'): 578, ('t23', 'wind'): 405.4,
    ('t24', 'load'): 544, ('t24', 'wind'): 470.4
}

################################################
# %% Optimization model
################################################

model=ConcreteModel()
model.name="DED ESS,Wind,CO2" # Energy Storage System Dynamic Economic Dispatch

# Adding sets to the model
model.t_hours=Set(initialize=t_hours)
model.g_units=Set(initialize=g_units)

# Decision variables: p (power), SOC (state of charge),Pd (Power Discharge),Pc (Power Charge)
# These are unknown variables that will be solved once the problem is optimized
model.p=Var(model.g_units,model.t_hours,bounds=lambda model,g,t:(gendata[g,'Pmin'],gendata[g,'Pmax']))
model.SOC=Var(model.t_hours,bounds=lambda model,t:(0.2*SOCmax,SOCmax))
model.Pd=Var(model.t_hours,bounds=(0,0.2*SOCmax))
model.Pc=Var(model.t_hours,bounds=(0,0.2*SOCmax))
model.SOC['t24'].fix(SOC0)
model.pw=Var(model.t_hours, bounds=lambda model, t: (0,data[t,'wind'])) # Wind below nominal
model.pwc=Var(model.t_hours, bounds=lambda model, t: (0,data[t,'wind'])) # Curtailed wind below nominal

# Define the optimization function. Objective: minimize the total generation cost
model.costThermal=Objective(expr=sum(gendata[g,'a']*model.p[g,t]**2+
                            gendata[g,'b']*model.p[g,t]+
                            gendata[g,'c']
                            for g in model.g_units for t in model.t_hours)
                            + sum(VWC*model.pwc[t] for t in model.t_hours),
                            sense=minimize)

################################################
# CONSTRAINTS: Ramp up / Ramp down
################################################

# Constraint for the ramp up
def Genconst_rule(model,g,t):
    if t=='t24':
        return Constraint.Skip
    else:
        return model.p[g,t_hours[t_hours.index(t)+1]]-model.p[g,t]<=gendata[g,'RU0']

model.Genconst3 = Constraint(model.g_units,model.t_hours,rule=Genconst_rule)

# Constraint for the ramp down
model.Genconst4=Constraint(model.g_units,model.t_hours,rule=lambda model,g,t:
                            model.p[g,t_hours[t_hours.index(t)-1]]-model.p[g,t]<=gendata[g,'RD0'])

# Constraint for the SOC for the Energy Storage
def constESS1_rule(model,t):
    if t=='t1':
        return model.SOC[t]==SOC0+model.Pc[t]*etac-model.Pd[t]/etad
    else:
        return model.SOC[t]==model.SOC[t_hours[t_hours.index(t)-1]] + model.Pc[t]*etac-model.Pd[t]/etad

model.constESS1=Constraint(model.t_hours, rule=constESS1_rule)

# Constraint for the power balance equation
model.balance=Constraint(model.t_hours,rule=lambda model,t:
                        sum(model.p[g,t] for g in model.g_units) + model.Pd[t] + model.pw[t] ==data[t,'load']+model.Pc[t])

# Constraint for wind: Wind power = Nominal wind power - "Curtailed power" (power not delivered)
model.wind=Constraint(model.t_hours,rule=lambda model, t: model.pw[t]+model.pwc[t]==data[t,'wind'])

# Add decision variables for EMISSIONS
model.EM=Var(bounds=(0,None))

# Constraint for the EMISSIONS decision variables
model.EMcalc=Constraint(rule=lambda model: model.EM==sum(gendata[g,'d']*model.p[g,t]**2+gendata[g,'e']*model.p[g,t]+
                            gendata[g,'f'] for t in model.t_hours for g in model.g_units))

################################################
# Solve the model
################################################

# Install the solver
solver=SolverFactory('gurobi')
solver.options['NonConvex']=2
result_wind=solver.solve(model)
model.display()

################################################
# PLOTS
################################################

#This is the load in MW
L_lst = [510.00,
         530.00,
         516.00,
         510.00,
         515.00,
         544.00,
         646.00,
         686.00,
         741.00,
         734.00,
         748.00,
         760.00,
         754.00,
         700.00,
         686.00,
         720.00,
         714.00,
         761.00,
         727.00,
         714.00,
         618.00,
         584.00,
         578.00,
         544.00]

# Get the list of power supply delivered to the bus
pg_lst = []
for t in model.t_hours:  # ['t1', 't2', etc.... 't24'] . Eg 't1'
    val = 0
    for g in model.g_units:  # ['p1', 'p2', 'p3', 'p4']
        val += model.p[g, t].value  # we sum the output of p1, p2, p3, p4, at periot t. Ie total output per period.
    pg_lst.append(round(val, 2))

# Get each SOC
soc_lst = []
for t in model.t_hours:  # ['t1', 't2', etc.... 't24'] . Eg 't1'
    soc_lst.append(round(model.SOC[t].value, 2))
soc_lst  # State of charge (MWh) of the storage unit

# Get each discharge of power by the battery (Pd)
pd_lst = []
for t in model.t_hours:  # ['t1', 't2', etc.... 't24'] . Eg 't1'
    pd_lst.append(round(model.Pd[t].value, 2))
pd_lst  # discharged power (MW) of the storage unit

#Get each charge of power by the battery (Pc)
pc_lst = []
for t in model.t_hours:  # ['t1', 't2', etc.... 't24'] . Eg 't1'
    pc_lst.append(round(model.Pc[t].value, 2))
pc_lst  # charged power (MW) of the storage unit

# Wind power production
pw_lst = []
for t in model.t_hours:  # ['t1', 't2', etc.... 't24'] . Eg 't1'
    pw_lst.append(round(model.pw[t].value, 2))
pw_lst  # Wind generation at time t in MW

# Wind power curtailed
pwc_lst = []
for t in model.t_hours:  # ['t1', 't2', etc.... 't24'] . Eg 't1'
    pwc_lst.append(round(model.pwc[t].value, 2))
pwc_lst  # Wind curtailment at time t

################################################
##% Order the model in one place
################################################

list1 = [L_lst, pg_lst, soc_lst, pd_lst, pc_lst, pw_lst, pwc_lst]
dataframe1 = pd.DataFrame(np.array(list1))  # the array is converted to a dataframe
data_tables = dataframe1.T  # we transpose it ie its rows become columns, and its columns become rows.
data_tables.index = range(1, 25)
data_tables.columns = ["Lt", "Pg", 'SOC', 'PD', 'Pc', 'PW', 'PWC']

# %%
plt.figure(figsize=(8, 3))
plt.plot(t_hours, L_lst, '-')

plt.xlabel('Time (h)')
plt.ylabel('Demand (MW)')
plt.title('Daily load pattern')
xticks = range(1, 25)
plt.xticks(t_hours, xticks)
plt.grid()
plt.show()
# %%
plt.figure(figsize=(8, 3))
plt.plot(t_hours, pw_lst, '-')

plt.xlabel('Time (h)')
plt.ylabel('Wind power (MW)')
plt.title('Daily wind power generation')
xticks = range(1, 25)
plt.xticks(t_hours, xticks)
plt.grid()
plt.show()

# %%
plt.figure(figsize=(8, 3))
plt.plot(t_hours, L_lst, '-', label='Demand')
plt.plot(t_hours, pg_lst, '-', label='Total Power by Thermal Units', linestyle='dashed')
plt.plot(t_hours, pc_lst, '-', color='red', label='Charge of Storage')
plt.plot(t_hours, pd_lst, color='blue', label='Discharge of Storage')
plt.plot(t_hours, soc_lst, 'o-', color='yellow', label='SOC(t)')
plt.plot(t_hours, pw_lst, 'o-', label='PW(t)')
plt.plot(t_hours, pwc_lst, 'o-', label='PWC(t)')

plt.ylim([0, 800])
plt.xlabel('Time (h)')
plt.ylabel('Power (MW)')
plt.title('Demand, Generation and Storage')
xticks = range(1, 25)
plt.xticks(t_hours, xticks)
plt.legend()
plt.grid()
plt.show()

# %%
plt.figure(figsize=(20, 6))
plt.bar(t_hours, pc_lst, color='yellow', label='Charge (Ptc)')
plt.bar(t_hours, pd_lst, color='purple', label='Discharge (Ptd)')
plt.xlabel('Time (h)')
plt.ylabel('Charge/discharge (MW)')
plt.title('Charge/Discharge (i.e. hourly dispatch of ESS)')
plt.xticks(t_hours, xticks)
plt.ylim(0, 70)
plt.legend()
plt.grid()
plt.show()

# %%
def func_max(lis, maxx):
    for i in range(len(lis)):
        if lis[i] > maxx:
            lis[i] = maxx
    return lis

# %%
g1_values = [model.p['p1', t].value for t in model.t_hours]
g2_values = [model.p['p2', t].value for t in model.t_hours]
g3_values = [model.p['p3', t].value for t in model.t_hours]
g4_values = [model.p['p4', t].value for t in model.t_hours]

plt.figure(figsize=(8, 6))
plt.plot(t_hours, g1_values, 'o-', label='Generator p1', color='red')
plt.plot(t_hours, g2_values, 'o-', linestyle='dashed', color='purple', label='Generator p2')
plt.plot(t_hours, g3_values, '-', linestyle='dashed', color='black', label='Generator p3')
plt.plot(t_hours, g4_values, '-', color='orange', label='Generator p4')
plt.xlabel('Time (h)')
plt.ylabel('Power Output (MW)')
plt.title('Pg,t vs Time (hourly schedules of thermal units)')
plt.xticks(t_hours, xticks)
plt.legend()
plt.grid()
plt.show()



