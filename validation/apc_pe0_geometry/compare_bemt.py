"""Matched BEMT operating points for original and thickness-scaled 10x7E."""
from pathlib import Path
import json, pickle
from audit import surfaces
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache, Environment, Simulation

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def main():
    rows=[]
    original=pickle.load(open(ROOT/'Data/10x7E.pkl','rb'))
    x=np.unique(np.asarray(original['airfoils'])[:,:,0]); control=dict(original); profiles=[]
    for profile in original['airfoils']:
        upper,lower=surfaces(profile,x)
        profiles.append(np.column_stack((np.r_[x[::-1],x[1:]],np.r_[upper[::-1],lower[1:]])))
    control['airfoils']=np.array(profiles)
    control_path=OUT/'10x7E_resampling_control.pkl'
    with control_path.open('wb') as file: pickle.dump(control,file)
    with threadpool_limits(1):
        for label,path in [('current',ROOT/'Data/10x7E.pkl'),('scaled',OUT/'10x7E_thickness_scaled.pkl'),('resampling_control',control_path)]:
            prop=Propeller.from_file(path,environment=Environment(),simulation=Simulation(revolutions=1,timesteps_per_revolution=12,device='cpu'))
            cache=BEMTAerodynamicCache('cpu')
            for rpm in [4000.,7000.,10000.]:
                for j in [0.,.2,.4,.6,.8]:
                    solver=BEMT(prop,rpm=rpm,J=j,calculate_boundary_layer=False,aerodynamic_cache=cache)
                    perf=solver.performance_for();frame=solver.solution_for()
                    frame.to_csv(OUT/f'bemt_sections_{label}_{int(rpm)}_J{j:.1f}.csv')
                    row=dict(geometry=label,rpm=rpm,J=j,**perf._asdict())
                    row['power_W']=perf.torque*rpm*2*np.pi/60
                    row['efficiency']=j*perf.thrust_coefficient/(2*np.pi*perf.torque_coefficient)
                    active=prop.aerodynamic_section_mask
                    row['active_sections']=int(np.sum(active))
                    row['solved_sections']=int(np.isfinite(frame.loc[active,'inflow_angle_deg']).sum())
                    rows.append(row)
                    print(label,rpm,j,row['thrust'],row['power_W'],row['solved_sections'],flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'bemt_performance.csv',index=False)
    a=f[f.geometry=='current'].set_index(['rpm','J']);b=f[f.geometry=='scaled'].set_index(['rpm','J']);d=b.drop(columns='geometry')-a.drop(columns='geometry')
    for k in ['thrust','torque','power_W','thrust_coefficient','torque_coefficient']:
        d[k+'_change_pct']=100*(b[k]/a[k]-1)
    d.to_csv(OUT/'bemt_changes.csv')
    control=f[f.geometry=='resampling_control'].set_index(['rpm','J'])
    matched=b.drop(columns='geometry')-control.drop(columns='geometry')
    for k in ['thrust','torque','power_W','thrust_coefficient','torque_coefficient']:
        matched[k+'_change_pct']=100*(b[k]/control[k]-1)
    matched.to_csv(OUT/'bemt_matched_sampling_changes.csv')
    (OUT/'bemt_settings.json').write_text(json.dumps(dict(rpm=[4000,7000,10000],J=[0,.2,.4,.6,.8],rho=prop.environment.rho,mu=prop.environment.mu,a_inf=prop.environment.a_inf,neuralfoil_config=str(solver.neuralfoil_config),correction_config=str(solver.correction_config),boundary_layer=False,device='cpu'),indent=2))
if __name__=='__main__':main()
