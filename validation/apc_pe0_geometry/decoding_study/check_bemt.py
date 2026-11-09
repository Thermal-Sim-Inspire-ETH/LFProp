"""BEMT sensitivity check for the candidate reconstruction families."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from LFProp import Propeller
from LFProp.Analyze import BEMT,BEMTAerodynamicCache,Environment,Simulation
HERE=Path(__file__).resolve().parent

def main():
    rows=[]
    with threadpool_limits(1):
        for name in ['thickness_only','smooth_station_area_cg_fit','smooth_interpolated_area_cg_fit']:
            prop=Propeller.from_file(HERE/f'10x7E_{name}.pkl',environment=Environment(),simulation=Simulation(revolutions=1,timesteps_per_revolution=12,device='cpu'))
            cache=BEMTAerodynamicCache('cpu')
            for j in [0.,.4,.6]:
                bemt=BEMT(prop,rpm=7000.,J=j,calculate_boundary_layer=False,aerodynamic_cache=cache)
                perf=bemt.performance_for();frame=bemt.solution_for()
                assert np.isfinite(frame.loc[prop.aerodynamic_section_mask,'inflow_angle_deg']).all()
                frame.to_csv(HERE/f'bemt_sections_{name}_J{j}.csv')
                row=dict(method=name,rpm=7000.,J=j,**perf._asdict(),power_W=perf.torque*7000*2*np.pi/60)
                rows.append(row);print(name,j,row['thrust'],row['power_W'],flush=True)
    pd.DataFrame(rows).to_csv(HERE/'bemt_sensitivity.csv',index=False)
if __name__=='__main__':main()
