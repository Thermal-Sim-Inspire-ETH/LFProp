import sys,pickle
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import surfaces
import numpy as np
from LFProp import Propeller
from LFProp.Analyze import BEMT,BEMTAerodynamicCache
from threadpoolctl import threadpool_limits
import pandas as pd
b=pickle.load(open('Data/10x7E.pkl','rb'));x=np.unique(np.asarray(b['airfoils'])[:,:,0]);profiles=[]
for p in b['airfoils']:
 u,l=surfaces(p,x);profiles.append(np.column_stack((np.r_[x[::-1],x[1:]],np.r_[u[::-1],l[1:]])))
b['airfoils']=np.array(profiles)
f=pd.read_csv('validation/apc_pe0_geometry/bemt_performance.csv');rows=[]
with threadpool_limits(1):
 p=Propeller(b);cache=BEMTAerodynamicCache('cpu')
 for j in [0.,.2,.4,.6,.8]:
  a=BEMT(p,rpm=7000.,J=j,calculate_boundary_layer=False,aerodynamic_cache=cache).performance_for()
  orig=f[(f.geometry=='current')&(f.rpm==7000)&(f.J==j)].iloc[0]
  rows.append(dict(J=j,thrust=a.thrust,torque=a.torque,thrust_change_pct=100*(a.thrust/orig.thrust-1),torque_change_pct=100*(a.torque/orig.torque-1)))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv('validation/apc_pe0_geometry/bemt_resampling_control.csv',index=False)
