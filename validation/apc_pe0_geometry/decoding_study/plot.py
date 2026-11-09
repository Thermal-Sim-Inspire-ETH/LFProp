"""German-labeled scientific figures for the decoder study."""
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scienceplots
from cycler import cycler
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));from audit import surfaces
plt.style.use(['science','no-latex'])
plt.rcParams.update({'font.size':12,'axes.prop_cycle':cycler(color=plt.get_cmap('Set1').colors)})
f=pd.read_csv(HERE/'sections.csv')
methods=[('current','Bisherige Geometrie'),('thickness_only','Nur Dickenverhältnis'),('smooth_interpolated_area_cg_fit','Form und Wölbung, interpoliert')]
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
for name,label in methods:
 s=f[(f.method==name)&(f.station_in>=1.1)&(f.station_in<5)]
 for ax,key,ref,factor in [(axes[0,0],'area','pe0_area',25.4**2),(axes[0,1],'cgy','pe0_cgy',25.4),(axes[1,0],'cgz','pe0_cgz',25.4),(axes[1,1],'zhigh','pe0_zhigh',25.4)]:
  ax.plot(s.station_in/5,(s[key]-s[ref])*factor,label=label)
for ax,label in zip(axes.flat,['Flächenabweichung [mm²]','Abweichung Schwerpunkt Y [mm]','Abweichung Schwerpunkt Z [mm]','Abweichung Oberkante [mm]']):
 ax.set_ylabel(label);ax.axhline(0,color='0.5',lw=.7,ls=':')
for ax in axes[1]:ax.set_xlabel('Relativer Radius $r/R$')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=1,frameon=False)
fig.tight_layout(rect=(0,0,1,.86))
for ext in ['png','pdf']:fig.savefig(HERE/f'decoding_errors.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
fig,axes=plt.subplots(3,1,figsize=(9,7))
for name,label in [('thickness_only','Nur Dickenverhältnis'),('smooth_station_area_cg_fit','An Fläche und Schwerpunkt angepasst')]:
 b=pickle.load(open(HERE/f'10x7E_{name}.pkl','rb'))
 for ax,index in zip(axes,[10,22,38]):
  p=b['airfoils'][index];ax.plot(p[:,0],p[:,1],label=label);ax.set_aspect('equal',adjustable='datalim')
  ax.set_ylabel('$z/c$');ax.text(.98,.9,f'$r/R={b["r"][index]/b["tip_radius"]:.3f}$',transform=ax.transAxes,ha='right',va='top')
axes[-1].set_xlabel('Relative Sehnenposition $x/c$')
axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.7),frameon=False)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(HERE/f'section_shapes.{ext}',dpi=180,bbox_inches='tight')
