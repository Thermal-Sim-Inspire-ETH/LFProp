"""Audit stored APC geometry against PE0; create an experimental scaled copy."""
from pathlib import Path
import argparse, csv, json, pickle, re
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def surfaces(p, x):
    le = np.argmin(p[:, 0])
    branches = [p[:le+1], p[le:]]
    ys = []
    for branch in branches:
        order = np.argsort(branch[:, 0], kind='stable')
        xx, ids = np.unique(branch[order, 0], return_index=True)
        ys.append(np.interp(x, xx, branch[order, 1][ids]))
    return np.maximum(*ys), np.minimum(*ys)

def metrics(p, c, theta, sweep, rake):
    x,y=p.T
    cross=x*np.roll(y,-1)-np.roll(x,-1)*y
    signed=cross.sum()/2
    cx=((x+np.roll(x,-1))*cross).sum()/(6*signed)
    cy=((y+np.roll(y,-1))*cross).sum()/(6*signed)
    a=np.radians(theta)
    u,l=surfaces(p,np.linspace(x.min(),x.max(),20001))
    return dict(tc=float(np.max(u-l)), area=abs(signed)*c*c,
                zhigh=float(np.max(rake-c*x*np.sin(a)+c*y*np.cos(a))),
                cgy=float(sweep-c*cx*np.cos(a)-c*cy*np.sin(a)),
                cgz=float(rake-c*cx*np.sin(a)+c*cy*np.cos(a)))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pe0',type=Path,default=Path('/home/dpusino/PropKit/data/propgen/APC Data/10x7E-PERF.PE0')); args=ap.parse_args()
    text=args.pe0.read_text(); rows=[]
    for line in text.splitlines():
        vals=re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?',line)
        if len(vals)==14: rows.append(list(map(float,vals)))
    t=np.array(rows); b=pickle.load(open(ROOT/'Data/10x7E.pkl','rb')); out=Path(__file__).parent
    # Invert the APC chord rotation to express its printed centroid in chord units.
    angle=np.radians(t[:,8]); A=t[:,5]-t[:,12]; B=t[:,13]-t[:,6]
    internal=dict(station_in=t[:,0],area_fill=t[:,10]/(t[:,1]*t[:,9]),
                  x_cg=(A*np.cos(angle)-B*np.sin(angle))/t[:,1],
                  y_cg=(A*np.sin(angle)+B*np.cos(angle))/t[:,1],
                  cgz=t[:,13],zhigh=t[:,11])
    with open(out/'pe0_internal_checks.csv','w') as f:
        writer=csv.writer(f); writer.writerow(internal)
        writer.writerows(zip(*internal.values()))
    assert np.allclose(b['r'],t[:,0]*.0254)
    mapping={k:float(np.max(np.abs(np.asarray(b[k])-t[:,j]*factor))) for k,j,factor in [('r',0,.0254),('chord',1,.0254),('twist',8,1),('sweep',5,.0254),('rake',6,.0254)]}
    scaled=dict(b); profiles=[]; records=[]; camber_errors=[]
    common_x=np.unique(np.asarray(b['airfoils'])[:,:,0])
    for i,p in enumerate(b['airfoils']):
        p=np.asarray(p); c=t[i,1]; theta=t[i,8]; sw,ra=t[i,5:7]
        old=metrics(p,c,theta,sw,ra); factor=t[i,7]/old['tc']
        u,l=surfaces(p,common_x); camber=(u+l)/2
        q=np.column_stack((np.r_[common_x[::-1],common_x[1:]],np.r_[(camber+factor*(u-l)/2)[::-1],(camber-factor*(u-l)/2)[1:]]))
        new=metrics(q,c,theta,sw,ra)
        grid=np.linspace(p[:,0].min(),p[:,0].max(),20001)
        a,d=surfaces(p,grid); e,f=surfaces(q,grid)
        camber_errors.append(float(np.max(np.abs((a+d-e-f)/2))))
        profiles.append(q)
        record=dict(station_in=t[i,0],r_R=t[i,0]/5,scale=factor,pe0_tc=t[i,7],pe0_max_thickness_in=t[i,9],pe0_area_in2=t[i,10],pe0_zhigh_in=t[i,11],pe0_cgy_in=t[i,12],pe0_cgz_in=t[i,13])
        for name,m in [('current',old),('scaled',new)]:
            record.update({name+'_'+k:v for k,v in m.items()});record[name+'_max_thickness_in']=m['tc']*c
        records.append(record)
    scaled['airfoils']=np.array(profiles)
    with open(out/'10x7E_thickness_scaled.pkl','wb') as f:pickle.dump(scaled,f)
    with open(out/'sections.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    summary={'pe0_source':str(args.pe0),'mapping_max_absolute_error':mapping,'max_camber_error_chord_units':max(camber_errors),'scale_range':[min(r['scale'] for r in records),max(r['scale'] for r in records)],'pe0_total_volume_in3':.740747,'pe0_station_integral_two_blades_in3':float(2*np.trapezoid(t[:,10],t[:,0]))}
    mask=t[:,0]>.4
    for name in ['current','scaled']:
        m={}
        areas=np.array([r[name+'_area'] for r in records]);m['two_blade_volume_in3']=float(2*np.trapezoid(areas,t[:,0]));m['volume_error_percent']=100*(m['two_blade_volume_in3']/.740747-1)
        for label,key,col in [('thickness','max_thickness_in',9),('area','area',10),('zhigh','zhigh',11),('cgy','cgy',12),('cgz','cgz',13)]:
            err=np.array([r[name+'_'+key] for r in records])-t[:,col]
            m[label+'_all_rmse']=float(np.sqrt(np.mean(err**2)));m[label+'_exposed_rmse']=float(np.sqrt(np.mean(err[mask]**2)));m[label+'_max_abs_error']=float(np.max(abs(err)))
        summary[name]=m
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
