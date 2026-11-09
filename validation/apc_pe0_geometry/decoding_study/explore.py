"""Compare APC decoding alternatives; keep fitted constraints distinct from checks.

All profile methods use a shared cosine x grid. Source profiles and PE0 are read
from the local PropKit data checkout; the production dictionary is never edited.
"""
from __future__ import annotations
import argparse
import json
import pickle
import re
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from audit import surfaces

X=(1-np.cos(np.linspace(0,np.pi,1001)))/2

def polygon(m,d):
    return np.column_stack((np.r_[X[::-1],X[1:]],np.r_[(m+d/2)[::-1],(m-d/2)[1:]]))

def moments(m,d):
    area=np.trapezoid(d,X)
    xc=np.trapezoid(X*d,X)/area
    yc=np.trapezoid(m*d,X)/area
    return area,xc,yc

def measure(m,d,c,angle,sw,ra):
    area,xc,yc=moments(m,d)
    return dict(tc=d.max(),area=area*c*c,
                cgy=sw-c*xc*np.cos(angle)-c*yc*np.sin(angle),
                cgz=ra-c*xc*np.sin(angle)+c*yc*np.cos(angle),
                zhigh=np.max(ra-c*X*np.sin(angle)+c*(m+d/2)*np.cos(angle)))

def raw_profile(path):
    points=[]
    for line in path.read_text().splitlines():
        try:
            row=list(map(float,line.split()))
        except ValueError:
            continue
        if len(row)==2:points.append(row)
    points=np.asarray(points)
    if np.linalg.norm(points[0]-points[-1])>1e-12:
        points=np.vstack((points,points[0]))
    return points

def unit_shape(d,p=1,k=0):
    q=np.maximum(d/d.max(),0)**p*np.exp(k*(X-.5))
    return q/q.max()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('/home/dpusino/PropKit/data/propgen'))
    args=parser.parse_args()
    pe0=args.data/'APC Data/10x7E-PERF.PE0'
    table=[]
    for line in pe0.read_text().splitlines():
        vals=re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?',line)
        if len(vals)==14:table.append(list(map(float,vals)))
    t=np.asarray(table)
    blade=pickle.load(open(ROOT/'Data/10x7E.pkl','rb'))
    angle=np.radians(t[:,8]);c=t[:,1];sw=t[:,5];ra=t[:,6]
    A=sw-t[:,12];B=t[:,13]-ra
    target_x=(A*np.cos(angle)-B*np.sin(angle))/c
    target_y=(A*np.sin(angle)+B*np.cos(angle))/c
    target_fill=t[:,10]/c**2/t[:,7]
    n=len(t)
    baseline=[]
    for profile in blade['airfoils']:
        upper,lower=surfaces(profile,X)
        baseline.append(((upper+lower)/2,upper-lower))
    baseline=np.asarray(baseline)
    scaled=baseline.copy()
    scaled[:,1]*=t[:,7,None]/scaled[:,1].max(axis=1)[:,None]
    base=[]
    for name in ['E63','APC12']:
        upper,lower=surfaces(raw_profile(args.data/'Base Airfoils'/f'{name}.dat'),X)
        base.append(((upper+lower)/2,upper-lower))
    base=np.asarray(base)
    ellipse=np.array([np.zeros_like(X),np.sqrt(np.maximum(0,1-(2*X-1)**2))*t[0,9]/c[0]])
    common=[];unit=[]
    for i,r in enumerate(t[:,0]):
        if r<1.1:
            f=r/1.1;left=ellipse;right=base[0]
        else:
            f=np.clip((r-1.1)/(3.66-1.1),0,1);left,right=base
        v=(1-f)*left+f*right
        common.append((v[0],v[1]/v[1].max()*t[i,7]))
        shape=(1-f)*left[1]/left[1].max()+f*right[1]/right[1].max()
        unit.append((v[0],shape/shape.max()*t[i,7]))
    candidates={'current':baseline,'thickness_only':scaled,
                'common_x_blend':np.asarray(common),'unit_thickness_blend':np.asarray(unit)}
    whole=baseline.copy()
    whole*=t[:,7,None,None]/baseline[:,1,:].max(axis=1)[:,None,None]
    candidates['scale_all_ordinates']=whole
    # Diagnostic: enforce only area, illustrating the conflict with thickness.
    area_only=baseline.copy()
    for i in range(1,n-1):area_only[i,1]*=t[i,10]/(moments(*area_only[i])[0]*c[i]**2)
    candidates['area_only']=area_only
    # Diagnostic: place the thickness-scaled section by its reported CG instead
    # of the LE. This modifies the PE0 sweep/rake datums, not the airfoil shape.
    cg_sw=sw.copy();cg_ra=ra.copy()
    for i in range(1,n-1):
        m=measure(*scaled[i],c[i],angle[i],sw[i],ra[i])
        cg_sw[i]+=t[i,12]-m['cgy'];cg_ra[i]+=t[i,13]-m['cgz']
    candidates['cg_anchored']=scaled.copy()
    # Preserve x and thickness: scale camber amplitude to enforce CGZ.
    camber=scaled.copy();camber_factors=np.ones(n)
    for i in range(n):
        if not (1.1<=t[i,0]<5):continue
        _,xc,yc=moments(*scaled[i])
        wanted=(t[i,13]-ra[i]+c[i]*xc*np.sin(angle[i]))/(c[i]*np.cos(angle[i]))
        camber_factors[i]=wanted/yc;camber[i,0]*=camber_factors[i]
    candidates['cgz_camber_scaled']=camber
    # Fit two GLOBAL shape parameters on alternate outer stations. ZHIGH and
    # CGZ are not used; also assess area/CG on the held-out radial stations.
    outer=np.flatnonzero((t[:,0]>=1.1)&(t[:,0]<5))
    train=outer[::2];test=outer[1::2]
    def shaped(i,v):return unit_shape(scaled[i,1],np.exp(v[0]),v[1])*t[i,7]
    def global_residual(v):
        residual=[]
        for i in train:
            area,xc,_=moments(scaled[i,0],shaped(i,v))
            residual.extend([(area/t[i,7]-target_fill[i]),xc-target_x[i]])
        return np.asarray(residual)
    fit=least_squares(global_residual,[0,0],bounds=([-3,-8],[3,8]),xtol=1e-12,gtol=1e-12,ftol=1e-12)
    global_shape=scaled.copy()
    for i in outer:global_shape[i,1]=shaped(i,fit.x)
    candidates['global_shape_fit']=global_shape
    # Per-station inverse fit: match area and local chordwise CG, then use the
    # resulting profile to check ZHIGH, which is never used in the fit.
    local_shape=scaled.copy();params=[];local_camber_factors=np.ones(n)
    for i in outer:
        def residual(v):
            area,xc,_=moments(scaled[i,0],shaped(i,v))
            return np.array([area/t[i,7]-target_fill[i],xc-target_x[i]])
        result=least_squares(residual,fit.x,bounds=([-4,-12],[3,12]),xtol=1e-13,gtol=1e-13,ftol=1e-13)
        local_shape[i,1]=shaped(i,result.x)
        params.append(dict(section=int(i),station_in=t[i,0],exponent=np.exp(result.x[0]),skew=result.x[1],residual_norm=np.linalg.norm(result.fun)))
    candidates['station_area_xcg_fit']=local_shape
    constrained=local_shape.copy()
    for i in outer:
        _,_,yc=moments(*constrained[i]);local_camber_factors[i]=target_y[i]/yc
        constrained[i,0]*=local_camber_factors[i]
    candidates['station_area_cg_fit']=constrained
    # A second inverse family changes only a smooth multiplier, preserving the
    # source LE/TE power laws instead of raising thickness to a new exponent.
    smooth=scaled.copy();smooth_params=[];smooth_camber_factors=np.ones(n)
    for i in outer:
        def smooth_d(v):
            shape=scaled[i,1]*np.exp(v[0]*(X-.5)+v[1]*4*X*(1-X))
            return shape/shape.max()*t[i,7]
        def smooth_residual(v):
            area,xc,_=moments(scaled[i,0],smooth_d(v))
            return np.array([area/t[i,7]-target_fill[i],xc-target_x[i]])
        result=least_squares(smooth_residual,[0,0],bounds=([-20,-20],[20,20]),xtol=1e-12,gtol=1e-12,ftol=1e-12)
        smooth[i,1]=smooth_d(result.x)
        _,_,yc=moments(*smooth[i]);smooth_camber_factors[i]=target_y[i]/yc
        smooth[i,0]*=smooth_camber_factors[i]
        smooth_params.append(dict(section=int(i),station_in=t[i,0],skew=result.x[0],bump=result.x[1],residual_norm=np.linalg.norm(result.fun)))
    candidates['smooth_station_area_cg_fit']=smooth
    smooth_parameters=pd.DataFrame(smooth_params)
    smooth_parameters['camber_scale']=smooth_camber_factors[smooth_parameters.section]
    smooth_parameters.to_csv(HERE/'smooth_fit_parameters.csv',index=False)
    smooth_training=smooth_parameters[smooth_parameters.section.isin(train)]
    smooth_interpolated=scaled.copy()
    for i in outer:
        skew=np.interp(t[i,0],smooth_training.station_in,smooth_training['skew'])
        bump=np.interp(t[i,0],smooth_training.station_in,smooth_training.bump)
        shape=scaled[i,1]*np.exp(skew*(X-.5)+bump*4*X*(1-X))
        smooth_interpolated[i,1]=shape/shape.max()*t[i,7]
        amp=np.interp(t[i,0],smooth_training.station_in,smooth_training.camber_scale)
        smooth_interpolated[i,0]*=amp
    candidates['smooth_interpolated_area_cg_fit']=smooth_interpolated
    # An endpoint-preserving camber correction offers an alternative to uniform
    # camber amplitude scaling. It does not move the sampled LE or TE midpoint.
    bump_cam=scaled.copy();bump_amplitudes=np.zeros(n)
    for i in outer:
        bump_cam[i,1]=smooth[i,1]
        area,_,yc=moments(*bump_cam[i])
        weight=np.trapezoid(4*X*(1-X)*bump_cam[i,1],X)/area
        bump_amplitudes[i]=(target_y[i]-yc)/weight
        bump_cam[i,0]+=bump_amplitudes[i]*4*X*(1-X)
    candidates['smooth_station_area_cg_bump']=bump_cam
    interp_bump=smooth_interpolated.copy()
    for i in outer:
        amp=np.interp(t[i,0],t[train,0],bump_amplitudes[train])
        interp_bump[i,0]=scaled[i,0]+amp*4*X*(1-X)
    candidates['smooth_interpolated_area_cg_bump']=interp_bump
    smooth_parameters['camber_bump']=bump_amplitudes[smooth_parameters.section]
    smooth_parameters.to_csv(HERE/'smooth_fit_parameters.csv',index=False)
    # Interpolate inverse-fit parameters from alternate stations, without using
    # held-out area/CG data. This checks whether the fit is radially smooth.
    parameters=pd.DataFrame(params)
    interp=scaled.copy();interpm=scaled.copy()
    training=parameters[parameters.section.isin(train)]
    for i in outer:
        p=np.interp(t[i,0],training.station_in,training.exponent)
        k=np.interp(t[i,0],training.station_in,training['skew'])
        interp[i,1]=unit_shape(scaled[i,1],p,k)*t[i,7]
        interpm[i,1]=interp[i,1]
        amp=np.interp(t[i,0],t[train,0],local_camber_factors[train])
        interpm[i,0]*=amp
    candidates['interpolated_area_xcg_fit']=interp
    candidates['interpolated_area_cg_fit']=interpm
    parameters['camber_scale']=local_camber_factors[parameters.section]
    parameters.to_csv(HERE/'fit_parameters.csv',index=False)
    sections=[];summary=[];ref={'thickness':t[:,9],'area':t[:,10],'zhigh':t[:,11],'cgy':t[:,12],'cgz':t[:,13]}
    masks={'exposed':(t[:,0]>.4)&(t[:,0]<5),'root_transition':(t[:,0]>.4)&(t[:,0]<1.1),
           'outer':(t[:,0]>=1.1)&(t[:,0]<5),'heldout_outer':np.isin(np.arange(n),test)}
    for name,profiles in candidates.items():
        r_sw,r_ra=(cg_sw,cg_ra) if name=='cg_anchored' else (sw,ra)
        measurements=[]
        for i,(m,d) in enumerate(profiles):
            data=measure(m,d,c[i],angle[i],r_sw[i],r_ra[i]);data['thickness']=data['tc']*c[i]
            measurements.append(data)
            record=dict(method=name,section=i,station_in=t[i,0],**data)
            record.update({f'pe0_{k}':v[i] for k,v in ref.items()})
            record['le_shift_mm']=25.4*np.hypot(r_sw[i]-sw[i],r_ra[i]-ra[i]);sections.append(record)
        for region,mask in masks.items():
            record=dict(method=name,region=region,sections=int(mask.sum()))
            for key in ref:
                error=np.asarray([m[key] for m in measurements])-ref[key]
                factor=25.4**(2 if key=='area' else 1)
                record[key+'_rmse_mm'+('2' if key=='area' else '')]=np.sqrt(np.mean(error[mask]**2))*factor
            record['volume_in3']=2*np.trapezoid([m['area'] for m in measurements],t[:,0])
            summary.append(record)
        if name in ['common_x_blend','global_shape_fit','station_area_cg_fit','interpolated_area_cg_fit','smooth_station_area_cg_fit','smooth_interpolated_area_cg_fit','thickness_only','smooth_station_area_cg_bump','smooth_interpolated_area_cg_bump']:
            decoded=dict(blade,airfoils=np.asarray([polygon(m,d) for m,d in profiles]))
            with open(HERE/f'10x7E_{name}.pkl','wb') as file:pickle.dump(decoded,file)
    section_frame=pd.DataFrame(sections)
    assert np.isfinite(section_frame.select_dtypes(include='number')).all().all()
    section_frame.to_csv(HERE/'sections.csv',index=False)
    chosen=section_frame[section_frame.method=='smooth_station_area_cg_fit']
    regions={}
    for name,mask in [('root_0_to_1p1',chosen.station_in<=1.1),('outer_1p1_to_tip',chosen.station_in>=1.1)]:
        region=chosen[mask]
        reference=2*np.trapezoid(region.pe0_area,region.station_in)
        decoded=2*np.trapezoid(region.area,region.station_in)
        regions[name]=dict(pe0_station_volume_in3=reference,decoded_volume_in3=decoded,difference_in3=decoded-reference)
    regions['scaled_total_vs_pe0_total_pct']=100*(float(2*np.trapezoid(chosen.area,chosen.station_in))/.740747-1)
    (HERE/'volume_regions.json').write_text(json.dumps(regions,indent=2)+'\n')
    results=pd.DataFrame(summary);results.to_csv(HERE/'summary.csv',index=False)
    metadata=dict(pe0=str(pe0),global_exponent=float(np.exp(fit.x[0])),global_skew=float(fit.x[1]),
                  train_stations_in=t[train,0].tolist(),heldout_stations_in=t[test,0].tolist(),
                  cgz_camber_scale_range=[float(min(camber_factors[outer])),float(max(camber_factors[outer]))],
                  local_camber_scale_range=[float(min(local_camber_factors[outer])),float(max(local_camber_factors[outer]))],
                  notes='Fits apply only at r >= 1.10 in and r < 5 in. Root/tip remain thickness-only. Only cg_anchored modifies LE datums.')
    (HERE/'settings.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(results[results.region=='outer'].drop(columns=['region','sections']).to_string(index=False))
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
