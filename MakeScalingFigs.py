#!/usr/bin/env python
### This script plots figures 2, 3, S2, S3, S4, S7, S8 of the article.
### Input files: tvsp_LightRadar_plotdata_PRTHRESHOLD_FIXBINOPTION.pickle, tvsp_LightRadar_plotdata_PRTHRESHOLD_stratSTRATOPTIONminFIXBINOPTION.pickle, tvsp_LightRadar_plotdata_temporalFIXBINOPTION.pickle
### Output files: Figure 2, 3, S2, S3, S4, S7, S8.


import pickle
import numpy as np
import os
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from cartopy import config
import cartopy.crs as ccrs
import copy
import pylab
from scipy import interpolate
from datetime import datetime, timedelta
import glob
import sys
from matplotlib.ticker import ScalarFormatter
from scipy.stats import bootstrap
from scipy.stats import gamma
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
from scipy.integrate import odeint
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA
from mpl_toolkits.axisartist.parasite_axes import HostAxes

def CCTwoCC(Td):
    bet = 17.625
    gam = 243.05
    return np.exp(bet*Td/(gam+Td)), np.exp(2*bet*Td/(gam+Td))

def Fitscaling(td,pr):
    bet = 17.625
    gam = 243.05
    nbins = len(td)
    scaling = np.zeros((3))
    weights = np.zeros((nbins))
    for ibin in range(0,nbins):
        if (ibin > 0 and ibin < nbins -1):
            weights[ibin] = 0.5 * (td[ibin+1] - td[ibin-1])
        elif (ibin == 0):
            weights[ibin] = 0.5 * (td[ibin+1] - td[ibin])
        else:
            weights[ibin] = 0.5 * (td[ibin] - td[ibin-1])

    abloc, resloc, _, _, _ = np.polyfit(td,np.log(pr[:,-2,1]),1,full=True,w=weights)
    Tdf = td[0] 
    Tdl = td[-1] 
    CCscaling = bet*gam/((gam+Tdf)*(gam+Tdl))
    scaling[1] = abloc[0]/CCscaling
    sig=np.sqrt(resloc[0])/nbins
    amin = ((abloc[0]*td[irad][-1] +  abloc[1] - sig)  - (abloc[0]*td[0] +  abloc[1] + sig))/(td[-1] - td[0])
    amax = ((abloc[0]*td[-1] +  abloc[1] + sig)  - (abloc[0]*td[0] +  abloc[1] - sig))/(td[-1] - td[0])
    scaling[0] = amin/CCscaling
    scaling[2] = amax/CCscaling
    return scaling

def Meanscaling(td,pr,iperc):
    bet = 17.625
    gam = 243.05
    nbins = len(td)
    scaling = np.zeros((3,nbins-1))
    weights = np.zeros((nbins-1))
    for ibin in range(0,nbins-1):
        weights[ibin] = (td[ibin+1] - td[ibin])

    scaling[1,:] = (np.log(pr[1:,iperc,1])-np.log(pr[0:-1,iperc,1]))/(td[1:] - td[0:-1])
    scaling[2,:] = (np.log(pr[1:,iperc,2])-np.log(pr[0:-1,iperc,0]))/(td[1:] - td[0:-1])
    scaling[0,:] = (np.log(pr[1:,iperc,0])-np.log(pr[0:-1,iperc,2]))/(td[1:] - td[0:-1])

    CCscaling = bet*gam/((gam+td[0:-1])*(gam+td[1:]))
    scalingavg = np.zeros((3))
    #scalingavg[0] = np.sum(weights*scaling[0,:]/CCscaling)/np.sum(weights)
    scalingavg[1] = np.sum(weights*scaling[1,:]/CCscaling)/np.sum(weights)
    #scalingavg[2] = np.sum(weights*scaling[2,:]/CCscaling)/np.sum(weights)
    
    scalingavg[0] = scalingavg[1] - np.sqrt(np.sum(weights*((scaling[1,:]/CCscaling) - scalingavg[1])**2)/np.sum(weights))/np.sqrt(nbins-1)
    scalingavg[2] = scalingavg[1] + np.sqrt(np.sum(weights*((scaling[1,:]/CCscaling) - scalingavg[1])**2)/np.sum(weights))/np.sqrt(nbins-1)
    return scalingavg


plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans']
plt.rcParams['font.size'] = 7

with open("tvsp_LightRadar_plotdata_0p1.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)
            
distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
bet = 17.625
gam = 243.05

iradmcsconv = 6
iconv = 2

prall = prbaaa_td[0]
prallseas = prbaaaseas_td[:,0]
prall_temp = prbaaa_temp[0]
tdall = tdbaaa[0]
tdallseas = tdbaaaseas[:,0]
tempall = tempbaaa[0]
histall = hist_aaa
histallseas = hist_seas
histall_temp = hist_aaa_temp
prconv = prallb_td[iconv,0] # 5km
prconvseas = prseasb_td[:,iconv,0] 
prconv_rad = prallb_td[1:,0]
prconv_temp = prallb_temp[iconv,0]
prconv_rad_temp = prallb_temp[1:,0]
tdconv = tdallb[iconv,0]
tdconvseas = tdseasb[:,iconv,0]
tdconv_rad = tdallb[1:,0]
tempconv = tempallb[iconv,0]
tempconv_rad = tempallb[1:,0]
prmcs_rad = prb_td[2,:,0]
prmcs_all = prbtype_td[2,0]
prmcs_rad_temp = prb_temp[2,:,0]
prmcs_all_temp = prbtype_temp[2,0]
prradmcs_rad = prradmb_td[2,:,0]
prradmcs_all = prradmbtype_td[2,0]
tdmcs_rad = tdb[2,:,0]
tdmcs_all = tdbtype[2,0]
tempmcs_rad = tempb[2,:,0]
tempmcs_all = tempbtype[2,0]
histmcs = hist_type[2,:]
histmcsconv = hist_all[2,iradmcsconv,:] ##
histconv = hist_rad[iconv,:]
histconvseas = hist_allseas[:,iconv,:]
nevconv_rad = nev_all[:,1:]
nevconv = nev_all[0,iconv] + nev_all[1,iconv] +  nev_all[2,iconv] + nev_all[3,iconv]
nevconvseas = nev_allseas[:,iconv]
nevall = nev_all[0,0] +  nev_all[0,-1] + nev_all[1,0] +  nev_all[1,-1]+ nev_all[2,0] +  nev_all[2,-1] + nev_all[3,0] +  nev_all[3,-1]
nevallseas = nev_allseas[0,0] +  nev_allseas[0,-1] + nev_allseas[1,0] +  nev_allseas[1,-1]+ nev_allseas[2,0] +  nev_allseas[2,-1] + nev_allseas[3,0] +  nev_allseas[3,-1]
nevmcs = nev_all[2,0] + nev_all[2,-1]
nevmcsconv = nev_all[2,iradmcsconv]

histmcs_temp = hist_type_temp[2,:]
histmcsconv_temp = hist_all_temp[2,iradmcsconv,:]
histconv_temp = hist_rad_temp[2,:]
nevconv_rad_temp = nev_all_temp[:,1:]
nevconv_temp = nev_all_temp[1,1] +  nev_all_temp[2,1] + nev_all_temp[3,1]
nevall_temp = nev_all_temp[0,0] +  nev_all_temp[0,-1] + nev_all_temp[1,0] +  nev_all_temp[1,-1]+ nev_all_temp[2,0] +  nev_all_temp[2,-1] + nev_all_temp[3,0] +  nev_all_temp[3,-1]
nevmcs_temp = nev_all_temp[2,0] + nev_all_temp[2,-1]
nevmcsconv_temp = nev_all_temp[2,iradmcsconv]

with open("tvsp_LightRadar_plotdata_0p1_strat10min.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)

bincNorm = 0.5 * (binhist[0:-1] + binhist[1:])
iradmcsstrat = 10
tdmcsstrat_rad = tdb[2,:,0]
prmcsstrat_rad = prb_td[2,:,0]
histmcsstrat = hist_all[2,iradmcsstrat,:]

tempmcsstrat_rad = tempb[2,:,0]
prmcsstrat_rad_temp = prb_temp[2,:,0]
histmcsstrat_temp = hist_all_temp[2,iradmcsstrat,:]

with open("tvsp_LightRadar_plotdata_0p1_strat180min.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)

prstrat_rad = prallb_td[1:,0]
prstrat_rad_temp = prallb_temp[1:,0]
tdstrat_rad = tdallb[1:,0]
tempstrat_rad = tempallb[1:,0]
nevstrat_rad = nev_all[:,1:]
nevstrat_rad_temp = nev_all_temp[:,1:]
nevstrat = nev_all[0,-1] + nev_all[1,-1] + nev_all[2,-1] + nev_all[3,-1]

prstrat = prallb_td[-1,0]
prstratseas = prseasb_td[:,-1,0]
tdstrat = tdallb[-1,0]
tdstratseas = tdseasb[:,-1,0]
histstrat = hist_rad[-1,:]
histstratseas = hist_allseas[:,-1,:]
nevstrat = nev_all[0,-1] +  nev_all[1,-1] + nev_all[2,-1] + nev_all[3,-1]
nevstratseas = nev_allseas[:,-1]

prstrat_temp = prallb_temp[-1,0]
tempstrat = tempallb[-1,0]
histstrat_temp = hist_rad_temp[-1,:]
nevstrat_temp = nev_all_temp[:,1:]
nevstrat_temp = nev_all_temp[0,-1] +  nev_all_temp[1,-1] + nev_all_temp[2,-1] + nev_all_temp[3,-1]

with open("tvsp_LightRadar_plotdata_temporal.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplestype,nsamplesall,nsamplesaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)

tdconvmolnar = tdallb[1,0]
tdconvberg = tdallb[2,0]
prconvmolnar = prallb_td[1,0]
prconvberg = prallb_td[2,0]

tempconvmolnar = tempallb[1,0]
tempconvberg = tempallb[2,0]
prconvmolnar_temp = prallb_temp[1,0]
prconvberg_temp = prallb_temp[2,0]


params = ["0p05","0p1","0p5","1p0"]
nparams = len(params)
prall_param = np.zeros((10,4,3))
tdall_param = np.zeros((10,4))
prconv_param = np.zeros((10,4,3))
tdconv_param = np.zeros((10,4))
prstrat_param = np.zeros((10,4,3))
tdstrat_param = np.zeros((10,4))

for iparam in range(0,nparams):
    with open("tvsp_LightRadar_plotdata_" + params[iparam] + ".pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)

    iperc = 4 ## 99th percentile
    prall_param[:,iparam,:] = prbaaa_td[0][:,iperc,0:3]
    tdall_param[:,iparam] = tdbaaa[0]
    prconv_param[:,iparam,:] = prallb_td[2,0][:,iperc,0:3] # 5km
    tdconv_param[:,iparam] = tdallb[2,0]

    with open("tvsp_LightRadar_plotdata_" + params[iparam] + "_strat180min" + fixbinstr + ".pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)


    prstrat_param[:,iparam,:] = prallb_td[-1,0][:,iperc,0:3]
    tdstrat_param[:,iparam] = tdallb[-1,0]


binc = 0.5 * (binhist[0:-1] + binhist[1:])
binc_temp = 0.5 * (binhist_temp[0:-1] + binhist_temp[1:])


props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)


############################## Fig. 2: Scaling of precipitation extremes with surface dew point temperature. ############################################

xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])
iperc = 4
f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,gridspec_kw={'height_ratios':[2.7,1]},figsize=(7.9,6.*7.9/10))

## all precips
ax1.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
## convective precips
ax1.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
## strat precips
ax1.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstrat[:],60*prstrat[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## Histograms
ax3.set_axis_off()
host3 = f.add_subplot(2,2,3,axes_class=HostAxes)
par3 = host3.get_aux_axes(viewlim_mode=None,sharex=host3)
host3.axis["right"].set_visible(False)
par3.axis["right"].set_visible(True)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].label.set_visible(True)
host3.plot(bincNorm,histall,color=[0,0,0.],linewidth=2)
host3.plot(bincNorm,histconv,color=[0,0,1.],linewidth=2)
host3.plot(bincNorm,histstrat,color=[1,0,0.],linewidth=2)

## Conv fraction
par3.plot(bincNorm[27:55],((histconv/histall)*(nevconv/nevall))[27:55],color=[0.4,0.4,0.4],linewidth=0.7)
par3.fill_between(bincNorm[27:55],0,((histconv/histall)*(nevconv/nevall))[27:55],color=[0.9,0.9,0.9],label='_nolegend_')
par3.set_yscale("log")
par3.set_ylim([0.001,1])
par3.set(yticks=[0.001,0.01,0.1,1])
par3.axis["right"].minor_ticks.set_visible(False)

## CC curves
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.text(21,22.5,'CC',rotation=18.5,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax1.text(1.5,15,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')
ax1.text(-0.8,125,'a',color='k',fontweight='bold',fontsize=7)
host3.text(-0.8,0.225,'c',color='k',fontweight='bold',fontsize=7)

## Axes format
host3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
ax1.set_ylabel("Precipitation rate, $P_{99}$ (mm h$^{-1}$)")
host3.set_ylabel("PDF ($\mathrm{^{o}}$C$^{-1}$)")
ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,24)
host3.set_xlim(-1,24)
ax1.set_ylim(3,120)
ax1.legend(["Total", "Convective", "Stratiform"],loc="lower right")
ax1.set_title("All")
ax1.tick_params(direction='in',which='both') 
host3.tick_params(direction='in',which='both') 
ax1.yaxis.set_ticks_position("both")
ax1.xaxis.set_ticks_position("both")
host3.yaxis.set_ticks_position("both")
host3.xaxis.set_ticks_position("both")
host3.set_ylim(0.,0.22)
host3.set_yticks([0,0.1,0.2])
ytickpos = [10,100]
yticklab = ["10","100"]

## MCS all precips
ax2.semilogy(tdmcs_all,60*prmcs_all[:,iperc,1],color=[0.,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdmcs_all[:],60*prmcs_all[:,iperc,0],60*prmcs_all[:,iperc,2],color=[0.8,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcs_all[:],60*prmcs_all[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcs_all[:],60*prmcs_all[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## MCS convective precips
irad = iradmcsconv
ax2.semilogy(tdmcs_rad[irad],60*prmcs_rad[irad][:,iperc,1],color=[0.,0,1.],linewidth=2,marker='.')  
ax2.fill_between(tdmcs_rad[irad],60*prmcs_rad[irad][:,iperc,0],60*prmcs_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcs_rad[irad][:],60*prmcs_rad[irad][:,iperc,0],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcs_rad[irad][:],60*prmcs_rad[irad][:,iperc,2],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')

## MCS strat precips
irad = iradmcsstrat
ax2.semilogy(tdmcsstrat_rad[irad],60*prmcsstrat_rad[irad][:,iperc,1],color=[1,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdmcsstrat_rad[irad],60*prmcsstrat_rad[irad][:,iperc,0],60*prmcsstrat_rad[irad][:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcsstrat_rad[irad][:],60*prmcsstrat_rad[irad][:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcsstrat_rad[irad][:],60*prmcsstrat_rad[irad][:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## Histograms
ax4.set_axis_off()
host4 = f.add_subplot(2,2,4,axes_class=HostAxes)
par4 = host4.get_aux_axes(viewlim_mode=None,sharex=host3)
par4.axis["right"].toggle(all=True)    
host4.axis["right"].set_visible(False)
par4.axis["right"].set_visible(True)
par4.axis["right"].major_ticklabels.set_visible(True)
par4.axis["right"].label.set_visible(True)
par4.axis["right"].minor_ticks.set_visible(False)

host4.plot(bincNorm,histmcs/np.sum(histmcs*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host4.plot(bincNorm,histmcsconv/np.sum(histmcsconv*(binhist[1:] - binhist[0:-1])),color=[0.,0,1.],linewidth=2)
host4.plot(bincNorm,histmcsstrat/np.sum(histmcsstrat*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

# Conv fraction
par4.plot(bincNorm[32:54],(histmcsconv/histmcs)[32:54],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par4.fill_between(bincNorm[32:54],0,(histmcsconv/histmcs)[32:54],color=[0.9,0.9,0.9],label='_nolegend_')
par4.set_yscale("log")
par4.set_ylim([0.001,1])
par4.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par4.set_ylabel("Convective fraction ($\%$)")

## CC curves
ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax2.text(21,22.5,'CC',rotation=18.5,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax2.text(1.5,15,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')
ax2.text(-1,125,'b',color='k',fontweight='bold',fontsize=7)
host4.text(-1,0.225,'d',color='k',fontweight='bold',fontsize=7)

## Axes format
host4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
#ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
#ax4.set_ylabel("PDF ($\mathrm{K^{-1}}$)")
ax2.set_xticklabels([])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(ScalarFormatter())
ax2.set_yticks(ytickpos)
#formatter = ScalarFormatter()
#formatter.set_scientific(False)
ax2.set_xlim(-1,24)
host4.set_xlim(-1,24)
ax2.set_ylim(3,120)
host4.set_ylim(0,0.22)
host4.set_yticks([0,0.1,0.2])
host4.set_yticklabels([])
ax2.set_yticklabels([])
ax2.set_yticklabels([],minor=True) 
ax2.tick_params(direction='in',which='both')
host4.tick_params(direction='in',which='both')
ax2.set_title("MCSs")
ax2.yaxis.set_ticks_position("both")
ax2.xaxis.set_ticks_position("both")
host4.yaxis.set_ticks_position("both")
host4.xaxis.set_ticks_position("both")
plt.subplots_adjust(hspace=0.12,wspace=0.05)
plt.savefig('Fig2.pdf',bbox_inches='tight',dpi=300)





############### SCALING LIGHTNING RADIUS DEPENDENCY ###############################

distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
colorradconv = [[0,0.65,1],[0,0.6,1],[0,0.55,1],[0,0.5,1],[0,0.45,1],[0,0.4,1],[0,0.35,1],[0,0.3,1],[0,0.2,1],[0,0,1],[0,0,0.8],[0,0,0.6],[0,0,0.5],[0,0,0.4],[0,0,0.2]]
#distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km
ytickpos = [10,100]
yticklab = ["10","100"]
iperc = 4

f = plt.figure(figsize=(7.75,8.1*7.75/10))
ax1=f.add_subplot(2,2,1)

# plots different light radius thresholds
irad=1
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=5
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=8
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


irad=9
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=10
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


irad=11
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=13
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=14
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


# CC curves
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19.5,20.5,'CC',rotation=17,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax1.text(1.5,14.6,'2xCC',rotation=41,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

# Axes
ax1.set_ylabel("Precipitation rate, $P_{99}$ (mm h$^{-1}$)")
ax1.set_xlim(-1,22)
#ax1.set_xticklabels([])
ax1.set_ylim(9,120)    
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.legend(title='Radius $r_{cv}$',loc=2)
ax1.yaxis.set_ticks_position('both')
ax1.xaxis.set_ticks_position('both')
ax1.tick_params(direction='in',which='both')
ax1.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")



ax2=f.add_subplot(2,2,2)
# Plots
irad=1
ax2.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label="$r_{cv}$=" + str(distrad[irad]) + " km")  
ax2.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

ax2.semilogy(tdconvmolnar,60*prconvmolnar[:,iperc,1],color=[0,0.6,0.2],linewidth=2,marker='.',label="M15")  
ax2.fill_between(tdconvmolnar[:],60*prconvmolnar[:,iperc,0],60*prconvmolnar[:,iperc,2],color=[0.8,1,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconvmolnar[:],60*prconvmolnar[:,iperc,2],color=[0,0.6,0.2],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconvmolnar[:],60*prconvmolnar[:,iperc,0],color=[0,0.6,0.2],linewidth=0.5,label='_nolegend_')

ax2.semilogy(tdconvberg,60*prconvberg[:,iperc,1],color=[0,0.3,0.2],linewidth=2,marker='.',label="B13")  
ax2.fill_between(tdconvberg[:],60*prconvberg[:,iperc,0],60*prconvberg[:,iperc,2],color=[0.8,1,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconvberg[:],60*prconvberg[:,iperc,2],color=[0,0.3,0.2],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconvberg[:],60*prconvberg[:,iperc,0],color=[0,0.3,0.2],linewidth=0.5,label='_nolegend_')

# CC curves

ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

#ax2.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(TdCC,10.*np.exp(bet*TdCC/(gam+TdCC)),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax2.text(19.5,20.5,'CC',rotation=17,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax2.text(1.5,14.6,'2xCC',rotation=41,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

# Axes
#ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
ax2.set_xlim(-1,22)
ax2.set_yticklabels([])
ax2.set_ylim(9,120)    
#ax2.yaxis.set_major_formatter(ScalarFormatter())
#ax2.yaxis.set_minor_formatter(ScalarFormatter())
#ax2.set_yticks(ytickpos)
#ax2.set_yticklabels(yticklab) 
##ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)
ax2.legend(loc=2)
ax2.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
ax2.yaxis.set_ticks_position('both')
ax2.xaxis.set_ticks_position('both')
ax2.tick_params(direction='in',which='both')

# Scaling rate as a function radius
ax3=f.add_subplot(2,2,3,axes_class=HostAxes)
nrad = len(distrad)
nbins = len(tdconv)
scalingconv = np.zeros((nrad,3))
scalingstrat= np.zeros((nrad,3))
convfrconv = np.zeros((nrad))
stratfr = np.zeros((nrad))
for irad in range(0,nrad):
    scalingconv[irad,:] = Meanscaling(tdconv_rad[irad],prconv_rad[irad],iperc)
    convfrconv[irad] = np.sum(nevconv_rad[:,1])/np.sum(nevconv_rad[:,irad])
    scalingstrat[irad,:] = Meanscaling(tdstrat_rad[irad],prstrat_rad[irad],iperc)
    stratfr[irad] =  ( np.sum(nevstrat_rad[:,-1]) / np.sum(nevstrat_rad[:,irad]))

scalingtot = Meanscaling(tdall,prall,iperc)
scalingberg = Meanscaling(tdconvberg,prconvberg,iperc)
scalingmolnar = Meanscaling(tdconvmolnar,prconvmolnar,iperc)


#plt.subplots_adjust(right=0.95)
par1 = ax3.get_aux_axes(viewlim_mode=None,sharex=ax3)#host.twinx()
ax3.axis["right"].set_visible(False)
par1.axis["right"].set_visible(False)
par1.axis["right"].major_ticklabels.set_visible(False)
par1.axis["right"].label.set_visible(False)
ax3.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax3.errorbar(distrad[irad],scalingconv[irad,1],yerr=scalingconv[irad,2] - scalingconv[irad,1],linestyle='None',marker='.',capsize=2,color=colorradconv[irad])

#ax3.errorbar(450,scalingtot[1],yerr=scalingtot[2] - scalingtot[1],linestyle='None',marker='.',capsize=2,color='k',clip_on=False)
#ax3.errorbar(450,scalingberg[1],yerr=scalingberg[2] - scalingberg[1],linestyle='None',marker='.',capsize=2,color=[0,0.3,0.2],clip_on=False)
#ax3.errorbar(450,scalingmolnar[1],yerr=scalingmolnar[2] - scalingmolnar[1],linestyle='None',marker='.',capsize=2,color=[0,0.6,0.2],clip_on=False)


#ax3.arrow(60,0.65,-40,0,head_width=0.05,head_length=5,color=colorradconv[0])
#ax3.text(21,0.7,"convective",color=colorradconv[0],fontweight='bold')
ax3.text(7,0.7,"Convective",color=colorradconv[0],fontweight='bold',fontsize=7)

p2,=par1.plot(distrad,convfrconv,'g')
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par1.axis["right"].line.set_color(p2.get_color())
par1.axis["right"].toggle(all=True)    
par1.axis["right"].label.set_color(p2.get_color())
ax3.set_xlabel('Radius with lightning, $r_{cv}$ (km)')
ax3.set_ylabel('Scaling rate ($\mathrm{\%\,^{o}}$C$^{-1}$)')
par1.set_ylabel('Convective fraction')
ax3.set_xscale("log")
par1.set_yscale("log")
ax3.set_xlim(4,400)
par1.set_ylim([0.04,1])


ax4=f.add_subplot(2,2,4,axes_class=HostAxes,sharey=ax3)
par2 = ax4.get_aux_axes(viewlim_mode=None,sharex=ax4)#host.twinx()
ax4.axis["right"].set_visible(False)
ax4.axis["left"].set_visible(False)
par2.axis["right"].set_visible(True)
par2.axis["right"].major_ticklabels.set_visible(True)
par2.axis["right"].label.set_visible(True)
#par2.spines["right"].set_color('green')
par2.axis["right"].label.set_color('green')

colorradstrat = [[1,0.4,0.4],[1,0.3,0.3],[1,0.2,0.2],[1,0.1,0.1],[1,0.,0],[0.9,0.,0],[0.8,0.,0],[0.7,0.,0],[0.6,0.,0],[0.5,0,0],[0.45,0,0],[0.4,0,0],[0.35,0,0],[0.3,0,0.],[0.25,0,0.]]
colorradstrat.reverse()
ax4.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax4.errorbar(distrad[irad],scalingstrat[irad,1],yerr=scalingstrat[irad,2] - scalingstrat[irad,1],linestyle='None',marker='.',capsize=2,color=colorradstrat[irad])
p2,=par2.plot(distrad,stratfr,'g')

#ax4.arrow(25,0.65,50,0,head_width=0.05,head_length=15,color=colorradstrat[-1])
#ax4.text(28,0.7,"stratiform",color=colorradstrat[-1],fontweight='bold')
ax4.text(140,0.7,"Stratiform",color=colorradstrat[-1],fontweight='bold',fontsize=7)
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par2.axis["right"].line.set_color(p2.get_color())
par2.axis["right"].toggle(all=True)    
par2.axis["right"].label.set_color(p2.get_color())
ax4.set_xlabel('Radius with no lightning, $r_{st}$ (km)')
ax4.set_ylabel('Scaling')
par2.set_ylabel('Fraction')
ax4.set_xscale("log")
par2.set_yscale("log")

par1.spines['right'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(True)
ax4.grid(True)
ax4.spines['left'].set_visible(False)
par2.spines['left'].set_visible(False)
par2.set_ylim([0.04,1])
#ax3.yaxis.tick_left()
#ax3.tick_params(labelright='off')
#ax4.yaxis.tick_right()
#par2.yaxis.set_major_formatter(ScalarFormatter())
#par2.yaxis.set_minor_formatter(ScalarFormatter())
#par2.set_yticks(np.logspace(0.04,))
#par2.set_yticklabels(yticklab) 
#ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)

#kwargs=dict(transform=ax3.transAxes,color='k',clip_on=False)
#ax3.plot(300 + np.cos(0.5*np.arange(0,500)),5.5 + np.arange(0,500)/100.,**kwargs)

ax3.plot(450.*np.exp(0.1*np.cos((41*np.pi/499.)*np.arange(0,500))),0.6+np.arange(0,500)/((499./1.4)),'k',clip_on=False,linewidth=0.1, alpha=0.25)
ax4.set_ylim(0.8,1.6)
ax4.set_xlim(4,400)
ax3.set_xlim(4,400)
ax3.set_yticks([0.6,0.8,1,1.2,1.4,1.6,1.8,2]) 
ax3.set_yticklabels(["0.6 CC","0.8 CC", "1 CC","1.2 CC","1.4 CC","1.6 CC","1.8 CC","2 CC"])
par2.tick_params(axis='y',colors='green')
par2.yaxis.label.set_color('green')
ax4.yaxis.label.set_color('green')
ax4.scatter(3.55,scalingtot[1],200,marker='*',color='k',clip_on=False)
ax4.scatter(3.55,scalingberg[1],200,marker='*',color=[0,0.3,0.2],clip_on=False)
ax4.scatter(3.55,scalingmolnar[1],200,marker='*',color=[0,0.6,0.2],clip_on=False)
ax4.text(3.55,0.7,"Mixed",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax4.text(3.55,1.28,"M15",color=[0,0.6,0.2],fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax4.text(3.55,1.57,"B13",color=[0,0.3,0.2],fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax4.text(3.55,1.75,"TOT",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax4.text(40,1.82,"Strat. frac.",color='g',clip_on=False,fontsize=7,rotation=9)
ax3.text(14.5,1.4,"Conv. frac.",color='g',clip_on=False,fontsize=7,rotation=-40)
ax3.text(4.1,2.01,'c',fontweight='bold',fontsize=7)
ax4.text(4.1,2.01,'d',fontweight='bold',fontsize=7)
#ax1.text(20,11,'a',fontweight='bold',fontsize=18)
ax1.text(-0.8,123,'a',fontweight='bold',fontsize=7)
ax2.text(-0.8,123,'b',fontweight='bold',fontsize=7)
par2.axis["right"].major_ticklabels.set_color('green')
par2.set(yticks=[0.1,1],yticklabels=['0.1','1'])

plt.subplots_adjust(wspace=0.05)
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingConv_article.pdf',bbox_inches='tight',dpi=300)
plt.show()





######################### SCALING ALL, CONVECTIVE, STRATIFORM : percentiles ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])

f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,figsize=(8.4,(8.5/9)*6.))

## all precips
iperc = 2
ax1.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax1.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax1.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstrat[:],60*prstrat[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax1.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19.5,20.8,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax1.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
#ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate (mm h$^{-1}$)")
#ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
ax1.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax1.set_ylim(1,100)
ax1.legend(["Total", "Convective", "Stratiform"],loc=2)
ax1.tick_params(direction='in',which='both') 
ax1.text(-0.8,103,'a',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax1.yaxis.set_ticks_position("both")


iperc = 3
ax2.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax2.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax2.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax2.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax2.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax2.fill_between(tdstrat[:],60*prstrat[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdstrat[:],60*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdstrat[:],60*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax2.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax2.text(19.5,20.8,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax2.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
#ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
#ax1.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
#ax1.set_xticklabels([])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(ScalarFormatter())
ax2.set_yticks(ytickpos)
ax2.set_yticklabels("")
ax2.set_yticklabels("",minor=True)    
ax2.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax2.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax2.set_ylim(1,100)
#ax2.legend(["Total", "Convective", "Stratiform"],loc=2)
ax2.tick_params(direction='in',which='both') 
ax2.text(-0.8,103,'b',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax2.yaxis.set_ticks_position("both")


iperc = 5
ax3.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax3.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax3.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax3.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax3.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax3.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax3.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax3.fill_between(tdstrat[:],60*prstrat[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax3.semilogy(tdstrat[:],60*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdstrat[:],60*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax3.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,160*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,160*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax3.text(19.5,20.8,'CC',rotation=12,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax3.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
ax3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
ax3.set_ylabel("Precipitation rate (mm h$^{-1}$)")
#ax1.set_xticklabels([])
ax3.yaxis.set_major_formatter(ScalarFormatter())
ax3.yaxis.set_minor_formatter(ScalarFormatter())
ax3.set_yticks(ytickpos)
ax3.set_yticklabels(yticklab)
ax3.set_yticklabels("",minor=True)    
#ax3.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax3.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax3.set_ylim(3,200)
#ax2.legend(["Total", "Convective", "Stratiform"],loc=2)
ax3.tick_params(direction='in',which='both') 
ax3.text(-0.8,205,'c',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax3.yaxis.set_ticks_position("both")


iperc = 6
ax4.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax4.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax4.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax4.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax4.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax4.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax4.semilogy(tdstrat,60*prstrat[:,-1,1],color=[1,0,0],linewidth=2,marker='.')  
ax4.fill_between(tdstrat[:],60*prstrat[:,-1,0],60*prstrat[:,-1,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax4.semilogy(tdstrat[:],60*prstrat[:,-1,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdstrat[:],60*prstrat[:,-1,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax4.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,160*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,160*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax4.text(19.5,20.8,'CC',rotation=12,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax4.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
ax4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
#ax4.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
#ax1.set_xticklabels([])
ax4.yaxis.set_major_formatter(ScalarFormatter())
ax4.yaxis.set_minor_formatter(ScalarFormatter())
ax4.set_yticks(ytickpos)
ax4.set_yticklabels("")
ax4.set_yticklabels("",minor=True)    
#ax4.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax4.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax4.set_ylim(3,200)
#ax2.legend(["Total", "Convective", "Stratiform"],loc=2)
ax4.tick_params(direction='in',which='both')
ax4.text(-0.8,205,'d',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax4.yaxis.set_ticks_position("both")

plt.subplots_adjust(hspace=0.08,wspace=0.05)

plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all_percentile.pdf',bbox_inches='tight',dpi=300)
plt.show()






######################### SCALING ALL, CONVECTIVE, STRATIFORM : threshold ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])

f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,figsize=(8.,(8/9)*6.))

## all precips
iparam = 0
ax1.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tdall_param[:,iparam],60*prall_param[:,iparam,0],60*prall_param[:,iparam,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax1.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],60*prconv_param[:,iparam,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax1.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax1.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19.5,20.8,'CC',rotation=10.5,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax1.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
#ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate, $P_{99}$ (mm h$^{-1}$)")
#ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
ax1.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax1.set_ylim(3,200)
ax1.legend(["Total", "Convective", "Stratiform"],loc=2)
ax1.tick_params(direction='in',which='both') 
ax1.text(-0.8,205,'a',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax1.yaxis.set_ticks_position("both")


## all precips
iparam = 1
ax2.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,1],color=[0,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdall_param[:,iparam],60*prall_param[:,iparam,0],60*prall_param[:,iparam,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax2.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax2.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,1],color=[0,0,1.],linewidth=2,marker='.')  
ax2.fill_between(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],60*prconv_param[:,iparam,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax2.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0],linewidth=2,marker='.')  
ax2.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax2.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax2.text(19.5,20.8,'CC',rotation=10.5,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax2.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
#ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
#ax1.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
#ax1.set_xticklabels([])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(ScalarFormatter())
ax2.set_yticks(ytickpos)
ax2.set_yticklabels("")
ax2.set_yticklabels("",minor=True)    
ax2.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax2.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax2.set_ylim(3,200)
#ax2.legend(["Total", "Convective", "Stratiform"],loc=2)
ax2.tick_params(direction='in',which='both') 
ax2.text(-0.8,205,'b',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax2.yaxis.set_ticks_position("both")


iparam = 2
ax3.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,1],color=[0,0,0.],linewidth=2,marker='.')  
ax3.fill_between(tdall_param[:,iparam],60*prall_param[:,iparam,0],60*prall_param[:,iparam,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax3.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax3.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,1],color=[0,0,1.],linewidth=2,marker='.')  
ax3.fill_between(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],60*prconv_param[:,iparam,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax3.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax3.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0],linewidth=2,marker='.')  
ax3.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax3.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax3.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax3.semilogy(TdCC,160*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax3.semilogy(TdCC,160*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax3.text(19.5,20.8,'CC',rotation=10.5,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax3.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
ax3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
ax3.set_ylabel("Precipitation rate, $P_{99}$ (mm h$^{-1}$)")
#ax1.set_xticklabels([])
ax3.yaxis.set_major_formatter(ScalarFormatter())
ax3.yaxis.set_minor_formatter(ScalarFormatter())
ax3.set_yticks(ytickpos)
ax3.set_yticklabels(yticklab)
ax3.set_yticklabels("",minor=True)    
#ax3.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax3.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax3.set_ylim(3,200)
#ax2.legend(["Total", "Convective", "Stratiform"],loc=2)
ax3.tick_params(direction='in',which='both') 
ax3.text(-0.8,205,'c',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax3.yaxis.set_ticks_position("both")


iparam = 3
ax4.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,1],color=[0,0,0.],linewidth=2,marker='.')  
ax4.fill_between(tdall_param[:,iparam],60*prall_param[:,iparam,0],60*prall_param[:,iparam,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax4.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdall_param[:,iparam],60*prall_param[:,iparam,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ax4.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,1],color=[0,0,1.],linewidth=2,marker='.')  
ax4.fill_between(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],60*prconv_param[:,iparam,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax4.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdconv_param[:,iparam],60*prconv_param[:,iparam,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')

## strat precips
ax4.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0],linewidth=2,marker='.')  
ax4.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax4.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax4.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax4.semilogy(TdCC,160*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax4.semilogy(TdCC,160*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax4.text(19.5,20.8,'CC',rotation=10.5,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax4.text(1,13.5,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
ax4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
#ax4.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
#ax1.set_xticklabels([])
ax4.yaxis.set_major_formatter(ScalarFormatter())
ax4.yaxis.set_minor_formatter(ScalarFormatter())
ax4.set_yticks(ytickpos)
ax4.set_yticklabels("")
ax4.set_yticklabels("",minor=True)    
#ax4.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax4.set_xlim(-1,22)
#ax2.set_xlim(-1,22)
ax4.set_ylim(3,200)
#ax2.legend(["Total", "Convective", "Stratiform"],loc=2)
ax4.tick_params(direction='in',which='both')
ax4.text(-0.8,205,'d',color='k',fontweight='bold',fontsize=7,horizontalalignment='center')
ax4.yaxis.set_ticks_position("both")

plt.subplots_adjust(hspace=0.08,wspace=0.05)

plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all_threshold.pdf',bbox_inches='tight',dpi=300)
plt.show()








################################################################################################################################
################################################################################################################################
################################################################################################################################
################################################ Scaling with temperature ######################################################
################################################################################################################################
################################################################################################################################
################################################################################################################################


#### Fig 2. ####
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,40,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])
iperc = 4
f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,gridspec_kw={'height_ratios':[2.7,1]},figsize=(10.,6.))

## all precips
ax1.semilogy(tempall,60*prall_temp[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tempall[:],60*prall_temp[:,iperc,0],60*prall_temp[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tempall[:],60*prall_temp[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempall[:],60*prall_temp[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
## convective precips
ax1.semilogy(tempconv,60*prconv_temp[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tempconv[:],60*prconv_temp[:,iperc,0],60*prconv_temp[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv[:],60*prconv_temp[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv[:],60*prconv_temp[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
## strat precips
ax1.semilogy(tempstrat,60*prstrat_temp[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tempstrat[:],60*prstrat_temp[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tempstrat[:],60*prstrat_temp[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempstrat[:],60*prstrat_temp[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## Histograms
ax3.set_axis_off()
host3 = f.add_subplot(2,2,3,axes_class=HostAxes)
par3 = host3.get_aux_axes(viewlim_mode=None,sharex=host3)
host3.axis["right"].set_visible(False)
par3.axis["right"].set_visible(True)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].label.set_visible(True)
indsup5=(binc_temp>=5)
host3.plot(binc_temp[indsup5],histall_temp[indsup5],color=[0,0,0.],linewidth=2)
host3.plot(binc_temp[indsup5],histconv_temp[indsup5],color=[0,0,1.],linewidth=2)
host3.plot(binc_temp[indsup5],histstrat_temp[indsup5],color=[1,0,0.],linewidth=2)

## Conv fraction

par3.plot(binc_temp[27:],((histconv_temp/histall_temp)*(nevconv_temp/nevall_temp))[27:],color=[0.4,0.4,0.4],linewidth=0.7)
par3.fill_between(binc_temp[27:],0,((histconv_temp/histall_temp)*(nevconv_temp/nevall_temp))[27:],color=[0.9,0.9,0.9],label='_nolegend_')
par3.set_yscale("log")
par3.set_ylim([0.0008,1])
par3.set(yticks=[0.001,0.01,0.1,1])
par3.axis["right"].minor_ticks.set_visible(False)

print("Mean slope for convective fraction, ALL")
print((np.log((histconv_temp/histall_temp)*(nevconv_temp/nevall_temp))[-1] - np.log((histconv_temp/histall_temp)*(nevconv_temp/nevall_temp))[24])/(binc_temp[-1]-binc_temp[24]))
#np.polyfit(binc_temp[24:],np.log((histconv_temp/histall_temp)*(nevconv_temp/nevall_temp))[24:],1)
#print((np.log(prall[:,iperc,1])[-1] - np.log(prall[:,iperc,1])[3])/(tdall[-1]-tdall[3]))


## CC curves
ax1.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,0.15625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(29,18.5,'CC',rotation=22.5,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(9.3,12,'2xCC',rotation=45,color=[0.2,0.2,0.2],fontsize=12)
ax1.text(4.2,125,'a',color='k',fontweight='bold',fontsize=15)
host3.text(4.2,0.215,'c',color='k',fontweight='bold',fontsize=15)

## Axes format
host3.set_xlabel("Surface temperature, $T$ ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate, $P_{99}$ ($\mathrm{mm\,h^{-1}}$)")
host3.set_ylabel("PDF ($\mathrm{^{o}C^{-1}}$)")
ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(4,35)
host3.set_xlim(4,35)
ax1.set_ylim(3,120)
ax1.legend(["Total", "Convective", "Stratiform"],loc="lower right")
ax1.set_title("All")
ax1.tick_params(direction='in',which='both') 
host3.tick_params(direction='in',which='both') 
ax1.yaxis.set_ticks_position("both")
ax1.xaxis.set_ticks_position("both")
host3.yaxis.set_ticks_position("both")
host3.xaxis.set_ticks_position("both")
host3.set_ylim(-0.01,0.21)
host3.set_yticks([0,0.1,0.2])
#plt.subplots_adjust(hspace=0.1)


#xlims = [(0,10),(0,18),(10,25),(2,17)]
#ylims = [(5,30),(8,150),(20,200),(5,100)]

ytickpos = [10,100]
yticklab = ["10","100"]

## MCS all precips
ax2.semilogy(tempmcs_all,60*prmcs_all_temp[:,iperc,1],color=[0.,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tempmcs_all[:],60*prmcs_all_temp[:,iperc,0],60*prmcs_all_temp[:,iperc,2],color=[0.8,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tempmcs_all[:],60*prmcs_all_temp[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tempmcs_all[:],60*prmcs_all_temp[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_all,10*prradmcs_all[:,-2,1],color=[0.3,0,0.3],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_all[:],10*prradmcs_all[:,-2,0],10*prradmcs_all[:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_all[:],10*prradmcs_all[:,-2,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_all[:],10*prradmcs_all[:,-2,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')


## MCS convective precips
irad = iradmcs
ax2.semilogy(tempmcs_rad[irad],60*prmcs_rad_temp[irad][:,iperc,1],color=[0.,0,1.],linewidth=2,marker='.')  
ax2.fill_between(tempmcs_rad[irad],60*prmcs_rad_temp[irad][:,iperc,0],60*prmcs_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tempmcs_rad[irad][:],60*prmcs_rad_temp[irad][:,iperc,0],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tempmcs_rad[irad][:],60*prmcs_rad_temp[irad][:,iperc,2],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,1],color=[0.5,0,1.],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,0],10*prradmcs_rad[irad][:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,0],color=[0.5,0,1.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,2],color=[0.5,0,1.],linewidth=0.5,label='_nolegend_')

## MCS strat precips
irad = 8
ax2.semilogy(tempmcsstrat_rad[irad],60*prmcsstrat_rad_temp[irad][:,-2,1],color=[1,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tempmcsstrat_rad[irad],60*prmcsstrat_rad_temp[irad][:,-2,0],60*prmcsstrat_rad_temp[irad][:,-2,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tempmcsstrat_rad[irad][:],60*prmcsstrat_rad_temp[irad][:,-2,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tempmcsstrat_rad[irad][:],60*prmcsstrat_rad_temp[irad][:,-2,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,1],color=[1,0,0.5],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,0],10*prradmcs_rad[irad][:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,0],color=[1,0,0.5],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,2],color=[1,0,0.5],linewidth=0.5,label='_nolegend_')


## Histograms
ax4.set_axis_off()
host4 = f.add_subplot(2,2,4,axes_class=HostAxes)
par4 = host4.get_aux_axes(viewlim_mode=None,sharex=host3)
par4.axis["right"].toggle(all=True)    
host4.axis["right"].set_visible(False)
par4.axis["right"].set_visible(True)
par4.axis["right"].major_ticklabels.set_visible(True)
par4.axis["right"].label.set_visible(True)
par4.axis["right"].minor_ticks.set_visible(False)

host4.plot(binc_temp[indsup5],(histmcs_temp/np.sum(histmcs_temp*(binhist_temp[1:] - binhist_temp[0:-1])))[indsup5],color=[0,0,0.],linewidth=2)
host4.plot(binc_temp[indsup5],(histmcsconv_temp/np.sum(histmcsconv_temp*(binhist_temp[1:] - binhist_temp[0:-1])))[indsup5],color=[0.,0,1.],linewidth=2)
host4.plot(binc_temp[indsup5],(histmcsstrat_temp/np.sum(histmcsstrat_temp*(binhist_temp[1:] - binhist_temp[0:-1])))[indsup5],color=[1,0,0.],linewidth=2)

# Conv fraction
par4.plot(binc_temp[25:],(histmcsconv_temp/histmcs_temp)[25:],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par4.fill_between(binc_temp[25:],0,(histmcsconv_temp/histmcs_temp)[25:],color=[0.9,0.9,0.9],label='_nolegend_')
par4.set_yscale("log")
par4.set_ylim([0.0008,1])
par4.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par4.set_ylabel("Convective fraction ($\%$)")

print("Mean slope for convective fraction, MCS")
print((np.log(histmcsconv_temp/histmcs_temp)[-1] - np.log((histmcsconv_temp/histmcs_temp))[25])/(binc_temp[-1]-binc_temp[25]))


## CC curves
ax2.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,0.15625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax2.text(29,18.5,'CC',rotation=22.5,color=[0.4,0.4,0.4],fontsize=12)
ax2.text(9.3,12,'2xCC',rotation=45,color=[0.2,0.2,0.2],fontsize=12)
ax2.text(4.2,125,'b',color='k',fontweight='bold',fontsize=7)
host4.text(4.2,0.215,'d',color='k',fontweight='bold',fontsize=7)

## Axes format
host4.set_xlabel("Surface temperature, $T$ ($\mathrm{^{o}}$C)")
#ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
#ax4.set_ylabel("PDF ($\mathrm{K^{-1}}$)")
ax2.set_xticklabels([])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(ScalarFormatter())
ax2.set_yticks(ytickpos)
#formatter = ScalarFormatter()
#formatter.set_scientific(False)
ax2.set_xlim(4,35)
host4.set_xlim(4,35)
ax2.set_ylim(3,120)
host4.set_ylim(-0.01,0.21)
host4.set_yticks([0,0.1,0.2])
host4.set_yticklabels([])
ax2.set_yticklabels([])
ax2.set_yticklabels([],minor=True) 
ax2.tick_params(direction='in',which='both')
host4.tick_params(direction='in',which='both')
ax2.set_title("MCSs")
ax2.yaxis.set_ticks_position("both")
ax2.xaxis.set_ticks_position("both")
host4.yaxis.set_ticks_position("both")
host4.xaxis.set_ticks_position("both")
plt.subplots_adjust(hspace=0.12,wspace=0.05)
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingAllandMCSs_article_T.png',bbox_inches='tight',dpi=300)




### Fig 3. ###

xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TempCC = np.arange(5,40,1)
prCC, prTwoCC = CCTwoCC(TempCC)


distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
colorradconv = [[0,0.65,1],[0,0.6,1],[0,0.55,1],[0,0.5,1],[0,0.45,1],[0,0.4,1],[0,0.35,1],[0,0.3,1],[0,0.2,1],[0,0,1],[0,0,0.8],[0,0,0.6],[0,0,0.5],[0,0,0.4],[0,0,0.2]]
#distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km
ytickpos = [10,100]
yticklab = ["10","100"]
iperc = 4

f = plt.figure(figsize=(6,(6/7.5)*5))
# Scaling rate as a function radius
ax1=f.add_subplot(1,2,1,axes_class=HostAxes,position=[0,0,0.49,0.45])
nrad = len(distrad)
nbins = len(tdconv)
scalingconv = np.zeros((nrad,3))
scalingstrat= np.zeros((nrad,3))
convfrconv = np.zeros((nrad))
stratfr = np.zeros((nrad))
for irad in range(0,nrad):
    scalingconv[irad,:] = Meanscaling(tempconv_rad[irad],prconv_rad_temp[irad],iperc)
    convfrconv[irad] = np.sum(nevconv_rad_temp[:,1])/np.sum(nevconv_rad_temp[:,irad])
    scalingstrat[irad,:] = Meanscaling(tempstrat_rad[irad],prstrat_rad_temp[irad],iperc)
    stratfr[irad] =  ( np.sum(nevstrat_rad_temp[:,-1]) / np.sum(nevstrat_rad_temp[:,irad]))

scalingtot = Meanscaling(tempall,prall_temp,iperc)
#scalingberg = Meanscaling(tdconvberg,prconvberg,iperc)
#scalingmolnar = Meanscaling(tdconvmolnar,prconvmolnar,iperc)


#plt.subplots_adjust(right=0.95)
par1 = ax1.get_aux_axes(viewlim_mode=None,sharex=ax1)#host.twinx()
ax1.axis["right"].set_visible(False)
par1.axis["right"].set_visible(False)
par1.axis["right"].major_ticklabels.set_visible(False)
par1.axis["right"].label.set_visible(False)
ax1.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax1.errorbar(distrad[irad],scalingconv[irad,1],yerr=scalingconv[irad,2] - scalingconv[irad,1],linestyle='None',marker='.',capsize=2,color=colorradconv[irad])

#ax3.errorbar(450,scalingtot[1],yerr=scalingtot[2] - scalingtot[1],linestyle='None',marker='.',capsize=2,color='k',clip_on=False)
#ax3.errorbar(450,scalingberg[1],yerr=scalingberg[2] - scalingberg[1],linestyle='None',marker='.',capsize=2,color=[0,0.3,0.2],clip_on=False)
#ax3.errorbar(450,scalingmolnar[1],yerr=scalingmolnar[2] - scalingmolnar[1],linestyle='None',marker='.',capsize=2,color=[0,0.6,0.2],clip_on=False)


#ax3.arrow(60,0.65,-40,0,head_width=0.05,head_length=5,color=colorradconv[0])
#ax3.text(21,0.7,"convective",color=colorradconv[0],fontweight='bold')
ax1.text(4.3,0.7,"Convective",color=colorradconv[0],fontweight='bold',fontsize=7)

p2,=par1.plot(distrad,convfrconv,'g')
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par1.axis["right"].line.set_color(p2.get_color())
par1.axis["right"].toggle(all=True)    
par1.axis["right"].label.set_color(p2.get_color())
ax1.set_xlabel('Radius with lightning, $r_{cv}$ (km)')
ax1.set_ylabel('Scaling rate ($\mathrm{\%\,^{o}}$C$^{-1}$)')
par1.set_ylabel('Convective fraction')
ax1.set_xscale("log")
par1.set_yscale("log")
ax1.set_xlim(4,400)
par1.set_ylim([0.04,1])


ax2=f.add_subplot(1,2,2,axes_class=HostAxes,sharey=ax1,position=[0.51,0.,0.49,0.45])
par2 = ax2.get_aux_axes(viewlim_mode=None,sharex=ax2)#host.twinx()
ax1.axis["right"].set_visible(False)
ax1.axis["left"].set_visible(True)
ax2.axis["left"].set_visible(False)
par2.axis["right"].set_visible(True)
par2.axis["right"].major_ticklabels.set_visible(True)
par2.axis["right"].label.set_visible(True)
#par2.spines["right"].set_color('green')
par2.axis["right"].label.set_color('green')

colorradstrat = [[1,0.4,0.4],[1,0.3,0.3],[1,0.2,0.2],[1,0.1,0.1],[1,0.,0],[0.9,0.,0],[0.8,0.,0],[0.7,0.,0],[0.6,0.,0],[0.5,0,0],[0.45,0,0],[0.4,0,0],[0.35,0,0],[0.3,0,0.],[0.25,0,0.]]
colorradstrat.reverse()
ax2.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax2.errorbar(distrad[irad],scalingstrat[irad,1],yerr=scalingstrat[irad,2] - scalingstrat[irad,1],linestyle='None',marker='.',capsize=2,color=colorradstrat[irad])
p2,=par2.plot(distrad,stratfr,'g')

#ax4.arrow(25,0.65,50,0,head_width=0.05,head_length=15,color=colorradstrat[-1])
#ax4.text(28,0.7,"stratiform",color=colorradstrat[-1],fontweight='bold')
ax2.text(160,0.7,"Stratiform",color=colorradstrat[-1],fontweight='bold',fontsize=7)
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par2.axis["right"].line.set_color(p2.get_color())
par2.axis["right"].toggle(all=True)    
par2.axis["right"].label.set_color(p2.get_color())
ax2.set_xlabel('Radius with no lightning, $r_{st}$ (km)')
par2.set_ylabel('Fraction')
ax2.set_xscale("log")
par2.set_yscale("log")

par1.spines['right'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax1.grid(True)
ax2.grid(True)
ax2.spines['left'].set_visible(False)
par2.spines['left'].set_visible(False)
par2.set_ylim([0.04,1])
#ax3.yaxis.tick_left()
#ax3.tick_params(labelright='off')
#ax4.yaxis.tick_right()
#par2.yaxis.set_major_formatter(ScalarFormatter())
#par2.yaxis.set_minor_formatter(ScalarFormatter())
#par2.set_yticks(np.logspace(0.04,))
#par2.set_yticklabels(yticklab) 
#ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)

#kwargs=dict(transform=ax3.transAxes,color='k',clip_on=False)
#ax3.plot(300 + np.cos(0.5*np.arange(0,500)),5.5 + np.arange(0,500)/100.,**kwargs)

#ax3.plot(460.*np.exp(0.1*np.cos((41*np.pi/499.)*np.arange(0,500))),0.6+np.arange(0,500)/((499./1.4)),'k',clip_on=False,linewidth=0.25)
#ax3.plot(460.*np.exp(0.08*np.cos((41*np.pi/499.)*np.arange(0,500))),0.6+np.arange(0,500)/((499./1.4)),'k',clip_on=False,linewidth=0.25)
ax2.plot(3.65*np.exp(0.09*np.cos((35*np.pi/499.)*np.arange(0,500))),0.2+np.arange(0,500)/((499./1.6)),'k',clip_on=False,linewidth=0.1, alpha=0.35)

ax2.set_ylim(0.2,1.6)
ax2.set_xlim(4,400)
ax1.set_xlim(4,400)
ax1.set_yticks([0.2,0.4,0.6,0.8,1,1.2,1.4,1.6,1.8]) 
ax1.set_yticklabels(["0.2 CC","0.4 CC","0.6 CC","0.8 CC", "1 CC","1.2 CC","1.4 CC","1.6 CC","1.8 CC"])
par2.tick_params(axis='y',colors='green')
par2.yaxis.label.set_color('green')
ax2.yaxis.label.set_color('green')
ax2.scatter(3.675,scalingtot[1],200,marker='*',color='k',clip_on=False)
ax2.text(3.675,0.7,"Mixed",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax2.text(3.675,1.52,"TOT",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax2.text(25,1.58,"Strat. frac.",color='g',clip_on=False,fontsize=7,rotation=7)
ax1.text(14.5,1.125,"Conv. frac.",color='g',clip_on=False,fontsize=7,rotation=-35)
ax1.text(4,1.81,'a',fontweight='bold',fontsize=7)
ax2.text(4,1.81,'b',fontweight='bold',fontsize=7)
par2.axis["right"].major_ticklabels.set_color('green')
par2.set(yticks=[0.1,1],yticklabels=['0.1','1'])

#plt.subplots_adjust(wspace=0.1) #0.05
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/FigSupScalingConv_article_temp.pdf',bbox_inches='tight',dpi=300)
plt.show()























distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
colorradconv = [[0,0.65,1],[0,0.6,1],[0,0.55,1],[0,0.5,1],[0,0.45,1],[0,0.4,1],[0,0.35,1],[0,0.3,1],[0,0.2,1],[0,0,1],[0,0,0.8],[0,0,0.6],[0,0,0.5],[0,0,0.4],[0,0,0.2]]
#distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km
ytickpos = [10,100]
yticklab = ["10","100"]
iperc = 4

f = plt.figure(figsize=(10,8))
ax1=f.add_subplot(2,2,1)

# plots different light radius thresholds
irad=1
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=5
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=8

ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=9

ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=10

ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=11

ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=13

ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=14

ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


# CC curves
ax1.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,0.15625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(30,19.5,'CC',rotation=22.5,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(22,15,'2xCC',rotation=45,color=[0.2,0.2,0.2],fontsize=12)

# Axes
ax1.set_ylabel("Precipitation rate, $P_{99}$ ($\mathrm{mm\,h^{-1}}$)")
ax1.set_xlim(4,35)
#ax1.set_xticklabels([])
ax1.set_ylim(9,120)    
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.legend(title='Radius $r_{cv}$',loc=2)
ax1.yaxis.set_ticks_position('both')
ax1.xaxis.set_ticks_position('both')
ax1.tick_params(direction='in',which='both')
ax1.set_xlabel("Surface temperature, $T$ ($\mathrm{^{o}C}$)")



ax2=f.add_subplot(2,2,2)
# Plots
irad=1
ax2.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label="$r_{cv}$=" + str(distrad[irad]) + " km")  
ax2.fill_between(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],60*prconv_rad_temp[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tempconv_rad[irad][:],60*prconv_rad_temp[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

ax2.semilogy(tempconvmolnar,60*prconvmolnar_temp[:,iperc,1],color=[0,0.6,0.2],linewidth=2,marker='.',label="M15")  
ax2.fill_between(tempconvmolnar[:],60*prconvmolnar_temp[:,iperc,0],60*prconvmolnar_temp[:,iperc,2],color=[0.8,1,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tempconvmolnar[:],60*prconvmolnar_temp[:,iperc,2],color=[0,0.6,0.2],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tempconvmolnar[:],60*prconvmolnar_temp[:,iperc,0],color=[0,0.6,0.2],linewidth=0.5,label='_nolegend_')

ax2.semilogy(tempconvberg,60*prconvberg_temp[:,iperc,1],color=[0,0.3,0.2],linewidth=2,marker='.',label="B13")  
ax2.fill_between(tempconvberg[:],60*prconvberg_temp[:,iperc,0],60*prconvberg[:,iperc,2],color=[0.8,1,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tempconvberg[:],60*prconvberg_temp[:,iperc,2],color=[0,0.3,0.2],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tempconvberg[:],60*prconvberg_temp[:,iperc,0],color=[0,0.3,0.2],linewidth=0.5,label='_nolegend_')

# CC curves


ax2.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,0.15625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

#ax2.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(TdCC,10.*np.exp(bet*TdCC/(gam+TdCC)),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax2.text(30,19.5,'CC',rotation=22.5,color=[0.4,0.4,0.4],fontsize=12)
ax2.text(22,15,'2xCC',rotation=45,color=[0.2,0.2,0.2],fontsize=12)

# Axes
#ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
ax2.set_xlim(4,35)
ax2.set_yticklabels([])
ax2.set_ylim(9,120)    
#ax2.yaxis.set_major_formatter(ScalarFormatter())
#ax2.yaxis.set_minor_formatter(ScalarFormatter())
#ax2.set_yticks(ytickpos)
#ax2.set_yticklabels(yticklab) 
##ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)
ax2.legend(loc=2)
ax2.set_xlabel("Surface temperature, $T$ ($\mathrm{^{o}C}$)")
ax2.yaxis.set_ticks_position('both')
ax2.xaxis.set_ticks_position('both')
ax2.tick_params(direction='in',which='both')

# Scaling rate as a function radius
ax3=f.add_subplot(2,2,3,axes_class=HostAxes)
nrad = len(distrad)
nbins = len(tdconv)
scalingconv = np.zeros((nrad,3))
scalingstrat= np.zeros((nrad,3))
convfrconv = np.zeros((nrad))
stratfr = np.zeros((nrad))
for irad in range(0,nrad):
    scalingconv[irad,:] = Meanscaling(tempconv_rad[irad],prconv_rad_temp[irad],iperc)
    convfrconv[irad] = np.sum(nevconv_rad_temp[:,1])/np.sum(nevconv_rad_temp[:,irad])
    scalingstrat[irad,:] = Meanscaling(tempstrat_rad[irad],prstrat_rad_temp[irad],iperc)
    stratfr[irad] =  ( np.sum(nevstrat_rad_temp[:,-1]) / np.sum(nevstrat_rad_temp[:,irad]))

scalingtot = Meanscaling(tempall,prall_temp,iperc)
scalingberg = Meanscaling(tempconvberg,prconvberg_temp,iperc)
scalingmolnar = Meanscaling(tempconvmolnar,prconvmolnar_temp,iperc)


#plt.subplots_adjust(right=0.95)
par1 = ax3.get_aux_axes(viewlim_mode=None,sharex=ax3)#host.twinx()
ax3.axis["right"].set_visible(False)
par1.axis["right"].set_visible(False)
par1.axis["right"].major_ticklabels.set_visible(False)
par1.axis["right"].label.set_visible(False)
ax3.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax3.errorbar(distrad[irad],scalingconv[irad,1],yerr=scalingconv[irad,2] - scalingconv[irad,1],linestyle='None',marker='.',capsize=2,color=colorradconv[irad])

#ax3.errorbar(450,scalingtot[1],yerr=scalingtot[2] - scalingtot[1],linestyle='None',marker='.',capsize=2,color='k',clip_on=False)
#ax3.errorbar(450,scalingberg[1],yerr=scalingberg[2] - scalingberg[1],linestyle='None',marker='.',capsize=2,color=[0,0.3,0.2],clip_on=False)
#ax3.errorbar(450,scalingmolnar[1],yerr=scalingmolnar[2] - scalingmolnar[1],linestyle='None',marker='.',capsize=2,color=[0,0.6,0.2],clip_on=False)

ax3.scatter(450,scalingtot[1],200,marker='*',color='k',clip_on=False)
ax3.scatter(450,scalingberg[1],200,marker='*',color=[0,0.3,0.2],clip_on=False)
ax3.scatter(450,scalingmolnar[1],200,marker='*',color=[0,0.6,0.2],clip_on=False)

#ax3.arrow(60,0.65,-40,0,head_width=0.05,head_length=5,color=colorradconv[0])
#ax3.text(21,0.7,"convective",color=colorradconv[0],fontweight='bold')
ax3.text(7,0.3,"convective",color=colorradconv[0],fontweight='bold',fontsize=14)

p2,=par1.plot(distrad,convfrconv,'g')
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par1.axis["right"].line.set_color(p2.get_color())
par1.axis["right"].toggle(all=True)    
par1.axis["right"].label.set_color(p2.get_color())
ax3.set_xlabel('Radius with lightning, $r_{cv}$ ($\mathrm{km}$)')
ax3.set_ylabel('Scaling rate ($\mathrm{\%\,^{o}C^{-1}}$)')
par1.set_ylabel('Convective fraction')
ax3.set_xscale("log")
par1.set_yscale("log")
ax3.set_xlim(4,400)
par1.set_ylim([0.04,1])


ax4=f.add_subplot(2,2,4,axes_class=HostAxes,sharey=ax3)
par2 = ax4.get_aux_axes(viewlim_mode=None,sharex=ax4)#host.twinx()
ax4.axis["right"].set_visible(False)
ax4.axis["left"].set_visible(False)
par2.axis["right"].set_visible(True)
par2.axis["right"].major_ticklabels.set_visible(True)
par2.axis["right"].label.set_visible(True)
#par2.spines["right"].set_color('green')
par2.axis["right"].label.set_color('green')

colorradstrat = [[1,0.4,0.4],[1,0.3,0.3],[1,0.2,0.2],[1,0.1,0.1],[1,0.,0],[0.9,0.,0],[0.8,0.,0],[0.7,0.,0],[0.6,0.,0],[0.5,0,0],[0.45,0,0],[0.4,0,0],[0.35,0,0],[0.3,0,0.],[0.25,0,0.]]
colorradstrat.reverse()
ax4.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax4.errorbar(distrad[irad],scalingstrat[irad,1],yerr=scalingstrat[irad,2] - scalingstrat[irad,1],linestyle='None',marker='.',capsize=2,color=colorradstrat[irad])
p2,=par2.plot(distrad,stratfr,'g')

#ax4.arrow(25,0.65,50,0,head_width=0.05,head_length=15,color=colorradstrat[-1])
#ax4.text(28,0.7,"stratiform",color=colorradstrat[-1],fontweight='bold')
ax4.text(80,0.3,"stratiform",color=colorradstrat[-1],fontweight='bold',fontsize=14)
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par2.axis["right"].line.set_color(p2.get_color())
par2.axis["right"].toggle(all=True)    
par2.axis["right"].label.set_color(p2.get_color())
ax4.set_xlabel('Radius with no lightning, $r_{st}$ ($\mathrm{km}$)')
ax4.set_ylabel('Scaling')
par2.set_ylabel('Fraction')
ax4.set_xscale("log")
par2.set_yscale("log")

par1.spines['right'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(True)
ax4.grid(True)
ax4.spines['left'].set_visible(False)
par2.spines['left'].set_visible(False)
par2.set_ylim([0.04,1])
#ax3.yaxis.tick_left()
#ax3.tick_params(labelright='off')
#ax4.yaxis.tick_right()
#par2.yaxis.set_major_formatter(ScalarFormatter())
#par2.yaxis.set_minor_formatter(ScalarFormatter())
#par2.set_yticks(np.logspace(0.04,))
#par2.set_yticklabels(yticklab) 
#ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)

#kwargs=dict(transform=ax3.transAxes,color='k',clip_on=False)
#ax3.plot(300 + np.cos(0.5*np.arange(0,500)),5.5 + np.arange(0,500)/100.,**kwargs)

ax3.plot(460.*np.exp(0.1*np.cos((41*np.pi/499.)*np.arange(0,500))),0.6+np.arange(0,500)/((499./1.4)),'k',clip_on=False,linewidth=0.25)
ax4.set_ylim(0.4,1.6)
ax4.set_xlim(4,400)
ax3.set_xlim(4,400)
ax3.set_yticks([0.2,0.4,0.6,0.8,1,1.2,1.4,1.6,1.8,2]) 
ax3.set_yticklabels(["0.2 CC","0.4 CC","0.6 CC","0.8 CC", "1 CC","1.2 CC","1.4 CC","1.6 CC","1.8 CC","2 CC"])
par2.tick_params(axis='y',colors='green')
par2.yaxis.label.set_color('green')
ax4.yaxis.label.set_color('green')
ax4.text(3.55,0.3,"mixed",color='k',fontweight='bold',clip_on=False,fontsize=14,horizontalalignment='center')
ax4.text(3.55,0.68,"M15",color=[0,0.6,0.2],fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax4.text(3.55,1.21,"B13",color=[0,0.3,0.2],fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax4.text(3.55,1.75,"TOT",color='k',fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax4.text(20,1.8,"Strat. frac",color='g',clip_on=False,fontsize=12,rotation=9)
ax3.text(12,1.4,"Conv. frac",color='g',clip_on=False,fontsize=12,rotation=-40)
ax3.text(1.5,1.95,'c',fontweight='bold',fontsize=18)
ax4.text(550,1.95,'d',fontweight='bold',fontsize=18)
#ax1.text(20,11,'a',fontweight='bold',fontsize=18)
ax1.text(-2.7,105,'a',fontweight='bold',fontsize=18)
ax2.text(37.1,105,'b',fontweight='bold',fontsize=18)
par2.axis["right"].major_ticklabels.set_color('green')
par2.set(yticks=[0.1,1],yticklabels=['0.1','1'])

plt.subplots_adjust(wspace=0.05)
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingConv_article_T.png',bbox_inches='tight',dpi=300)
plt.show()




################################################################################################################################
################################################################################################################################
################################################################################################################################
################################################ Fixed bin width ###############################################################
################################################################################################################################
################################################################################################################################
################################################################################################################################

#plt.figure()
#plt.plot(tdconv,nsamplesindconv,label='independent')
#plt.plot(tdconv,nsamplesconv,label='all')
#plt.plot(tdconv,nsampleseffconv,label='eff')

#plt.yscale('log')
#plt.axis([3,22.5,100,30000])
#plt.legend()


#plt.figure()
#plt.plot(ballpdf_td[2,0][2,:],prallbpdf_td[2,0][2,:])
#plt.yscale('log')
#plt.axis([3,22.5,100,30000])
#plt.legend()

#with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7.pickle",'rb') as f:
#    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)


with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_fixbin.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)

bet = 17.625
gam = 243.05
nsamplemin = 500.

#binc = 

iradmcs = 8
iradconv = 2
iperc = 4
iconv = 2
nsamplesmcs_rad=nsamples[2,:,0,:]
nsamplesmcs_all=nsamplestype[2,0,:]

nsamplesconv=nsamplesall[iradconv,0,:]
nsampleseffconv=nsampleseffall[iradconv,0,:]
nsamplesindconv=nsamplesindall[iradconv,0,:]
nsamplesrad=nsamplesall[1:,0,:]
nsamplesall=nsamplesaaa[0,:]
nsampleseffall=nsampleseffaaa[0,:]

#prconv1 = prallb_td[iconv,0][:,iperc,5] # 5km
#prconv2 = prallb_td[iconv,0][:,iperc,6] # 5km
#prconv3 = prallb_td[iconv,0][:,iperc,7] # 5km



prall = prbaaa_td[0]
prall_temp = prbaaa_temp[0]
tdall = tdbaaa[0]
tdall[nsamplesall<nsamplemin] = np.nan
tempall = tempbaaa[0]
histall = hist_aaa
histall_temp = hist_aaa_temp
prconv = prallb_td[iradconv,0] # 5km
prconv_rad = prallb_td[1:,0] # 5km
prconv_temp = prallb_temp[iradconv,0] # 5km
prconv_rad_temp = prallb_temp[1:,0] # 5km
tdconv = tdallb[iradconv,0]
tdconv[nsamplesconv<nsamplemin] = np.nan
tdconv_rad = tdallb[1:,0]
for irad in range(0,len(nsamplesrad[:,0])):
    tdconv_rad[irad][nsamplesrad[irad,:]<nsamplemin] = np.nan
tempconv = tempallb[2,0]
tempconv_rad = tempallb[1:,0]
prmcs_rad = prb_td[2,:,0]
prmcs_all = prbtype_td[2,0]
prmcs_rad_temp = prb_temp[2,:,0]
prmcs_all_temp = prbtype_temp[2,0]
prradmcs_rad = prradmb_td[2,:,0]
prradmcs_all = prradmbtype_td[2,0]
tdmcs_rad = tdb[2,:,0]
for irad in range(0,len(nsamplesmcs_rad[:,0])):
    tdmcs_rad[irad][nsamplesmcs_rad[irad,:]<nsamplemin] = np.nan
tdmcs_all = tdbtype[2,0]
tdmcs_all[nsamplesmcs_all<nsamplemin] = np.nan
tempmcs_rad = tempb[2,:,0]
tempmcs_all = tempbtype[2,0]
histmcs = hist_type[2,:]
histmcsconv = hist_all[2,iradmcs,:]
histconv = hist_rad[2,:]
nevconv_rad = nev_all[:,1:]
nevconv = nev_all[1,1] +  nev_all[2,1] + nev_all[3,1]
nevall = nev_all[0,0] +  nev_all[0,-1] + nev_all[1,0] +  nev_all[1,-1]+ nev_all[2,0] +  nev_all[2,-1] + nev_all[3,0] +  nev_all[3,-1]
nevmcs = nev_all[2,0] + nev_all[2,-1]
nevmcsconv = nev_all[2,iradmcs]

histmcs_temp = hist_type_temp[2,:]
histmcsconv_temp = hist_all_temp[2,iradmcs,:]
histconv_temp = hist_rad_temp[2,:]
nevconv_rad_temp = nev_all_temp[:,1:]
nevconv_temp = nev_all_temp[1,1] +  nev_all_temp[2,1] + nev_all_temp[3,1]
nevall_temp = nev_all_temp[0,0] +  nev_all_temp[0,-1] + nev_all_temp[1,0] +  nev_all_temp[1,-1]+ nev_all_temp[2,0] +  nev_all_temp[2,-1] + nev_all_temp[3,0] +  nev_all_temp[3,-1]
nevmcs_temp = nev_all_temp[2,0] + nev_all_temp[2,-1]
nevmcsconv_temp = nev_all_temp[2,iradmcs]


with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_0p1_strat10min_fixbin.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)


#with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_strat.pickle",'rb') as f:
#    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)

#prstrat_rad = prallb_td[1:,0]
#tdstrat_rad = tdallb[1:,0]
#nevstrat_rad = nev_all[:,1:]

nsamplesmcsstrat_rad=nsamples[2,:,0,:]

tdmcsstrat_rad = tdb[2,:,0]
for irad in range(0,len(nsamplesmcsstrat_rad[:,0])):
    tdmcsstrat_rad[irad][nsamplesmcsstrat_rad[irad,:]<nsamplemin] = np.nan
prmcsstrat_rad = prb_td[2,:,0]
histmcsstrat = hist_all[2,8,:]

tempmcsstrat_rad = tempb[2,:,0]
prmcsstrat_rad_temp = prb_temp[2,:,0]
histmcsstrat_temp = hist_all_temp[2,8,:]

#with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_strat__180min.pickle",'rb') as f:
#    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)
with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_0p1_strat180min_fixbin.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)

nsamplesstrat_rad = nsamplesall[1:,0,:]
nsamplesstrat = nsamplesall[-1,0,:]
prstrat_rad = prallb_td[1:,0]
prstrat_rad_temp = prallb_temp[1:,0]
tdstrat_rad = tdallb[1:,0]
for irad in range(0,len(nsamplesstrat_rad[:,0])):
    tdstrat_rad[irad][nsamplesstrat_rad[irad,:]<nsamplemin] = np.nan
tempstrat_rad = tempallb[1:,0]
nevstrat_rad = nev_all[:,1:]
nevstrat_rad_temp = nev_all_temp[:,1:]

prstrat = prallb_td[-1,0]
tdstrat = tdallb[-1,0]
tdstrat[nsamplesstrat<nsamplemin] = np.nan
histstrat = hist_rad[-1,:]
nevstrat = nev_all[:,1:]
nevstrat = nev_all[0,-1] +  nev_all[1,-1] + nev_all[2,-1] + nev_all[3,-1]

prstrat_temp = prallb_temp[-1,0]
tempstrat = tempallb[-1,0]
histstrat_temp = hist_rad_temp[-1,:]
nevstrat_temp = nev_all_temp[:,1:]
nevstrat_temp = nev_all_temp[0,-1] +  nev_all_temp[1,-1] + nev_all_temp[2,-1] + nev_all_temp[3,-1]




xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])

f = plt.figure(figsize=(3.7,(3.7/5)*4.))
ax1 = f.add_subplot(1,1,1)

## all precips
iperc = 4
ibe = 12
ax1.semilogy(tdall[0:ibe],60*prall[0:ibe,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tdall[0:ibe],60*prall[0:ibe,iperc,3],60*prall[0:ibe,iperc,4],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tdall[0:ibe],60*prall[0:ibe,iperc,3],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdall[0:ibe],60*prall[0:ibe,iperc,4],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

## convective precips
ibs = 5
ax1.semilogy(tdconv[ibs:],60*prconv[ibs:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconv[ibs:],60*prconv[ibs:,iperc,3],60*prconv[ibs:,iperc,4],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv[ibs:],60*prconv[ibs:,iperc,3],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv[ibs:],60*prconv[ibs:,iperc,4],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv[0:(ibs+1)],60*prconv[0:(ibs+1),iperc,1],color=[0,0,1.],linewidth=2,marker='.',linestyle='--',label='_nolegend_')  
#ax1.semilogy(tdconv[0:(ibs+1)],60*prconv1[0:(ibs+1)],color=[0,0,1.],linewidth=1,marker='.',linestyle='--',label='_nolegend_')  
#ax1.semilogy(tdconv[0:(ibs+1)],60*prconv2[0:(ibs+1)],color=[0,0,1.],linewidth=1,marker='.',linestyle='--',label='_nolegend_')  
#ax1.semilogy(tdconv[0:(ibs+1)],60*prconv3[0:(ibs+1)],color=[0,0,1.],linewidth=1,marker='.',linestyle='--',label='_nolegend_')  
ax1.fill_between(tdconv[0:(ibs+1)],60*prconv[0:(ibs+1),iperc,3],60*prconv[0:(ibs+1),iperc,4],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv[0:(ibs+1)],60*prconv[0:(ibs+1),iperc,3],color=[0,0,1.],linewidth=0.5,label='_nolegend_',linestyle='--')
ax1.semilogy(tdconv[0:(ibs+1)],60*prconv[0:(ibs+1),iperc,4],color=[0,0,1.],linewidth=0.5,label='_nolegend_',linestyle='--')


## strat precips
ax1.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstrat[:],60*prstrat[:,iperc,3],60*prstrat[:,iperc,4],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,3],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,4],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## CC curves
ax1.semilogy(TdCC,0.3125*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.15625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

ax1.text(20.5,21.8,'CC',rotation=18,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
ax1.text(1,13.5,'2xCC',rotation=36,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')

## Axes format
ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}}$C)")
ax1.set_ylabel("Precipitation rate (mm h$^{-1}$)")
#ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
#ax1.set_xticklabels("")    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,23)
#ax2.set_xlim(-1,22)
ax1.set_ylim(3,120)
ax1.legend(["Total", "Convective", "Stratiform"],loc=4)
ax1.tick_params(direction='in',which='both') 
#ax1.text(-4.5,90,'a',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
ax1.yaxis.set_ticks_position('both')
ax1.xaxis.set_ticks_position('both')
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/FigSup_Fixbin_article.pdf',bbox_inches='tight',dpi=300)


































############################################## SCALINGS ALL AND MCSs #############################################################


xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])
iperc = 5
f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,gridspec_kw={'height_ratios':[2.7,1]},figsize=(10.,6.))

## all precips
ax1.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
## convective precips
ax1.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
## strat precips
ax1.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstrat[:],60*prstrat[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat[:],60*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## Histograms
ax3.set_axis_off()
host3 = f.add_subplot(2,2,3,axes_class=HostAxes)
par3 = host3.get_aux_axes(viewlim_mode=None,sharex=host3)
host3.axis["right"].set_visible(False)
par3.axis["right"].set_visible(True)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].label.set_visible(True)
#host3.plot(binc,histall,color=[0,0,0.],linewidth=2)
#host3.plot(binc,histconv,color=[0,0,1.],linewidth=2)
#host3.plot(binc,histstrat,color=[1,0,0.],linewidth=2)

## Conv fraction

#par3.plot(binc[27:],((histconv/histall)*(nevconv/nevall))[27:],color=[0.4,0.4,0.4],linewidth=0.7)
#par3.fill_between(binc[27:],0,((histconv/histall)*(nevconv/nevall))[27:],color=[0.9,0.9,0.9],label='_nolegend_')
par3.set_yscale("log")
par3.set_ylim([0.0008,1])
par3.set(yticks=[0.001,0.01,0.1,1])
par3.axis["right"].minor_ticks.set_visible(False)

print("Mean slope for convective fraction, ALL")
#print((np.log((histconv/histall)*(nevconv/nevall))[-1] - np.log((histconv/histall)*(nevconv/nevall))[24])/(binc[-1]-binc[24]))
#np.polyfit(binc[24:],np.log((histconv/histall)*(nevconv/nevall))[24:],1)
#print((np.log(prall[:,iperc,1])[-1] - np.log(prall[:,iperc,1])[3])/(tdall[-1]-tdall[3]))


## CC curves
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
ax1.text(-0.8,125,'a',color='k',fontweight='bold',fontsize=15)
host3.text(-0.8,0.215,'c',color='k',fontweight='bold',fontsize=15)

## Axes format
host3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate, $P_{99}$ ($\mathrm{mm\,h^{-1}}$)")
host3.set_ylabel("PDF ($\mathrm{^{o}C^{-1}}$)")
ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,22)
host3.set_xlim(-1,22)
ax1.set_ylim(3,120)
ax1.legend(["Total", "Convective", "Stratiform"],loc="lower right")
ax1.set_title("All")
ax1.tick_params(direction='in',which='both') 
host3.tick_params(direction='in',which='both') 
ax1.yaxis.set_ticks_position("both")
ax1.xaxis.set_ticks_position("both")
host3.yaxis.set_ticks_position("both")
host3.xaxis.set_ticks_position("both")
host3.set_ylim(-0.01,0.21)
host3.set_yticks([0,0.1,0.2])
#plt.subplots_adjust(hspace=0.1)


#xlims = [(0,10),(0,18),(10,25),(2,17)]
#ylims = [(5,30),(8,150),(20,200),(5,100)]

ytickpos = [10,100]
yticklab = ["10","100"]

## MCS all precips
ax2.semilogy(tdmcs_all,60*prmcs_all[:,iperc,1],color=[0.,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdmcs_all[:],60*prmcs_all[:,iperc,3],60*prmcs_all[:,iperc,4],color=[0.8,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcs_all[:],60*prmcs_all[:,iperc,3],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcs_all[:],60*prmcs_all[:,iperc,4],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_all,10*prradmcs_all[:,-2,1],color=[0.3,0,0.3],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_all[:],10*prradmcs_all[:,-2,0],10*prradmcs_all[:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_all[:],10*prradmcs_all[:,-2,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_all[:],10*prradmcs_all[:,-2,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')


## MCS convective precips
irad = iradmcs
ax2.semilogy(tdmcs_rad[irad],60*prmcs_rad[irad][:,iperc,1],color=[0.,0,1.],linewidth=2,marker='.')  
ax2.fill_between(tdmcs_rad[irad],60*prmcs_rad[irad][:,iperc,3],60*prmcs_rad[irad][:,iperc,4],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcs_rad[irad][:],60*prmcs_rad[irad][:,iperc,3],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcs_rad[irad][:],60*prmcs_rad[irad][:,iperc,4],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,1],color=[0.5,0,1.],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,0],10*prradmcs_rad[irad][:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,0],color=[0.5,0,1.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,2],color=[0.5,0,1.],linewidth=0.5,label='_nolegend_')

## MCS strat precips
irad = 8
ax2.semilogy(tdmcsstrat_rad[irad],60*prmcsstrat_rad[irad][:,-2,1],color=[1,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdmcsstrat_rad[irad],60*prmcsstrat_rad[irad][:,-2,0],60*prmcsstrat_rad[irad][:,-2,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcsstrat_rad[irad][:],60*prmcsstrat_rad[irad][:,-2,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcsstrat_rad[irad][:],60*prmcsstrat_rad[irad][:,-2,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,1],color=[1,0,0.5],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,0],10*prradmcs_rad[irad][:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,0],color=[1,0,0.5],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,2],color=[1,0,0.5],linewidth=0.5,label='_nolegend_')


## Histograms
ax4.set_axis_off()
host4 = f.add_subplot(2,2,4,axes_class=HostAxes)
par4 = host4.get_aux_axes(viewlim_mode=None,sharex=host3)
par4.axis["right"].toggle(all=True)    
host4.axis["right"].set_visible(False)
par4.axis["right"].set_visible(True)
par4.axis["right"].major_ticklabels.set_visible(True)
par4.axis["right"].label.set_visible(True)
par4.axis["right"].minor_ticks.set_visible(False)

#host4.plot(binc,histmcs/np.sum(histmcs*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
#host4.plot(binc,histmcsconv/np.sum(histmcsconv*(binhist[1:] - binhist[0:-1])),color=[0.,0,1.],linewidth=2)
#host4.plot(binc,histmcsstrat/np.sum(histmcsstrat*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

# Conv fraction
#par4.plot(binc[33:],(histmcsconv/histmcs)[33:],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
#par4.fill_between(binc[33:],0,(histmcsconv/histmcs)[33:],color=[0.9,0.9,0.9],label='_nolegend_')
par4.set_yscale("log")
par4.set_ylim([0.0008,1])
par4.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par4.set_ylabel("Convective fraction ($\%$)")

print("Mean slope for convective fraction, MCS")
#print((np.log(histmcsconv/histmcs)[-1] - np.log((histmcsconv/histmcs))[37])/(binc[-1]-binc[37]))


## CC curves
ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax2.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
ax2.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
ax2.text(-1,125,'b',color='k',fontweight='bold',fontsize=15)
host4.text(-1,0.215,'d',color='k',fontweight='bold',fontsize=15)

## Axes format
host4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
#ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
#ax4.set_ylabel("PDF ($\mathrm{K^{-1}}$)")
ax2.set_xticklabels([])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(ScalarFormatter())
ax2.set_yticks(ytickpos)
#formatter = ScalarFormatter()
#formatter.set_scientific(False)
ax2.set_xlim(-1,22)
host4.set_xlim(-1,22)
ax2.set_ylim(3,120)
host4.set_ylim(-0.01,0.21)
host4.set_yticks([0,0.1,0.2])
host4.set_yticklabels([])
ax2.set_yticklabels([])
ax2.set_yticklabels([],minor=True) 
ax2.tick_params(direction='in',which='both')
host4.tick_params(direction='in',which='both')
ax2.set_title("MCSs")
ax2.yaxis.set_ticks_position("both")
ax2.xaxis.set_ticks_position("both")
host4.yaxis.set_ticks_position("both")
host4.xaxis.set_ticks_position("both")
plt.subplots_adjust(hspace=0.12,wspace=0.05)
#plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingAllandMCSs_article.png',bbox_inches='tight',dpi=300)


############### SCALING LIGHTNING RADIUS DEPENDENCY ###############################

distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
colorradconv = [[0,0.65,1],[0,0.6,1],[0,0.55,1],[0,0.5,1],[0,0.45,1],[0,0.4,1],[0,0.35,1],[0,0.3,1],[0,0.2,1],[0,0,1],[0,0,0.8],[0,0,0.6],[0,0,0.5],[0,0,0.4],[0,0,0.2]]
#distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km
ytickpos = [10,100]
yticklab = ["10","100"]
iperc = 4

f = plt.figure(figsize=(10,8))
ax1=f.add_subplot(2,2,1)

# plots different light radius thresholds
irad=1
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=5
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=8
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


irad=9
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=10
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


irad=11
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=13
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

irad=14
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label=str(distrad[irad]) + " km")  
ax1.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')


# CC curves
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19,20,'CC',rotation=20,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(1,14,'2xCC',rotation=40,color=[0.2,0.2,0.2],fontsize=12)

# Axes
ax1.set_ylabel("Precipitation rate, $P_{99}$ ($\mathrm{mm\,h^{-1}}$)")
ax1.set_xlim(-1,22)
#ax1.set_xticklabels([])
ax1.set_ylim(9,120)    
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.legend(title='Radius $r_{cv}$',loc=2)
ax1.yaxis.set_ticks_position('both')
ax1.xaxis.set_ticks_position('both')
ax1.tick_params(direction='in',which='both')
ax1.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")



ax2=f.add_subplot(2,2,2)
# Plots
irad=1
ax2.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,1],color=colorradconv[irad],linewidth=2,marker='.',label="$r_{cv}$=" + str(distrad[irad]) + " km")  
ax2.fill_between(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],60*prconv_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,2],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconv_rad[irad][:],60*prconv_rad[irad][:,iperc,0],color=colorradconv[irad],linewidth=0.5,label='_nolegend_')

ax2.semilogy(tdconvmolnar,60*prconvmolnar[:,iperc,1],color=[0,0.6,0.2],linewidth=2,marker='.',label="M15")  
ax2.fill_between(tdconvmolnar[:],60*prconvmolnar[:,iperc,0],60*prconvmolnar[:,iperc,2],color=[0.8,1,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconvmolnar[:],60*prconvmolnar[:,iperc,2],color=[0,0.6,0.2],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconvmolnar[:],60*prconvmolnar[:,iperc,0],color=[0,0.6,0.2],linewidth=0.5,label='_nolegend_')

ax2.semilogy(tdconvberg,60*prconvberg[:,iperc,1],color=[0,0.3,0.2],linewidth=2,marker='.',label="B13")  
ax2.fill_between(tdconvberg[:],60*prconvberg[:,iperc,0],60*prconvberg[:,iperc,2],color=[0.8,1,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdconvberg[:],60*prconvberg[:,iperc,2],color=[0,0.3,0.2],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdconvberg[:],60*prconvberg[:,iperc,0],color=[0,0.3,0.2],linewidth=0.5,label='_nolegend_')

# CC curves

ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

#ax2.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(TdCC,10.*np.exp(bet*TdCC/(gam+TdCC)),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax2.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax2.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax2.text(19,20,'CC',rotation=20,color=[0.4,0.4,0.4],fontsize=12)
ax2.text(1,14,'2xCC',rotation=40,color=[0.2,0.2,0.2],fontsize=12)

# Axes
#ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
ax2.set_xlim(-1,22)
ax2.set_yticklabels([])
ax2.set_ylim(9,120)    
#ax2.yaxis.set_major_formatter(ScalarFormatter())
#ax2.yaxis.set_minor_formatter(ScalarFormatter())
#ax2.set_yticks(ytickpos)
#ax2.set_yticklabels(yticklab) 
##ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)
ax2.legend(loc=2)
ax2.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
ax2.yaxis.set_ticks_position('both')
ax2.xaxis.set_ticks_position('both')
ax2.tick_params(direction='in',which='both')

# Scaling rate as a function radius
ax3=f.add_subplot(2,2,3,axes_class=HostAxes)
nrad = len(distrad)
nbins = len(tdconv)
scalingconv = np.zeros((nrad,3))
scalingstrat= np.zeros((nrad,3))
convfrconv = np.zeros((nrad))
stratfr = np.zeros((nrad))
for irad in range(0,nrad):
    scalingconv[irad,:] = Meanscaling(tdconv_rad[irad][np.isfinite(tdconv_rad[irad])],prconv_rad[irad][np.isfinite(tdconv_rad[irad])],iperc)
    convfrconv[irad] = np.sum(nevconv_rad[:,1])/np.sum(nevconv_rad[:,irad])
    scalingstrat[irad,:] = Meanscaling(tdstrat_rad[irad][np.isfinite(tdstrat_rad[irad])],prstrat_rad[irad][np.isfinite(tdstrat_rad[irad])],iperc)
    stratfr[irad] =  ( np.sum(nevstrat_rad[:,-1]) / np.sum(nevstrat_rad[:,irad]))

scalingtot = Meanscaling(tdall,prall,iperc)
scalingberg = Meanscaling(tdconvberg,prconvberg,iperc)
scalingmolnar = Meanscaling(tdconvmolnar,prconvmolnar,iperc)


#plt.subplots_adjust(right=0.95)
par1 = ax3.get_aux_axes(viewlim_mode=None,sharex=ax3)#host.twinx()
ax3.axis["right"].set_visible(False)
par1.axis["right"].set_visible(False)
par1.axis["right"].major_ticklabels.set_visible(False)
par1.axis["right"].label.set_visible(False)
ax3.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax3.errorbar(distrad[irad],scalingconv[irad,1],yerr=scalingconv[irad,2] - scalingconv[irad,1],linestyle='None',marker='.',capsize=2,color=colorradconv[irad])

#ax3.errorbar(450,scalingtot[1],yerr=scalingtot[2] - scalingtot[1],linestyle='None',marker='.',capsize=2,color='k',clip_on=False)
#ax3.errorbar(450,scalingberg[1],yerr=scalingberg[2] - scalingberg[1],linestyle='None',marker='.',capsize=2,color=[0,0.3,0.2],clip_on=False)
#ax3.errorbar(450,scalingmolnar[1],yerr=scalingmolnar[2] - scalingmolnar[1],linestyle='None',marker='.',capsize=2,color=[0,0.6,0.2],clip_on=False)

ax3.scatter(450,scalingtot[1],200,marker='*',color='k',clip_on=False)
ax3.scatter(450,scalingberg[1],200,marker='*',color=[0,0.3,0.2],clip_on=False)
ax3.scatter(450,scalingmolnar[1],200,marker='*',color=[0,0.6,0.2],clip_on=False)

#ax3.arrow(60,0.65,-40,0,head_width=0.05,head_length=5,color=colorradconv[0])
#ax3.text(21,0.7,"convective",color=colorradconv[0],fontweight='bold')
ax3.text(7,0.7,"convective",color=colorradconv[0],fontweight='bold',fontsize=14)

p2,=par1.plot(distrad,convfrconv,'g')
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par1.axis["right"].line.set_color(p2.get_color())
par1.axis["right"].toggle(all=True)    
par1.axis["right"].label.set_color(p2.get_color())
ax3.set_xlabel('Radius with lightning, $r_{cv}$ ($\mathrm{km}$)')
ax3.set_ylabel('Scaling rate ($\mathrm{\%\,^{o}C^{-1}}$)')
par1.set_ylabel('Convective fraction')
ax3.set_xscale("log")
par1.set_yscale("log")
ax3.set_xlim(4,400)
par1.set_ylim([0.04,1])


ax4=f.add_subplot(2,2,4,axes_class=HostAxes,sharey=ax3)
par2 = ax4.get_aux_axes(viewlim_mode=None,sharex=ax4)#host.twinx()
ax4.axis["right"].set_visible(False)
ax4.axis["left"].set_visible(False)
par2.axis["right"].set_visible(True)
par2.axis["right"].major_ticklabels.set_visible(True)
par2.axis["right"].label.set_visible(True)
#par2.spines["right"].set_color('green')
par2.axis["right"].label.set_color('green')

colorradstrat = [[1,0.4,0.4],[1,0.3,0.3],[1,0.2,0.2],[1,0.1,0.1],[1,0.,0],[0.9,0.,0],[0.8,0.,0],[0.7,0.,0],[0.6,0.,0],[0.5,0,0],[0.45,0,0],[0.4,0,0],[0.35,0,0],[0.3,0,0.],[0.25,0,0.]]
colorradstrat.reverse()
ax4.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax4.errorbar(distrad[irad],scalingstrat[irad,1],yerr=scalingstrat[irad,2] - scalingstrat[irad,1],linestyle='None',marker='.',capsize=2,color=colorradstrat[irad])
p2,=par2.plot(distrad,stratfr,'g')

#ax4.arrow(25,0.65,50,0,head_width=0.05,head_length=15,color=colorradstrat[-1])
#ax4.text(28,0.7,"stratiform",color=colorradstrat[-1],fontweight='bold')
ax4.text(80,0.7,"stratiform",color=colorradstrat[-1],fontweight='bold',fontsize=14)
#new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
#par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
par2.axis["right"].line.set_color(p2.get_color())
par2.axis["right"].toggle(all=True)    
par2.axis["right"].label.set_color(p2.get_color())
ax4.set_xlabel('Radius with no lightning, $r_{st}$ ($\mathrm{km}$)')
ax4.set_ylabel('Scaling')
par2.set_ylabel('Fraction')
ax4.set_xscale("log")
par2.set_yscale("log")

par1.spines['right'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(True)
ax4.grid(True)
ax4.spines['left'].set_visible(False)
par2.spines['left'].set_visible(False)
par2.set_ylim([0.04,1])
#ax3.yaxis.tick_left()
#ax3.tick_params(labelright='off')
#ax4.yaxis.tick_right()
#par2.yaxis.set_major_formatter(ScalarFormatter())
#par2.yaxis.set_minor_formatter(ScalarFormatter())
#par2.set_yticks(np.logspace(0.04,))
#par2.set_yticklabels(yticklab) 
#ax2.set_yticklabels("",minor=True)    
#formatter = ScalarFormatter()
#formatter.set_scientific(False)

#kwargs=dict(transform=ax3.transAxes,color='k',clip_on=False)
#ax3.plot(300 + np.cos(0.5*np.arange(0,500)),5.5 + np.arange(0,500)/100.,**kwargs)

ax3.plot(460.*np.exp(0.1*np.cos((41*np.pi/499.)*np.arange(0,500))),0.6+np.arange(0,500)/((499./1.4)),'k',clip_on=False,linewidth=0.25)
ax4.set_ylim(0.8,1.6)
ax4.set_xlim(4,400)
ax3.set_xlim(4,400)
ax3.set_yticks([0.6,0.8,1,1.2,1.4,1.6,1.8,2]) 
ax3.set_yticklabels(["0.6 CC","0.8 CC", "1 CC","1.2 CC","1.4 CC","1.6 CC","1.8 CC","2 CC"])
par2.tick_params(axis='y',colors='green')
par2.yaxis.label.set_color('green')
ax4.yaxis.label.set_color('green')
ax4.text(3.55,0.7,"mixed",color='k',fontweight='bold',clip_on=False,fontsize=14,horizontalalignment='center')
ax4.text(3.55,1.25,"M15",color=[0,0.6,0.2],fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax4.text(3.55,1.55,"B13",color=[0,0.3,0.2],fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax4.text(3.55,1.75,"TOT",color='k',fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax4.text(20,1.8,"Strat. frac",color='g',clip_on=False,fontsize=12,rotation=9)
ax3.text(12,1.4,"Conv. frac",color='g',clip_on=False,fontsize=12,rotation=-40)
ax3.text(1.5,1.95,'c',fontweight='bold',fontsize=18)
ax4.text(550,1.95,'d',fontweight='bold',fontsize=18)
#ax1.text(20,11,'a',fontweight='bold',fontsize=18)
ax1.text(-5.7,105,'a',fontweight='bold',fontsize=18)
ax2.text(23.5,105,'b',fontweight='bold',fontsize=18)
par2.axis["right"].major_ticklabels.set_color('green')
par2.set(yticks=[0.1,1],yticklabels=['0.1','1'])

plt.subplots_adjust(wspace=0.05)
#plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingConv_article.png',bbox_inches='tight',dpi=300)
plt.show()


################################################ Scaling for different seasons #####################################################

######################### SCALING ALL, CONVECTIVE, STRATIFORM ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
f, (ax1, ax2) = plt.subplots(2,1,gridspec_kw={'height_ratios':[2.7,1]},figsize=(6.,7.))
iseas = 3
## all precips
#ax1.semilogy(tdallseas[iseas],60*prallseas[iseas][:,-2,1],color=[0,0,0.],linewidth=2,marker='.')  
#ax1.fill_between(tdallseas[iseas],60*prallseas[iseas][:,-2,0],60*prallseas[iseas][:,-2,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdallseas[iseas],60*prallseas[iseas][:,-2,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdallseas[iseas],60*prallseas[iseas][:,-2,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
## convective precips
ax1.semilogy(tdconvseas[iseas],60*prconvseas[iseas][:,-2,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconvseas[iseas],60*prconvseas[iseas][:,-2,0],60*prconvseas[iseas][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconvseas[iseas],60*prconvseas[iseas][:,-2,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconvseas[iseas],60*prconvseas[iseas][:,-2,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
## strat precips
ax1.semilogy(tdstratseas[iseas],60*prstratseas[iseas][:,-2,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstratseas[iseas],60*prstratseas[iseas][:,-2,0],60*prstratseas[iseas][:,-2,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstratseas[iseas],60*prstratseas[iseas][:,-2,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstratseas[iseas],60*prstratseas[iseas][:,-2,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## Histograms
ax2.set_axis_off()
host2 = f.add_subplot(2,1,2,axes_class=HostAxes)
par2 = host2.get_aux_axes(viewlim_mode=None,sharex=host2)
host2.axis["right"].set_visible(False)
par2.axis["right"].set_visible(True)
par2.axis["right"].major_ticklabels.set_visible(True)
par2.axis["right"].label.set_visible(True)

host2.plot(binc,histallseas[iseas]/np.sum(histallseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host2.plot(binc,histconvseas[iseas]/np.sum(histconvseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,1.],linewidth=2)
host2.plot(binc,histstratseas[iseas]/np.sum(histstratseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

par2.plot(binc[0:],(histconvseas[iseas]/histallseas[iseas])[0:],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par2.fill_between(binc[30:],0,(histconvseas[iseas]/histallseas[iseas])[30:],color=[0.9,0.9,0.9],label='_nolegend_')
par2.set_yscale("log")
par2.set_ylim([0.0008,1])
par2.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par2.axis["right"].minor_ticks.set_visible(False)
par2.set_ylabel("Convective fraction ($\%$)")
host2.set_ylim(-0.01,0.21)
host2.set_yticks([0,0.1,0.2])


## CC curves
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
ax2.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
ax2.set_ylabel("PDF ($\mathrm{K^{-1}}$)")
ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,22)
ax2.set_xlim(-1,22)
ax1.set_ylim(3,120)
ax1.legend(["All", "Convective", "Stratiform"],loc=2)
plt.subplots_adjust(hspace=0.1)
#plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all.png',bbox_inches='tight',dpi=300)
plt.show()





######################### Convective Fraction for different seasons ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
f, (ax1, ax2, ax3, ax4) = plt.subplots(4,1,figsize=(3.27,(3.27/6)*7.))
iseas = 0
## Histograms
ax1.set_axis_off()
host1 = f.add_subplot(4,1,1,axes_class=HostAxes)
par1 = host1.get_aux_axes(viewlim_mode=None,sharex=host1)
host1.axis["right"].set_visible(False)
par1.axis["right"].set_visible(True)
par1.axis["right"].major_ticklabels.set_visible(True)
par1.axis["right"].label.set_visible(True)

host1.plot(bincNorm,histallseas[iseas]/np.sum(histallseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host1.plot(bincNorm,histconvseas[iseas]/np.sum(histconvseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,1.],linewidth=2)
host1.plot(bincNorm,histstratseas[iseas]/np.sum(histstratseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

par1.plot(bincNorm[5:30],(histconvseas[iseas]/histallseas[iseas])[5:30],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par1.fill_between(bincNorm[5:30],0,(histconvseas[iseas]/histallseas[iseas])[5:30],color=[0.9,0.9,0.9],label='_nolegend_')
par1.set_yscale("log")
par1.set_ylim([0.001,1])
par1.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par1.axis["right"].minor_ticks.set_visible(False)
#par1.set_ylabel("Convective fraction ($\%$)")
host1.set_ylim(-0.,0.22)
host1.set_xlim(-4,24)
host1.set_yticks([0,0.1,0.2])
host1.set_xticklabels([])
host1.text(-4.,0.228,'a',fontweight='bold',fontsize=7)

iseas = 1
ax2.set_axis_off()
host2 = f.add_subplot(4,1,2,axes_class=HostAxes)
par2 = host2.get_aux_axes(viewlim_mode=None,sharex=host2)
host2.axis["right"].set_visible(False)
par2.axis["right"].set_visible(True)
par2.axis["right"].major_ticklabels.set_visible(True)
par2.axis["right"].label.set_visible(True)

host2.plot(bincNorm,histallseas[iseas]/np.sum(histallseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host2.plot(bincNorm,histconvseas[iseas]/np.sum(histconvseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,1.],linewidth=2)
host2.plot(bincNorm,histstratseas[iseas]/np.sum(histstratseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

par2.plot(bincNorm[20:54],(histconvseas[iseas]/histallseas[iseas])[20:54],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par2.fill_between(bincNorm[20:54],0,(histconvseas[iseas]/histallseas[iseas])[20:54],color=[0.9,0.9,0.9],label='_nolegend_')
par2.set_yscale("log")
par2.set_ylim([0.001,1])
par2.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par2.axis["right"].minor_ticks.set_visible(False)
#par2.set_ylabel("Convective fraction ($\%$)")
host2.set_ylim(0,0.22)
host2.set_xlim(-4,24)
host2.set_yticks([0,0.1,0.2])
host2.set_xticklabels([])
host2.text(-4.,0.228,'b',fontweight='bold',fontsize=7)

iseas = 2
ax3.set_axis_off()
host3 = f.add_subplot(4,1,3,axes_class=HostAxes)
par3 = host3.get_aux_axes(viewlim_mode=None,sharex=host3)
host3.axis["right"].set_visible(False)
par3.axis["right"].set_visible(True)
par3.axis["right"].major_ticklabels.set_visible(True)
par3.axis["right"].label.set_visible(True)

host3.plot(bincNorm,histallseas[iseas]/np.sum(histallseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host3.plot(bincNorm,histconvseas[iseas]/np.sum(histconvseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,1.],linewidth=2)
host3.plot(bincNorm,histstratseas[iseas]/np.sum(histstratseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

par3.plot(bincNorm[30:],(histconvseas[iseas]/histallseas[iseas])[30:],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par3.fill_between(bincNorm[30:],0,(histconvseas[iseas]/histallseas[iseas])[30:],color=[0.9,0.9,0.9],label='_nolegend_')
par3.set_yscale("log")
par3.set_ylim([0.001,1])
par3.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par3.axis["right"].minor_ticks.set_visible(False)
#par3.set_ylabel("Convective fraction ($\%$)")
host3.set_ylim(0,0.22)
host3.set_xlim(-4,24)
host3.set_xticklabels([])
host3.set_yticks([0,0.1,0.2])
host3.text(-4.,0.228,'c',fontweight='bold',fontsize=7)

iseas = 3
ax4.set_axis_off()
host4 = f.add_subplot(4,1,4,axes_class=HostAxes)
par4 = host4.get_aux_axes(viewlim_mode=None,sharex=host4)
host4.axis["right"].set_visible(False)
par4.axis["right"].set_visible(True)
par4.axis["right"].major_ticklabels.set_visible(True)
par4.axis["right"].label.set_visible(True)

host4.plot(bincNorm,histallseas[iseas]/np.sum(histallseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host4.plot(bincNorm,histconvseas[iseas]/np.sum(histconvseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[0,0,1.],linewidth=2)
host4.plot(bincNorm,histstratseas[iseas]/np.sum(histstratseas[iseas]*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

par4.plot(bincNorm[25:53],(histconvseas[iseas]/histallseas[iseas])[25:53],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par4.fill_between(bincNorm[25:53],0,(histconvseas[iseas]/histallseas[iseas])[25:53],color=[0.9,0.9,0.9],label='_nolegend_')
par4.set_yscale("log")
par4.set_ylim([0.001,1])
par4.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par4.axis["right"].minor_ticks.set_visible(False)
#par4.set_ylabel("Convective fraction ($\%$)")
host4.set_ylim(0.,0.22)
host4.set_xlim(-4,24)
host4.set_yticks([0,0.1,0.2])
host4.set_xlabel("Surface dew point temperature ($\mathrm{^{o}}$C)")
host4.text(-4.,0.228,'d',fontweight='bold',fontsize=7)

plt.text(-8,0.425,"PDF ($\mathrm{^{o}}$C$^{-1}$)",rotation=90)
plt.text(27,0.35,"Convective fraction ($\%$)",rotation=90)
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/FigSupSeason.pdf',bbox_inches='tight',dpi=300)














## CC curves
ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
#ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
#ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')

ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
ax2.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
ax2.set_ylabel("PDF ($\mathrm{K^{-1}}$)")
ax1.set_xticklabels([])
ax1.yaxis.set_major_formatter(ScalarFormatter())
ax1.yaxis.set_minor_formatter(ScalarFormatter())
ax1.set_yticks(ytickpos)
ax1.set_yticklabels(yticklab) 
ax1.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax1.set_xlim(-1,22)
ax2.set_xlim(-1,22)
ax1.set_ylim(3,120)
ax1.legend(["All", "Convective", "Stratiform"],loc=2)
plt.subplots_adjust(hspace=0.1)
#plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all.png',bbox_inches='tight',dpi=300)
plt.show()



















