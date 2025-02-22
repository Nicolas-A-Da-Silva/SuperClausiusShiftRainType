#!/usr/bin/env python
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




with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_hourly.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp= pickle.load(f)

bet = 17.625
gam = 243.05

iradmcs = 8

prall = prbaaa_td[0]
prall_temp = prbaaa_temp[0]
tdall = tdbaaa[0]
tempall = tempbaaa[0]
histall = hist_aaa
histall_temp = hist_aaa_temp
prconv = prallb_td[2,0] # 5km
prconv_rad = prallb_td[1:,0] # 5km
prconv_temp = prallb_temp[2,0] # 5km
prconv_rad_temp = prallb_temp[1:,0] # 5km
tdconv = tdallb[2,0]
tdconv_rad = tdallb[1:,0]
tempconv = tempallb[2,0]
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

#with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_temporal_strat.pickle",'rb') as f:
#    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)

#prstrat = prallb_td[-1,0]
#tdstrat = tdallb[-1,0]
#histstrat = hist_rad[-1,:]

with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_hourly_0p1_strat10min.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp = pickle.load(f)

#prstrat_rad = prallb_td[1:,0]
#tdstrat_rad = tdallb[1:,0]
#nevstrat_rad = nev_all[:,1:]

tdmcsstrat_rad = tdb[2,:,0]
prmcsstrat_rad = prb_td[2,:,0]
histmcsstrat = hist_all[2,8,:]

tempmcsstrat_rad = tempb[2,:,0]
prmcsstrat_rad_temp = prb_temp[2,:,0]
histmcsstrat_temp = hist_all_temp[2,8,:]

#with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_strat__180min.pickle",'rb') as f:
#    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)
with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_hourly_0p1_strat180min.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp = pickle.load(f)


prstrat_rad = prallb_td[1:,0]
prstrat_rad_temp = prallb_temp[1:,0]
tdstrat_rad = tdallb[1:,0]
tempstrat_rad = tempallb[1:,0]
nevstrat_rad = nev_all[:,1:]
nevstrat_rad_temp = nev_all_temp[:,1:]

prstrat = prallb_td[-1,0]
tdstrat = tdallb[-1,0]
histstrat = hist_rad[-1,:]
nevstrat = nev_all[:,1:]
nevstrat = nev_all[0,-1] +  nev_all[1,-1] + nev_all[2,-1] + nev_all[3,-1]

prstrat_temp = prallb_temp[-1,0]
tempstrat = tempallb[-1,0]
histstrat_temp = hist_rad_temp[-1,:]
nevstrat_temp = nev_all_temp[:,1:]
nevstrat_temp = nev_all_temp[0,-1] +  nev_all_temp[1,-1] + nev_all_temp[2,-1] + nev_all_temp[3,-1]

with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_temporal.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)

tdconvmolnar = tdallb[1,0]
tdconvberg = tdallb[2,0]
prconvmolnar = prallb_td[1,0]
prconvberg = prallb_td[2,0]

tempconvmolnar = tempallb[1,0]
tempconvberg = tempallb[2,0]
prconvmolnar_temp = prallb_temp[1,0]
prconvberg_temp = prallb_temp[2,0]


"""
params = ["_0p05","","_0p5","_1p0"]
nparams = len(params)
prall_param = np.zeros((10,4,3))
tdall_param = np.zeros((10,4))
prconv_param = np.zeros((10,4,3))
tdconv_param = np.zeros((10,4))
prstrat_param = np.zeros((10,4,3))
tdstrat_param = np.zeros((10,4))

for iparam in range(0,nparams):
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7" + params[iparam] + ".pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)

    iperc = 4 ## 99th percentile
    iradmcs = 8
    prall_param[:,iparam,:] = prbaaa_td[0][:,iperc,:]
    tdall_param[:,iparam] = tdbaaa[0]
    
    prconv_param[:,iparam,:] = prallb_td[2,0][:,iperc,:] # 5km
    tdconv_param[:,iparam] = tdallb[2,0]

    if (iparam == 1):
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_strat__180min.pickle",'rb') as f:
            prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)
    else:
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_strat" + params[iparam] + "_180min.pickle",'rb') as f:
            prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)
    
    prstrat_param[:,iparam,:] = prallb_td[-1,0][:,iperc,:]
    tdstrat_param[:,iparam] = tdallb[-1,0]
"""


binc = 0.5 * (binhist[0:-1] + binhist[1:])
binc_temp = 0.5 * (binhist_temp[0:-1] + binhist_temp[1:])


# rain yield
#tdconv, prconv, tdall, prall, ((histconv/histall)*(nevconv/nevall))[27:]

prallconv = np.interp(tdconv,tdall,prall[:,0,1])
convfracconv =  np.interp(tdconv,binc,((histconv/histall)*(nevconv/nevall)))
prconv[:,0,1] * convfracconv / prallconv

prallstrat = np.interp(tdstrat,tdall,prall[:,0,1])
stratfracstrat =  np.interp(tdstrat,binc,((histstrat/histall)*(nevstrat/nevall)))
prstrat[:,0,1] * stratfracstrat / prallstrat





props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)


prfac = 10

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans']
plt.rcParams['font.size'] = 7


############### SCALING LIGHTNING RADIUS DEPENDENCY ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)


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
    scalingconv[irad,:] = Meanscaling(tdconv_rad[irad],prconv_rad[irad],iperc)
    convfrconv[irad] = np.sum(nevconv_rad[:,1])/np.sum(nevconv_rad[:,irad])
    scalingstrat[irad,:] = Meanscaling(tdstrat_rad[irad],prstrat_rad[irad],iperc)
    stratfr[irad] =  ( np.sum(nevstrat_rad[:,-1]) / np.sum(nevstrat_rad[:,irad]))

scalingtot = Meanscaling(tdall,prall,iperc)
scalingberg = Meanscaling(tdconvberg,prconvberg,iperc)
scalingmolnar = Meanscaling(tdconvmolnar,prconvmolnar,iperc)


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
ax2.text(175,0.7,"Stratiform",color=colorradstrat[-1],fontweight='bold',fontsize=7)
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
ax2.plot(3.65*np.exp(0.11*np.cos((35*np.pi/499.)*np.arange(0,500))),0.6+np.arange(0,500)/((499./1.4)),'k',clip_on=False,linewidth=0.25,alpha=0.15)

ax2.set_ylim(0.8,1.6)
ax2.set_xlim(4,400)
ax1.set_xlim(4,400)
ax1.set_yticks([0.6,0.8,1,1.2,1.4,1.6,1.8,2]) 
ax1.set_yticklabels(["0.6 CC","0.8 CC", "1 CC","1.2 CC","1.4 CC","1.6 CC","1.8 CC","2 CC"])
par2.tick_params(axis='y',colors='green')
par2.yaxis.label.set_color('green')
ax2.yaxis.label.set_color('green')
ax2.scatter(3.6,scalingtot[1],200,marker='*',color='k',clip_on=False)
#ax2.scatter(3.6,scalingberg[1],200,marker='*',color=[0,0.3,0.2],clip_on=False)
#ax2.scatter(3.6,scalingmolnar[1],200,marker='*',color=[0,0.6,0.2],clip_on=False)
ax2.text(3.675,0.7,"Mixed",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
#ax2.text(3.675,1.25,"M15",color=[0,0.6,0.2],fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
#ax2.text(3.675,1.55,"B13",color=[0,0.3,0.2],fontweight='bold',clip_on=False,fontsize=12,horizontalalignment='center')
ax2.text(3.675,1.82,"TOT",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax2.text(14,1.705,"Strat. frac.",color='g',clip_on=False,fontsize=7,rotation=6.5)
ax1.text(11.,1.59,"Conv. frac.",color='g',clip_on=False,fontsize=7,rotation=-31)
ax1.text(4,2.02,'a',fontweight='bold',fontsize=7)
ax2.text(4,2.02,'b',fontweight='bold',fontsize=7)
#ax1.text(20,11,'a',fontweight='bold',fontsize=18)
#ax1.text(-5.7,45,'a',fontweight='bold',fontsize=18)
#ax2.text(23.5,105,'b',fontweight='bold',fontsize=18)
par2.axis["right"].major_ticklabels.set_color('green')
par2.set(yticks=[0.1,1],yticklabels=['0.1','1'])

#plt.subplots_adjust(wspace=0.1) #0.05
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/FigSupScalingConv_article_hourly.pdf',bbox_inches='tight',dpi=300)
plt.show()

############################################## SCALINGS ALL AND MCSs #############################################################


xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])
iperc = 4
f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,gridspec_kw={'height_ratios':[2.7,1]},figsize=(10.,6.))

## all precips
ax1.semilogy(tdall,prfac*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
ax1.fill_between(tdall[:],prfac*prall[:,iperc,0],prfac*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
ax1.semilogy(tdall[:],prfac*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdall[:],prfac*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
## convective precips
ax1.semilogy(tdconv,prfac*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
ax1.fill_between(tdconv[:],prfac*prconv[:,iperc,0],prfac*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax1.semilogy(tdconv[:],prfac*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdconv[:],prfac*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
## strat precips
ax1.semilogy(tdstrat,prfac*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
ax1.fill_between(tdstrat[:],prfac*prstrat[:,iperc,0],prfac*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat[:],prfac*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat[:],prfac*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

## Histograms
ax3.set_axis_off()
host3 = f.add_subplot(2,2,3,axes_class=HostAxes)
par3 = host3.get_aux_axes(viewlim_mode=None,sharex=host3)
host3.axis["right"].set_visible(False)
par3.axis["right"].set_visible(True)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].major_ticklabels.set_visible(False)
par3.axis["right"].label.set_visible(True)
host3.plot(binc,histall,color=[0,0,0.],linewidth=2)
host3.plot(binc,histconv,color=[0,0,1.],linewidth=2)
host3.plot(binc,histstrat,color=[1,0,0.],linewidth=2)

## Conv fraction

par3.plot(binc[27:],((histconv/histall)*(nevconv/nevall))[27:],color=[0.4,0.4,0.4],linewidth=0.7)
par3.fill_between(binc[27:],0,((histconv/histall)*(nevconv/nevall))[27:],color=[0.9,0.9,0.9],label='_nolegend_')
par3.set_yscale("log")
par3.set_ylim([0.0008,1])
par3.set(yticks=[0.001,0.01,0.1,1])
par3.axis["right"].minor_ticks.set_visible(False)

print("Mean slope for convective fraction, ALL")
print((np.log((histconv/histall)*(nevconv/nevall))[-1] - np.log((histconv/histall)*(nevconv/nevall))[24])/(binc[-1]-binc[24]))
#np.polyfit(binc[24:],np.log((histconv/histall)*(nevconv/nevall))[24:],1)
print((np.log(prall[:,iperc,1])[-1] - np.log(prall[:,iperc,1])[3])/(tdall[-1]-tdall[3]))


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
ax2.semilogy(tdmcs_all,prfac*prmcs_all[:,iperc,1],color=[0.,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdmcs_all[:],prfac*prmcs_all[:,iperc,0],prfac*prmcs_all[:,iperc,2],color=[0.8,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcs_all[:],prfac*prmcs_all[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcs_all[:],prfac*prmcs_all[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_all,10*prradmcs_all[:,-2,1],color=[0.3,0,0.3],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_all[:],10*prradmcs_all[:,-2,0],10*prradmcs_all[:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_all[:],10*prradmcs_all[:,-2,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_all[:],10*prradmcs_all[:,-2,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')


## MCS convective precips
irad = 6#iradmcs
ax2.semilogy(tdmcs_rad[irad],prfac*prmcs_rad[irad][:,iperc,1],color=[0.,0,1.],linewidth=2,marker='.')  
ax2.fill_between(tdmcs_rad[irad],prfac*prmcs_rad[irad][:,iperc,0],prfac*prmcs_rad[irad][:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcs_rad[irad][:],prfac*prmcs_rad[irad][:,iperc,0],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcs_rad[irad][:],prfac*prmcs_rad[irad][:,iperc,2],color=[0.,0,1.],linewidth=0.5,label='_nolegend_')

#ax1.semilogy(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,1],color=[0.5,0,1.],linewidth=2,linestyle='--',marker='.')  
#ax1.fill_between(tdmcs_rad[irad],10*prradmcs_rad[irad][:,-2,0],10*prradmcs_rad[irad][:,-2,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,0],color=[0.5,0,1.],linewidth=0.5,label='_nolegend_')
#ax1.semilogy(tdmcs_rad[irad][:],10*prradmcs_rad[irad][:,-2,2],color=[0.5,0,1.],linewidth=0.5,label='_nolegend_')

## MCS strat precips
irad = 14
ax2.semilogy(tdmcsstrat_rad[irad],prfac*prmcsstrat_rad[irad][:,-2,1],color=[1,0,0.],linewidth=2,marker='.')  
ax2.fill_between(tdmcsstrat_rad[irad],prfac*prmcsstrat_rad[irad][:,-2,0],prfac*prmcsstrat_rad[irad][:,-2,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdmcsstrat_rad[irad][:],prfac*prmcsstrat_rad[irad][:,-2,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdmcsstrat_rad[irad][:],prfac*prmcsstrat_rad[irad][:,-2,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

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

host4.plot(binc,histmcs/np.sum(histmcs*(binhist[1:] - binhist[0:-1])),color=[0,0,0.],linewidth=2)
host4.plot(binc,histmcsconv/np.sum(histmcsconv*(binhist[1:] - binhist[0:-1])),color=[0.,0,1.],linewidth=2)
host4.plot(binc,histmcsstrat/np.sum(histmcsstrat*(binhist[1:] - binhist[0:-1])),color=[1,0,0.],linewidth=2)

# Conv fraction
par4.plot(binc[33:],(histmcsconv/histmcs)[33:],color=[0.4,0.4,0.4],linewidth=0.7,label='_nolegend_')
par4.fill_between(binc[33:],0,(histmcsconv/histmcs)[33:],color=[0.9,0.9,0.9],label='_nolegend_')
par4.set_yscale("log")
par4.set_ylim([0.0008,1])
par4.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
par4.set_ylabel("Convective fraction ($\%$)")

print("Mean slope for convective fraction, MCS")
print((np.log(histmcsconv/histmcs)[-1] - np.log((histmcsconv/histmcs))[37])/(binc[-1]-binc[37]))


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
#plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingAllandMCSs_article_hourly.png',bbox_inches='tight',dpi=300)


######################### SCALING ALL, CONVECTIVE, STRATIFORM : percentiles ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])

f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,figsize=(9.,6.))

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

ax1.text(19,20,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(0,3,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
#ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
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
ax1.text(-4.5,90,'a',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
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

ax2.text(19,20,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax2.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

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
ax2.text(23,90,'b',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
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

ax3.text(19,20.5,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax3.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
ax3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
ax3.set_ylabel("Precipitation rate ($\mathrm{mm\,h^{-1}}$)")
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
ax3.text(-4.5,180,'c',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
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

ax4.text(19,20.5,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax4.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
ax4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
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
ax4.text(23,180,'d',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
ax4.yaxis.set_ticks_position("both")

plt.subplots_adjust(hspace=0.08,wspace=0.05)

plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all_percentile.png',bbox_inches='tight',dpi=300)
plt.show()






######################### SCALING ALL, CONVECTIVE, STRATIFORM : threshold ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

ytickpos = [10,100]
yticklab = ["10","100"]
perc = np.array([50,75,90,95,99,99.5,99.9])

f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,figsize=(9.,6.))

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
ax1.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax1.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax1.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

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

ax1.text(19,20,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax1.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
#ax1.set_xlabel("Surface dew point temperature ($\mathrm{^{o}C}$)")
ax1.set_ylabel("Precipitation rate, $P_{99}$ ($\mathrm{mm\,h^{-1}}$)")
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
ax1.text(-3.,180,'a',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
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
ax2.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax2.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax2.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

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

ax2.text(19,20,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax2.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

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
ax2.text(23,180,'b',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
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
ax3.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax3.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax3.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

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

ax3.text(19,20.5,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax3.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
ax3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
ax3.set_ylabel("Precipitation rate, $P_{99}$ ($\mathrm{mm\,h^{-1}}$)")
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
ax3.text(-3.,180,'c',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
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
ax4.fill_between(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],60*prstrat_param[:,iparam,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
ax4.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
ax4.semilogy(tdstrat_param[:,iparam],60*prstrat_param[:,iparam,1],color=[1,0,0.],linewidth=0.5,label='_nolegend_')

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

ax4.text(19,20.5,'CC',rotation=14,color=[0.4,0.4,0.4],fontsize=12)
ax4.text(0,12,'2xCC',rotation=28,color=[0.2,0.2,0.2],fontsize=12)

## Axes format
ax4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}C}$)")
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
ax4.text(23,180,'d',color='k',fontweight='bold',fontsize=14,horizontalalignment='center')
ax4.yaxis.set_ticks_position("both")

plt.subplots_adjust(hspace=0.08,wspace=0.05)

plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all_threshold.png',bbox_inches='tight',dpi=300)
plt.show()






















