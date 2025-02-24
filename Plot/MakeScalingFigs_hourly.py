#!/usr/bin/env python
### This script plots the mean scaling rates of hourly precipitation extremes versus dew point temperatures for different lightning radius (Extended Data Fig. 8).
### Input files: tvsp_LightRadar_0p1_plotdata_hourly.pickle, tvsp_LightRadar_0p1_plotdata_hourly_strat180min.pickle
### Output files: ED_Fig8.pdf

import pickle
import numpy as np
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

################################ FUNCTIONS ##############################################
def CCTwoCC(Td):
    bet = 17.625
    gam = 243.05
    return np.exp(bet*Td/(gam+Td)), np.exp(2*bet*Td/(gam+Td))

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
    scalingavg[1] = np.sum(weights*scaling[1,:]/CCscaling)/np.sum(weights)
    
    scalingavg[0] = scalingavg[1] - np.sqrt(np.sum(weights*((scaling[1,:]/CCscaling) - scalingavg[1])**2)/np.sum(weights))/np.sqrt(nbins-1)
    scalingavg[2] = scalingavg[1] + np.sqrt(np.sum(weights*((scaling[1,:]/CCscaling) - scalingavg[1])**2)/np.sum(weights))/np.sqrt(nbins-1)
    return scalingavg

################################ END FUNCTIONS ##############################################



with open("tvsp_LightRadar_0p1_plotdata_hourly.pickle",'rb') as f:
    prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp= pickle.load(f)

prall = prbaaa_td[0]
prall_temp = prbaaa_temp[0]
tdall = tdbaaa[0]
tempall = tempbaaa[0]
prconv = prallb_td[2,0] # 5km
prconv_rad = prallb_td[1:,0] # 5km
tdconv = tdallb[2,0]
tdconv_rad = tdallb[1:,0]
nevconv_rad = nev_all[:,1:]
nevconv = nev_all[1,1] +  nev_all[2,1] + nev_all[3,1]
nevall = nev_all[0,0] +  nev_all[0,-1] + nev_all[1,0] +  nev_all[1,-1]+ nev_all[2,0] +  nev_all[2,-1] + nev_all[3,0] +  nev_all[3,-1]

with open("tvsp_LightRadar_0p1_plotdata_hourly_strat180min.pickle",'rb') as f:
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


props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
prfac = 10

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans']
plt.rcParams['font.size'] = 7


############### Extended Data Fig. 8: Sensitivity of extreme scaling to the detection radius for hourly accumulations. ###############################
xlims = [(0,10),(0,18),(10,25),(2,17)]
ylims = [(5,30),(8,150),(20,200),(5,100)]
TdCC = np.arange(-2,25,1)
prCC, prTwoCC = CCTwoCC(TdCC)

distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
colorradconv = [[0,0.65,1],[0,0.6,1],[0,0.55,1],[0,0.5,1],[0,0.45,1],[0,0.4,1],[0,0.35,1],[0,0.3,1],[0,0.2,1],[0,0,1],[0,0,0.8],[0,0,0.6],[0,0,0.5],[0,0,0.4],[0,0,0.2]]
ytickpos = [10,100]
yticklab = ["10","100"]
iperc = 4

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


f = plt.figure(figsize=(6,(6/7.5)*5))
ax1=f.add_subplot(1,2,1,axes_class=HostAxes,position=[0,0,0.49,0.45])
par1 = ax1.get_aux_axes(viewlim_mode=None,sharex=ax1)
ax1.axis["right"].set_visible(False)
par1.axis["right"].set_visible(False)
par1.axis["right"].major_ticklabels.set_visible(False)
par1.axis["right"].label.set_visible(False)
ax1.plot([3.5,450],[1,1],'k',linewidth=2)
for irad in range(1,nrad):
    ax1.errorbar(distrad[irad],scalingconv[irad,1],yerr=scalingconv[irad,2] - scalingconv[irad,1],linestyle='None',marker='.',capsize=2,color=colorradconv[irad])

ax1.text(4.3,0.7,"Convective",color=colorradconv[0],fontweight='bold',fontsize=7)

p2,=par1.plot(distrad,convfrconv,'g')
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


ax2.text(175,0.7,"Stratiform",color=colorradstrat[-1],fontweight='bold',fontsize=7)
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
ax2.text(3.675,0.7,"Mixed",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax2.text(3.675,1.82,"TOT",color='k',fontweight='bold',clip_on=False,fontsize=7,horizontalalignment='center')
ax2.text(14,1.705,"Strat. frac.",color='g',clip_on=False,fontsize=7,rotation=6.5)
ax1.text(11.,1.59,"Conv. frac.",color='g',clip_on=False,fontsize=7,rotation=-31)
ax1.text(4,2.02,'a',fontweight='bold',fontsize=7)
ax2.text(4,2.02,'b',fontweight='bold',fontsize=7)
par2.axis["right"].major_ticklabels.set_color('green')
par2.set(yticks=[0.1,1],yticklabels=['0.1','1'])

plt.savefig('ED_Fig8.pdf',bbox_inches='tight',dpi=300)
plt.show()


