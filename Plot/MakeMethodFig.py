#!/usr/bin/env python
### This script gathers all data and plots Fig. 1.
### Input files: radolan_YYYYMM.nc, gebco_2021_Europe.nc, EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat, Inforr10Stations.pickle, Infot10Stations.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle
### Output files: Fig1.pdf


import pickle
import numpy as np
import os
import sys
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridpsec
from cartopy import config
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import copy
from scipy import optimize
import pylab
import time
from datetime import datetime, timedelta
from mpl_toolkits.axes_grid1 import make_axes_locatable
import cartopy.mpl.ticker as cticker
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA
from mpl_toolkits.axisartist.parasite_axes import HostAxes


###################################### Radar data #########################################################

timesnap = datetime(2015,7,5,18,0)
lonmin = 5.2
lonmax = 15.7
latmin = 46.8
latmax = 56

timesnapr = timesnap + timedelta(minutes=5)
# Radar data
mm = str(timesnapr.month)
if (timesnap.month<10):
    mm = "0" + mm 
yeamon = str(timesnapr.year) + mm

fn = "radolan_" + yeamon + ".nc"
ds = nc.Dataset(fn)
latrad = ds['lat'][:]
lonrad = ds['lon'][:]
ttime = ds['time'][:]
ttarg = (timesnapr - datetime(1970,1,1)).total_seconds()
it = np.where(ttime == ttarg)[0][0]
prrad = ds['rr'][it,:,:]
prrad[prrad>0.00013653330] = np.nan
prrad = prrad * 3600. * 1000.

maskrad = np.isnan(prrad)

########################################### Topography data ###############################################################
fn = "gebco_2021_Europe.nc"
ds = nc.Dataset(fn)
h = ds['elevation'][:,:]
# time, lat, lon
hlat = ds['lat'][:]
hlon = ds['lon'][:]

############################################ Lightning data ####################################################### 

lon_EUC = np.arange(5,16.005,0.071)
lat_EUC = np.arange(47,56,0.045)

xlon_EUC, xlat_EUC = np.meshgrid(lon_EUC,lat_EUC)
xlon_EUC = np.transpose(xlon_EUC)
xlat_EUC = np.transpose(xlat_EUC)

nlon_EUC = lon_EUC.shape[0]
nlat_EUC = lat_EUC.shape[0]

ts = timesnap - timedelta(minutes=180)
te = timesnap + timedelta(minutes=180)
nt = int(((te-ts).total_seconds())/(60.*10.))

lightcount = np.zeros((nt,nlon_EUC,nlat_EUC))
for it in range(0,nt):
    timesnaploc = ts + timedelta(minutes=it*10)
    
    dday = timesnaploc.day
    if (dday<10):
        daystr = "0" + str(dday)
    else:
        daystr = str(dday)
        
    hhour = timesnaploc.hour
    mmin = timesnaploc.minute        
    if (hhour<10):
        hourstr = "0" + str(hhour)
    else:
        hourstr = str(hhour)
    
    if (mmin<10):
        minstr = "0" + str(mmin)
    else:
        minstr = str(mmin)
            
            
    fn = "EUCLID_FL_CG_" + yeamon + daystr + "_" + hourstr + minstr + "00_" + yeamon + daystr + "_" + hourstr + minstr[0] +  "959.dat"
    lightcountloc = np.loadtxt(fn, unpack = True, skiprows = 4)
    lightcount[it,:,:] = lightcountloc[:,-1::-1]


######################################## Station data #######################################################
with open("Inforr10Stations.pickle",'rb') as f:
    rrlon,rrlat,rrid,rralt,rrts,rrte = pickle.load(f)    
with open("Infot10Stations.pickle",'rb') as f:
    _,_,tid,_,_,_= pickle.load(f)

stid = []
for ist in range(0,tid.shape[0]):
    if tid[ist] in rrid:
        stid.append(tid[ist])

indstrr = np.isin(rrid,stid)
rrid = list(rrid[indstrr])
rrts = list(rrts[indstrr])
rrte = list(rrte[indstrr])
rrlon = list(rrlon[indstrr])
rrlat = list(rrlat[indstrr])
rralt = list(rralt[indstrr])
nst = len(rrid)

toremove = [233,237,318,515,518]
dur = []


sss = 0
for ist in range(0,nst):
    nl = len(rrts[ist])
    isin = False
    durloc = 0
    for il in range(0,nl):
        if ((int(rrts[ist][il])>=20050101 and int(rrts[ist][il]) <= 20210101) or (int(rrte[ist][il])>=20050101 and int(rrte[ist][il]) <= 20210101) or (int(rrts[ist][il])< 20050101 and int(rrte[ist][il]) >= 20210101)):
            #if (rrlon[ist][il]>=8 and rrlon[ist][il]<=14 and rrlat[ist][il] >=49 and rrlat[ist][il] <=55):
            if 1:
                isin = True
                yeastrts = int(rrts[ist][il][1:5])
                monstrts = int(rrts[ist][il][5:7])
                daystrts = int(rrts[ist][il][7:9])
                
                if (yeastrts<2005):
                    yeastrts = 2005
                    monstrts = 1
                    daystrts = 1
                    
                yeastrte = int(rrte[ist][il][1:5])
                monstrte = int(rrte[ist][il][5:7])
                daystrte = int(rrte[ist][il][7:9])
    
                if (yeastrte>2020):
                    yeastrts = 2021
                    monstrts = 1
                    daystrts = 1
                    
                durloc += ((datetime(yeastrte,monstrte,daystrte)-datetime(yeastrts,monstrts,daystrts)).total_seconds())/(3600*24)


nrem = len(toremove)
for ist in range(0,nrem):
    rrid.pop(toremove[ist]-ist)
    rrts.pop(toremove[ist]-ist)
    rrlon.pop(toremove[ist]-ist)
    rrlat.pop(toremove[ist]-ist)
    rralt.pop(toremove[ist]-ist)
    rrte.pop(toremove[ist]-ist)
    #dur.pop(toremove[ist]-ist)


nst = len(rrid)

ts = timesnap - timedelta(minutes=180)
te = timesnap + timedelta(minutes=180)
nt = int(((te-ts).total_seconds())/(60.*10.))

tts = (((ts-datetime(1900,1,1))).total_seconds())/60
tte = (((te-datetime(1900,1,1))).total_seconds())/60


td = np.nan*np.zeros((nst,nt))
temp =  np.nan*np.zeros((nst,nt))
pr =  np.nan*np.zeros((nst,nt))

isconv = np.nan*np.zeros((nst,nt))
isstrat = np.nan*np.zeros((nst,nt))

Rt = 6371 # km
for ist in range(0,nst):
    idloc=rrid[ist]
    try:
        # RR
        with open("rr10min_" + idloc + ".pickle",'rb') as f:
            _,_,_,_,_,_,prloc,_,_,tt_rr = pickle.load(f)
            
        # T
        with open("t10min_" + idloc + ".pickle",'rb') as f:
            _,_,_,_,_,_,press,_,temploc,tdloc,tt_t = pickle.load(f)
                    

        indrr = np.logical_and(tt_rr >= tts + 10, tt_rr <= tte)
        indtt = np.logical_and(tt_t >= tts + 10, tt_t <= tte)

        if (np.sum(indrr)>0):
            indrrb = ((tt_rr[indrr] - tts - 10.)/10.).astype('int')
            pr[ist,indrrb] = prloc[indrr]

        for it in range(0,nt):
            lightloc = lightcount[it,:,:]
            distloc = *(np.pi / 180.)*np.sq((xlon_EUC - rrlon[ist][-1])*np.cos(rrlat[ist][-1]*np.pi/180.) * (xlon_EUC - rrlon[ist][-1])*np.cos(rrlat[ist][-1]*np.pi/180.) + (xlat_EUC - rrlat[ist][-1])*(xlat_EUC - rrlat[ist][-1]))
            indloc = (distloc <= 5)
            lightloc = lightloc[indloc]
            if (np.sum(lightloc)>0):
                isconv[ist,it] = 1
            # strat
            lightloc = lightcount[it,:,:]
            distloc = Rt*(np.pi / 180.)*np.sqrt((xlon_EUC - rrlon[ist][-1])*np.cos(rrlat[ist][-1]*np.pi/180.) * (xlon_EUC - rrlon[ist][-1])*np.cos(rrlat[ist][-1]*np.pi/180.) + (xlat_EUC - rrlat[ist][-1])*(xlat_EUC - rrlat[ist][-1]))
            indloc = (distloc <= 10)
            lightloc = lightloc[indloc]
            if (np.sum(lightloc)==0):
                isstrat[ist,it] = 1    

        if (np.sum(indtt)>0):
            indttb = ((tt_t[indtt] - tts - 10.)/10.).astype('int')
            td[ist,indttb] = tdloc[indtt]
            temp[ist,indttb] = temploc[indtt]
    except:
        print(ist)


################################# Fig. 1:  Separating convective and stratiform precipitation. ###########################################

lon_formatter = cticker.LongitudeFormatter()
lat_formatter = cticker.LatitudeFormatter()

lonmin = 5.2
lonmax = 15.7
latmin = 46.8
latmax = 55.1


props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
cma = plt.cm.get_cmap('terrain',20)
st = 0.3
lev = np.array([0,100,500,1000,1500,2000,3000])
nlev = len(lev)

ccol = []
colbox = [] 
for ilev in range(0,nlev-1):
    indd = st + ilev*(1-st)/(nlev-1)
    ccol.append(cma(indd)[0:3])

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Liberation Sans']
plt.rcParams['font.size'] = 7

f = plt.figure(figsize=(6.42,(6.42/9)*6))#,constrained_layout=True)

asp_ratiolat = 0.6/(latmax-latmin)
asp_ratiolon = 0.375/(lonmax-lonmin)
asp_ratio = asp_ratiolat/asp_ratiolon


ax1=f.add_subplot(2,2,1,projection=ccrs.PlateCarree(),facecolor="w",position=[0.,0.4,0.375,0.6])
cs1h = ax1.contourf(hlon[0::4],hlat[0::4],h[0::4,0::4]/1000.,levels=lev/1000.,colors=ccol,vmin=0,vmax=3000,transform=ccrs.PlateCarree(),extend="both",aspect='auto',rasterized=True)    
cs1h.cmap.set_under(cma(0.)[0:3])
cs1h.cmap.set_over(cma(1.)[0:3])
cs2h = ax1.contour(hlon,hlat,h,levels=[0],colors='k',transform=ccrs.PlateCarree(),linewidths=1)    

for ist in range(0,nst):
    ax1.scatter(rrlon[ist][-1],rrlat[ist][-1],s=16,c=['m'],edgecolors=['k'])

ax1.plot([10,12],[53.7,53.7],'b',linewidth=2)
ax1.plot([10,12],[51.,51.],'b',linewidth=2)
ax1.plot([10,10],[51.,53.7],'b',linewidth=2)
ax1.plot([12,12],[51.,53.7],'b',linewidth=2)

ax1.set_xticks(np.arange(-180,181,2),crs=ccrs.PlateCarree())
ax1.xaxis.set_major_formatter(lon_formatter)
ax1.set_yticks(np.arange(-90,91,2),crs=ccrs.PlateCarree())
ax1.yaxis.set_major_formatter(lat_formatter)
ax1.set_extent((lonmin,lonmax,latmin,latmax),crs=ccrs.PlateCarree())  
ax1.add_feature(cfeature.BORDERS)
cbar_ax = f.add_axes([0.4,0.4,0.015,0.6])
cbar = f.colorbar(cs1h,cbar_ax,ax=ax1,orientation='vertical',ticks=lev/1000.,label='Elevation (km)')
ax1.set_aspect('auto')


ax2=f.add_subplot(2,2,2,projection=ccrs.PlateCarree(),facecolor="w",position=[0.55,0.0891566,0.45,0.9108433])
levPr = [2,5,10,15,20,30,50,100]
nlev = len(levPr)
cmapPr = plt.cm.get_cmap('nipy_spectral',nlev+1)
cmapPr.set_under('w')
ccolPr = [cmapPr(-1)[0:3]]
for ilev in range(0,nlev):
    ccolPr.append(cmapPr((ilev+0.99)/nlev)[0:3])

ccolPr[2]=(0.5,0.5,1)
ccolPr[3]=(0.8,0.8,1)
ccolPr[4]=(0,0.5,1)
ccolPr[5]=(1,1,0)
ccolPr[6]=(1,0.5,0)



lon_formatter = cticker.LongitudeFormatter()
lat_formatter = cticker.LatitudeFormatter()
props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
Rt=6371
dateloc = timesnapr
textstr =  dateloc.strftime("%H:%M")
textstr = "July 5, 2015 " + textstr + " UTC"
cs = ax2.contourf(lonrad,latrad,prrad,levels = levPr, vmin = levPr[0], vmax = levPr[-1] + 1,colors=ccolPr, extend='both',transform=ccrs.PlateCarree(),linewidth=0.0001,rasterized=True)
ax2.scatter(xlon_EUC[lightcount[int(0.5*nt),:,:]>0],xlat_EUC[lightcount[int(0.5*nt),:,:]>0],s=50,marker='+',c='darkblue',linewidth=1,alpha=1,edgecolors=['k'],label='Lightning')   

iconv = 0
istrat = 0
imix = 0
istconv = []
iststrat = []

for ist in range(0,nst):
    if (isconv[ist,int(0.5*nt)] == 1):
        ccc = 'b'
        if (iconv==0):
            ax2.scatter(rrlon[ist][-1],rrlat[ist][-1],s=40,c=[ccc],edgecolors=['k'],label='Convective')
            iconv+=1
        if (rrlon[ist][-1]>= 10 and rrlon[ist][-1] <= 12 and rrlat[ist][-1]>=51 and rrlat[ist][-1]<=53.7):
            istconv.append(ist)
    elif (isstrat[ist,int(0.5*nt)] == 1):
        ccc = 'r'
        if (istrat == 0):
            plt.scatter(rrlon[ist][-1],rrlat[ist][-1],s=40,c=[ccc],edgecolors=['k'],label='Stratiform')
            istrat+=1
        if (rrlon[ist][-1]>= 10 and rrlon[ist][-1] <= 12 and rrlat[ist][-1]>=51 and rrlat[ist][-1]<=53.7):
            iststrat.append(ist)
    else:
        ccc = [0.4,0.4,0.4]
        if (imix==0):
            ax2.scatter(rrlon[ist][-1],rrlat[ist][-1],s=40,c=[ccc],edgecolors=['k'],label='Undefined')
            imix +=1
    
    ax2.scatter(rrlon[ist][-1],rrlat[ist][-1],s=40,c=[ccc],edgecolors=['k'],label='_nolegend_')


circle1=plt.Circle((rrlon[istconv[1]][-1]+0.003,rrlat[istconv[1]][-1]),0.06,fill=False,color='b',linewidth=1.2)
ax2.add_patch(circle1)
ax2.text(rrlon[istconv[1]][-1]+0.08,rrlat[istconv[1]][-1]-0.1,"$\mathbf{r_{cv}}$",fontweight='bold',fontsize=7,color='b')
ax2.plot([rrlon[istconv[1]][-1]+0.008,rrlon[istconv[1]][-1]+0.04],[rrlat[istconv[1]][-1],rrlat[istconv[1]][-1]-0.044],'b',linewidth=1.2)

circle2=plt.Circle((rrlon[iststrat[11]][-1]+0.003,rrlat[iststrat[11]][-1]),0.12,fill=False,color='r',linewidth=1.2)
ax2.add_patch(circle2)
ax2.text(rrlon[iststrat[11]][-1]+0.16,rrlat[iststrat[11]][-1],"$\mathbf{r_{st}}$",fontweight='bold',fontsize=7,color='r')
ax2.plot([rrlon[iststrat[11]][-1]+0.008,rrlon[iststrat[11]][-1]+0.08],[rrlat[iststrat[11]][-1],rrlat[iststrat[11]][-1]-0.088],'r',linewidth=1.2)

cbar_ax = f.add_axes([0.55,0.015,0.45,0.02])
cbar = f.colorbar(cs,cbar_ax,ax=ax2,orientation="horizontal",ticks=levPr,fraction=0.047*(lonmax-lonmin)/(latmax-latmin),label="Precipitation rate ($\mathrm{mm\, h^{-1}}$)")
ax2.set_xticks(np.arange(-180,181,1),crs=ccrs.PlateCarree())
ax2.xaxis.set_major_formatter(lon_formatter)
ax2.set_yticks(np.arange(46,58,1),crs=ccrs.PlateCarree())
ax2.yaxis.set_major_formatter(lat_formatter)
ax2.set_extent((lonmin,lonmax,latmin,latmax),crs=ccrs.PlateCarree())
ax2.add_feature(cfeature.BORDERS)
ax2.set_extent((10,12,51,53.7),crs=ccrs.PlateCarree())

ax2.text(11.9,51.15,textstr,fontsize=7,bbox=props,fontweight="bold",verticalalignment='top',horizontalalignment='right') 
handles, labels = ax2.get_legend_handles_labels()
order = [0,3,1,2]
ax2.legend([handles[idx] for idx in order],[labels[idx] for idx in order],loc='upper right',fontsize=7)
ax2.text(rrlon[iststrat[1]][-1]-0.03,rrlat[iststrat[1]][-1]+0.05,"A",color='r',fontweight='bold',fontsize=7)
ax2.text(rrlon[iststrat[17]][-1]-0.035,rrlat[iststrat[17]][-1]+0.05,"B",color='r',fontweight='bold',fontsize=7)
ax2.set_aspect('auto')

nconv = len(istconv)
rrlonconv = []
rrlatconv = []
for iconv in range(0,nconv):
    rrlonconv.append(rrlon[istconv[iconv]][-1])
    rrlatconv.append(rrlat[istconv[iconv]][-1])

nstrat = len(iststrat)
rrlonstrat = []
rrlatstrat = []
for iconv in range(0,nstrat):
    rrlonstrat.append(rrlon[iststrat[iconv]][-1])
    rrlatstrat.append(rrlat[iststrat[iconv]][-1])

ax3=f.add_subplot(2,2,3,axes_class=HostAxes,position=[0.,0.,0.42,0.35])
ax3.set_aspect('auto')
ax3.set_ylabel('Precipitation rate (mm h$^{-1}$)')
par1 = ax3.get_aux_axes(viewlim_mode=None,sharex=ax3)#host.twinx()
ax3.axis["right"].set_visible(False)
par1.axis["right"].set_visible(True)
par1.axis["right"].label.set_visible(True)
par1.axis["right"].toggle(True)

par1.set_ylabel("Dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)",color='darkorange')
ittime = np.arange(0,nt)
nconv = len(istconv)
nstrat = len(iststrat)

ax3.axvline(ittime[18]-0.5,color='k',linewidth=1*7/12)#[0.4,0.4,0.4])

istrat = 1
ax3.plot(ittime-0.5,6*pr[iststrat[istrat]],color='k',linewidth=2*7/12)
for it in range(0,nt):
     if (isconv[iststrat[istrat],it] == 1):
         ax3.scatter(ittime[it]-0.5,6*pr[iststrat[istrat]][it],12,color=[0.,0.,1])
     elif (isstrat[iststrat[istrat],it] == 1):
         ax3.scatter(ittime[it]-0.5,6*pr[iststrat[istrat]][it],12,color=[1.,0.,0])
     else:
         ax3.scatter(ittime[it]-0.5,6*pr[iststrat[istrat]][it],12,color=[0.4,0.4,0.4])


par1.plot(ittime,td[iststrat[istrat]],color='darkorange',linewidth=1*7/12,marker='o',markersize=1.2)
indmax=np.argmax(td[iststrat[istrat]][0:18][pr[iststrat[istrat]][0:18]<=0])

par1.scatter(ittime[indmax],td[iststrat[istrat]][indmax],s=40,marker='*',color='darkorange')#[0.4,0.4,0.4])
 

istrat =  17
ax3.plot(ittime-0.5,6*pr[iststrat[istrat]],'--',color='k',linewidth=2*7/12)#[0.4,0.4,0.4])
for it in range(0,nt):
    if (isconv[iststrat[istrat],it] == 1):
        ax3.scatter(ittime[it]-0.5,6*pr[iststrat[istrat]][it],12,color=[0.,0.,1])
    elif (isstrat[iststrat[istrat],it] == 1):
        ax3.scatter(ittime[it]-0.5,6*pr[iststrat[istrat]][it],12,color=[1.,0.,0.])
    else:
        ax3.scatter(ittime[it]-0.5,6*pr[iststrat[istrat]][it],12,color=[0.4,0.4,0.4])


par1.plot(ittime,td[iststrat[istrat]],'--',color='darkorange',linewidth=1*7/12,marker='o',markersize=1.2)

indmax=np.argmax(td[iststrat[istrat]][0:18][pr[iststrat[istrat]][0:18]<=0])
par1.scatter(ittime[indmax], td[iststrat[istrat]][indmax],s=40,marker='*',color='darkorange')#[0.4,0.4,0.4])

par1.text(1,20.5,"A",fontweight='bold',fontsize=7,color='darkorange')#[0.4,0.4,0.4])
par1.text(1,18.2,"B",fontweight='bold',fontsize=7,color='darkorange')#[0.4,0.4,0.4])

ax3.text(13,55,"A",fontweight='bold',fontsize=7,color='k')#[0.4,0.4,0.4])
ax3.text(21,20,"B",fontweight='bold',fontsize=7,color='k')#[0.4,0.4,0.4])

par1.axis["right"].line.set_color('darkorange')
par1.axis["right"].major_ticks.set_color('darkorange')
par1.axis["right"].major_ticklabels.set_color('darkorange')


ax3.set_xlim(0,24)
ax3.set_ylim(-1,60)
par1.set_ylim(16,22)
ax3.set_xticks([5,11,17,23])
ax3.set_yticks([0,20,40,60])
par1.set_yticks([16,18,20,22])
ax3.set_xticklabels(["16:00","17:00","18:00","19:00"])
ax3.set_xlabel("Time, UTC (hours)")

ax1.text(5.2,55.14,'a',color='k',fontweight='bold',fontsize=7)
ax2.text(10,53.71,'b',color='k',fontweight='bold',fontsize=7)
ax3.text(0,60.7,'c',color='k',fontweight='bold',fontsize=7)


plt.savefig('Fig1.pdf',bbox_inches='tight',dpi=300)


