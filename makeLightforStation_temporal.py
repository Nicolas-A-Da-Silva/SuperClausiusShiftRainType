#!/usr/bin/env python
### This script is the equivalent of makeLightforStation.py but for precipitation events. It gathers lightning data within a time T from the precipitation events, and according to Berg et al. (2013) and Molnar et al. (2015) studies.
### Input files: Light_StaINDEXSTATION.pickle, Inforr10Stations.pickle, rr10min_IDSTATION.pickle
### Output files: Light_StaINDEXSTATION_temporal.pickle, Light_StaINDEXSTATION_temporal_strat.pickle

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
from calendar import monthrange

disttime = np.array([0,10,20,30,40,50,60,90,120,150,180]) # in minutes
ntime = len(disttime)

iststr = sys.argv[1]

if 0:
    ist = int(iststr)
    with open("Light_Sta" + iststr + ".pickle",'rb') as f:
        lightsta, = pickle.load(f)

    lightsta5 = lightsta[:,1]
    nt = len(lightsta5)
    lightsta_temp = np.zeros((nt,ntime))
    lightstaberg = np.zeros((nt))
    lightsta_temp[:,0] = lightsta5
    for it in range(0,nt):
        for itime in range(1,ntime):
            lightsta_temp[it,itime] = np.sum(lightsta5[max(it-int(disttime[itime]/10.),0):min(it+int(disttime[itime]/10.) + 1,nt)])
        lightstaberg[it] = np.sum(lightsta[max(it-int(disttime[7]/10.),0):min(it+int(disttime[7]/10.) + 1,nt),10])

    
    lightsta30 = lightsta[:,9]
    with open("Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)   
    with open("rr10min_" + rrid[ist] + ".pickle",'rb') as f:
        _,_,_,_,_,_,pr,qn,_,tt_rr = pickle.load(f)
        
    thrr = 0.1 ## mm
    
    ntsta = len(pr)
    
    lightev = []
    prev = []
    itev = []
    
    prmax=[]
    itmax = []
    if (pr[0]>=thrr):
        dryinterv = 0
    else:
        dryinterv = 130
    its = 0
    ite = 0
    for it in range(1,ntsta):
        if (tt_rr[it] < ((datetime(2005,1,1)-datetime(1900,1,1)).total_seconds()/60.)):
            pass
        else:
            if (pr[it]>=thrr):
                prmax.append(pr[it])
                itmax.append(it)
                if (dryinterv>=120):
                    its = it
                dryinterv = 0
                ite = it
            elif (np.isfinite(pr[it]) and (tt_rr[it] - tt_rr[it-1] == 10)):
                dryinterv += 10
            else:
                dryinterv = 0
                prmax = []
                itmax = []
            if dryinterv>=120 and not(its + ite == 0) and len(prmax)>0:
                itslight = int((tt_rr[its] - ((datetime(2005,1,1)-datetime(1900,1,1)).total_seconds()/60.))/10.)
                itsslight = itslight-3
                if (itsslight>=0):
                    #lightev[max(its-3,0):(ite+1)] = np.sum(lightsta30[itsslight:(itsslight + ite - its + 1)])
                    lightev.append(np.sum(lightsta30[itsslight:(itsslight + ite - its + 1)]))
                    prev.append(np.amax(prmax))
                    itev.append(itmax[np.argmax(prmax)])
                prmax = []
                itmax = []
                its = 0
                ite = 0
                
    
    with open("Light_Sta" + iststr + "_temporal.pickle",'wb') as f:
        pickle.dump([lightsta_temp,itev,lightev,lightstaberg],f)      

if 0:
    ist = int(iststr)
    with open("Light_Sta" + iststr + ".pickle",'rb') as f:
        lightsta, = pickle.load(f)

    lightsta300 = lightsta[:,-1]
    nt = len(lightsta300)
    lightsta_temp = np.zeros((nt,ntime))
    lightsta_temp[:,0] = lightsta300
    for itime in range(1,ntime):
        for it in range(0,nt):
            lightsta_temp[it,itime] = np.sum(lightsta300[max(it-int(disttime[itime]/10.),0):min(it+int(disttime[itime]/10.) + 1,nt)])
    
    with open("Light_Sta" + iststr + "_temporal_strat.pickle",'wb') as f:
        pickle.dump([lightsta_temp],f)      
