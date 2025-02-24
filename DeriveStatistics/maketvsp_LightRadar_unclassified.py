#!/usr/bin/env python
### This script computes the scaling of precipitation extremes with dew point temperature for all the unclassified points and for all the classified points.
### Input files: tvsp_LightRadar_0p1.pickle, tvsp_LightRadar_0p1_strat180min.pickle
### Output files: tvsp_LightRadar_plotdata_Unclassified.pickle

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
    
def calcperc(td,pr,nbins,perc):
    nt = len(pr)
    nsamplesloc = int(nt/nbins)
    nperc=len(perc)
    
    tdbl = np.nan*np.zeros((nbins))
    prbl = np.nan*np.zeros((nbins,nperc,5))

    indsort = np.argsort(td)
    tdll = td[indsort]
    prll = pr[indsort]
    
    for ibin in range(0,nbins):
        indst = ibin*nsamplesloc
        inden = (ibin+1)*nsamplesloc
        tdbl[ibin] = np.mean(tdll[indst:inden])
        indbin = np.logical_and(tdll>=tdll[indst:inden][0],tdll<=tdll[indst:inden][-1])
        
        for iperc in range(0,nperc):
            prbl[ibin,iperc,1] = np.nanpercentile(prll[indst:inden]/10.,perc[iperc])
            percinf = max(perc[iperc] - (100 - perc[iperc]),0)
            percsup = min(100,2*perc[iperc])
            ind = np.logical_and(prll[indst:inden]/10.>=np.nanpercentile(prll[indst:inden]/10.,percinf),prll[indst:inden]/10.<=np.nanpercentile(prll[indst:inden]/10.,percsup))
            percup = 100.*(nsamplesloc*perc[iperc]/100. + 1.96*np.sqrt(nsamplesloc*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsamplesloc)
            if (percup<100.):
                prbl[ibin,iperc,2] = np.nanpercentile(prll[indst:inden]/10.,percup)
            perclow = 100.*(nsamplesloc*perc[iperc]/100. - 1.96*np.sqrt(nsamplesloc*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsamplesloc)
            if (perclow>0):
                prbl[ibin,iperc,0] = np.nanpercentile(prll[indst:inden]/10.,perclow)

    return tdbl,prbl


alpha = 0.065
Ra = 287.
g = 9.81
Cp = 1004.


## OPTION resolution 
threshpr = 0.1
threshprstr = "0p1"

if 1:
    # Convective
    with open("tvsp_LightRadar_0p1.pickle",'rb') as f:
        pr_all,_,_,td_all,_,_,_,_ = pickle.load(f)   

    iradconv = 2
    iradstrat = -1
    iwet = 0
    prconv = np.concatenate((pr_all[0,iradconv,iwet],pr_all[1,iradconv,iwet],pr_all[2,iradconv,iwet],pr_all[3,iradconv,iwet]))
    tdconv = np.concatenate((td_all[0,iradconv,iwet],td_all[1,iradconv,iwet],td_all[2,iradconv,iwet],td_all[3,iradconv,iwet]))

    prmix = list(np.concatenate((pr_all[0,-1,iwet],pr_all[1,-1,iwet],pr_all[2,-1,iwet],pr_all[3,-1,iwet]))) 
    tdmix = list(np.concatenate((td_all[0,-1,iwet],td_all[1,-1,iwet],td_all[2,-1,iwet],td_all[3,-1,iwet])))

    # Assuming prconv, tdconv, prmix, tdmix are lists
    prconv_tdconv_pairs = list(zip(prconv, tdconv))  # Create pairs of (prmix[i], tdmix[i])

    # Remove elements from prmix and tdmix if (prconv[i], tdconv[i]) exists in prmix_tdmix_pairs
    prconv_tdmix_filtered = [(x, y) for x, y in zip(prmix, tdmix) if (x, y) not in prconv_tdconv_pairs]

    # Separate prconv and tdconv again after filtering
    prmix, tdmix = zip(*prconv_tdmix_filtered) if prconv_tdmix_filtered else ([], [])
    prmix = np.array(prmix)
    tdmix = np.array(tdmix) # We get all unclassified pairs
    
    # Stratiform
    with open("tvsp_LightRadar_0p1_strat180min.pickle",'rb') as f:
        pr_all,_,_,td_all,_,_,_,_ = pickle.load(f)   

    prstrat = np.concatenate((pr_all[0,iradstrat,iwet],pr_all[1,iradstrat,iwet],pr_all[2,iradstrat,iwet],pr_all[3,iradstrat,iwet]))
    tdstrat = np.concatenate((td_all[0,iradstrat,iwet],td_all[1,iradstrat,iwet],td_all[2,iradstrat,iwet],td_all[3,iradstrat,iwet]))

    # Concatenate
    prall = np.concatenate((prconv,prstrat))
    tdall = np.concatenate((tdconv,tdstrat))
    
    # Take finite values
    indfinite = np.logical_and(np.isfinite(prall),np.isfinite(tdall))
    prall =  prall[indfinite]
    tdall =  tdall[indfinite]
    
    indfinite = np.logical_and(np.isfinite(prmix),np.isfinite(tdmix))
    prmix =  prmix[indfinite]
    tdmix =  tdmix[indfinite]
    
    # Get scaling
    nbins = 10
    perc = np.array([50,75,90,95,99,99.5,99.9])
    tdb,prb = calcperc(tdall,prall,nbins,perc)
    tdmixb, prmixb = calcperc(tdmix,prmix,nbins,perc)

    # Create histograms of occurrence
    dbhist = 0.5
    binhist = np.arange(-5,25,dbhist)
    nbinhist = binhist.shape[0]-1
    
    hist_all, _ = np.histogram(tdall,bins=binhist,density=True)
    hist_mix, _ = np.histogram(tdmix,bins=binhist,density=True)
    
        
    with open("tvsp_LightRadar_plotdata_Unclassified.pickle",'wb') as f:
        pickle.dump([tdb, prb, hist_all, tdmixb, prmixb, hist_mix, binhist],f)
