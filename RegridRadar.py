#!/usr/bin/env python
# This script regrids the RADOLAN precipitation data from its original grid into a 0.1° grid for use in the tracking algorithm.
# Input files: radolan_YYYYMM.nc 
# Output files: radar_5min_01deg_YYYYMM_TIMEINDEX.pickle, radar_5min_01deg_YYYYMM.pickle

import pickle
import numpy as np
import os
import sys
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from cartopy import config
import cartopy.crs as ccrs
import copy
from scipy import optimize
import pylab
import time
import itertools
from collections import Counter
from calendar import monthrange
from datetime import datetime, timedelta

################# Functions #################################################
    
def RegridRadv2(pr, xlat, xlon):
    lon_rad = np.arange(5 + 0.05, 16 + 0.05, 0.1)
    lat_rad = np.arange(47 + 0.05, 55.5 + 0.05, 0.1)
    nlon = lon_rad.shape[0]
    nlat = lat_rad.shape[0]
        
    newpr = np.nan * np.zeros((nlon,nlat))
    
    for ilon in range(0,nlon):
        lonloc = lon_rad[ilon]
        indlon = np.where(np.abs(xlon-lonloc)<=0.05)
        if (indlon[0].shape[0]>0):
            prloc = pr[indlon]
            for ilat in range(0,nlat):
                latloc = lat_rad[ilat]
                indlat = np.where(np.abs(xlat[indlon]-latloc)<=0.05)[0]
                if (indlat.shape[0]>0):
                    prll = prloc[indlat]
                    if (np.sum(np.isfinite(prll))>=36):
                        newpr[ilon,ilat] = np.nanmean(prll)
        return newpr, lon_rad, lat_rad

########################## END Functions #########################################


yeamon=sys.argv[1] #"YYYYMM", e.g. "201005"
IT = sys.argv[2] # time index
IT = int(IT)

### Load radar data ###
fn = "radolan_" + yeamon + ".nc"
ds = nc.Dataset(fn)
timerad = (ds['time'][:]).data
timerad = timerad[IT]
xlatrad = ds['lat'][:,:]
xlatrad = np.transpose(xlatrad)
xlonrad = ds['lon'][:,:]
xlonrad = np.transpose(xlonrad)
nxrad = xlonrad.shape[0]
nyrad = xlatrad.shape[1]
rr = ds['rr'][IT,:,:]
rr = np.transpose(rr)
rr[np.logical_or(rr<0,rr>0.00013652)] = np.nan
    
## Regrid in a lon - lat grid 0.1°
newrr, lonrad, latrad = RegridRadv2(rr, xlatrad, xlonrad)
    
with open("radar_5min_01deg_" + yeamon + "_"  + str(IT) + ".pickle", 'wb') as f:
    pickle.dump([lonrad,latrad,timerad,newrr], f)

if 1: # Set as 1 to concatenate time steps and make monthly files
    ndays = monthrange(int(yeamon[0:4]),int(yeamon[4:6]))[1]
    nt = ndays * 24 * 12
    with open("radar_5min_01deg_" + yeamon + "_0.pickle", 'rb') as f:
        lonrad,latrad,_,_ = pickle.load(f)
    nlon = lonrad.shape[0]
    nlat = latrad.shape[0]

    rr = np.nan * np.zeros((nt,nlon,nlat))
    
    for it in range(0,nt):
        try:
            with open("radar_5min_01deg_" + yeamon + "_" + str(it) + ".pickle", 'rb') as f:
                _,_,timeradloc,rrloc = pickle.load(f)
            
            dateloc = datetime(1970,1,1) + timedelta(seconds=timeradloc)
            itloc = int(((dateloc - datetime(int(yeamon[0:4]),int(yeamon[4:6]),1)).total_seconds())/(5*60))
            rr[itloc,:,:] = 3600.* 1000.* rrloc #mm/h
        except:
            pass

    with open("radar_5min_01deg_" + yeamon + ".pickle", 'wb') as f:
        pickle.dump([lonrad,latrad,rr], f)
