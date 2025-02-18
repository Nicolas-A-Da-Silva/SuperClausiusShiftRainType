#!/usr/bin/env python
### This scripts regrids EUCLID lightning strikes from their native grid to a 0.1° grid and stores the values in monthly files.
### Input files: EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat
### Output files: EUCLID_YYYYMM.pickle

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
import sys
import cartopy.crs as ccrs
import time 
from calendar import monthrange

def weights_regrid2D(lon_or,lat_or,lon_tar,lat_tar):  
    nlon_tar = lon_tar.shape[0]
    nlat_tar = lat_tar.shape[0]
    nlon_or = lon_or.shape[0]
    nlat_or = lat_or.shape[0]
    
    res_orlon = lon_or[1] - lon_or[0]
    res_orlat = lat_or[1] - lat_or[0]
    res_tarlon = lon_tar[1] - lon_tar[0]    
    res_tarlat = lat_tar[1] - lat_tar[0] 
    
    weightlon = np.zeros((nlon_tar,nlon_or))
    weightlat = np.zeros((nlat_tar,nlat_or))
    
    for ix in range(0,nlon_tar):
        lontarleft = lon_tar[ix] - 0.5*res_tarlon
        lontarright = lon_tar[ix] + 0.5*res_tarlon
        
        indlon = np.logical_and((lon_or + 0.5*res_orlon) > lontarleft,(lon_or - 0.5*res_orlon) < lontarright)
        lonorloc = lon_or[indlon]
        nloc = lonorloc.shape[0]
        weightlon[ix,indlon] = (res_orlon + np.minimum((lonorloc + 0.5*res_orlon - lontarleft) - res_orlon,np.zeros((nloc))) + np.minimum(lontarright - (lonorloc - 0.5*res_orlon) - res_orlon,np.zeros((nloc))))/res_orlon
        
    for iy in range(0,nlat_tar):
        lattarbot = lat_tar[iy] - 0.5*res_tarlat
        lattartop = lat_tar[iy] + 0.5*res_tarlat
        
        indlat = np.logical_and((lat_or + 0.5*res_orlat) > lattarbot,(lat_or - 0.5*res_orlat) < lattartop)
        latorloc = lat_or[indlat]
        nloc = latorloc.shape[0]
        weightlat[iy,indlat] = (res_orlat + np.minimum((latorloc + 0.5*res_orlat - lattarbot) - res_orlat,np.zeros((nloc))) + np.minimum(lattartop - (latorloc - 0.5*res_orlat) - res_orlat,np.zeros((nloc))))/res_orlat

    return weightlon, weightlat


yeamon= sys.argv[1] # YYYYMM, e.g. "201506"

lon01 = np.arange(5.05,16,0.1)
lat01 = np.arange(47.05,55.5,0.1)
lon_EUC = np.arange(5,16.005,0.071)
lat_EUC = np.arange(47,56,0.045)

weightlon, weightlat = weights_regrid2D(lon_EUC,lat_EUC,lon01,lat01)


nlon01 = lon01.shape[0]
nlat01 = lat01.shape[0]
nlon_EUC = lon_EUC.shape[0]
nlat_EUC = lat_EUC.shape[0]

ndays = monthrange(int(yeamon[0:4]),int(yeamon[4:6]))[1]
nt = ndays * 24 * 6
newlightcount = np.zeros((nt,nlon01,nlat01))


for it in range(0,nt):
    day = int(it/(6*24)) + 1
    if (day<10):
        daystr = "0" + str(day)
    else:
        daystr = str(day)
    
    hour = int((it - 6*24*int(it/(6*24)))/6)
    minute = int((it - 6*24*(day - 1) - 6*hour)*10)
    
    if (hour<10):
        hourstr = "0" + str(hour)
    else:
        hourstr = str(hour)

    if (minute<10):
        minstr = "0" + str(minute)
    else:
        minstr = str(minute)
    
    
    fn = "EUCLID_FL_CG_" + yeamon + daystr + "_" + hourstr + minstr + "00_" + yeamon + daystr + "_" + hourstr + minstr[0] +  "959.dat"
    lightcountloc = np.loadtxt(fn, unpack = True, skiprows = 4)
    
    newlightcount[it,:,:] = np.matmul(weightlon,np.transpose(np.matmul(weightlat,np.transpose(lightcountloc[:,-1::-1]))))

with open("EUCLID_" + yeamon + ".pickle", 'wb') as f:
    pickle.dump([newlightcount,lon01,lat01], f)
