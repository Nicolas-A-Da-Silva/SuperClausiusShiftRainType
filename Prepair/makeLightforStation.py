#!/usr/bin/env python
### This script gather lightning data within a radius R of the stations, for 10 min and 6-hour centered time windows.
### Input files: EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat, Inforr10Stations.pickle
### Output files: Light_YYYYMM.pickle, Light_StaINDEXSTATION.pickle, Light_StaINDEXSTATION_strat.pickle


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

created = False

distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
nrad = len(distrad)
Rt = 6371

if not(created):
  
    yeamon = sys.argv[1] #YYYYMM, e.g. "201508"
    lon_EUC = np.arange(5,16.005,0.071)
    lat_EUC = np.arange(47,56,0.045)

    xlon_EUC, xlat_EUC = np.meshgrid(lon_EUC,lat_EUC)
    xlon_EUC = np.transpose(xlon_EUC)
    xlat_EUC = np.transpose(xlat_EUC)
    
    nlon_EUC = lon_EUC.shape[0]
    nlat_EUC = lat_EUC.shape[0]
    
    year = yeamon[0:4]
    month = yeamon[4:6]
    ndays = monthrange(int(year),int(month))[1]
    ntbrut = int(ndays*6*24)
    lightcount = np.zeros((ntbrut,nlon_EUC,nlat_EUC))


    for it in range(0,ntbrut):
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
        
        lightcount[it,:,:] = lightcountloc[:,-1::-1]
      
  
    # Reshape EUCLID according to rain stations
    with open("Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    
    nst = rrid.shape[0]
    
    tfloat = int(year) * 10000 + int(month)*100 + np.arange(6*24,(ndays+1)*6*24)/(6*24) + (5/(60.*24))

    
    lightbrut = np.zeros((nst,ntbrut,nrad))

    RRLON = np.zeros((nst),dtype='object')
    RRLAT = np.zeros((nst),dtype='object')
    RRTS = np.zeros((nst),dtype='object')
    RRTE = np.zeros((nst),dtype='object')
    badstations = []
    for ist in range(0,nst):
        idloc=rrid[ist]

        try:
            with open("rr10min_" + idloc + ".pickle",'rb') as f:
                rrlon,rrlat,_,_,rrts,rrte,_,_,_,_ = pickle.load(f)
                
            RRLON[ist] = rrlon
            RRLAT[ist] = rrlat
            RRTS[ist] = rrts
            RRTE[ist] = rrte
            
            rrts = np.array(rrts).astype(float)  
            rrte = np.array(rrte).astype(float)
            nrrts = rrts.shape[0]
            
            
            #lightll = np.zeros((ndays*48,nrad))
            lightll = np.zeros((ndays*24*6,nrad))
            lightll[:] = np.nan
            
            for irrts in range(0,nrrts):
                ind = np.logical_and(tfloat>=rrts[irrts],tfloat<rrte[irrts]+1)
                if (np.sum(ind)>0):
                    londist = (rrlon[irrts]-xlon_EUC)
                    latdist = (rrlat[irrts]-xlat_EUC)
                    distloc = Rt*(np.pi/180.)*np.sqrt(londist*londist*np.cos(rrlat[irrts]*np.pi/180.)*np.cos(rrlat[irrts]*np.pi/180.) + latdist*latdist)
                    
                    for it in np.where(ind)[0]:
                        for irad in range(0,nrad):
                            lightll[it,irad] = np.sum(lightcount[it,:,:][distloc<=distrad[irad]])



            ## if some were not filled, take the last interval
            if np.any(np.isnan(lightll)):
                ind=np.any(np.isnan(lightll),axis=1)
                
                londist = (rrlon[-1]-xlon_EUC)
                latdist = (rrlat[-1]-xlat_EUC)
                distloc = Rt*(np.pi/180.)*np.sqrt(londist*londist*np.cos(rrlat[irrts]*np.pi/180.)*np.cos(rrlat[irrts]*np.pi/180.) + latdist*latdist)

                for it in np.where(ind)[0]:
                    for irad in range(0,nrad):
                        lightll[it,irad] = np.sum(lightcount[it,:,:][distloc<=distrad[irad]])
            lightbrut[ist,:,:] = lightll            
        except:
            lightbrut[ist,:,:] = np.nan * np.zeros((ntbrut,nrad))
    
    with open("Light_" + yeamon + ".pickle",'wb') as f:
        pickle.dump([lightbrut],f)

if 0:    # Set as 1 to concatenate months for a specific station          
    with open("Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    nst = rrid.shape[0]
    iststr = sys.argv[1]
    ist = int(iststr)
    for year in range(2005,2021):
        print(year)
        yearstr = str(year)
        for month in range(1,13):
            if (month<10):
                monstr = "0" + str(month)
            else:
                monstr = str(month)
            
            
            yeamon = yearstr + monstr
                 
            with open("Light_" + yeamon + ".pickle",'rb') as f:
                lightl, = pickle.load(f)  
            
            if (year==2005 and month==1):
                light = lightl[ist,:,:]
            else:
                light = np.concatenate((light,lightl[ist,:,:]),axis=0)

    with open("Light_Sta" + str(ist) + ".pickle",'wb') as f:
        pickle.dump([light],f) 

if 0: # Set as 1 to get the number of lightning strikes in a 6h centered time window (for the definition of stratiform precipitation)
    ist = int(iststr)
    with open("Light_Sta" + iststr + ".pickle",'rb') as f:
        lightsta, = pickle.load(f)

    nt = len(lightsta[:,0])
    dt = 180 # min
    lightsta_temp = np.zeros((nt,nrad))
    for irad in range(0,nrad):
        print(irad)
        for it in range(0,nt):
            istart = max(it-int(dt/10.),0)
            iend = min(it+int(dt/10.)+1,nt)
            lightsta_temp[it,irad] = np.sum(lightsta[istart:iend,irad])    
    with open("Light_Sta" + iststr + "_strat.pickle",'wb') as f:
        pickle.dump([lightsta_temp],f)
