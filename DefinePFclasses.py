#!/usr/bin/env python
### This script defines the type of Precipitation Features (PFs) type (Stratiform, isolated Convective, and MCS) using EUCLID lightning strikes.
### Input files: TrackedPFv2_YYYYMM.pickle, EUCLID_YYYYMM.pickle, radar_5min_01deg_YYYYMM.pickle
### Output files: TrackedPFv2_YYYYMM.pickle


import pickle
import numpy as np
import os
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from cartopy import config
import cartopy.crs as ccrs
import sys
import pylab
from scipy import interpolate
from datetime import datetime, timedelta
import cartopy.mpl.ticker as cticker
from calendar import monthrange

yeamon = sys.argv[1] #YYYYMM, e.g. "201705"
trackfilename = "TrackedPFv2_" + yeamon + ".pickle"
trackfilenameout = "TrackedPFv2_" + yeamon + ".pickle"

with open(trackfilename, 'rb') as f:
    _, _, PFlist, PFlistpr, AccArea, LonPF, LatPF, PrPF, PrPFF, ParSplnum, Mergenum, Splnum, Diemerge, MinorAxeEll, MajorAxeEll, OrientEll, ItPF, PFnumn, Lon, Lat, Wsize, thPF, precision, jacc, loss = pickle.load(f)    
    
nPF = LonPF.shape[0]
ConvIndexLight = np.zeros((nPF))
ConvFractionLight = np.zeros((nPF),dtype='object')

thlight = 1
ntph  = 12 # 12*5 min = 1 hour minimum duration of large diameter > 100 km

try:
    lightningfilename = "EUCLID_" + yeamon + ".pickle"
    with open(lightningfilename, 'rb') as f:
        lightcount, lonlight01, latlight01 = pickle.load(f)    

    fn = "radar_5min_01deg_" + yeamon + ".pickle"    
    with open(fn, 'rb') as f:
        lonrad01,latrad01,_ = pickle.load(f)    
     
    ixstart = np.argwhere(np.abs(lonlight01-lonrad01[0])<0.01)[0][0] 
    iystart = np.argwhere(np.abs(latlight01-latrad01[0])<0.01)[0][0] 

    Rt = 6371 # km
    
    nlon = lonlight01.shape[0]
    nlat = latlight01.shape[0]

    for iPF in range(0,nPF):
        itpfloc = np.asarray(ItPF[iPF])
        ConvFractionLight[iPF] = []
        nt = itpfloc.shape[0]
        
        total_light = 0
        consdiameter = 0
        islong = False
        islonglong = False

        lastlight = 1000000.
        
        lightocc = np.zeros((nt))
        diamocc = np.zeros((nt))
        
        for it in range(0,nt):
            a = 2*abs(MajorAxeEll[iPF][it])
            itlightloc = int(itpfloc[it]/2)
            lightcountloc = lightcount[itlightloc,:,:]
            
            ix = np.array(PFlistpr[iPF][it])[:,0]
            iy = np.array(PFlistpr[iPF][it])[:,1]

            
            pfxm1 = np.zeros((ix.shape[0],2))
            pfxm1[:,0] = np.maximum(np.zeros((ix.shape[0])),ix-1)
            pfxm1[:,1] = iy
            pfxp1 = np.zeros((ix.shape[0],2))
            pfxp1[:,0] = np.minimum((nlon-1)*np.ones((ix.shape[0])),ix+1)
            pfxp1[:,1] = iy

            pfym1 = np.zeros((iy.shape[0],2))
            pfym1[:,1] = np.maximum(iy-1,np.zeros((iy.shape[0])))
            pfym1[:,0] = ix
            pfyp1 = np.zeros((iy.shape[0],2))
            pfyp1[:,1] = np.minimum((nlat-1)*np.ones((ix.shape[0])),iy+1)
            pfyp1[:,0] = ix
            
            
            indpfext = (np.unique(np.concatenate((pfxm1,pfxp1,pfym1,pfyp1,np.array(PFlistpr[iPF][it])),axis=0),axis=0)).astype(int)

            ixext = ixstart + indpfext[:,0]
            iyext = iystart + indpfext[:,1]

            lightloc = lightcountloc[ixext,iyext]
            
            ConvFractionLight[iPF].append(np.sum(lightloc>0)/np.sum(np.array(PrPF[iPF][it])>0))
            

            
            total_light += np.sum(lightloc)
        
            if (np.sum(lightloc)>0):
                lastlight = 0
                lightocc[it] = 1
            else:
                lastlight += 1
            if (a>100):
                consdiameter += 1
                diamocc[it] = 1
            else:
                consdiameter = 0
                diamocc[it] = 0
            #print(a,np.sum(lightcountloc[ind]))
            if (consdiameter>=ntph and lastlight<consdiameter):
                islong = True
            if (consdiameter>=4*ntph and lastlight<consdiameter):
                islonglong = True
            
            
        if (total_light > thlight-0.01):
            ConvIndexLight[iPF] = 1
            if (islong):
                ConvIndexLight[iPF] = 2
                if (islonglong):
                    ConvIndexLight[iPF] = 2.5
 
    with open(trackfilenameout, 'wb') as f:
        pickle.dump([ConvIndexLight, ConvFractionLight, PFlist, PFlistpr, AccArea, LonPF, LatPF, PrPF, PrPFF, ParSplnum, Mergenum, Splnum, Diemerge, MinorAxeEll, MajorAxeEll, OrientEll, ItPF, PFnumn, Lon, Lat, Wsize, thPF, precision, jacc, loss], f)    
except:
    print(lightningfilename + " not found")
