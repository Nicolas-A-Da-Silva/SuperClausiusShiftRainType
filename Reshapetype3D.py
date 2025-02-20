#!/usr/bin/env python
### This script creates maps of precipitation type from radar precipitation at 0.1 degrees and from the object files of precipitation features (PFs).
### Input files: TrackedPFv2_YYYYMM.pickle, radar_5min_01deg_YYYYMM.pickle
### Output files: prtype_5min_01deg_YYYYMM.pickle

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

yeamon= sys.argv[1] #YYYYMM, e.g. "200701"
trackfilename = "TrackedPFv2_" + yeamon + ".pickle"

with open(trackfilename, 'rb') as f:
    ConvIndexLight, _, _, PFlistpr, _, _, _, _, _, _, _, _, _, _, _, _, ItPF, _, _, _, _, _, _, _, _ = pickle.load(f)    
    
fn = "radar_5min_01deg_" + yeamon + ".pickle"

with open(fn, 'rb') as f:
    lon01,lat01,_ = pickle.load(f)

ndays = monthrange(int(yeamon[0:4]),int(yeamon[4:6]))[1]
nt = ndays * 24 * 12
nlon = lon01.shape[0]
nlat = lat01.shape[0]
Prtype = 3 * np.ones((nt,nlon,nlat))

nPF = len(ConvIndexLight)

for iPF in range(0,nPF):
    itpfloc = ItPF[iPF]
    ntloc = len(itpfloc)
    pflistprloc = PFlistpr[iPF]
    convindexloc = ConvIndexLight[iPF]
    
    for it in range(0,ntloc):
        pflistprll = pflistprloc[it]
        ixx = np.array(pflistprll)[:,0]
        iyy = np.array(pflistprll)[:,1]
        itt = itpfloc[it]
        Prtype[itt,ixx,iyy] = convindexloc

with open("prtype_5min_01deg_" + yeamon + ".pickle", 'wb') as f:
    pickle.dump([lon01,lat01,Prtype], f)
