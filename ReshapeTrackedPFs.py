#!/usr/bin/env python
### This script converts the monthly arrays (list of precipitation features at each time step) into object arrays (a list of time steps for each precipitation features) for the precipitation features detected in IdentifyPFs.py 
### Input files: IdentifyRadarPFs_YYYYMM.pickle
### Output files: TrackedPFv2_YYYYMM.pickle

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

isfilter = False
yeamon = sys.argv[1] #YYYYMM, e.g. "201705"

filename_in = "IdentifyRadarPFs_" + yeamon + ".pickle"
filename_out = "TrackedPFv2_" + yeamon + ".pickle"

with open(filename_in, 'rb') as f:
    PFlist, AccAreaEll, CenterPF, CenterEll, PrPF, PrPFF, PFlistpr, MajorAxeEll, MinorAxeEll, OrientEll, PFnum, Splnum, Mergenum, ParSplnum, Lon, Lat, Wsize, thPF, precision, jacc, losss = pickle.load(f)    
    
nt = PFnum.shape[0]
PFnumn = np.array([])
for it in range(0,nt):
    PFnumloc = list(map(abs,PFnum[it]))
    PFnumn = np.unique(PFnumn.tolist() + PFnumloc)


nPF = len(PFnumn)
PFlistn = np.zeros((nPF),dtype='object')
PFlistprn = np.zeros((nPF),dtype='object')
AccArean = np.zeros((nPF), dtype ='object')
LonPF = np.zeros((nPF),dtype='object')
LatPF = np.zeros((nPF), dtype ='object')
PrPFn = np.zeros((nPF), dtype ='object')
PrPFFn = np.zeros((nPF), dtype ='object')
MinorAxeElln = np.zeros((nPF), dtype ='object')
MajorAxeElln = np.zeros((nPF), dtype ='object')
OrientElln = np.zeros((nPF), dtype ='object')
ItPF = np.zeros((nPF), dtype ='object')
Splnumn = np.zeros((nPF), dtype ='object')
Mergenumn = np.zeros((nPF), dtype ='object')
ParSplnumn = np.zeros((nPF), dtype ='object')
Diemerge = np.zeros((nPF))

# initialise new arrays with a void list
for iPF in range(0,nPF):
    PFlistn[iPF] = [] 
    PFlistprn[iPF] = [] 
    AccArean[iPF] = []
    LonPF[iPF] = []
    LatPF[iPF] = []
    PrPFn[iPF] = []
    PrPFFn[iPF] = []
    MinorAxeElln[iPF] = []
    MajorAxeElln[iPF] = []
    OrientElln[iPF] = []
    ItPF[iPF] = []
    Splnumn[iPF] = []
    Mergenumn[iPF] = []
    ParSplnumn[iPF] = []
# Fill arrays
for it in range(0,nt):
    pfnumloc = PFnum[it]
    npfloc = len(pfnumloc)
    for ipf in range(0,npfloc):
        pfnumll = pfnumloc[ipf]
        indpf = np.nonzero(PFnumn==abs(pfnumll))
        indpf = indpf[0][0]      
        PFlistn[indpf].append(PFlist[it][ipf])
        PFlistprn[indpf].append(PFlistpr[it][ipf])
        AccArean[indpf].append(AccAreaEll[it][ipf])
        LonPF[indpf].append(CenterPF[it][ipf][0])
        LatPF[indpf].append(CenterPF[it][ipf][1])
        PrPFn[indpf].append(PrPF[it][ipf])
        PrPFFn[indpf].append(PrPFF[it][ipf])
        MinorAxeElln[indpf].append(MinorAxeEll[it][ipf])
        MajorAxeElln[indpf].append(MajorAxeEll[it][ipf])
        OrientElln[indpf].append(OrientEll[it][ipf])       
        ItPF[indpf].append(it)
        Splnumn[indpf].append(Splnum[it][ipf])
        ParSplnumn[indpf].append(ParSplnum[it][ipf])
        Mergenumn[indpf].append(Mergenum[it][ipf])
        if (pfnumll<0):
            Diemerge[indpf] = 1

# Reduce Precipitation to one time step

PrPFnn = np.zeros((nPF), dtype ='object')
PFlistprnn = PFlistprn
for iPF in range(0,nPF):
    ntloc = len(PrPFn[iPF])
    PrPFnn[iPF] = []       
    for it in range(0,ntloc):
        PrPFnn[iPF].append(PrPFn[iPF][it][0])
    
with open(filename_out, 'wb') as f:
        pickle.dump([PFlistn, PFlistprnn, AccArean, LonPF, LatPF, PrPFnn, PrPFFn, ParSplnumn, Mergenumn, Splnumn, Diemerge, MinorAxeElln, MajorAxeElln, OrientElln, ItPF, PFnumn, Lon, Lat, Wsize, thPF, precision, jacc, losss], f)                                     
                                     
