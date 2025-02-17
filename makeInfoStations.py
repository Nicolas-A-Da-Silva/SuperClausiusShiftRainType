#!/usr/bin/env python
### This files reads the meta data (longitude, latitude, altitude, ...) of each DWD weather station and store the information in a pickle file (for the precipitation and temperature separately).
### Input files: geo10.txt (for precipitation and for temperature data)
### Output files: Inforr10Stations.pickle, Infot10Stations.pickle"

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



############################################# RR 10 min ###########################################################
### Use the geo10.txt files of the stations measuring precipitation.

filename="geo10.txt"
f = open(filename,"r")
lines = f.readlines()
rrid = []
rralt = []
rrlat = []
rrlon = []
rrts = []
rrte = []
rridprev=-1
for x in lines:
    rridloc = x.split(",")[0]
    if (rridloc != rridprev):
        rrid.append(x.split(",")[0])
        rralt.append([])
        rrlat.append([])
        rrlon.append([])
        rrts.append([])
        rrte.append([])
    rralt[-1].append(float(x.split(",")[3]))
    rrts[-1].append(x.split(",")[1])
    rrte[-1].append(x.split(",")[2])
    rrlon[-1].append(float(x.split(",")[5][0:-2]))
    rrlat[-1].append(float(x.split(",")[4]))    
    rridprev = rridloc
    
f.close()
rrlon=np.asarray(rrlon,dtype='object')
rrlat=np.asarray(rrlat,dtype='object')
rrid=np.asarray(rrid)
rralt=np.asarray(rralt,dtype='object')
rrts=np.asarray(rrts,dtype='object')
rrte=np.asarray(rrte,dtype='object')

with open("Inforr10Stations.pickle",'wb') as f:
    pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte],f)





############################################### T 10 min #############################################################
### Use the geo10.txt files of the stations measuring temperature.

filename="geo10.txt"
f = open(filename,"r")
lines = f.readlines()
rrid = []
rralt = []
rrlat = []
rrlon = []
rrts = []
rrte = []
rridprev=-1
for x in lines:
    rridloc = x.split(",")[0]
    if (rridloc != rridprev):
        rrid.append(x.split(",")[0])
        rralt.append([])
        rrlat.append([])
        rrlon.append([])
        rrts.append([])
        rrte.append([])
    rralt[-1].append(float(x.split(",")[3]))
    rrts[-1].append(x.split(",")[1])
    rrte[-1].append(x.split(",")[2])
    rrlon[-1].append(float(x.split(",")[5][0:-2]))
    rrlat[-1].append(float(x.split(",")[4]))    
    rridprev = rridloc
    
f.close()
rrlon=np.asarray(rrlon,dtype='object')
rrlat=np.asarray(rrlat,dtype='object')
rrid=np.asarray(rrid)
rralt=np.asarray(rralt,dtype='object')
rrts=np.asarray(rrts,dtype='object')
rrte=np.asarray(rrte,dtype='object')


with open("Infot10Stations.pickle",'wb') as f:
    pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte],f)    
