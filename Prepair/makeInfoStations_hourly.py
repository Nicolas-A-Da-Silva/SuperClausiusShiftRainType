#!/usr/bin/env python
### This files reads the meta data (longitude, latitude, altitude, ...) of each DWD hourly weather station and store the information in a pickle file (for the precipitation and temperature separately).
### Input files: RR_Stundenwerte_Beschreibung_Stationen.txt, TD_Stundenwerte_Beschreibung_Stationen.txt
### Output files: InforrHourlyStations.pickle, InfotdHourlyStations.pickle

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
    
## RR hourly
filename="RR_Stundenwerte_Beschreibung_Stationen.txt"
f = open(filename,"r",errors='ignore')
lines = f.readlines()
rrid = []
rralt = []
rrlat = []
rrlon = []
rrts = []
rrte = []
for x in lines[2:]:
    rrid.append(x.split()[0])
    rralt.append(x.split()[3])
    rrlat.append(x.split()[4])
    rrlon.append(x.split()[5])
    rrts.append(x.split()[1])
    rrte.append(x.split()[2])
f.close()
rrlon=np.asarray(rrlon).astype(float)
rrlat=np.asarray(rrlat).astype(float)
rrid=np.asarray(rrid)
rralt=np.asarray(rralt).astype(float)
rrts=np.asarray(rrts)
rrte=np.asarray(rrte)

with open("InforrHourlyStations.pickle",'wb') as f:
    pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte],f)
  
## Td hourly
filename="TD_Stundenwerte_Beschreibung_Stationen.txt"
f = open(filename,"r",errors='ignore')
lines = f.readlines()
rrid = []
rralt = []
rrlat = []
rrlon = []
rrts = []
rrte = []
for x in lines[2:]:
    rrid.append(x.split()[0])
    rralt.append(x.split()[3])
    rrlat.append(x.split()[4])
    rrlon.append(x.split()[5])
    rrts.append(x.split()[1])
    rrte.append(x.split()[2])
f.close()
rrlon=np.asarray(rrlon).astype(float)
rrlat=np.asarray(rrlat).astype(float)
rrid=np.asarray(rrid)
rralt=np.asarray(rralt).astype(float)
rrts=np.asarray(rrts)
rrte=np.asarray(rrte)

with open("InfotdHourlyStations.pickle",'wb') as f:
    pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte],f)
