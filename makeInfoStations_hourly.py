#!/usr/bin/env python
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
filename="/dataspace/mcs-extreme-precipitation-and-future-climate/inbox/GermanyStations/hourly/precip_hourly/RR_Stundenwerte_Beschreibung_Stationen.txt"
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

with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InforrHourlyStations.pickle",'wb') as f:
    pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte],f)
  
## Td hourly
filename="/dataspace/mcs-extreme-precipitation-and-future-climate/inbox/GermanyStations/hourly/td_hourly/TD_Stundenwerte_Beschreibung_Stationen.txt"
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

with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InfotdHourlyStations.pickle",'wb') as f:
    pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte],f)
