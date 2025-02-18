#!/usr/bin/env python
### This script converts 5-min radar precipitation and precipitation type data into radar hourly precipitation and precipitation type at the location of the DWD weather stations (one file per station)
### Input files: Inforr10Stations.pickle, prtype_5min_01deg_YYYYMM.pickle, rr10min_ID.pickle
### Output files: Radar_YYYYMM_INDEXSTATION.pickle, PrRad_IDSTATION.pickle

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


yeamon = sys.argv[1] #YYYYMM, e.g. "200807"
ist = sys.argv[2]
ist = int(ist)
acc = 60# min 
created = False
if not(created):
    fn = "radolan_" + yeamon + ".nc"
    ds = nc.Dataset(fn)
    
    lat = ds['lat'][:]
    lon = ds['lon'][:]
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InforrHourlyStations.pickle",'rb') as f:
        rrlon,rrlat,rrid,_,_,_ = pickle.load(f)
    #rrlon,rrlat,rrid,rralt,rrts,rrte

    
    year = yeamon[0:4]
    month = yeamon[4:6]
    #fn = "/dataspace/mcs-extreme-precipitation-and-future-climate/work/radar/tracked/TrackedPFv2_" + yeamon + ".pickle"
    #with open(fn, 'rb') as f:
    #    ConvIndexLight, _, _, PFlistpr, _, _, _, _, _, _, _, _, _, _, _, _, ItPF, _, _, _, _, _, _, _, _ = pickle.load(f)   

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/radar/prtype/prtype_5min_01deg_" + yeamon + ".pickle", 'rb') as f:
        lon01,lat01,Prtype = pickle.load(f)

    Prtype[Prtype==3] = -1
    nst = rrid.shape[0]
    
    
    #for ist in range(0,nst):
    idloc = rrid[ist]
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rrhourly_" + idloc + ".pickle",'rb') as f:
        rrlon,rrlat,_,_,_,_,_,_,_ = pickle.load(f)
    

    distsimpl = (lon-rrlon)*np.cos(rrlat*np.pi/180.)*(lon-rrlon)*np.cos(rrlat*np.pi/180.) + (lat-rrlat)*(lat-rrlat)
    ind = np.argmin(distsimpl)
    indx = int(ind/lon.shape[0])
    indy = ind - lon.shape[0]*indx 
    
    Pr = ds['rr'][:,indx,indy]
    Pr[np.logical_or(Pr<0,Pr>0.00013652)] = np.nan
    
    Timerad = ds['time'][:]
    nt = Pr.shape[0]
    
    indlon01 = np.argmin(np.abs(lon01 - rrlon))
    indlat01 = np.argmin(np.abs(lat01 - rrlat))

    prtypeloc = Prtype[:,indlon01-1:(indlon01+2),:]
    prtypeloc = prtypeloc[:,:,indlat01-1:(indlat01+2)]
    prtypeloc = np.nanmax(np.nanmax(prtypeloc,axis=2),axis=1)
    dt = 5 # min

    ## convert into hourly accumulations in mm/h
    ndays = monthrange(int(yeamon[0:4]),int(yeamon[4:6]))[1]
    nttarg = ndays * 24
    PrH = np.nan * np.zeros((nttarg))
    Prmax = np.nan * np.zeros((nttarg))
    Prtype = np.nan * np.zeros((nttarg))
    for it in range(0,nttarg):
        ttarg = (datetime(int(yeamon[0:4]),int(yeamon[4:6]),1) + timedelta(minutes = int(acc)*it) - datetime(1970,1,1)).total_seconds()
        if np.any(Timerad == ttarg):
            indtarg = np.nonzero(Timerad == ttarg)[0][0]
            if (Timerad[indtarg:(indtarg+int(acc/dt)+1)][-1] - ttarg == acc*60):
                PrH[it] = 1000. * 3600. * (np.sum(Pr[(indtarg+1):(indtarg+int(acc/dt))]) + 0.5 * (Pr[indtarg] + Pr[indtarg+int(acc/dt)])) / (acc/dt)
                Prmax[it] = 1000. * 3600. * max(Pr[indtarg:indtarg+int(acc/dt)])
                Prtype[it] = max(prtypeloc[it*int(acc/dt):(it+1)*int(acc/dt)])
    Prtype[Prtype == -1] = 3
    # time, lat, lon

    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/" + yeamon + "/RadarHourly_" + yeamon + "_" + str(ist) + ".pickle",'wb') as f:
        pickle.dump([PrH, Prmax, Prtype],f)
if 0:    


    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InforrHourlyStations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    nst = rrid.shape[0]
    nt = int(((datetime(2019,4,1) - datetime(2007,1,1)).total_seconds())/(60.*60))
    #prten = np.nan * np.zeros((nst,nt))
    #prtype = np.nan * np.zeros((nst,nt))
    #prmax = np.nan * np.zeros((nst,nt))

    for ist in range(0,nst):
        print(ist)
        idloc = rrid[ist]



        prHl = np.nan * np.zeros((nt))
        prtypel = np.nan * np.zeros((nt))
        prmaxl = np.nan * np.zeros((nt))
        
        indtl = np.zeros((nt),dtype='bool')
        for year in range(2007,2020):
            yearstr = str(year)
            if (year<2019):
                nmon  = 13
            else:
                nmon = 4
            

            for month in range(1,nmon):
                if (month<10):
                    monstr = "0" + str(month)
                else:
                    monstr = str(month)
                
                
                yeamon = yearstr + monstr
                
                try:
                    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/" + yeamon + "/RadarHourly_" + yeamon + "_" + str(ist) + ".pickle",'rb') as f:
                        prHll, prmaxll, prtypell = pickle.load(f)
            
                    its = int(((datetime(year,month,1) - datetime(2007,1,1)).total_seconds())/(60.*60))
                    ite = its + monthrange(year, month)[1] * 24


                    prHl[its:ite] = prHll
                    prmaxl[its:ite] = prmaxll
                    prtypel[its:ite] = prtypell
                    #indtl[its:ite] = True
                except:
                    print(ist,yeamon)

  
            
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/PrRadHourly_" + idloc + ".pickle",'wb') as f:
            pickle.dump([prHl,prtypel,prmaxl],f) 


    #with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/PrG.pickle",'rb') as f:
    #    ilonlat,prG,tG,prtype = pickle.load(f)
