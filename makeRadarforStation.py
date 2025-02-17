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
import sys
from calendar import monthrange


#yeamon = sys.argv[1]
#yeamon = "200807"
ist = sys.argv[1]
ist = int(ist)

created = True
if not(created):
    os.chdir("/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/data/inbox/Radolan/drnet/00/rr/l3/hdfd/miub/" + yeamon[0:4] + "/monthfiles/")
    fn = "radolan_" + yeamon + ".nc"
    ds = nc.Dataset(fn)
    
    lat = ds['lat'][:]
    lon = ds['lon'][:]
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/Inforr10Stations.pickle",'rb') as f:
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
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rr10min_" + idloc + ".pickle",'rb') as f:
        rrlon,rrlat,_,_,_,_,_,_,_,_ = pickle.load(f)
    
    rrlon = rrlon[-1]
    rrlat = rrlat[-1]
    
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
    prtypeloc = np.maximum(np.maximum(prtypeloc[0::2],prtypeloc[1::2]),np.concatenate((prtypeloc[2::2],np.array([-1]))))
    prtypeloc[prtypeloc==-1] = 3
    
    ## convert into 10 min accumulations in mm/h
    ndays = monthrange(int(yeamon[0:4]),int(yeamon[4:6]))[1]
    nttarg = ndays * 24 * 6
    Prten = np.nan * np.zeros((nttarg))
    Prmax = np.nan * np.zeros((nttarg))
    for it in range(0,nttarg):
        ttarg = (datetime(int(yeamon[0:4]),int(yeamon[4:6]),1) + timedelta(minutes = 10*it) - datetime(1970,1,1)).total_seconds()
        if np.any(Timerad == ttarg):
            indtarg = np.nonzero(Timerad == ttarg)[0][0]
            if (Timerad[indtarg:(indtarg+3)][-1] - ttarg == 600):
                Prten[it] = 1000. * 3600. * ((0.5 * Pr[indtarg] + Pr[indtarg+1] + 0.5 * Pr[indtarg+2])/2.)
                Prmax[it] = 1000. * 3600. * max(Pr[indtarg],Pr[indtarg+1])
    
    # time, lat, lon

    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/" + yeamon + "/Radar_" + yeamon + "_" + str(ist) + ".pickle",'wb') as f:
        pickle.dump([Prten, Prmax, prtypeloc],f)
if 1:    


    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    nst = rrid.shape[0]
    nt = int(((datetime(2019,4,1) - datetime(2007,1,1)).total_seconds())/(60.*10))
    #prten = np.nan * np.zeros((nst,nt))
    #prtype = np.nan * np.zeros((nst,nt))
    #prmax = np.nan * np.zeros((nst,nt))

    for ist in range(0,nst):
        print(ist)
        idloc = rrid[ist]



        prtenl = np.nan * np.zeros((nt))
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
                    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/" + yeamon + "/Radar_" + yeamon + "_" + str(ist) + ".pickle",'rb') as f:
                        prtenll, prmaxll, prtypell = pickle.load(f)
            
                    its = int(((datetime(year,month,1) - datetime(2007,1,1)).total_seconds())/(60.*10))
                    ite = its + monthrange(year, month)[1] * 24 * 6


                    prtenl[its:ite] = prtenll
                    prmaxl[its:ite] = prmaxll
                    prtypel[its:ite] = prtypell
                    #indtl[its:ite] = True
                except:
                    print(ist,yeamon)

  
            
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/PrRad_" + idloc + ".pickle",'wb') as f:
            pickle.dump([prtenl,prtypel,prmaxl],f) 


    #with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/PrG.pickle",'rb') as f:
    #    ilonlat,prG,tG,prtype = pickle.load(f)
