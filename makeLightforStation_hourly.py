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

# get lightning data around stations
#yeamon = sys.argv[1]
#yeamon = "201005"
created = True



distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km
nrad = len(distrad)
Rt = 6371

if not(created):
    #lon_EUC = np.arange(-13,38,0.064) # OLD 30 min files
    #lat_EUC = np.arange(30.,60.,0.045)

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
    
    nttarg = int(ndays*24)
    ntbrut = int(ndays*6*24)
    lightcount = np.zeros((nttarg,nlon_EUC,nlat_EUC))

    #os.chdir("/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/data/inbox/EUCLID/" + year + "/")
    os.chdir("/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/data/inbox/EUCLID/Germany/" + year + "/" + month + "/")


    for it in range(0,ntbrut):
        #print(it)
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
        #EUCLID_FL_CG_20050107_003000_20050107_003959.dat
        lightcountloc = np.loadtxt(fn, unpack = True, skiprows = 4)
        lightcountloc = lightcountloc[:,-1::-1]
        
        if (it%6 == 0):
            if (it>0):
                IT = int(it/6)-1
                lightcount[IT,:,:] = lightcountll
            lightcountll = lightcountloc
        else:
            lightcountll = lightcountll + lightcountloc

    IT = -1
    lightcount[IT,:,:] = lightcountll
        

    """
    for it in range(0,ntbrut):
        print(it)
        day = int(it/48) + 1
        if (day<10):
            daystr = "0" + str(day)
        else:
            daystr = str(day)
        
        hour = int((it - 48*int(it/48))/2)
        
        if (hour<10):
            if (it%2==0):
                hourstart = "0" + str(hour) + "0000"
                hourend = "0" + str(hour) + "2959"
            else:
                hourstart = "0" + str(hour) + "3000"
                hourend = "0" + str(hour) + "5959"
        else:     
            if (it%2==0):
                hourstart = str(hour) + "0000"
                hourend = str(hour) + "2959"
            else:
                hourstart = str(hour) + "3000"
                hourend = str(hour) + "5959" 
          
        fn = "EUCLID_" + yeamon + daystr + "_" + hourstart + "_" + yeamon + daystr + "_" + hourend + "_CG.dat"
        lightcountloc = np.loadtxt(fn, unpack = True, skiprows = 4)
        
        lightcount[it,:,:] = lightcountloc[:,-1::-1]
        """
        


  
    # Reshape EUCLID according to rain stations
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InforrHourlyStations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    
    nst = rrid.shape[0]
    
    #tfloat = int(year) * 10000 + int(month)*100 + np.arange(48,(ndays+1)*48)/48 + (15/(60.*24))
    tfloat = int(year) * 10000 + int(month)*100 + np.arange(24,(ndays+1)*24)/(24) + (30/(60.*24))

    
    lightbrut = np.zeros((nst,nttarg,nrad))

    RRLON = np.zeros((nst),dtype='object')
    RRLAT = np.zeros((nst),dtype='object')
    RRTS = np.zeros((nst),dtype='object')
    RRTE = np.zeros((nst),dtype='object')
    badstations = []
    for ist in range(0,nst):
        #ist = 0
        #print(ist)
        
        idloc=rrid[ist]

        try:
            with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rrhourly_" + idloc + ".pickle",'rb') as f:
                rrlon,rrlat,_,_,rrts,rrte,_,_,_ = pickle.load(f)
                
            RRLON[ist] = rrlon
            RRLAT[ist] = rrlat
            RRTS[ist] = rrts
            RRTE[ist] = rrte
            
            rrts = np.array([rrts]).astype(float)  
            rrte = np.array([rrte]).astype(float)
            
            rrlon = np.array([rrlon]).astype(float)  
            rrlat = np.array([rrlat]).astype(float)
            
            nrrts = rrts.shape[0]
            
            
            #lightll = np.zeros((ndays*48,nrad))
            lightll = np.zeros((ndays*24,nrad))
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
            lightbrut[ist,:,:] = np.nan * np.zeros((nttarg,nrad))

    
    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/LightHourly_" + yeamon + ".pickle",'wb') as f:
        pickle.dump([lightbrut],f)
if 1:             
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InforrHourlyStations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    nst = rrid.shape[0]

    ist = int(sys.argv[1])
    #ist = 0
    for year in range(2005,2021):
        print(year)
        yearstr = str(year)
        for month in range(1,13):
            if (month<10):
                monstr = "0" + str(month)
            else:
                monstr = str(month)
            
            
            yeamon = yearstr + monstr
                 
            with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/LightHourly_" + yeamon + ".pickle",'rb') as f:
                lightl, = pickle.load(f)
            
            if (year==2005 and month==1):
                light = lightl[ist,:,:]
            else:
                light = np.concatenate((light,lightl[ist,:,:]),axis=0)

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/LightHourly_Sta" + str(ist) + ".pickle",'wb') as f:
        pickle.dump([light],f) 



if 0:
    iststr = sys.argv[1]
    ist = int(iststr)
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/LightHourly_Sta" + iststr + ".pickle",'rb') as f:
        lightsta, = pickle.load(f)

    nt = len(lightsta[:,0])
    dt = 180 # min
    lightsta_temp = np.zeros((nt,nrad))
    for irad in range(0,nrad):
        for it in range(0,nt):
            istart = max(it-int(dt/60.),0)
            iend = min(it+int(dt/60.)+1,nt)

            lightsta_temp[it,irad] = np.sum(lightsta[istart:iend,irad])    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/LightHourly_Sta" + iststr + "_strat.pickle",'wb') as f:
        pickle.dump([lightsta_temp],f)    

if 0:
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Light_201007.pickle",'rb') as f:
        light30, = pickle.load(f)
        
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/Light_201007.pickle",'rb') as f:
        light10, = pickle.load(f)
      
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/Light_Sta0.pickle",'rb') as f:
        lightsta, = pickle.load(f)  
      
    itstart = int((datetime(2010,7,1) - datetime(2005,1,1)).total_seconds()/(60.*10.))  
    ist = 0    
    ll30 = light10[:,0:-2,0] + light10[:,1:-1,0] + light10[:,2::,0]
    ll30 = ll30[0::3]
    print(np.nansum(ll30))
    print(np.nansum(light30[:,:,0]))

    plt.plot(ll30,'b')
    plt.plot(light30[0,:,2],'r')
    plt.axis([460,490,0,15])
