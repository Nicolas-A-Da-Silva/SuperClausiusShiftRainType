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

ist = sys.argv[1] # index of the station as argument
ist = int(ist)

######################################################### RR 10 min ##########################################################################

if 1: # Set as 1 if you want to reformat the rain files
    try:
        with open("Inforr10Stations.pickle", 'rb') as f:
            rrlon, rrlat, rrid, rralt, rrts, rrte = pickle.load(f)

        rrlon = rrlon[ist]
        rrlat = rrlat[ist]
        rrid = rrid[ist]
        rralt = rralt[ist]
        rrts = rrts[ist]
        rrte = rrte[ist]

        filename = "/dataspace/mcs-extreme-precipitation-and-future-climate/inbox/GermanyStations/InfoInstru_rr10min.txt"
        f = open(filename,"r")
        lines = f.readlines()
        datePOtt = []
        for x in lines:
            if ((x.split(",")[0])==rrid):
                if ((x.split(",")[3][1])=="0"):
                    d1 = x.split(",")[1]
                    d2 = x.split(",")[2]
                    #print(int(d1[1:5]))
                    #print(int(d1[5:7]))
                    #print(int(d1[7:9]))
                    
                    ts=(datetime(int(d1[1:5]),int(d1[5:7]),int(d1[7:9])) - datetime(1900,1,1,0)).total_seconds()/60.
                    te=(datetime(int(d2[1:5]),int(d2[5:7]),int(d2[7:9])) - datetime(1900,1,1,0)).total_seconds()/60.             
                    
                    datePOtt.append(ts)
                    datePOtt.append(te)
                    
    
        pref = "produkt_zehn_min_rr_*_" + rrid + ".txt"
        filelist=glob.glob(pref)
        nfiles = len(filelist)        
         
        for ifile in range(0,nfiles):
            filename=filelist[ifile]
            f = open(filename,"r")
            lines = f.readlines()    
            prloc = []
            tloc = []
            durloc = []
            qnloc = [] # quality index 1: only formal control   2: controlled with individually defined criteria  3 : routine Qualimet -> recommended >= 2
            newtloc = [9]
            for x in lines:
                prloc.append(x.split(";")[4])
                durloc.append(x.split(";")[3])
                tloc.append(x.split(";")[1])
                qnloc.append(x.split(";")[2])
            prloc = np.asarray(prloc)
            prloc = prloc[1:].astype(float)
            prloc[prloc==-999] = np.nan
            durloc = np.asarray(durloc)
            durloc = durloc[1:].astype(float)
            durloc[durloc==-999] = np.nan
            qnloc = np.asarray(qnloc)
            qnloc = qnloc[1:].astype(float)
            qnloc[qnloc==-999] = np.nan
            tloc = np.asarray(tloc)
            tloc = tloc[1:]
            
            ntloc = tloc.shape[0]
            ttloc = [] 
            for it in range(0,ntloc):
                tll = tloc[it]
                dateloc = datetime(int(tll[0:4]),int(tll[4:6]),int(tll[6:8]),int(tll[8:10]),int(tll[10:12]))   
                tlll = (dateloc - datetime(1900,1,1,0)).total_seconds()/60.
                #itloc = int((dateloc-datest).total_seconds()/(60*10))
                if (dateloc.year<2000): #from MEZ to UTC
                    tlll = tlll - 60
                if (len(datePOtt)>0):
                    nloc = int(len(datePOtt)/2)
                    for iloc in range(nloc):
                        if (tlll>=datePOtt[iloc*2] and tlll<= datePOtt[iloc*2+1]):
                            tlll = tlll - 5
                            break
                ttloc.append(tlll)  
            if (ifile==0):
                tt = ttloc
                pr = prloc
                qn = qnloc
                dur = durloc
            else:
                tt = tt + ttloc
                pr = np.concatenate((pr,prloc))
                qn = np.concatenate((qn,qnloc))
                dur = np.concatenate((dur,durloc))
        
        tt, ind = np.unique(tt,return_index=True)
        pr = pr[ind]
        qn = qn[ind]
        dur = dur[ind]
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rr10min_" + rrid + ".pickle",'wb') as f:
            pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte,pr,qn,dur,tt],f)
    except:
        print(ist,"rr")

################################################### T 10 min ########################################################################

if 0: # Set as 1 if you want to reformat the temperature files
    try:    
        with open("Infot10Stations.pickle",'rb') as f:
            rrlon,rrlat,rrid,rralt,rrts,rrte = pickle.load(f)
        
        rrlon = rrlon[ist]
        rrlat = rrlat[ist]
        rrid = rrid[ist]
        rralt = rralt[ist]
        rrts = rrts[ist]
        rrte = rrte[ist]
        
        pref = "/dataspace/mcs-extreme-precipitation-and-future-climate/inbox/GermanyStations/temp_10min/produkt_zehn_min_tu_*_" + rrid + ".txt" 
        filelist=glob.glob(pref)
        nfiles = len(filelist)
        
        #for ifile in range(0,nfiles):
        #    filename=filelist[ifile]
        #    f = open(filename,"r")
        #    lines = f.readlines()
        #    minind = int(lines[1].split(";")[1][0:8])
        #    if (minind ==  1 and int(lines[1].split(";")[1][0:8])>0):          
        #        rrts = lines[1].split(";")[1][0:8]
        #    maxind = np.argmax([int(rrte),int(lines[-1].split(";")[1][0:8])])
        #    if (maxind ==  1 and int(lines[-1].split(";")[1][0:8])>0):          
        #        rrte = lines[-1].split(";")[1][0:8]    
        
        
        #datest = datetime(int(rrts[0:4]),int(rrts[4:6]),int(rrts[6:8]))
        #dateen = datetime(int(rrte[0:4]),int(rrte[4:6]),int(rrte[6:8]),23,50) # included
        #nt = int((((dateen - datest).total_seconds())/(60*10))+1)
        #temp = np.zeros((nt))
        #temp[:] = np.nan
        #td = np.zeros((nt))
        #td[:] = np.nan
        #press = np.zeros((nt))
        #press[:] = np.nan   
        #qn = np.zeros((nt))
        #qn[:] = np.nan
        
        
        for ifile in range(0,nfiles):
            filename=filelist[ifile]
            f = open(filename,"r")
            lines = f.readlines()
            temploc = []
            tloc = []
            tdloc = []
            pressloc = []
            qnloc = [] # quality index 1: only formal control   2: controlled with individually defined criteria  3 : routine Qualimet -> recommended >= 2
            
            for x in lines:
                temploc.append(x.split(";")[4]) # deg
                pressloc.append(x.split(";")[3]) # hPa
                tdloc.append(x.split(";")[7]) # deg
                tloc.append(x.split(";")[1])
                qnloc.append(x.split(";")[2])
                
            pressloc = np.asarray(pressloc)
            pressloc = pressloc[1:].astype(float)
            pressloc[pressloc==-999] = np.nan
            temploc = np.asarray(temploc)
            temploc = temploc[1:].astype(float)
            temploc[temploc==-999] = np.nan
            tdloc = np.asarray(tdloc)
            tdloc = tdloc[1:].astype(float)
            tdloc[tdloc==-999] = np.nan
            qnloc = np.asarray(qnloc)
            qnloc = qnloc[1:].astype(float)
            qnloc[qnloc==-999] = np.nan
            tloc = np.asarray(tloc)
            tloc = tloc[1:]
            
            ttloc=[]
            ntloc = tloc.shape[0]
            for it in range(0,ntloc):
                tll = tloc[it]
                dateloc = datetime(int(tll[0:4]),int(tll[4:6]),int(tll[6:8]),int(tll[8:10]),int(tll[10:12]))   
                tlll = (dateloc - datetime(1900,1,1,0)).total_seconds()/60.
                #itloc = int((dateloc-datest).total_seconds()/(60*10))
                if (dateloc.year<2000): #from MEZ to UTC
                    #itloc = max(itloc - 6,0)
                    tlll = tlll - 60
    
                ttloc.append(tlll) 
            if (ifile==0):
                tt = ttloc
                press = pressloc
                td = tdloc
                temp = temploc
                qn = qnloc
            else:
                tt = tt + ttloc
                press = np.concatenate((press,pressloc))
                qn = np.concatenate((qn,qnloc))
                td = np.concatenate((td,tdloc))
                temp = np.concatenate((temp,temploc))
        
        tt, ind = np.unique(tt,return_index=True)
        press = press[ind]
        qn = qn[ind]
        td = td[ind]
        temp = temp[ind]
        with open("t10min_" + rrid + ".pickle",'wb') as f:
            pickle.dump([rrlon,rrlat,rrid,rralt,rrts,rrte,press,qn,temp,td,tt],f)
    except:
        print(ist,"tt")
