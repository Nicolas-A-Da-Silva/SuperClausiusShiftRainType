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
from matplotlib.ticker import ScalarFormatter
from scipy.stats import bootstrap
from scipy.stats import gamma
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
from scipy.integrate import odeint
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

def p99(data):
    return np.percentile(data,99)
def p999(data):
    return np.percentile(data,99.9)
def set_size(width, fraction=1, subplots=(1, 1)):
    """Set figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    width: float or string
            Document width in points, or string of predined document type
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy
    subplots: array-like, optional
            The number of rows and columns of subplots.
    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    if width == 'thesis':
        width_pt = 426.79135
    elif width == 'beamer':
        width_pt = 307.28987
    else:
        width_pt = width

    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches
    #inches_per_pt = 1 / 72.27
    inches_per_pt = 1 # (already in inches)


    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)

def getpercfromcdf(bcdf,cdf,perctarg):
    perctarg = perctarg/100.
    imin = np.argmin(np.abs(perctarg - cdf))
    if (perctarg - cdf[imin]>0.):
        dp = (perctarg - cdf[imin])
        perc = (dp * bcdf[imin+1] +  ( bcdf[imin+1] -  bcdf[imin] -dp) * bcdf[imin]) / (bcdf[imin+1] -  bcdf[imin])
    else:
        dp = (perctarg - cdf[imin-1])
        perc = (dp * bcdf[imin] +  ( bcdf[imin] -  bcdf[imin-1] -dp) * bcdf[imin-1]) / (bcdf[imin] -  bcdf[imin-1])
    return perc
      
def calcperc(td,pr,light,tt,nevents,nbins,irad,perc,binpdf):
    nt = len(pr)
    nsamplesloc = int(nt/nbins)
    nst = len(nevents)
    nperc=len(perc)
    npdf = len(binpdf)-1
    
    tdbl = np.nan*np.zeros((nbins))
    ttbl = np.nan*np.zeros((nbins),dtype='object')
    istbl = np.nan*np.zeros((nbins),dtype='object')
    prbl = np.nan*np.zeros((nbins,nperc,3))
    tdbextl = np.nan*np.zeros((nbins,nperc))
    prbpdfloc = np.nan*np.zeros((nbins,npdf))
    prbcdfloc = np.nan*np.zeros((nbins,npdf+1))
    bpdfloc = np.nan*np.zeros((nbins,npdf))                       
    lightbl = np.nan*np.zeros((nbins,nperc,3))
    
    if (nsamplesloc>500.):
        indsort = np.argsort(td)
        tdll = td[indsort]
        prll = pr[indsort]
        if (irad >= 1):
            lightll = light[indsort]
        ttll = tt[indsort]
        diff = np.ones((len(indsort)))
        isst = np.zeros((len(indsort)))
        for ist in range(0,nst):
            cumulevents = np.sum(nevents[0:(ist+1)])
            diffloc = (cumulevents - indsort)
            ind = np.logical_and(diff<=0,diffloc>0)
            isst[ind] = ist
            diff = diffloc
        
        for ibin in range(0,nbins):
            indst = ibin*nsamplesloc
            inden = (ibin+1)*nsamplesloc
            tdbl[ibin] = np.mean(tdll[indst:inden])
            for iperc in range(0,nperc):
                prbl[ibin,iperc,1] = np.nanpercentile(prll[indst:inden]/10.,perc[iperc])
                percinf = max(perc[iperc] - (100 - perc[iperc]),0)
                percsup = min(100,2*perc[iperc])
                ind = np.logical_and(prll[indst:inden]/10.>=np.nanpercentile(prll[indst:inden]/10.,percinf),prll[indst:inden]/10.<=np.nanpercentile(prll[indst:inden]/10.,percsup))
                tdbextl[ibin,iperc] = np.median(tdll[indst:inden][ind])                      
                percup = 100.*(nsamplesloc*perc[iperc]/100. + 1.96*np.sqrt(nsamplesloc*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsamplesloc)
                if (percup<100.):
                    prbl[ibin,iperc,2] = np.nanpercentile(prll[indst:inden]/10.,percup)
                perclow = 100.*(nsamplesloc*perc[iperc]/100. - 1.96*np.sqrt(nsamplesloc*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsamplesloc)
                if (perclow>0):
                    prbl[ibin,iperc,0] = np.nanpercentile(prll[indst:inden]/10.,perclow)
                                    
                if (irad>=1):
                    lightbl[ibin,iperc,1] = np.nanpercentile(lightll[indst:inden],perc[iperc])                   
                    if (percup<100.):
                        lightbl[ibin,iperc,2] = np.nanpercentile(lightll[indst:inden],percup)
                        if (perclow>0):
                            lightbl[ibin,iperc,0] = np.nanpercentile(lightll[indst:inden],perclow)
                                

                            
        indloc = (prll[indst:inden]/10. >= prbl[ibin,-2,1])
        ttbl[ibin] = ttll[indst:inden][indloc]
        istbl[ibin] = isst[indst:inden][indloc]
        prbpdfloc[ibin,:], _ = np.histogram(60.*prll[indst:inden]/10.,bins=binpdf,density=True)                       
        yloc = 60.*prll[indst:inden]/10. 
        for iibin in range(0,npdf):
            ind = np.logical_and(yloc>=binpdf[iibin],yloc<=binpdf[iibin+1])
            bpdfloc[ibin,iibin] = np.median(yloc[ind])                   

        for iibin in range(0,npdf+1):
            prbcdfloc[ibin,iibin] = np.sum(prll[indst:inden]/10.<=binpdf[iibin])


    return nsamplesloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc


    
alpha = 0.065
Ra = 287.
g = 9.81
Cp = 1004.

created = True
#iststr = "186"


if not(created):  
    # Get id stations couples of t and pr
    iststr = sys.argv[1]
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InforrHourlyStations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/InfotdHourlyStations.pickle",'rb') as f:
        _,_,tid,_,_,_ = pickle.load(f)
    stid = []
    for ist in range(0,tid.shape[0]):
        if tid[ist] in rrid:
            stid.append(tid[ist])
    
    nst = len(stid)
    indstrr = np.isin(rrid,stid)

    # Load EUCLID

    #with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Light.pickle",'rb') as f:
    #   light, = pickle.load(f)

    #with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/Light.pickle",'rb') as f:
    #   light, = pickle.load(f)

    #light = light[indstrr,:,:][int(iststr),:,:]

    
    # Load CAPE
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/CAPEhourly.pickle",'rb') as f:
        cape, = pickle.load(f)

    cape = cape[indstrr,:]    
    
    # Create and initialise arrays
    altth = 1000
    ntypes = 4 # stratiform, isolated convective, mcs, undefined
    threshpr = 0.1
    nwet = 2
    
    
    for ist in range(int(iststr),int(iststr)+1):
        print(ist)
        idloc=stid[ist]
    
        # Load Radar
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/PrRadHourly_" + idloc + ".pickle",'rb') as f:
            prradl,prtypel,prradml = pickle.load(f) 

        # Load Lightning
        iststa = np.where(indstrr)[0][ist]
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/LightHourly_Sta" + str(iststa) + ".pickle",'rb') as f:
            lightl, = pickle.load(f) 

        nrad = lightl.shape[1] + 1 # 0 no lightning, then rad
    
        pr_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        prrad_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        prradm_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        td_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        tt_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        temp_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        #dur_all = np.zeros((ntypes,nrad,nwet),dtype='object')
        light_all = np.zeros((ntypes,nrad-1,nwet),dtype='object')
    
        for itype in range(0,ntypes):
            for irad in range(0,nrad):    
                for iwet in range(0,nwet):
                    pr_all[itype,irad,iwet] = []
                    prrad_all[itype,irad,iwet] = []
                    prradm_all[itype,irad,iwet] = []
                    td_all[itype,irad,iwet] = []
                    temp_all[itype,irad,iwet] = []
                    tt_all[itype,irad,iwet] = []
                    #dur_all[itype,irad,iwet] = []
                    if (irad>=1):
                        light_all[itype,irad-1,iwet] = []

        # RR
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rrhourly_" + idloc + ".pickle",'rb') as f:
            rrlon,rrlat,rrid,rralt,rrts,rrte,pr,qn,tt_rr = pickle.load(f)
        #ts = ((datetime(int(rrts[0:4]),int(rrts[4:6]),int(rrts[6:8]))-datetime(1900, 1, 1)).total_seconds())/(60)
        #tt_rr = np.arange(ts,ts+10*pr.shape[0],10)
        
        # select quality data    
        indqual =np.logical_and(np.isfinite(qn),qn>1)
        if (np.sum(indqual)>0):
            pr = pr[indqual]
            qn = qn[indqual]
            tt_rr = tt_rr[indqual]
        else:
            continue
        
        # select not nan data
        indfin = np.isfinite(pr)
        #indfin = np.logical_and(np.isfinite(pr),np.isfinite(dur)) # 502 -> 185 stations with duration finite -> Not anymore!
        if (np.sum(indfin)>0):
            pr = pr[indfin]
            qn = qn[indfin]
            tt_rr = tt_rr[indfin]
        else:
            continue
        # T
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/thourly_" + idloc + ".pickle",'rb') as f:
            tlon,tlat,tidloc,talt,tts,tte,qn,temp,td,tt_t = pickle.load(f)
                
        #ts = ((datetime(int(tts[0:4]),int(tts[4:6]),int(tts[6:8]))-datetime(1900, 1, 1)).total_seconds())/60
        #tt_t = np.arange(ts,ts+10*temp.shape[0],10)
        
        # select quality data
        indqual =np.logical_and(np.isfinite(qn),qn>1)
        if (np.sum(indqual)>0):
            temp = temp[indqual]
            qn = qn[indqual]
            td = td[indqual]
            tt_t = tt_t[indqual]
        else:
            continue
        
        # select not nan data
        indfin = np.logical_and(np.isfinite(temp),np.isfinite(td))
        if (np.sum(indfin)>0):
            temp = temp[indfin]
            qn = qn[indfin]
            td = td[indfin]
            tt_t = tt_t[indfin]
        else:
            continue
        
        
        # Select wet 10 minutes > threshpr
        
        indwet = (pr>threshpr)
        if (np.sum(indwet)>0):
            tt_rr_dry = tt_rr[np.logical_not(indwet)]
            tt_rr = tt_rr[indwet]
            pr = pr[indwet]
            #td = td[indwet]
            #temp = temp[indwet]
            #press = press[indwet]
            #dur = dur[indwet]
        else:
            continue
        
        # Select strictly pos durations, Not anymore!
        """
        inddur = (dur>0)
        if (np.sum(inddur)>0):
            tt_rr = tt_rr[inddur]
            pr = pr[inddur]
            #td = td[inddur]
            #temp = temp[inddur]
            #press = press[inddur]
            dur = dur[inddur]
        else:
            continue    
        """
        
        # Common times with Lightning 
        ts = (datetime(2005,1,1) - datetime(1900, 1, 1)).total_seconds()/60
        te = (datetime(2020,12,31,23,30) - datetime(1900, 1, 1)).total_seconds()/60

        indgpmera = np.logical_and(tt_rr >= ts + 10, tt_rr <= te + 30)
        indgpmerat = np.logical_and(tt_t >= ts + 10, tt_t <= te + 30)
        indgpmera_dry = np.logical_and(tt_rr_dry >= ts + 10, tt_rr_dry <= te + 30)
        
        if (np.sum(indgpmera)>0):
            tt_rr = tt_rr[indgpmera]
            pr = pr[indgpmera]
            #td = td[indgpmerat]
            #temp = temp[indgpmerat]
            #press = press[indgpmerat]
            #dur = dur[indgpmera]
            tt_rr_dry = tt_rr_dry[indgpmera_dry]
        else:
            continue
        
        
        
        # Find temperature cape before event
        
        capel = cape[ist,:]
        
        nt = tt_rr.shape[0]
        if (nt>0):
            newtt_t = np.zeros((nt))
            iswettemp = np.zeros((nt))
            newtemp = np.zeros((nt))
            newtd = np.zeros((nt))
            newcape = np.zeros((nt))
            for it in range(0,nt):
                tt_rrloc = tt_rr[it]
                ind_dry = np.logical_and(tt_rrloc - tt_rr_dry>=5, tt_rrloc - tt_rr_dry <= 180)  # search dry 10 minutes up to 3 hours before event
                tt_rrera = (tt_rrloc -  (((datetime(2005,1,1)-datetime(1900,1,1))).total_seconds())/60)/60
                indera = np.array([int(tt_rrera)]*3) - np.array([0,1,2])
                if np.any(indera<0):
                    newcape[it] = np.nan
                    newtemp[it] = np.nan
                    newtd[it] = np.nan
                
                else:               
                    #ts = ((datetime(int(tts[0:4]),int(tts[4:6]),int(tts[6:8]))-datetime(1900, 1, 1)).total_seconds())/60
                    #tt_t = np.arange(ts,ts+10*temp.shape[0],10)
                    
                    newcape[it] = np.amax(capel[indera])

                    if (np.sum(ind_dry)>0):
                        temploc = []
                        tdloc = []
                        for ttdry in tt_rr_dry[ind_dry]:
                            if np.any(np.abs(tt_t-ttdry)<10):
                                indt = np.abs(tt_t-ttdry)<10
                                temploc.append(np.amax(temp[indt])) 
                                tdloc.append(np.amax(td[indt])) 
                                
                        if (len(temploc)>0):
                            newtemp[it] = np.amax(temploc)
                            newtd[it] = np.amax(tdloc)
                        else:
                            newtemp[it] = np.nan
                            newtd[it] = np.nan

                    else:
                        iswettemp[it] = 1
                        ind_t = np.logical_and(tt_rrloc - tt_t>=5, tt_rrloc - tt_t <= 180)
                        if (np.sum(ind_t)>0):
                            newtemp[it] = np.amax(temp[ind_t])
                            newtd[it] = np.amax(td[ind_t])
                        else:
                            newtemp[it] = np.nan
                            newtd[it] = np.nan
            
        temp = newtemp
        td = newtd

        # remove nan
        indfin = np.isfinite(temp)
        if (np.sum(indfin)>0):
            temp = temp[indfin]
            td = td[indfin]
            pr = pr[indfin]
            #dur = dur[indfin]
            tt = tt_rr[indfin]
            iswettemp = iswettemp[indfin]
            newcape = newcape[indfin]
        else:
            continue
        
        # Correct temperature according to a dry adiabitic lapse rate
        nper = len(tts)
        ntt = tt.shape[0]
        for it in range(0,ntt):
            dateloc = datetime(1900,1,1) + timedelta(minutes=tt[it])
            datefloat = dateloc.year * 10000 + dateloc.month*100 + dateloc.day + (dateloc.hour)/24. + (dateloc.minute)/(60.*24) + (15./(60.*24))
            for irrts in range(0,nper):
                if (datefloat>=int(tts[irrts]) and datefloat<int(tte[irrts])+1):
                    temp[it] = temp[it] + (g/Cp)*talt[irrts] ####### ATTENTION
                    td[it] = td[it] + g*talt[irrts]/(alpha*Ra*(temp[it]+273.15))
        
        
        
        # altitude, time

        indtype = np.zeros((ntypes),dtype='object')
        for itype in range(0,ntypes):
            indtype[itype] = []   

        indwet = np.zeros((nwet),dtype='object')
        for iwet in range(0,nwet):
            indwet[iwet] = []             

        indrad = np.zeros((nrad),dtype='object')
        for irad in range(0,nrad):
            indrad[irad] = []  

        #lightl = light[ist,:,:]
        tini = ((datetime(2007,1,1) - datetime(1900,1,1)).total_seconds()/60.)
        tradl = np.arange(tini,tini+60*len(prradl),60)

        tini = ((datetime(2005,1,1) - datetime(1900,1,1)).total_seconds()/60.)
        tlightl = np.arange(tini,tini+60*len(lightl),60)

        prtypel[np.isnan(prtypel)] = 3

        indmin = []
        indminlight = []
        for it in range(0,tt.shape[0]):
            dateloc = datetime(1900,1,1) + timedelta(minutes=tt[it])      

            indminl = np.argmin(np.abs(tt[it] - 30 - (np.array(tradl) + 30)))
            indmin.append(indminl)
            mint = np.abs(tt[it] - 30 - (tradl[indminl] + 30))
            capell = newcape[it]
            if ((mint < 6 and not(prtypel[indminl]==0 and capell>100.))):
                indtype[int(prtypel[indminl])].append(it)
            else:
                indtype[3].append(it)

            if (iswettemp[it]==1):
                indwet[1].append(it)
            else:
                indwet[0].append(it)
                
            indminll = np.argmin(np.abs(tt[it] - 30 - (np.array(tlightl) + 30)))
            indminlight.append(indminll)
            if (lightl[indminll,-1] == 0):
                indrad[0].append(it)
            else:
                for irad in range(0,nrad-1):
                    if (lightl[indminll,irad] > 0):
                        indrad[irad+1].append(it)

        lightl = np.array(lightl[indminlight,:])
        prtypel = np.array(prtypel)[indmin]
        prradl = np.array(prradl)[indmin]
        prradml = np.array(prradml)[indmin]


        for iwet in range(0,nwet):
            for itype in range(0,ntypes):
                for irad in range(0,nrad):
                    indloc = np.asarray(list(set(list(set(indtype[itype]).intersection(indwet[iwet]))).intersection(indrad[irad]))).astype(int)
                    pr_all[itype,irad,iwet] = pr_all[itype,irad,iwet] + list(pr[indloc])
                    prrad_all[itype,irad,iwet] = prrad_all[itype,irad,iwet] + list(prradl[indloc])
                    prradm_all[itype,irad,iwet] = prradm_all[itype,irad,iwet] + list(prradml[indloc])
                    td_all[itype,irad,iwet] = td_all[itype,irad,iwet] + list(td[indloc])
                    temp_all[itype,irad,iwet] = temp_all[itype,irad,iwet] + list(temp[indloc])
                    #dur_all[itype,irad,iwet] = dur_all[itype,irad,iwet] + list(dur[indloc])
                    tt_all[itype,irad,iwet] = tt_all[itype,irad,iwet] + list(tt[indloc])
                    if (irad>=1):
                        light_all[itype,irad-1,iwet] = light_all[itype,irad-1,iwet] + list(lightl[indloc,irad-1])

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightRadarv7_hourly_" + iststr + ".pickle",'wb') as f:
        pickle.dump([pr_all,prrad_all,prradm_all,td_all,temp_all,tt_all,light_all],f)
        
        
#### TEST TMP ####
#    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightv7_0.pickle",'rb') as f:
#        pr_alll,_,_,_,_,_ = pickle.load(f)
#    
#    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_typev7_0.pickle",'rb') as f:
#        pr_alltype,td_alll,temp_alll,dur_alll,cape_alll,tt_alll,light_alll = pickle.load(f)
 
        
#concatenate
if 0:
       
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightRadarv7_hourly_6.pickle",'rb') as f:
        pr_alll,_,_,_,_,_,_ = pickle.load(f)
    
    ntypes = pr_alll.shape[0]
    nrad = pr_alll.shape[1]
    nwet = pr_alll.shape[2]
    
    pr_all = np.zeros((ntypes,nrad,nwet),dtype='object')
    prrad_all = np.zeros((ntypes,nrad,nwet),dtype='object')
    prradm_all = np.zeros((ntypes,nrad,nwet),dtype='object')
    td_all = np.zeros((ntypes,nrad,nwet),dtype='object')
    temp_all = np.zeros((ntypes,nrad,nwet),dtype='object')
    tt_all = np.zeros((ntypes,nrad,nwet),dtype='object')
    light_all = np.zeros((ntypes,nrad-1,nwet),dtype='object')

    for itype in range(0,ntypes):
        for irad in range(0,nrad):
            for iwet in range(0,nwet):
                pr_all[itype,irad,iwet] = []
                prrad_all[itype,irad,iwet] = []
                prradm_all[itype,irad,iwet] = []
                td_all[itype,irad,iwet] = []
                temp_all[itype,irad,iwet] = []
                tt_all[itype,irad,iwet] = []
                if (irad >= 1):
                    light_all[itype,irad-1,iwet] = []

    nst = 699 ########################
    nevents = np.zeros((nst,ntypes,nrad,nwet))
    
    nnn = 0
    for ist in range(0,nst):
        #print(ist)
        iststr = str(ist)
        try:
            with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightRadarv7_hourly_" + iststr + ".pickle",'rb') as f:
                pr_alll,prrad_alll,prradm_alll,td_alll,temp_alll,tt_alll,light_alll = pickle.load(f)        
            
            #print(len(pr_alll[0,1,0]) + len(pr_alll[1,1,0]) + len(pr_alll[2,1,0]) + len(pr_alll[3,1,0]))
            for itype in range(0,ntypes):
                for iwet in range(0,nwet):
                    for irad in range(0,nrad):
                        ind=np.array(temp_alll[itype,irad,iwet])>5
                        pr_all[itype,irad,iwet] = pr_all[itype,irad,iwet] + list(np.array(pr_alll[itype,irad,iwet])[ind])
                        prrad_all[itype,irad,iwet] = prrad_all[itype,irad,iwet] + list(np.array(prrad_alll[itype,irad,iwet])[ind])
                        td_all[itype,irad,iwet] = td_all[itype,irad,iwet] + list(np.array(td_alll[itype,irad,iwet])[ind])
                        temp_all[itype,irad,iwet] = temp_all[itype,irad,iwet] + list(np.array(temp_alll[itype,irad,iwet])[ind])
                        tt_all[itype,irad,iwet] = tt_all[itype,irad,iwet] + list(np.array(tt_alll[itype,irad,iwet])[ind])
                        prradm_all[itype,irad,iwet] = prradm_all[itype,irad,iwet] + list(np.array(prradm_alll[itype,irad,iwet])[ind])
                        nevents[ist,itype,irad,iwet] = len(tt_alll[itype,irad,iwet])
                        
                        if (irad >= 1):
                            light_all[itype,irad-1,iwet] = light_all[itype,irad-1,iwet] + list(np.array(light_alll[itype,irad-1,iwet])[ind])  
        except:
            pass
            print(ist)
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadarv7_hourly.pickle",'wb') as f:
        pickle.dump([pr_all,prrad_all,prradm_all,td_all,temp_all,tt_all,light_all,nevents],f)


if 1:
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadarv7_hourly.pickle",'rb') as f:
        pr_all,prrad_all,prradm_all,td_all,temp_all,tt_all,light_all,nevents = pickle.load(f)   

    
    ntypes = pr_all.shape[0]  
    nrad = pr_all.shape[1]
    nwet = pr_all.shape[2]
    
    nbins = 10
    perc = np.array([50,75,90,95,99,99.5,99.9])
    nperc = len(perc)
    

    prb_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    prb_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    prradb_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    prradb_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    prradmb_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    prradmb_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    lightb_td = np.zeros((ntypes,nrad-1,nwet),dtype='object')
    lightb_temp = np.zeros((ntypes,nrad-1,nwet),dtype='object')
    tdb = np.zeros((ntypes,nrad,nwet),dtype='object')
    tdb_ext = np.zeros((ntypes,nrad,nwet),dtype='object')
    tempb = np.zeros((ntypes,nrad,nwet),dtype='object')
    tempb_ext = np.zeros((ntypes,nrad,nwet),dtype='object')
    ttb_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    ttb_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    istb_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    istb_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    
    prbtype_td = np.zeros((ntypes,nwet),dtype='object')
    prbtype_temp = np.zeros((ntypes,nwet),dtype='object')
    prradbtype_td = np.zeros((ntypes,nwet),dtype='object')
    prradbtype_temp = np.zeros((ntypes,nwet),dtype='object')
    prradmbtype_td = np.zeros((ntypes,nwet),dtype='object')
    prradmbtype_temp = np.zeros((ntypes,nwet),dtype='object')
    lightbtype_td = np.zeros((ntypes,nwet),dtype='object')
    lightbtype_temp = np.zeros((ntypes,nwet),dtype='object')
    tdbtype = np.zeros((ntypes,nwet),dtype='object')
    tdbtype_ext = np.zeros((ntypes,nwet),dtype='object')
    tempbtype = np.zeros((ntypes,nwet),dtype='object')
    ttbtype_td = np.zeros((ntypes,nwet),dtype='object')
    ttbtype_temp = np.zeros((ntypes,nwet),dtype='object')
    istbtype_td = np.zeros((ntypes,nwet),dtype='object')
    istbtype_temp = np.zeros((ntypes,nwet),dtype='object')
    
    nsamples = np.zeros((ntypes,nrad,nwet))

    prbpdf_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    bpdf_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    prbcdf_td = np.zeros((ntypes,nrad,nwet),dtype='object')
    prbpdf_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    bpdf_temp = np.zeros((ntypes,nrad,nwet),dtype='object')
    prbcdf_temp = np.zeros((ntypes,nrad,nwet),dtype='object')

    prallb_td = np.zeros((nrad,nwet),dtype='object')
    prallb_temp = np.zeros((nrad,nwet),dtype='object')
    prradallb_td = np.zeros((nrad,nwet),dtype='object')
    prradallb_temp = np.zeros((nrad,nwet),dtype='object')
    prradmallb_td = np.zeros((nrad,nwet),dtype='object')
    prradmallb_temp = np.zeros((nrad,nwet),dtype='object')
    lightallb_td = np.zeros((nrad-1,nwet),dtype='object')
    lightallb_temp = np.zeros((nrad-1,nwet),dtype='object')   
    ttallb_td = np.zeros((nrad,nwet),dtype='object')
    ttallb_temp = np.zeros((nrad,nwet),dtype='object') 
    istallb_td = np.zeros((nrad,nwet),dtype='object')
    istallb_temp = np.zeros((nrad,nwet),dtype='object')  
    tdallb = np.zeros((nrad,nwet),dtype='object')
    tdallb_ext = np.zeros((nrad,nwet),dtype='object')
    tempallb = np.zeros((nrad,nwet),dtype='object') 
    nsamplesall = np.zeros((nrad,nwet))
    prallbpdf_td = np.zeros((nrad,nwet),dtype='object')
    prallbcdf_td = np.zeros((nrad,nwet),dtype='object')
    ballpdf_td = np.zeros((nrad,nwet),dtype='object')


    prbaaa_td = np.zeros((nwet),dtype='object')
    prbaaa_temp = np.zeros((nwet),dtype='object')
    prradbaaa_td = np.zeros((nwet),dtype='object')
    prradbaaa_temp = np.zeros((nwet),dtype='object')
    prradmbaaa_td = np.zeros((nwet),dtype='object')
    prradmbaaa_temp = np.zeros((nwet),dtype='object')
    lightbaaa_td = np.zeros((nwet),dtype='object')
    lightbaaa_temp = np.zeros((nwet),dtype='object')
    tdbaaa = np.zeros((nwet),dtype='object')
    tdbaaa_ext = np.zeros((nwet),dtype='object')
    tempbaaa = np.zeros((nwet),dtype='object')
    ttbaaa_td = np.zeros((nwet),dtype='object')
    ttbaaa_temp = np.zeros((nwet),dtype='object')
    istbaaa_td = np.zeros((nwet),dtype='object')
    istbaaa_temp = np.zeros((nwet),dtype='object')


    nst = nevents.shape[0]
    npdf = 80
    binpdf = 60.*np.concatenate((np.array([0]),np.logspace(-2, np.log(500/60)/np.log(10),npdf)))

    for iwet in range(0,nwet):
        for irad in range(0,nrad):
            print(irad)
            prlll = np.concatenate((pr_all[0,irad,iwet],pr_all[1,irad,iwet],pr_all[2,irad,iwet],pr_all[3,irad,iwet]))
            prradlll = np.concatenate((prrad_all[0,irad,iwet],prrad_all[1,irad,iwet],prrad_all[2,irad,iwet],prrad_all[3,irad,iwet]))
            prradmlll = np.concatenate((prradm_all[0,irad,iwet],prradm_all[1,irad,iwet],prradm_all[2,irad,iwet],prradm_all[3,irad,iwet]))
            neventslll = np.concatenate((nevents[:,0,irad,iwet],nevents[:,1,irad,iwet],nevents[:,2,irad,iwet],nevents[:,3,irad,iwet]))
            if (irad >= 1):
                lightlll = np.concatenate((light_all[0,irad-1,iwet],light_all[1,irad-1,iwet],light_all[2,irad-1,iwet],light_all[3,irad-1,iwet]))  
            else:
                lightlll = 0                
            tdlll = np.concatenate((td_all[0,irad,iwet],td_all[1,irad,iwet],td_all[2,irad,iwet],td_all[3,irad,iwet]))
            templll = np.concatenate((temp_all[0,irad,iwet],temp_all[1,irad,iwet],temp_all[2,irad,iwet],temp_all[3,irad,iwet]))
            ttlll = np.concatenate((tt_all[0,irad,iwet],tt_all[1,irad,iwet],tt_all[2,irad,iwet],tt_all[3,irad,iwet]))
            
            
            for itype in range(0,ntypes):            
                
                
                prloc = np.array(pr_all[itype,irad,iwet])
                prradloc = np.array(prrad_all[itype,irad,iwet])
                prradmloc = np.array(prradm_all[itype,irad,iwet])
                tdloc = np.array(td_all[itype,irad,iwet])
                temploc = np.array(temp_all[itype,irad,iwet])
                ttloc = np.array(tt_all[itype,irad,iwet])
                neventsloc = nevents[:,itype,irad,iwet]
                
                indfinite = np.logical_and(np.isfinite(prloc),np.isfinite(prradloc))
                indfinite = np.logical_and(indfinite,np.isfinite(prradmloc))
                indfinite = np.logical_and(indfinite,np.isfinite(tdloc))
                indfinite = np.logical_and(indfinite,np.isfinite(temploc))
                indfinite = np.logical_and(indfinite,np.isfinite(ttloc))

                prloc =  prloc[indfinite]
                prradloc =  prradloc[indfinite]
                prradmloc =  prradmloc[indfinite]
                tdloc =  tdloc[indfinite]
                temploc =  temploc[indfinite]
                ttloc =  ttloc[indfinite]

                if (irad>=1):
                    lightloc = np.array(light_all[itype,irad-1,iwet])[indfinite]                
                else:
                    lightloc=0
    
                nt = len(prloc)
                            
                if nt>0:
                    # td
                    nsamplesloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdloc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf)
                    _,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdloc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf)
                    _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdloc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf)

                    prb_td[itype,irad,iwet] = prbl
                    prradb_td[itype,irad,iwet] = prradbl
                    prradmb_td[itype,irad,iwet] = prradmbl
                    tdb[itype,irad,iwet] = tdbl
                    tdb_ext[itype,irad,iwet] = tdbextl
                    ttb_td[itype,irad,iwet] = ttbl
                    istb_td[itype,irad,iwet] = istbl
                    prbpdf_td[itype,irad,iwet] = prbpdfloc
                    prbcdf_td[itype,irad,iwet] = prbcdfloc
                    bpdf_td[itype,irad,iwet] = bpdfloc
                    nsamples[itype,irad,iwet] = nsamplesloc
                    if (irad>=1):
                        lightb_td[itype,irad-1,iwet] = lightbl
                    
                    # temp
                    _,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(temploc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf)
                    _,_,_,prradbl,_,_,_,_,_,_ = calcperc(temploc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf)
                    _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(temploc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf)

                    prb_temp[itype,irad,iwet] = prbl
                    prradb_temp[itype,irad,iwet] = prradbl
                    prradmb_temp[itype,irad,iwet] = prradmbl
                    tempb[itype,irad,iwet] = tempbl
                    tempb_ext[itype,irad,iwet] = tempbextl
                    ttb_temp[itype,irad,iwet] = ttbl
                    istb_temp[itype,irad,iwet] = istbl
                    prbpdf_temp[itype,irad,iwet] = prbpdfloc
                    prbcdf_temp[itype,irad,iwet] = prbcdfloc
                    bpdf_temp[itype,irad,iwet] = bpdfloc
                    if (irad>=1):
                        lightb_temp[itype,irad-1,iwet] = lightbl
                    
       

            nt = len(prlll)
            if nt>0:
                
                nsamplesloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdlll,prlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf)
                _,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdlll,prradlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf)
                _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdlll,prradmlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf)
            
                prallb_td[irad,iwet] = prbl
                prradallb_td[irad,iwet] = prradbl
                prradmallb_td[irad,iwet] = prradmbl
                tdallb[irad,iwet] = tdbl
                tdallb_ext[irad,iwet] = tdbextl
                ttallb_td[irad,iwet] = ttbl
                if (irad>=1):
                    lightallb_td[irad-1,iwet] = lightbl 
                prallbpdf_td[irad,iwet] = prbpdfloc
                prallbcdf_td[irad,iwet] = prbcdfloc
                ballpdf_td[irad,iwet] = bpdfloc
                
                nsamplesloc,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(templll,prlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf)
                _,_,_,prradbl,_,_,_,_,_,_ = calcperc(templll,prradlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf)
                _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(templll,prradmlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf)
            
                prallb_temp[irad,iwet] = prbl
                prradallb_temp[irad,iwet] = prradbl
                prradmallb_temp[irad,iwet] = prradmbl
                tempallb[irad,iwet] = tempbl
                #tempallb_ext[irad,iwet] = tempbextl
                ttallb_temp[irad,iwet] = ttbl
                if (irad>=1):
                    lightallb_temp[irad-1,iwet] = lightbl 
                #prallbpdf_temp[irad,iwet] = prbpdfloc
                #prallbcdf_temp[irad,iwet] = prbcdfloc
                #ballpdf_temp[irad,iwet] = bpdfloc
                
        ## type, rad independent
        for itype in range(0,ntypes):
            prlll = np.concatenate((pr_all[itype,0,iwet],pr_all[itype,-1,iwet]))
            prradlll = np.concatenate((prrad_all[itype,0,iwet],prrad_all[itype,-1,iwet]))
            prradmlll = np.concatenate((prradm_all[itype,0,iwet],prradm_all[itype,-1,iwet]))
            neventslll = np.concatenate((nevents[:,itype,0,iwet],nevents[:,1,-1,iwet]))
            lightlll = np.concatenate((np.zeros((len(pr_all[itype,0,iwet]))),light_all[itype,-1,iwet]))  
    
            tdlll = np.concatenate((td_all[itype,0,iwet],td_all[itype,-1,iwet]))
            templll = np.concatenate((temp_all[itype,0,iwet],temp_all[itype,-1,iwet]))
            ttlll = np.concatenate((tt_all[itype,0,iwet],tt_all[itype,-1,iwet]))
                
    
            nsamplesloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdlll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf) #irad = 1 in order to calculate lightning
            _,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdlll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
            _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdlll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
                
            
            prbtype_td[itype,iwet] = prbl
            prradbtype_td[itype,iwet] = prradbl
            prradmbtype_td[itype,iwet] = prradmbl
            tdbtype[itype,iwet] = tdbl
            tdbtype_ext[itype,iwet] = tdbextl
            ttbtype_td[itype,iwet] = ttbl
            istbtype_td[itype,iwet] = istbl
            lightbtype_td[itype,iwet] = lightbl
            
            nsamplesloc,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(templll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf) #irad = 1 in order to calculate lightning
            _,_,_,prradbl,_,_,_,_,_,_ = calcperc(templll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
            _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(templll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
                
    
            prbtype_temp[itype,iwet] = prbl
            prradbtype_temp[itype,iwet] = prradbl
            prradmbtype_temp[itype,iwet] = prradmbl
            tempbtype[itype,iwet] = tempbl
            ttbtype_temp[itype,iwet] = ttbl
            istbtype_temp[itype,iwet] = istbl
            lightbtype_temp[itype,iwet] = lightbl
    
        ## type and rad independent
        prlll = np.concatenate((pr_all[0,0,iwet],pr_all[0,-1,iwet],pr_all[1,0,iwet],pr_all[1,-1,iwet],pr_all[2,0,iwet],pr_all[2,-1,iwet],pr_all[3,0,iwet],pr_all[3,-1,iwet]))
        prradlll = np.concatenate((prrad_all[0,0,iwet],prrad_all[0,-1,iwet],prrad_all[1,0,iwet],prrad_all[1,-1,iwet],prrad_all[2,0,iwet],prrad_all[2,-1,iwet],prrad_all[3,0,iwet],prrad_all[3,-1,iwet]))
        prradmlll = np.concatenate((prradm_all[0,0,iwet],prradm_all[0,-1,iwet],prradm_all[1,0,iwet],prradm_all[1,-1,iwet],prradm_all[2,0,iwet],prradm_all[2,-1,iwet],prradm_all[3,0,iwet],prradm_all[3,-1,iwet]))
        neventslll = np.concatenate((nevents[:,0,0,iwet],nevents[:,0,-1,iwet],nevents[:,1,0,iwet],nevents[:,1,-1,iwet],nevents[:,2,0,iwet],nevents[:,2,-1,iwet],nevents[:,3,0,iwet],nevents[:,3,-1,iwet]))
        lightlll = np.concatenate((np.zeros((len(pr_all[0,0,iwet]))),light_all[0,-1,iwet],np.zeros((len(pr_all[1,0,iwet]))),light_all[1,-1,iwet],np.zeros((len(pr_all[2,0,iwet]))),light_all[2,-1,iwet],np.zeros((len(pr_all[3,0,iwet]))),light_all[3,-1,iwet])) 
    
        tdlll = np.concatenate((td_all[0,0,iwet],td_all[0,-1,iwet],td_all[1,0,iwet],td_all[1,-1,iwet],td_all[2,0,iwet],td_all[2,-1,iwet],td_all[3,0,iwet],td_all[3,-1,iwet])) 
        templll = np.concatenate((temp_all[0,0,iwet],temp_all[0,-1,iwet],temp_all[1,0,iwet],temp_all[1,-1,iwet],temp_all[2,0,iwet],temp_all[2,-1,iwet],temp_all[3,0,iwet],temp_all[3,-1,iwet])) 
        ttlll = np.concatenate((tt_all[0,0,iwet],tt_all[0,-1,iwet],tt_all[1,0,iwet],tt_all[1,-1,iwet],tt_all[2,0,iwet],tt_all[2,-1,iwet],tt_all[3,0,iwet],tt_all[3,-1,iwet])) 
    
        nsamplesloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdlll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf) #irad = 1 in order to calculate lightning
        _,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdlll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
        _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdlll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
        
        prbaaa_td[iwet] = prbl
        prradbaaa_td[iwet] = prradbl
        prradmbaaa_td[iwet] = prradmbl
        tdbaaa[iwet] = tdbl
        tdbaaa_ext[iwet] = tdbextl
        ttbaaa_td[iwet] = ttbl
        istbaaa_td[iwet] = istbl
        lightbaaa_td[iwet] = lightbl
            
        nsamplesloc,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(templll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf) #irad = 1 in order to calculate lightning
        _,_,_,prradbl,_,_,_,_,_,_ = calcperc(templll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
        _,_,_,prradmbl,_,_,_,_,_,_ = calcperc(templll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf)
    
        prbaaa_temp[iwet] = prbl
        prradbaaa_temp[iwet] = prradbl
        prradmbaaa_temp[iwet] = prradmbl
        tempbaaa[iwet] = tempbl
        ttbaaa_temp[iwet] = ttbl
        istbaaa_temp[iwet] = istbl
        lightbaaa_temp[iwet] = lightbl


    # Create histograms of occurrence
    dbhist = 0.5
    binhist = np.arange(-5,22,dbhist)
    nbinhist = binhist.shape[0]-1
    hist_all = np.zeros((ntypes,nrad,nbinhist))
    hist_rad = np.zeros((nrad,nbinhist))
    hist_type = np.zeros((ntypes,nbinhist))
    hist_aaa = np.zeros((nbinhist))
    
    iwet = 0
    nev_all = np.zeros((ntypes,nrad))
    for itype in range(0,ntypes):
        for irad in range(0,nrad):
            tdloc = np.array(td_all[itype,irad,iwet])
            nev_all[itype,irad] = nev_all[itype,irad] + tdloc.shape[0]     
            yy, _ = np.histogram(tdloc,bins=binhist)
            hist_all[itype,irad,:] = yy / dbhist
            
        tdloc = np.concatenate((td_all[itype,0,iwet],td_all[itype,-1,iwet]))
        yy, _ = np.histogram(tdloc,bins=binhist)
        hist_type[itype,:] = yy / dbhist
    
    
    for irad in range(0,nrad):
        tdloc = np.concatenate((td_all[0,irad,iwet],td_all[1,irad,iwet],td_all[2,irad,iwet],td_all[3,1,iwet]))
        yy, _ = np.histogram(tdloc,bins=binhist)
        hist_rad[irad,:] = (yy / dbhist)/len(tdloc)
    
    tdloc = np.concatenate((td_all[0,0,iwet],td_all[0,-1,iwet],td_all[1,0,iwet],td_all[1,-1,iwet],td_all[2,0,iwet],td_all[2,-1,iwet],td_all[3,0,iwet],td_all[3,-1,iwet])) 
    yy, _ = np.histogram(tdloc,bins=binhist)
    hist_aaa = yy / dbhist
    
    # normalization
    for itype in range(0,ntypes):
        for irad in range(0,nrad):
            hist_all[itype,irad,:] = hist_all[itype,irad,:]/(nev_all[itype,0] + nev_all[itype,-1])
        hist_type[itype,:] = hist_type[itype,:] /  (nev_all[itype,0] + nev_all[itype,-1])
    
    hist_aaa = hist_aaa /  (len(tdloc))
    
    
    
    
    
    # Create histograms of occurrence temperatures
    dbhist = 0.5
    binhist_temp = np.arange(-0,35,dbhist)
    nbinhist = binhist_temp.shape[0]-1
    hist_all_temp = np.zeros((ntypes,nrad,nbinhist))
    hist_rad_temp = np.zeros((nrad,nbinhist))
    hist_type_temp = np.zeros((ntypes,nbinhist))
    hist_aaa_temp = np.zeros((nbinhist))
    
    iwet = 0
    nev_all_temp = np.zeros((ntypes,nrad))
    for itype in range(0,ntypes):
        for irad in range(0,nrad):
            temploc = np.array(temp_all[itype,irad,iwet])
            nev_all_temp[itype,irad] = nev_all_temp[itype,irad] + temploc.shape[0]     
            yy, _ = np.histogram(temploc,bins=binhist_temp)
            hist_all_temp[itype,irad,:] = yy / dbhist
            
        temploc = np.concatenate((temp_all[itype,0,iwet],temp_all[itype,-1,iwet]))
        yy, _ = np.histogram(temploc,bins=binhist_temp)
        hist_type_temp[itype,:] = yy / dbhist
    
    
    for irad in range(0,nrad):
        temploc = np.concatenate((temp_all[0,irad,iwet],temp_all[1,irad,iwet],temp_all[2,irad,iwet],temp_all[3,1,iwet]))
        yy, _ = np.histogram(temploc,bins=binhist_temp)
        hist_rad_temp[irad,:] = (yy / dbhist)/len(temploc)
    
    temploc = np.concatenate((temp_all[0,0,iwet],temp_all[0,-1,iwet],temp_all[1,0,iwet],temp_all[1,-1,iwet],temp_all[2,0,iwet],temp_all[2,-1,iwet],temp_all[3,0,iwet],temp_all[3,-1,iwet])) 
    yy, _ = np.histogram(temploc,bins=binhist_temp)
    hist_aaa_temp = yy / dbhist
    
    # normalization
    for itype in range(0,ntypes):
        for irad in range(0,nrad):
            hist_all_temp[itype,irad,:] = hist_all_temp[itype,irad,:]/(nev_all_temp[itype,0] + nev_all_temp[itype,-1])
        hist_type_temp[itype,:] = hist_type_temp[itype,:] /  (nev_all_temp[itype,0] + nev_all_temp[itype,-1])
    
    hist_aaa_temp = hist_aaa_temp /  (len(temploc))
    
    del pr_all, td_all, temp_all, light_all, tt_all
        
        
        
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_hourly.pickle",'wb') as f:
        pickle.dump([prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp],f)


if 0:  
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7.pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prradbtype_temp,prradbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsamplesall,binhist,hist_type,hist_all,hist_aaa,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all = pickle.load(f)


    ############### LIGHTNING RADIUS DEPENDENCY ###############################

    distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km

    ### Td vs Pr 99th - convective depending on lightning radius  
    iwet = 0
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    xlims = [(0,10),(0,18),(10,25),(2,17)]
    ylims = [(5,30),(8,150),(20,200),(5,100)]
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],60*prallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],60*prallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],60*prallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],60*prallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],60*prallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],60*prallb_td[irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)

    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_Convrad.png',bbox_inches='tight',dpi=300)
    plt.show()



    ### Td vs Pr 99th - MCS depending on lightning radius 
    iwet = 0
    itype = 2
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_MCSconvvsstrat.png',bbox_inches='tight',dpi=300)
    plt.show()
    
        
    ### Td vs Pr 99th - Isolated convective depending on lightning radius 
    iwet = 0
    itype = 1
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],60*prb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],60*prb_td[itype,irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_MCSconvvsstrat.png',bbox_inches='tight',dpi=300)
    plt.show()
    
    
    
    ### Scaling as a function of radius + convective fraction
    
    iwet =0
    nbins = 10
    scaling= np.zeros((nrad-1,3))
    convfr = np.zeros((nrad-1))
    for irad in range(1,nrad):
        weights = np.zeros((nbins))
        for ibin in range(0,nbins):
            if (ibin > 0 and ibin < nbins -1):
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin+1] - tdallb[irad,iwet][ibin-1])
            elif (ibin == 0):
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin+1] - tdallb[irad,iwet][ibin])
            else:
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin] - tdallb[irad,iwet][ibin-1])

        abloc, resloc, _, _, _ = np.polyfit(tdallb[irad,iwet],np.log(60*prallb_td[irad,iwet][:,-2,1]),1,full=True,w=weights)
        scaling[irad-1,1] = abloc[0]
        sig=np.sqrt(resloc[0])/len(tdallb[irad,iwet])
        amin = ((abloc[0]*tdallb[irad,iwet][-1] +  abloc[1] - sig)  - (abloc[0]*tdallb[irad,iwet][0] +  abloc[1] + sig))/(tdallb[irad,iwet][-1] - tdallb[irad,iwet][:][0])
        amax = ((abloc[0]*tdallb[irad,iwet][-1] +  abloc[1] + sig)  - (abloc[0]*tdallb[irad,iwet][0] +  abloc[1] - sig))/(tdallb[irad,iwet][-1] - tdallb[irad,iwet][:][0])
        scaling[irad-1,0] = amin
        scaling[irad-1,2] = amax
        convfr[irad-1] = np.sum(nev_all[:,1])/np.sum(nev_all[:,irad])

    host = host_subplot(1,1,1,axes_class=AA.Axes)
    plt.subplots_adjust(right=0.95)
    par1 = host.twinx()
    xxx = distrad#["< 4 km","< 5 km","< 6 km", "< 7 km", "< 8 km", "< 10 km", "< 12 km", "< 15 km", "< 20 km", "CG < 30 km", "< 50 km","< 100 km"]
    #plt.plot(xxx,scaling[:,1],'.')
    host.errorbar(xxx,100*scaling[:,1],yerr=100*scaling[:,2] - 100*scaling[:,1],linestyle='None',marker='.',capsize=2)
    p2,=par1.plot(xxx,convfr,'b')
    new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
    par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
    par1.axis["right"].line.set_color(p2.get_color())
    par1.axis["right"].toggle(all=True)    
    par1.axis["right"].label.set_color(p2.get_color())
    host.set_xlabel('Distance from closest CG ($\mathrm{km}$)')
    host.set_ylabel('Scaling rate ($\mathrm{\%/K}$)')
    par1.set_ylabel('Convective fraction')
    host.set_xscale("log")
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_Scalingradius.png',bbox_inches='tight',dpi=300)

    
    
    
    ############### LIGHTNING RADIUS DEPENDENCY - Radar precips ###############################

    distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km

    ### Td vs Pr 99th - convective depending on lightning radius  
    iwet = 0
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    xlims = [(0,10),(0,18),(10,25),(2,17)]
    ylims = [(5,30),(8,150),(20,200),(5,100)]
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],10.*prradallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],10.*prradallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],10.*prradallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],10.*prradallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],10.*prradallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradallb_td[irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)

    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_Convrad.png',bbox_inches='tight',dpi=300)
    plt.show()

    
    ### Td vs Pr 99th - MCS depending on lightning radius 
    iwet = 0
    itype = 2
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_MCSconvvsstrat.png',bbox_inches='tight',dpi=300)
    plt.show()


    ### Td vs Pr 99th - Isolated Convection depending on lightning radius 
    iwet = 0
    itype = 1
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradb_td[itype,irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_MCSconvvsstrat.png',bbox_inches='tight',dpi=300)
    plt.show()


    ### Scaling as a function of radius + convective fraction
    
    iwet =0
    nbins = 10
    scaling= np.zeros((nrad-1,3))
    convfr = np.zeros((nrad-1))
    for irad in range(1,nrad):
        weights = np.zeros((nbins))
        for ibin in range(0,nbins):
            if (ibin > 0 and ibin < nbins -1):
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin+1] - tdallb[irad,iwet][ibin-1])
            elif (ibin == 0):
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin+1] - tdallb[irad,iwet][ibin])
            else:
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin] - tdallb[irad,iwet][ibin-1])

        abloc, resloc, _, _, _ = np.polyfit(tdallb[irad,iwet],np.log(10*prradallb_td[irad,iwet][:,-2,1]),1,full=True,w=weights)
        scaling[irad-1,1] = abloc[0]
        sig=np.sqrt(resloc[0])/len(tdallb[irad,iwet])
        amin = ((abloc[0]*tdallb[irad,iwet][-1] +  abloc[1] - sig)  - (abloc[0]*tdallb[irad,iwet][0] +  abloc[1] + sig))/(tdallb[irad,iwet][-1] - tdallb[irad,iwet][:][0])
        amax = ((abloc[0]*tdallb[irad,iwet][-1] +  abloc[1] + sig)  - (abloc[0]*tdallb[irad,iwet][0] +  abloc[1] - sig))/(tdallb[irad,iwet][-1] - tdallb[irad,iwet][:][0])
        scaling[irad-1,0] = amin
        scaling[irad-1,2] = amax
        convfr[irad-1] = np.sum(nev_all[:,1])/np.sum(nev_all[:,irad])

    host = host_subplot(1,1,1,axes_class=AA.Axes)
    plt.subplots_adjust(right=0.95)
    par1 = host.twinx()
    xxx = distrad#["< 4 km","< 5 km","< 6 km", "< 7 km", "< 8 km", "< 10 km", "< 12 km", "< 15 km", "< 20 km", "CG < 30 km", "< 50 km","< 100 km"]
    #plt.plot(xxx,scaling[:,1],'.')
    host.errorbar(xxx,100*scaling[:,1],yerr=100*scaling[:,2] - 100*scaling[:,1],linestyle='None',marker='.',capsize=2)
    p2,=par1.plot(xxx,convfr,'b')
    new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
    par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
    par1.axis["right"].line.set_color(p2.get_color())
    par1.axis["right"].toggle(all=True)    
    par1.axis["right"].label.set_color(p2.get_color())
    host.set_xlabel('Distance from closest CG ($\mathrm{km}$)')
    host.set_ylabel('Scaling rate ($\mathrm{\%/K}$)')
    par1.set_ylabel('Convective fraction')
    host.set_xscale("log")
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_Scalingradius.png',bbox_inches='tight',dpi=300)


    ############### LIGHTNING RADIUS DEPENDENCY - Radar inst. precips ###############################

    distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100]) # in km

    ### Td vs Pr 99th - convective depending on lightning radius  
    iwet = 0
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    xlims = [(0,10),(0,18),(10,25),(2,17)]
    ylims = [(5,30),(8,150),(20,200),(5,100)]
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdallb[irad,iwet][:],10.*prradmallb_td[irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)

    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_Convrad.png',bbox_inches='tight',dpi=300)
    plt.show()

    ### Td vs Pr 99th - MCS depending on lightning radius 
    iwet = 0
    itype = 2
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,120)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_MCSconvvsstrat.png',bbox_inches='tight',dpi=300)
    plt.show()

    ### Td vs Pr 99th - Isolated Convection depending on lightning radius 
    iwet = 0
    itype = 1
    nrad = tdb_ext[2,:,iwet].shape[0]
    binc = 0.5 * (binhist[0:-1] + binhist[1:])

    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    tempCC = np.array([-2,26])
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f = plt.figure(figsize=set_size(7.89))
    ax1=f.add_axes([0.1,0.1,0.9,0.9])
    irad=1
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.4],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.4],linewidth=0.5,label='_nolegend_')

    irad = 6
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0,0.7],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0,0.7],linewidth=0.5,label='_nolegend_')

    irad = 9
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0,1],linewidth=0.5,label='_nolegend_')

    irad = 11
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0.5,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0.5,1],linewidth=0.5,label='_nolegend_')

    irad = 12
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,1],color=[0,0.8,1],linewidth=2,marker='.')  
    ax1.fill_between(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,2],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.semilogy(tdb[itype,irad,iwet][:],10*prradmb_td[itype,irad,iwet][:,-2,0],color=[0,0.8,1],linewidth=0.5,label='_nolegend_')
    ax1.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")

    ax1.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.set_xlim(-1,22)

    ax1.set_xticklabels([])
    ax1.set_ylim(10,150)    
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.legend(["CG < 4 km", "CG < 10 km", "CG < 20 km", "CG < 50 km", "CG < 100 km"],loc=2)
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_MCSconvvsstrat.png',bbox_inches='tight',dpi=300)
    plt.show()
    
    
    iwet =0
    nbins = 10
    scaling= np.zeros((nrad-1,3))
    convfr = np.zeros((nrad-1))
    for irad in range(1,nrad):
        weights = np.zeros((nbins))
        for ibin in range(0,nbins):
            if (ibin > 0 and ibin < nbins -1):
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin+1] - tdallb[irad,iwet][ibin-1])
            elif (ibin == 0):
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin+1] - tdallb[irad,iwet][ibin])
            else:
                weights[ibin] = 0.5 * (tdallb[irad,iwet][ibin] - tdallb[irad,iwet][ibin-1])

        abloc, resloc, _, _, _ = np.polyfit(tdallb[irad,iwet],np.log(10*prradmallb_td[irad,iwet][:,-2,1]),1,full=True,w=weights)
        scaling[irad-1,1] = abloc[0]
        sig=np.sqrt(resloc[0])/len(tdallb[irad,iwet])
        amin = ((abloc[0]*tdallb[irad,iwet][-1] +  abloc[1] - sig)  - (abloc[0]*tdallb[irad,iwet][0] +  abloc[1] + sig))/(tdallb[irad,iwet][-1] - tdallb[irad,iwet][:][0])
        amax = ((abloc[0]*tdallb[irad,iwet][-1] +  abloc[1] + sig)  - (abloc[0]*tdallb[irad,iwet][0] +  abloc[1] - sig))/(tdallb[irad,iwet][-1] - tdallb[irad,iwet][:][0])
        scaling[irad-1,0] = amin
        scaling[irad-1,2] = amax
        convfr[irad-1] = np.sum(nev_all[:,1])/np.sum(nev_all[:,irad])

    host = host_subplot(1,1,1,axes_class=AA.Axes)
    plt.subplots_adjust(right=0.95)
    par1 = host.twinx()
    xxx = distrad#["< 4 km","< 5 km","< 6 km", "< 7 km", "< 8 km", "< 10 km", "< 12 km", "< 15 km", "< 20 km", "CG < 30 km", "< 50 km","< 100 km"]
    #plt.plot(xxx,scaling[:,1],'.')
    host.errorbar(xxx,100*scaling[:,1],yerr=100*scaling[:,2] - 100*scaling[:,1],linestyle='None',marker='.',capsize=2)
    p2,=par1.plot(xxx,convfr,'b')
    new_fixed_axis1 = par1.get_grid_helper().new_fixed_axis
    par1.axis["right"] = new_fixed_axis1(loc="right",axes=par1,offset=(0,0))
    par1.axis["right"].line.set_color(p2.get_color())
    par1.axis["right"].toggle(all=True)    
    par1.axis["right"].label.set_color(p2.get_color())
    host.set_xlabel('Distance from closest CG ($\mathrm{km}$)')
    host.set_ylabel('Scaling rate ($\mathrm{\%/K}$)')
    par1.set_ylabel('Convective fraction')
    host.set_xscale("log")
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_Scalingradius.png',bbox_inches='tight',dpi=300)

    
