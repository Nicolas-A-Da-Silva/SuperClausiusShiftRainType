#!/usr/bin/env python
### This script defines precipitation events and collect relevant data for each event in order to build the Intensity-Duration-Frequency (IDF) statistics. It then plots Fig. 4.
### Input files: Inforr10Stations.pickle, rr10min_IDSTATION.pickle, Light_StaIDSTATION.pickle, t10min_IDSTATION.pickle
### Output files: IDFdata_PRTHRESHOLD_INDEXSTATION.pickle, Fig4.pdf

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

###################################### FUNCTIONS #######################################################
def DefineEvents(pr,qn,tt_rr,light,dur,dryintervmin=10,thrr=0.1):
    prm = []
    prM = []
    itsev= []
    qnev = []
    durev = []
    durevreal = []
    fracconv = []
    
    if (pr[0]>thrr):
        dryinterv = 0
        prloc = [pr[0]]
        durevrealloc = [dur[0]]
        itsloc = 0
        qnloc = [qn[0]]
        lightloc = [light[0]]
    else:
        dryinterv = dryintervmin + 10
        prloc = []
        durevrealloc = []
        itsloc = 0
        qnloc = []
        lightloc = []
        
    ntsta = len(pr)
    for it in range(1,ntsta):
        if (pr[it]>thrr):
            if (dryinterv>=dryintervmin):
                itsloc = it
            if not(len(prloc)==0 and dryinterv<dryintervmin):
                prloc.append(pr[it])
                durevrealloc.append(dur[it])
                qnloc.append(qn[it])
                lightloc.append(light[it])
            dryinterv = 0
        elif (np.isfinite(pr[it]) and (tt_rr[it] - tt_rr[it-1] == 10)):
            dryinterv += 10
            if (len(prloc)>0):
                prloc.append(pr[it])
                durevrealloc.append(dur[it])
                qnloc.append(qn[it])
                lightloc.append(light[it])
        else:
            prloc = []
            durevrealloc = []
            qnloc = []
            lightloc = []
            dryinterv = 0
        
        if (dryinterv>=dryintervmin and len(prloc)>dryinterv/10):
            ite = len(prloc) - int(dryinterv/10)
            prM.append(np.amax(prloc[0:ite]))
            prm.append(np.mean(prloc[0:ite]))
            itsev.append(itsloc)
            qnev.append(np.amin(qnloc))
            durev.append(len(prloc[0:ite])*10.) #min
            durevreal.append(np.sum(durevrealloc[0:ite])) #min
            fracconv.append(np.sum(np.array(lightloc[0:ite])>0)/len(lightloc[0:ite]))
            
            
            prloc = []
            durevrealloc = []
            qnloc = []
            lightloc = []
            
            
    prm = np.array(prm)
    prM = np.array(prM)
    itsev = np.array(itsev)
    qnev = np.array(qnev)
    fracconv = np.array(fracconv)
    durev = np.array(durev)
    durevreal = np.array(durevreal)
    return prm, prM, itsev, qnev, durev, durevreal, fracconv

def GetTdEvent(Td,tt_td,tsev):
    ntev = tsev.shape[0]
    if (ntev>0):
        newtd = np.nan * np.zeros((ntev))
        indt = np.nan * np.zeros((ntev))
        for it in range(0,ntev):
            tsevloc = tsev[it]
            ind_dry = np.logical_and(tsevloc - tt_td>=5, tsevloc - tt_td <= 180)  # search dry 10 minutes up to 3 hours before event
            if (np.sum(ind_dry)>0):
                newtd[it] = np.amax(Td[ind_dry])
                indt[it] = np.argmax(Td[ind_dry])
    indt = indt.astype(int)
    return newtd, indt

def calcidf(pr,dur,durb,convfrac,numyear,returnper):
    nbins = durb.shape[0]
    prb = np.nan * np.zeros((nbins,3))
    num = np.nan * np.zeros((nbins))
    durmean = np.nan * np.zeros((nbins))
    cfb = np.nan * np.zeros((nbins))
    percb = np.nan * np.zeros((nbins))


    for ibin in range(0,nbins):
        if (durb[ibin] == 10):
            indbin = (dur == durb[ibin])
            prloc = pr[indbin]*dur[indbin]/(2.88)
        else:
            indbin = np.logical_and(dur <= durb[ibin],dur>durb[ibin-1])
            prloc = pr[indbin]*dur[indbin]/(dur[indbin]-10)
        percloc = 100. * (1 - numyear/(returnper*len(prloc)))
        #percloc = 95
        percb[ibin] = percloc
        if (len(prloc) > 5*(100./(100 - percloc))):
            percloc = max(0,percloc)
            num[ibin] = len(prloc)
            prb[ibin,1] = np.percentile(prloc,percloc)
            percup = 100.*(num[ibin]*percloc/100. + 1.96*np.sqrt(num[ibin]*percloc*(1-percloc/100.)/100.))/(num[ibin])
            if (percup<100.):
                prb[ibin,2] = np.nanpercentile(prloc,percup)
            perclow = 100.*(num[ibin]*percloc/100. - 1.96*np.sqrt(num[ibin]*percloc*(1-percloc/100.)/100.))/(num[ibin])
            if (perclow>0):
                prb[ibin,0] = np.nanpercentile(prloc,perclow)

            if (durb[ibin] == 10):
                durmean[ibin] = 2.88
            else:
                durmean[ibin] = np.mean(dur[indbin]-10)
            cfb[ibin] = np.nanmean(convfrac[indbin][prloc>=prb[ibin,1]])
    return prb, durmean, cfb, num, percb
  
def calcratioCC(tdcold,tdwarm,durcold,durwarm):
    nbins = durb.shape[0]
    ratioCC = np.nan * np.zeros((nbins))
    ratiotwoCC = np.nan * np.zeros((nbins))


    for ibin in range(0,nbins):
        if (ibin == 0):
            indbinwarm = (durwarm == durb[ibin])
            indbincold = (durcold == durb[ibin])
        else:
            indbinwarm = np.logical_and(durwarm <= durb[ibin],durwarm>durb[ibin-1])
            indbincold = np.logical_and(durcold <= durb[ibin],durcold>durb[ibin-1])

        tdcoldloc = np.mean(tdcold[indbincold])
        tdwarmloc = np.mean(tdwarm[indbinwarm])
        
        bet = 17.625
        gam = 243.05
        ratioCC[ibin]  = np.exp(bet*tdwarmloc/(gam+tdwarmloc)) * np.exp(-bet*tdcoldloc/(gam+tdcoldloc))
        ratiotwoCC[ibin]  = np.exp(2*bet*tdwarmloc/(gam+tdwarmloc)) * np.exp(-2*bet*tdcoldloc/(gam+tdcoldloc))


            
    return ratioCC, ratiotwoCC

###################################### END FUNCTIONS #######################################################



if 1: # Create precipitation events for a specific station and collect precipitation, dew point temperature, convective fraction, and duration of the events.
    thrr = 0.1 # mm
    thprstr = "0p1"
    g = 9.81
    Cp = 1004.
    alpha = 0.065
    Ra = 287.
    iststr = sys.argv[1]
    ist = int(iststr) 
    
    # open datasets
    with open("Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)   
    with open("rr10min_" + rrid[ist] + ".pickle",'rb') as f:
        _,_,_,_,_,_,pr,qnr,durrr,tt_rr = pickle.load(f)
    with open("Light_Sta" + iststr + ".pickle",'rb') as f:
        lightsta, = pickle.load(f)

    lightsta5 = lightsta[:,1]  # 5km
    del lightsta
    
    # same time steps
    tslight = ((datetime(2005,1,1)-datetime(1900,1,1)).total_seconds())/60.
    telight = ((datetime(2021,1,1)-datetime(1900,1,1)).total_seconds())/60.

    ntsta = len(pr)
    newlight = np.zeros((ntsta))
    newlight[np.logical_and(tt_rr<=tslight,tt_rr>telight)] = -1
    indlight = ((tt_rr[np.logical_and(tt_rr>tslight,tt_rr<=telight)]- tslight - 10 ) /10.).astype(int)
    newlight[np.logical_and(tt_rr>tslight,tt_rr<=telight)] = lightsta5[indlight]
    
    # Define events
    prm, prM, itsev, qnev, durev, durevreal, fracconv = DefineEvents(pr,qnr,tt_rr,newlight,durrr,dryintervmin=10,thrr=thrr)
    
    
    # Get Td for each event
    with open("t10min_" + rrid[ist] + ".pickle",'rb') as f:
        tlon,tlat,tidloc,talt,tts,tte,press,qn,temp,td,tt_t = pickle.load(f)
  
    numyear = len(np.intersect1d(tt_t[np.isfinite(td)],tt_rr[np.logical_and(np.isfinite(pr),qnr>1)]))/(6.*24*365.25)
    td, indt = GetTdEvent(td,tt_t,tt_rr[itsev])
    
    # Correct temperature according to a dry adiabatic lapse rate
    nper = len(tts)
    ntt = tt_t[indt].shape[0]
    for it in range(0,ntt):
        dateloc = datetime(1900,1,1) + timedelta(minutes=tt_t[indt][it])
        datefloat = dateloc.year * 10000 + dateloc.month*100 + dateloc.day + (dateloc.hour)/24. + (dateloc.minute)/(60.*24) + (15./(60.*24))
        for irrts in range(0,nper):
            if (datefloat>=int(tts[irrts]) and datefloat<int(tte[irrts])+1):
                temploc = temp[it] + (g/Cp)*talt[irrts]
                td[it] = td[it] + g*talt[irrts]/(alpha*Ra*(temploc+273.15))

    ## Select not nan data and with qn > 1
    indacc = np.logical_and(np.logical_and(np.isfinite(td),np.isfinite(prm)),qnev>1)
    
    td = td[indacc]
    prm = prm[indacc]
    prM = prM[indacc]
    durev = durev[indacc]
    durevreal = durevreal[indacc]
    itsev = itsev[indacc]
    fracconv = fracconv[indacc]
    
    with open("IDFdata_" + thprstr + "_" + iststr + ".pickle",'wb') as f:
        pickle.dump([td,prm,prM,itsev,durev,durevreal,fracconv,numyear],f)     

if 0: # Concatenate stations and plot Fig. 4
    thpr = "0p1"
  
    # Concatenate data from each station
    with open("IDFdata_" + thpr +"_4.pickle",'rb') as f:
        td,prm,prM,its,dur,durreal,convfrac,numyear = pickle.load(f)   

    nst = 1201 # Number of stations
    
    num = 0
    for ist in range(0,nst):
        iststr = str(ist)
        try:
            with open("IDFdata_" + thpr + "_" + iststr + ".pickle",'rb') as f:
                tdloc,prmloc,prMloc,itsloc,durloc,durrealloc,fracconvloc,numyearloc = pickle.load(f)   
            
            
            td = np.concatenate((td,tdloc))
            prm = np.concatenate((prm,prmloc))
            prM = np.concatenate((prM,prMloc))
            its = np.concatenate((its,itsloc))
            dur = np.concatenate((dur,durloc))
            durreal = np.concatenate((durreal,durrealloc))
            convfrac = np.concatenate((convfrac,fracconvloc))
            numyear = numyear + numyearloc 
            num+=1
        except:
            pass
            
    
    durb = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140 ,150,160, 170, 180,190,200,210,220,230,240,250])
    returnper = 5  # years
  
    prallb = calcidf(prM, dur, durb, convfrac, numyear, returnper)
    indwarm = (np.logical_and(td >= 15, td <= 20))
    indcold = (np.logical_and(td >= 10, td <= 15))

    prallbwarm, durmeanwarm, convfracwarm, numwarm, percwarm  = calcidf(prm[indwarm], dur[indwarm], durb, convfrac[indwarm], numyear,returnper)
    prallbcold, durmeancold, convfraccold,numcold, perccold  = calcidf(prm[indcold], dur[indcold], durb, convfrac[indcold], numyear,returnper)
    ratioCC, ratiotwoCC = calcratioCC(td[indcold], td[indwarm], dur[indcold], dur[indwarm])

    

    ########################## Fig 4: Scalings for storm-mean intensities. ########################
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Liberation Sans']
    plt.rcParams['font.size'] = 7
  
    f, ((ax1),(ax2)) = plt.subplots(2,1,gridspec_kw={'height_ratios':[2.7,1]},figsize=(3.75,3.75))
    ax1.plot(durmeancold[0:15], prallbcold[:,1][0:15]*6, 'b', label="$T_{d}$ 10-15$\mathrm{^{o}}$C")
    ax1.plot(durmeanwarm[0:15], prallbwarm[:,1][0:15]*6, 'r', label="$T_{d}$ 15-20$\mathrm{^{o}}$C")
    ax1.plot(durmeancold[0:15], ratioCC[0:15] * prallbcold[:,1][0:15]*6,color=[0.6, 0.6, 0.6], linestyle='--', label="CC")
    ax1.plot(durmeancold[0:15], ratiotwoCC[0:15] * prallbcold[:,1][0:15]*6,color=[0.3, 0.3, 0.3], linestyle='--', label="2xCC")
    ax1.set_ylabel('Intensity (mm h$^{-1}$)')
    ax1.set_yscale('log')
    ax1.set_xscale('log')
    ax1.set_xticks([3,7,15,30,60,120],labels=["","","","","",""])
    ax1.set_yticks([3,10,30,90],labels=["3","10","30","90"])
    ax1.minorticks_off()
    ax1.axis([2.5,180,3,90])
    ax1.text(2.55,93,'a',fontweight='bold',fontsize=7)
    ax1.tick_params(top=True,right=True,labeltop=False,labelright=False,direction='in',which='both')
    ax1.legend()

    ax2.plot(durmeancold[0:15],100.*convfraccold[0:15],'b')
    ax2.plot(durmeanwarm[0:15],100.*convfracwarm[0:15],'r')
    ax2.set_yscale('log')
    ax2.set_xscale('log')
    ax2.set_ylabel('Convective fraction ($\%$)')
    ax2.set_xticks([3,7,15,30,60,120],labels=["3","7","15","30","60","120"])
    ax2.set_yticks([1,10,100],labels=["1","10","100"])
    ax2.minorticks_off()
    ax2.text(2.55,110,'b',fontweight='bold',fontsize=7)
    ax2.set_xlabel('Duration (min)')
    ax2.axis([2.5,180,1,100])
    ax2.tick_params(top=True,right=True,labeltop=False,labelright=False,direction='in',which='both')
    plt.subplots_adjust(hspace=0.13)
    plt.savefig('Fig4.pdf',bbox_inches='tight',dpi=300)
    plt.show()
