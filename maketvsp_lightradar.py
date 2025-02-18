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
from scipy.stats import bootstrap
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA
import random


def p50(data):
    return np.percentile(data,50)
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
      
def calcpercvar(td,pr,light,tt,nevents,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=True,isneff=True,isconv=False):
    nt = len(pr)
    nsamplesloc = int(nt/nbins)
    nst = len(nevents)
    nperc=len(perc)
    npdf = len(binpdf)-1
    
    tdbl = np.nan*np.zeros((nbins))
    ttbl = np.nan*np.zeros((nbins),dtype='object')
    istbl = np.nan*np.zeros((nbins),dtype='object')
    prbl = np.nan*np.zeros((nbins,nperc,5))
    tdbextl = np.nan*np.zeros((nbins,nperc))
    prbpdfloc = np.nan*np.zeros((nbins,npdf))
    prbcdfloc = np.nan*np.zeros((nbins,npdf+1))
    bpdfloc = np.nan*np.zeros((nbins,npdf))                       
    lightbl = np.nan*np.zeros((nbins,nperc,5))
    nsamplesind = np.nan*np.zeros((nbins))
    nsampleseff = np.nan*np.zeros((nbins))
    if (nsamplesloc>500.):
        indsort = np.argsort(td)
        tdll = td[indsort]
        prll = pr[indsort]
        if (irad >= 1):
            lightll = light[indsort]
        ttll = tt[indsort]
        diff = np.ones((len(indsort)))
        isst = np.zeros((len(indsort)))
        if isevent:
            for ist in range(0,nst):
                cumulevents = np.sum(nevents[0:(ist+1)])
                diffloc = (cumulevents - indsort)
                ind = np.logical_and(diff<=0,diffloc>0)
                isst[ind] = ist%519
                diff = diffloc
        
        for ibin in range(0,nbins):
            indst = ibin*nsamplesloc
            inden = (ibin+1)*nsamplesloc
            tdbl[ibin] = np.mean(tdll[indst:inden])
            nsamplesind[ibin] = len(np.unique((ttll[indst:inden] / (60*24)).astype(int)))
            
            indbin = np.logical_and(tdll>=tdll[indst:inden][0],tdll<=tdll[indst:inden][-1])
            if isneff:
                nsampleseff[ibin] = derive_nsampleeffv2(ttll[indbin],isst[indbin],rrlon,rrlat,corrdist = 50,corrtimedist = 1)
                #nsampleseff[ibin] = derive_nsampleeff(ttll,nsamplesloc,prll,indbin)

            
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
                
                if isneff:
                    percupeff = 100.*(nsampleseff[ibin]*perc[iperc]/100. + 1.96*np.sqrt(nsampleseff[ibin]*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsampleseff[ibin])
                    if (percupeff<100.):
                        prbl[ibin,iperc,4] = np.nanpercentile(prll[indbin]/10.,percupeff)
                    percloweff = 100.*(nsampleseff[ibin]*perc[iperc]/100. - 1.96*np.sqrt(nsampleseff[ibin]*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsampleseff[ibin])
                    if (percloweff>0):
                        prbl[ibin,iperc,3] = np.nanpercentile(prll[indbin]/10.,percloweff)

                    
                if (irad>=1):
                    lightbl[ibin,iperc,1] = np.nanpercentile(lightll[indst:inden],perc[iperc])                   
                    if (percup<100.):
                        lightbl[ibin,iperc,2] = np.nanpercentile(lightll[indst:inden],percup)
                    if (perclow>0):
                        lightbl[ibin,iperc,0] = np.nanpercentile(lightll[indst:inden],perclow)
                    if isneff:
                        if (percupeff<100.):
                            lightbl[ibin,iperc,4] = np.nanpercentile(lightll[indbin],percupeff)
                        if (percloweff>0):
                            lightbl[ibin,iperc,3] = np.nanpercentile(lightll[indbin],percloweff)
                                
            indloc = (prll[indst:inden]/10. >= prbl[ibin,-3,1])
            ttbl[ibin] = ttll[indst:inden][indloc]
            if isevent:
                istbl[ibin] = isst[indst:inden][indloc]
            else:
                istbl[ibin] = []
            prbpdfloc[ibin,:], _ = np.histogram(60.*prll[indst:inden]/10.,bins=binpdf,density=True)                       
            yloc = 60.*prll[indst:inden]/10. 
            for iibin in range(0,npdf):
                ind = np.logical_and(yloc>=binpdf[iibin],yloc<=binpdf[iibin+1])
                bpdfloc[ibin,iibin] = np.median(yloc[ind])                   
    
            for iibin in range(0,npdf+1):
                prbcdfloc[ibin,iibin] = np.sum(yloc<=binpdf[iibin])


    return nsamplesloc,nsamplesind,nsampleseff,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc

#td,pr,light,tt,nevents,nbins,irad,perc,binpdf = tdlll,prlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf
#td,pr,light,tt,nevents,nbins,irad,perc,binpdf,rrlon,rrlat = tdloc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat
def calcpercfix(td,pr,light,tt,nevents,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=True,isneff=True,isconv=False):
    dtdbin = 2
    tdbin = np.arange(-1,43,dtdbin)
    nbins = len(tdbin)-1
    
    nst = len(nevents)
    nperc=len(perc)
    npdf = len(binpdf)-1
    
    tdbl = np.nan*np.zeros((nbins))
    ttbl = np.nan*np.zeros((nbins),dtype='object')
    istbl = np.nan*np.zeros((nbins),dtype='object')
    if isconv:
        prbl = np.nan*np.zeros((nbins,nperc,8))
    else:
        prbl = np.nan*np.zeros((nbins,nperc,5))
    tdbextl = np.nan*np.zeros((nbins,nperc))
    prbpdfloc = np.nan*np.zeros((nbins,npdf))
    prbcdfloc = np.nan*np.zeros((nbins,npdf+1))
    bpdfloc = np.nan*np.zeros((nbins,npdf))                       
    lightbl = np.nan*np.zeros((nbins,nperc,5))
    nsamples = np.nan*np.zeros((nbins))
    nsamplesind = np.nan*np.zeros((nbins))
    nsampleseff = np.nan*np.zeros((nbins))

    indsort = np.argsort(td)
    tdll = td[indsort]
    prll = pr[indsort]
    if (irad >= 1):
        lightll = light[indsort]
    ttll = tt[indsort]
    diff = np.ones((len(indsort)))
    isst = np.zeros((len(indsort)))
    if isevent:
        for ist in range(0,nst):
            cumulevents = np.sum(nevents[0:(ist+1)])
            diffloc = (cumulevents - indsort)
            ind = np.logical_and(diff<=0,diffloc>0)
            isst[ind] = ist%519
            diff = diffloc

    for ibin in range(0,nbins):
        indbin = np.logical_and(tdll>=tdbin[ibin],tdll<=tdbin[ibin+1])
        nsamplesloc = np.sum(indbin)
        nsamples[ibin] = nsamplesloc
        nsamplesind[ibin] = len(np.unique((ttll[indbin] / (60*24)).astype(int)))
        
        if (nsamplesloc > 500):
            tdbl[ibin] = np.mean(tdll[indbin])
            if isneff:
                nsampleseff[ibin] = derive_nsampleeffv2(ttll[indbin],isst[indbin],rrlon,rrlat,corrdist = 50,corrtimedist = 1)
                #derive_nsampleeff(ttll,nsamplesloc,prll,indbin)
            for iperc in range(0,nperc):
                prbl[ibin,iperc,1] = np.nanpercentile(prll[indbin]/10.,perc[iperc])
                percinf = max(perc[iperc] - (100 - perc[iperc]),0)
                percsup = min(100,2*perc[iperc])
                ind = np.logical_and(prll[indbin]/10.>=np.nanpercentile(prll[indbin]/10.,percinf),prll[indbin]/10.<=np.nanpercentile(prll[indbin]/10.,percsup))
                tdbextl[ibin,iperc] = np.median(tdll[indbin][ind])                      
                percup = 100.*(nsamplesloc*perc[iperc]/100. + 1.96*np.sqrt(nsamplesloc*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsamplesloc)
                if (percup<100.):
                    prbl[ibin,iperc,2] = np.nanpercentile(prll[indbin]/10.,percup)
                perclow = 100.*(nsamplesloc*perc[iperc]/100. - 1.96*np.sqrt(nsamplesloc*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsamplesloc)
                if (perclow>0):
                    prbl[ibin,iperc,0] = np.nanpercentile(prll[indbin]/10.,perclow)
                
                if isneff:
                    percupeff = 100.*(nsampleseff[ibin]*perc[iperc]/100. + 1.96*np.sqrt(nsampleseff[ibin]*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsampleseff[ibin])
                    if (percupeff<100.):
                        prbl[ibin,iperc,4] = np.nanpercentile(prll[indbin]/10.,percupeff)
                    percloweff = 100.*(nsampleseff[ibin]*perc[iperc]/100. - 1.96*np.sqrt(nsampleseff[ibin]*perc[iperc]*(1-perc[iperc]/100.)/100.))/(nsampleseff[ibin])
                    if (percloweff>0):
                        prbl[ibin,iperc,3] = np.nanpercentile(prll[indbin]/10.,percloweff)

                if isconv:
                    prlll = np.random.choice(prll[indbin],size = int(0.5*prll[indbin].shape[0]))
                    prbl[ibin,iperc,5] = np.nanpercentile(prlll/10.,perc[iperc])
                    prlll = np.random.choice(prll[indbin],size = int(0.5*prll[indbin].shape[0]))
                    prbl[ibin,iperc,6] = np.nanpercentile(prlll/10.,perc[iperc])
                if (irad>=1):
                    lightbl[ibin,iperc,1] = np.nanpercentile(lightll[indbin],perc[iperc])                   
                    if (percup<100.):
                        lightbl[ibin,iperc,2] = np.nanpercentile(lightll[indbin],percup)
                    if (perclow>0):
                        lightbl[ibin,iperc,0] = np.nanpercentile(lightll[indbin],perclow)
                    if isneff:
                        if (percupeff<100.):
                            lightbl[ibin,iperc,4] = np.nanpercentile(lightll[indbin],percupeff)
                        if (percloweff>0):
                            lightbl[ibin,iperc,3] = np.nanpercentile(lightll[indbin],percloweff)
                                
            indloc = (prll[indbin]/10. >= prbl[ibin,-3,1])
            ttbl[ibin] = ttll[indbin][indloc]
            if isevent:
                istbl[ibin] = isst[indbin][indloc]
            else:
                istbl[ibin] = []
            prbpdfloc[ibin,:], _ = np.histogram(60.*prll[indbin]/10.,bins=binpdf,density=True)                       
            yloc = 60.*prll[indbin]/10. 
            for iibin in range(0,npdf):
                ind = np.logical_and(yloc>=binpdf[iibin],yloc<=binpdf[iibin+1])
                bpdfloc[ibin,iibin] = np.median(yloc[ind])                   

            for iibin in range(0,npdf+1):
                prbcdfloc[ibin,iibin] = np.sum(yloc<=binpdf[iibin])


    return nsamples,nsamplesind,nsampleseff,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc
 
"""
def most_scattered_elements(arr, n):
    arr.sort()  # Sort the array
    max_gap = 0
    most_scattered_elements = []

    # Calculate the maximum gap between adjacent elements
    for i in range(len(arr) - 1):
        gap = arr[i + 1] - arr[i]
        if gap > max_gap:
            max_gap = gap

    # Initialize a list to store the indices of selected elements
    selected_indices = [0] * n
    selected_indices[0] = 0  # Start with the first element

    # Find the most scattered elements by selecting elements with maximum gaps between them
    for i in range(1, n):
        print(i)
        max_next_gap = 0
        next_index = 0
        for j in range(1, len(arr)):
            if j not in selected_indices:
                gap = min(abs(arr[j] - arr[selected_indices[i - 1]]), abs(arr[j] - arr[selected_indices[0]]))
                if gap > max_next_gap:
                    max_next_gap = gap
                    next_index = j
        selected_indices[i] = next_index

    # Get the most scattered elements based on the selected indices
    most_scattered_elements = [arr[idx] for idx in sorted(selected_indices)]
    
    indsca = np.array(most_scattered_elements)
    indscall = []
    for ii in range(0,n):
        indscaloc = np.where(arr == arr[indsca[ii]])[0]
        nscaloc = len(indscaloc)
        if (nscaloc>1):
            ii = random.randint(0,nscaloc-1)
            indscall.append(indscaloc[ii])

    return indscall
"""

def most_scattered_elementsfast(arr, n):
    arrloc = np.unique(arr)
    arrloc.sort()
    if (len(arrloc)>n):
        dt = len(arrloc)/n
        indsca = np.zeros((n))
        for ii in range(0,n):
            indloc = np.where(arr==arrloc[int(dt*ii)])[0]
            nscaloc = len(indloc)
            if (nscaloc>1):
                iii = random.randint(0,nscaloc-1)
                indsca[ii] = indloc[iii]
            else:
                indsca[ii] = indloc[0]
    else:
        arr.sort()
        indsca = np.zeros((n))
        dt = len(arr)/n
        indsca = np.array([int(dt*ii) for ii in range(0,n)])
    indsca = indsca.astype(int)
    return indsca

def most_scattered_elementsfastv2(arr,n):
    timemin = 60
    arrlocrange = np.arange(np.amin(arr),np.amax(arr)+1,timemin)
    
    _,ind,_ = np.intersect1d(arr,arrlocrange,return_indices=True)
    return ind


def derive_nsampleeff(ttll,nsampleloc,prll,indbin):
    statistic = p50
    indsca = most_scattered_elementsfastv2(ttll[indbin], int(nsampleloc))
    prlllind = prll[indbin][indsca]
    nind = len(prlllind)
    if (nind > 1000):
        prlllind = np.random.choice(prlllind,1000,replace=False)
        nind = 1000
    if (nind>100):
        prlllcorr = prll[indbin]
        nrep = 10
        stdcorr = np.zeros((nrep))
        Pprcorr = np.zeros((nrep))
        stdind,Pprind = Getstd(prlllind, statistic,perccut=100)
        for irep in range(0,nrep):
            prlllcorrex = np.random.choice(prlllcorr,nind,replace=False)
            stdcorr[irep],Pprcorr[irep] = Getstd(prlllcorrex, statistic,perccut=100)
        nsampleseff = nsampleloc * ((Pprind*np.median(stdcorr)/(np.median(Pprcorr)*stdind))**2)
    else:
        nsampleseff = np.nan

    return nsampleseff

def derive_nsampleeffv2(tt,isst,rrlon,rrlat,corrdist = 100,corrtimedist = 3):
    nev = len(tt)
    corrtot = 0
    for iev in range(0,nev-1):
        ttloc = tt[iev]
        isstloc = isst[iev]
        rrlonloc = rrlon[int(isstloc)]
        rrlatloc = rrlat[int(isstloc)]
        indtime = (np.abs(tt[(iev+1):] - ttloc) < corrtimedist*60)
        if (np.sum(indtime)>0):
            ttll = tt[(iev+1):][indtime]
            isstll = isst[(iev+1):][indtime]
            rrlonll = np.array(rrlon)[isstll.astype(int)]
            rrlatll = np.array(rrlat)[isstll.astype(int)]

            distlonll = 6371 * (rrlonll - rrlonloc)*(np.pi/180.)*np.cos((np.pi/180.)* 0.5 * (rrlatll + rrlatloc))
            distlatll = 6371 * (rrlatll - rrlatloc)*(np.pi/180.)
            distll = np.sqrt(distlatll**2  + distlonll**2)
            distll = distll/corrdist
            disttimell = np.abs(ttll - ttloc)/60.
            disttimell = disttimell/corrtimedist
            dist3Dll = np.sqrt(disttimell**2 + distll**2)
            corrll = np.maximum(1 - dist3Dll,np.zeros((len(dist3Dll))))
            corrtot += 2*np.sum(corrll)
        corrtot += 1 #iev
    corrtot += 1 #last event
    nsampleseff = nev*nev/corrtot
    return nsampleseff

def Getstd(prlll,statistic,perccut):
    Pprind = statistic(prlll)
    prlll.sort()
    argpercsup = np.argmin(np.abs(prlll-np.percentile(prlll,min(50+perccut,100))))
    argpercinf = np.argmin(np.abs(prlll-np.percentile(prlll,max(50-perccut,0))))

    
    
    prllll = prlll[argpercinf:argpercsup+1]
    argpercn = np.argmin(np.abs(prllll-Pprind))
        
    dperc = prllll[argpercn] - Pprind
    if (dperc>0):
        if (prllll[argpercn]>prllll[argpercn-1]):
            adjperc = (dperc/(prllll[argpercn]-prllll[argpercn-1]))/(len(prllll)-1)
        else:
            adjperc = 0
    else:
        if (prllll[argpercn+1]>prllll[argpercn]):
            adjperc = (-dperc/(prllll[argpercn+1]-prllll[argpercn]))/(len(prllll)-1)
        else:
            adjperc = 0
    newperc = 100. * ((argpercn/(len(prllll)-1)) + adjperc)
        
    def locperc(data):
        return np.percentile(data,newperc)
    
    res = bootstrap([prllll], locperc,n_resamples=1000)
    stdboot = res.standard_error
    
    return stdboot,Pprind



def GetSeason(tt):
    indseas = (np.mod((tt/(60*24*365.25/4.)) + 1./3.,4)).astype(int)
    return indseas    


alpha = 0.065
Ra = 287.
g = 9.81
Cp = 1004.

created = True
#iststr = "186"


if not(created): 
    iststr = sys.argv[1]
    # Get id stations couples of t and pr

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/Infot10Stations.pickle",'rb') as f:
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
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/CAPE.pickle",'rb') as f:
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
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/radar/PrRad_" + idloc + ".pickle",'rb') as f:
            prradl,prtypel,prradml = pickle.load(f) 

        # Load Lightning
        iststa = np.where(indstrr)[0][ist]
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/Lightning/Light_Sta" + str(iststa) + ".pickle",'rb') as f:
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
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rr10min_" + idloc + ".pickle",'rb') as f:
            rrlon,rrlat,rrid,rralt,rrts,rrte,pr,qn,dur,tt_rr = pickle.load(f)
        #ts = ((datetime(int(rrts[0:4]),int(rrts[4:6]),int(rrts[6:8]))-datetime(1900, 1, 1)).total_seconds())/(60)
        #tt_rr = np.arange(ts,ts+10*pr.shape[0],10)
        
        # select quality data    
        indqual =np.logical_and(np.isfinite(qn),qn>1)
        if (np.sum(indqual)>0):
            pr = pr[indqual]
            qn = qn[indqual]
            dur = dur[indqual]
            tt_rr = tt_rr[indqual]
        else:
            continue
        
        # select not nan data
        indfin = np.isfinite(pr)
        #indfin = np.logical_and(np.isfinite(pr),np.isfinite(dur)) # 502 -> 185 stations with duration finite -> Not anymore!
        if (np.sum(indfin)>0):
            pr = pr[indfin]
            qn = qn[indfin]
            #dur = dur[indfin]
            tt_rr = tt_rr[indfin]
        else:
            continue
        # T
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/t10min_" + idloc + ".pickle",'rb') as f:
            tlon,tlat,tidloc,talt,tts,tte,press,qn,temp,td,tt_t = pickle.load(f)
                
        #ts = ((datetime(int(tts[0:4]),int(tts[4:6]),int(tts[6:8]))-datetime(1900, 1, 1)).total_seconds())/60
        #tt_t = np.arange(ts,ts+10*temp.shape[0],10)
        
        # select quality data
        indqual =np.logical_and(np.isfinite(qn),qn>1)
        if (np.sum(indqual)>0):
            temp = temp[indqual]
            qn = qn[indqual]
            td = td[indqual]
            press = press[indqual]
            tt_t = tt_t[indqual]
        else:
            continue
        
        # select not nan data
        indfin = np.logical_and(np.isfinite(temp),np.isfinite(td))
        if (np.sum(indfin)>0):
            temp = temp[indfin]
            qn = qn[indfin]
            td = td[indfin]
            press = press[indfin]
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
        tradl = np.arange(tini,tini+10*len(prradl),10)

        tini = ((datetime(2005,1,1) - datetime(1900,1,1)).total_seconds()/60.)
        tlightl = np.arange(tini,tini+10*len(lightl),10)

        prtypel[np.isnan(prtypel)] = 3

        indmin = []
        indminlight = []
        for it in range(0,tt.shape[0]):
            dateloc = datetime(1900,1,1) + timedelta(minutes=tt[it])      

            indminl = np.argmin(np.abs(tt[it] - 5 - (np.array(tradl) + 5)))
            indmin.append(indminl)
            mint = np.abs(tt[it] - 5 - (tradl[indminl] + 5))
            capell = newcape[it]
            if ((mint < 6) and not(prtypel[indminl]==0 and capell>100.)):
                indtype[int(prtypel[indminl])].append(it)
            else:
                indtype[3].append(it)

            if (iswettemp[it]==1):
                indwet[1].append(it)
            else:
                indwet[0].append(it)
                
            indminll = np.argmin(np.abs(tt[it] - 5 - (np.array(tlightl) + 5)))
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

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightRadarv7_" + iststr + ".pickle",'wb') as f:
        pickle.dump([pr_all,prrad_all,prradm_all,td_all,temp_all,tt_all,light_all],f)

#### TEST TMP ####
#    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightv7_0.pickle",'rb') as f:
#        pr_alll,_,_,_,_,_ = pickle.load(f)
#    
#    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_typev7_0.pickle",'rb') as f:
#        pr_alltype,td_alll,temp_alll,dur_alll,cape_alll,tt_alll,light_alll = pickle.load(f)
 
        
#concatenate
if 0:
       
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightRadarv7_0.pickle",'rb') as f:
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

    nst = 519 ########################
    nevents = np.zeros((nst,ntypes,nrad,nwet))
    
    nnn = 0
    for ist in range(0,nst):
        #print(ist)
        iststr = str(ist)
        try:
            with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_typev7/tvsp_lightRadarv7_" + iststr + ".pickle",'rb') as f:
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
                        nevents[ist,itype,irad,iwet] = len(np.array(tt_alll[itype,irad,iwet])[ind])
                        
                        if (irad >= 1):
                            light_all[itype,irad-1,iwet] = light_all[itype,irad-1,iwet] + list(np.array(light_alll[itype,irad-1,iwet])[ind])  
        except:
            pass
            print(ist)
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadarv7v2.pickle",'wb') as f:
        pickle.dump([pr_all,prrad_all,prradm_all,td_all,temp_all,tt_all,light_all,nevents],f)


if 1:      
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadarv7v2.pickle",'rb') as f:
        pr_all,prrad_all,prradm_all,td_all,temp_all,tt_all,light_all,nevents = pickle.load(f)   



    #FixedBinWidth = True
    FixedBinWidth = sys.argv[1] 
    if (FixedBinWidth == "True"):
        FixedBinWidth = True
    else:
        FixedBinWidth = False
        
    
    if FixedBinWidth:
        calcperc = calcpercfix
        fixbinstr = "_fixbin"
        dtdbin = 2
        tdbin = np.arange(-1,43,dtdbin)
        nbins = len(tdbin)-1
    else:
        calcperc = calcpercvar
        fixbinstr = ""
        nbins = 10

    ntypes = pr_all.shape[0]  
    nrad = pr_all.shape[1]
    nwet = pr_all.shape[2]
    nseas = 4
    
    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/Infot10Stations.pickle",'rb') as f:
        rrlonloc,rrlatloc,tid,_,_,_ = pickle.load(f)
    rrlon = []
    rrlat = []
    for ist in range(0,tid.shape[0]):
        if tid[ist] in rrid:
            rrlon.append(rrlonloc[ist][-1])
            rrlat.append(rrlatloc[ist][-1])

    
    
    
    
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
    nsamples = np.zeros((ntypes,nrad,nwet,nbins))
    nsamplesind = np.zeros((ntypes,nrad,nwet,nbins))
    nsampleseff = np.zeros((ntypes,nrad,nwet,nbins))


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
    nsamplestype = np.zeros((ntypes,nwet,nbins))
    nsamplesindtype = np.zeros((ntypes,nwet,nbins))
    nsamplesefftype = np.zeros((ntypes,nwet,nbins))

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
    nsamplesall = np.zeros((nrad,nwet,nbins))
    nsamplesindall = np.zeros((nrad,nwet,nbins))
    nsampleseffall = np.zeros((nrad,nwet,nbins))
    prallbpdf_td = np.zeros((nrad,nwet),dtype='object')
    prallbcdf_td = np.zeros((nrad,nwet),dtype='object')
    ballpdf_td = np.zeros((nrad,nwet),dtype='object')

    prseasb_td = np.zeros((nseas,nrad,nwet),dtype='object')
    prseasb_temp = np.zeros((nseas,nrad,nwet),dtype='object')
    prradseasb_td = np.zeros((nseas,nrad,nwet),dtype='object')
    prradseasb_temp = np.zeros((nseas,nrad,nwet),dtype='object')
    prradmseasb_td = np.zeros((nseas,nrad,nwet),dtype='object')
    prradmseasb_temp = np.zeros((nseas,nrad,nwet),dtype='object')
    lightseasb_td = np.zeros((nseas,nrad-1,nwet),dtype='object')
    lightseasb_temp = np.zeros((nseas,nrad-1,nwet),dtype='object')   
    ttseasb_td = np.zeros((nseas,nrad,nwet),dtype='object')
    ttseasb_temp = np.zeros((nseas,nrad,nwet),dtype='object') 
    istseasb_td = np.zeros((nseas,nrad,nwet),dtype='object')
    istseasb_temp = np.zeros((nseas,nrad,nwet),dtype='object')  
    tdseasb = np.zeros((nseas,nrad,nwet),dtype='object')
    tdseasb_ext = np.zeros((nseas,nrad,nwet),dtype='object')
    tempseasb = np.zeros((nseas,nrad,nwet),dtype='object') 
    nsamplesseas = np.zeros((nseas,nrad,nwet,nbins))
    nsamplesindseas = np.zeros((nseas,nrad,nwet,nbins))
    nsampleseffseas = np.zeros((nseas,nrad,nwet,nbins))
    prseasbpdf_td = np.zeros((nseas,nrad,nwet),dtype='object')
    prseasbcdf_td = np.zeros((nseas,nrad,nwet),dtype='object')
    bseaspdf_td = np.zeros((nseas,nrad,nwet),dtype='object')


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
    nsamplesaaa = np.zeros((nwet,nbins))
    nsamplesindaaa = np.zeros((nwet,nbins))
    nsampleseffaaa = np.zeros((nwet,nbins))

    prbaaaseas_td = np.zeros((nseas,nwet),dtype='object')
    prbaaaseas_temp = np.zeros((nseas,nwet),dtype='object')
    prradbaaaseas_td = np.zeros((nseas,nwet),dtype='object')
    prradbaaaseas_temp = np.zeros((nseas,nwet),dtype='object')
    prradmbaaaseas_td = np.zeros((nseas,nwet),dtype='object')
    prradmbaaaseas_temp = np.zeros((nseas,nwet),dtype='object')
    lightbaaaseas_td = np.zeros((nseas,nwet),dtype='object')
    lightbaaaseas_temp = np.zeros((nseas,nwet),dtype='object')
    tdbaaaseas = np.zeros((nseas,nwet),dtype='object')
    tdbaaaseas_ext = np.zeros((nseas,nwet),dtype='object')
    tempbaaaseas = np.zeros((nseas,nwet),dtype='object')
    ttbaaaseas_td = np.zeros((nseas,nwet),dtype='object')
    ttbaaaseas_temp = np.zeros((nseas,nwet),dtype='object')
    istbaaaseas_td = np.zeros((nseas,nwet),dtype='object')
    istbaaaseas_temp = np.zeros((nseas,nwet),dtype='object')
    nsamplesaaaseas = np.zeros((nseas,nwet,nbins))
    nsamplesindaaaseas = np.zeros((nseas,nwet,nbins))
    nsampleseffaaaseas = np.zeros((nseas,nwet,nbins))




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
                    nsamplesloc,nsamplesindloc,nsampleseffloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdloc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat)
                    _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdloc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)
                    _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdloc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)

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
                    nsamples[itype,irad,iwet,:] = nsamplesloc
                    nsamplesind[itype,irad,iwet,:] = nsamplesindloc
                    nsampleseff[itype,irad,iwet,:] = nsampleseffloc

                    if (irad>=1):
                        lightb_td[itype,irad-1,iwet] = lightbl
                    
                    # temp
                    _,_,_,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(temploc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat)
                    _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(temploc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)
                    _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(temploc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)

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
            
            indseas = GetSeason(ttlll)
            for iseas in range(0,nseas):            
                indloc = (indseas == iseas)
                prloc = np.array(prlll[indloc])
                prradloc = np.array(prradlll[indloc])
                prradmloc = np.array(prradmlll[indloc])
                tdloc = np.array(tdlll[indloc])
                temploc = np.array(templll[indloc])

                ttloc = np.array(ttlll[indloc])
                neventsloc = neventslll
                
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
                    lightloc = np.array(lightlll[indloc])[indfinite]                
                else:
                    lightloc=0
    
                nt = len(prloc)
                            
                if nt>0:
                    # td
                    nsamplesloc,nsamplesindloc,nsampleseffloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdloc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False,isevent=False)
                    _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdloc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
                    _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdloc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)

                    prseasb_td[iseas,irad,iwet] = prbl
                    prradseasb_td[iseas,irad,iwet] = prradbl
                    prradmseasb_td[iseas,irad,iwet] = prradmbl
                    tdseasb[iseas,irad,iwet] = tdbl
                    tdseasb_ext[iseas,irad,iwet] = tdbextl
                    ttseasb_td[iseas,irad,iwet] = ttbl
                    istseasb_td[iseas,irad,iwet] = istbl
                    prseasbpdf_td[iseas,irad,iwet] = prbpdfloc
                    prseasbcdf_td[iseas,irad,iwet] = prbcdfloc
                    bseaspdf_td[iseas,irad,iwet] = bpdfloc
                    nsamplesseas[iseas,irad,iwet,:] = nsamplesloc
                    nsamplesindseas[iseas,irad,iwet,:] = nsamplesindloc
                    nsampleseffseas[iseas,irad,iwet,:] = nsampleseffloc

                    if (irad>=1):
                        lightseasb_td[iseas,irad-1,iwet] = lightbl
                    
                    # temp
                    _,_,_,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(temploc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False,isevent=False)
                    _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(temploc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
                    _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(temploc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)

                    prseasb_temp[iseas,irad,iwet] = prbl
                    prradseasb_temp[iseas,irad,iwet] = prradbl
                    prradmseasb_temp[iseas,irad,iwet] = prradmbl
                    tempseasb[iseas,irad,iwet] = tempbl
                    ttseasb_temp[iseas,irad,iwet] = ttbl
                    istseasb_temp[iseas,irad,iwet] = istbl
                    if (irad>=1):
                        lightseasb_temp[iseas,irad-1,iwet] = lightbl


            nt = len(prlll)
            if nt>0:
                
                nsamplesloc,nsamplesindloc,nsampleseffloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdlll,prlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf,rrlon,rrlat)
                _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdlll,prradlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)
                _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdlll,prradmlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)
            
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
                nsamplesall[irad,iwet,:] = nsamplesloc
                nsamplesindall[irad,iwet,:] = nsamplesindloc
                nsampleseffall[irad,iwet,:] = nsampleseffloc
                istallb_td[irad,iwet] = istbl

                
                nsamplesloc,nsamplesindloc,nsampleseffloc,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(templll,prlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf,rrlon,rrlat)
                _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(templll,prradlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)
                _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(templll,prradmlll,lightlll,ttlll,neventslll,nbins,irad,perc,binpdf,rrlon,rrlat,isneff=False)
            
                prallb_temp[irad,iwet] = prbl
                prradallb_temp[irad,iwet] = prradbl
                prradmallb_temp[irad,iwet] = prradmbl
                tempallb[irad,iwet] = tempbl
                #tempallb_ext[irad,iwet] = tempbextl
                ttallb_temp[irad,iwet] = ttbl
                if (irad>=1):
                    lightallb_temp[irad-1,iwet] = lightbl 
                istallb_temp[irad,iwet] = istbl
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
                
    
            nsamplesloc,nsamplesindloc,nsampleseffloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdlll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat) #irad = 1 in order to calculate lightning
            _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdlll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
            _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdlll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
                
            
            prbtype_td[itype,iwet] = prbl
            prradbtype_td[itype,iwet] = prradbl
            prradmbtype_td[itype,iwet] = prradmbl
            tdbtype[itype,iwet] = tdbl
            tdbtype_ext[itype,iwet] = tdbextl
            ttbtype_td[itype,iwet] = ttbl
            istbtype_td[itype,iwet] = istbl
            lightbtype_td[itype,iwet] = lightbl
            nsamplestype[itype,iwet,:] = nsamplesloc
            nsamplesindtype[itype,iwet,:] = nsamplesindloc
            nsamplesefftype[itype,iwet,:] = nsampleseffloc

            nsamplesloc,nsamplesindloc,nsampleseffloc,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(templll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat) #irad = 1 in order to calculate lightning
            _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(templll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
            _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(templll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
                
    
            prbtype_temp[itype,iwet] = prbl
            prradbtype_temp[itype,iwet] = prradbl
            prradmbtype_temp[itype,iwet] = prradmbl
            tempbtype[itype,iwet] = tempbl
            ttbtype_temp[itype,iwet] = ttbl
            istbtype_temp[itype,iwet] = istbl
            lightbtype_temp[itype,iwet] = lightbl
    
        # seasons, rad independent 
        prlll = np.concatenate((pr_all[0,0,iwet],pr_all[0,-1,iwet],pr_all[1,0,iwet],pr_all[1,-1,iwet],pr_all[2,0,iwet],pr_all[2,-1,iwet],pr_all[3,0,iwet],pr_all[3,-1,iwet]))
        prradlll = np.concatenate((prrad_all[0,0,iwet],prrad_all[0,-1,iwet],prrad_all[1,0,iwet],prrad_all[1,-1,iwet],prrad_all[2,0,iwet],prrad_all[2,-1,iwet],prrad_all[3,0,iwet],prrad_all[3,-1,iwet]))
        prradmlll = np.concatenate((prradm_all[0,0,iwet],prradm_all[0,-1,iwet],prradm_all[1,0,iwet],prradm_all[1,-1,iwet],prradm_all[2,0,iwet],prradm_all[2,-1,iwet],prradm_all[3,0,iwet],prradm_all[3,-1,iwet]))
        neventslll = np.concatenate((nevents[:,0,0,iwet],nevents[:,0,-1,iwet],nevents[:,1,0,iwet],nevents[:,1,-1,iwet],nevents[:,2,0,iwet],nevents[:,2,-1,iwet],nevents[:,3,0,iwet],nevents[:,3,-1,iwet]))
        lightlll = np.concatenate((np.zeros((len(pr_all[0,0,iwet]))),light_all[0,-1,iwet],np.zeros((len(pr_all[1,0,iwet]))),light_all[1,-1,iwet],np.zeros((len(pr_all[2,0,iwet]))),light_all[2,-1,iwet],np.zeros((len(pr_all[3,0,iwet]))),light_all[3,-1,iwet])) 
    
        tdlll = np.concatenate((td_all[0,0,iwet],td_all[0,-1,iwet],td_all[1,0,iwet],td_all[1,-1,iwet],td_all[2,0,iwet],td_all[2,-1,iwet],td_all[3,0,iwet],td_all[3,-1,iwet])) 
        templll = np.concatenate((temp_all[0,0,iwet],temp_all[0,-1,iwet],temp_all[1,0,iwet],temp_all[1,-1,iwet],temp_all[2,0,iwet],temp_all[2,-1,iwet],temp_all[3,0,iwet],temp_all[3,-1,iwet])) 
        ttlll = np.concatenate((tt_all[0,0,iwet],tt_all[0,-1,iwet],tt_all[1,0,iwet],tt_all[1,-1,iwet],tt_all[2,0,iwet],tt_all[2,-1,iwet],tt_all[3,0,iwet],tt_all[3,-1,iwet])) 
    
        
        
        indseas = GetSeason(ttlll)
        for iseas in range(0,nseas):            
            indloc = (indseas == iseas)
            prloc = np.array(prlll[indloc])
            prradloc = np.array(prradlll[indloc])
            prradmloc = np.array(prradmlll[indloc])
            tdloc = np.array(tdlll[indloc])
            temploc = np.array(templll[indloc])
    
            ttloc = np.array(ttlll[indloc])
            neventsloc = neventslll
            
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
                lightloc = np.array(lightlll[indloc])[indfinite]                
            else:
                lightloc=0
    
            nt = len(prloc)
                        
            if nt>0:
                # td
                nsamplesloc,nsamplesindloc,nsampleseffloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdloc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
                _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdloc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
                _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdloc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
    
                prbaaaseas_td[iseas,iwet] = prbl
                prradbaaaseas_td[iseas,iwet] = prradbl
                prradmbaaaseas_td[iseas,iwet] = prradmbl
                tdbaaaseas[iseas,iwet] = tdbl
                tdbaaaseas_ext[iseas,iwet] = tdbextl
                ttbaaaseas_td[iseas,iwet] = ttbl
                istbaaaseas_td[iseas,iwet] = istbl
                nsamplesaaaseas[iseas,iwet,:] = nsamplesloc
                nsamplesindaaaseas[iseas,iwet,:] = nsamplesindloc
                nsampleseffaaaseas[iseas,iwet,:] = nsampleseffloc
                lightbaaaseas_td[iseas,iwet] = lightbl
                
                # temp
                _,_,_,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(temploc,prloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
                _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(temploc,prradloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
                _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(temploc,prradmloc,lightloc,ttloc,neventsloc,nbins,irad,perc,binpdf,rrlon,rrlat,isevent=False,isneff=False)
    
                prbaaaseas_temp[iseas,iwet] = prbl
                prradbaaaseas_temp[iseas,iwet] = prradbl
                prradmbaaaseas_temp[iseas,iwet] = prradmbl
                tempbaaaseas[iseas,iwet] = tempbl
                ttbaaaseas_temp[iseas,iwet] = ttbl
                istbaaaseas_temp[iseas,iwet] = istbl
                lightbaaaseas_temp[iseas,iwet] = lightbl

    
    
    
        ## type and rad independent
        prlll = np.concatenate((pr_all[0,0,iwet],pr_all[0,-1,iwet],pr_all[1,0,iwet],pr_all[1,-1,iwet],pr_all[2,0,iwet],pr_all[2,-1,iwet],pr_all[3,0,iwet],pr_all[3,-1,iwet]))
        prradlll = np.concatenate((prrad_all[0,0,iwet],prrad_all[0,-1,iwet],prrad_all[1,0,iwet],prrad_all[1,-1,iwet],prrad_all[2,0,iwet],prrad_all[2,-1,iwet],prrad_all[3,0,iwet],prrad_all[3,-1,iwet]))
        prradmlll = np.concatenate((prradm_all[0,0,iwet],prradm_all[0,-1,iwet],prradm_all[1,0,iwet],prradm_all[1,-1,iwet],prradm_all[2,0,iwet],prradm_all[2,-1,iwet],prradm_all[3,0,iwet],prradm_all[3,-1,iwet]))
        neventslll = np.concatenate((nevents[:,0,0,iwet],nevents[:,0,-1,iwet],nevents[:,1,0,iwet],nevents[:,1,-1,iwet],nevents[:,2,0,iwet],nevents[:,2,-1,iwet],nevents[:,3,0,iwet],nevents[:,3,-1,iwet]))
        lightlll = np.concatenate((np.zeros((len(pr_all[0,0,iwet]))),light_all[0,-1,iwet],np.zeros((len(pr_all[1,0,iwet]))),light_all[1,-1,iwet],np.zeros((len(pr_all[2,0,iwet]))),light_all[2,-1,iwet],np.zeros((len(pr_all[3,0,iwet]))),light_all[3,-1,iwet])) 
    
        tdlll = np.concatenate((td_all[0,0,iwet],td_all[0,-1,iwet],td_all[1,0,iwet],td_all[1,-1,iwet],td_all[2,0,iwet],td_all[2,-1,iwet],td_all[3,0,iwet],td_all[3,-1,iwet])) 
        templll = np.concatenate((temp_all[0,0,iwet],temp_all[0,-1,iwet],temp_all[1,0,iwet],temp_all[1,-1,iwet],temp_all[2,0,iwet],temp_all[2,-1,iwet],temp_all[3,0,iwet],temp_all[3,-1,iwet])) 
        ttlll = np.concatenate((tt_all[0,0,iwet],tt_all[0,-1,iwet],tt_all[1,0,iwet],tt_all[1,-1,iwet],tt_all[2,0,iwet],tt_all[2,-1,iwet],tt_all[3,0,iwet],tt_all[3,-1,iwet])) 
    
        nsamplesloc,nsamplesindloc,nsampleseffloc,tdbl,tdbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(tdlll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat) #irad = 1 in order to calculate lightning
        _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(tdlll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
        _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(tdlll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
        
        prbaaa_td[iwet] = prbl
        prradbaaa_td[iwet] = prradbl
        prradmbaaa_td[iwet] = prradmbl
        tdbaaa[iwet] = tdbl
        tdbaaa_ext[iwet] = tdbextl
        ttbaaa_td[iwet] = ttbl
        istbaaa_td[iwet] = istbl
        lightbaaa_td[iwet] = lightbl
        nsamplesaaa[iwet] = nsamplesloc
        nsamplesindaaa[iwet] = nsamplesindloc
        nsampleseffaaa[iwet] = nsampleseffloc

        nsamplesloc,nsamplesindloc,nsampleseffloc,tempbl,tempbextl,prbl,lightbl,ttbl,istbl,prbpdfloc,prbcdfloc,bpdfloc = calcperc(templll,prlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat) #irad = 1 in order to calculate lightning
        _,_,_,_,_,prradbl,_,_,_,_,_,_ = calcperc(templll,prradlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
        _,_,_,_,_,prradmbl,_,_,_,_,_,_ = calcperc(templll,prradmlll,lightlll,ttlll,neventslll,nbins,1,perc,binpdf,rrlon,rrlat,isneff=False)
    
        prbaaa_temp[iwet] = prbl
        prradbaaa_temp[iwet] = prradbl
        prradmbaaa_temp[iwet] = prradmbl
        tempbaaa[iwet] = tempbl
        ttbaaa_temp[iwet] = ttbl
        istbaaa_temp[iwet] = istbl
        lightbaaa_temp[iwet] = lightbl


    # Create histograms of occurrence
    dbhist = 0.5
    binhist = np.arange(-5,25,dbhist)
    nbinhist = binhist.shape[0]-1
    hist_all = np.zeros((ntypes,nrad,nbinhist))
    hist_rad = np.zeros((nrad,nbinhist))
    hist_type = np.zeros((ntypes,nbinhist))
    hist_seas = np.zeros((nseas,nbinhist))
    hist_allseas = np.zeros((nseas,nrad,nbinhist))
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
    
    nev_allseas = np.zeros((nseas,nrad))
    for irad in range(0,nrad):
        tdloc = np.concatenate((td_all[0,irad,iwet],td_all[1,irad,iwet],td_all[2,irad,iwet],td_all[3,1,iwet]))
        ttloc = np.concatenate((tt_all[0,irad,iwet],tt_all[1,irad,iwet],tt_all[2,irad,iwet],tt_all[3,1,iwet]))
        indseas = GetSeason(ttloc)
        for iseas in range(0,nseas):
            indloc = (indseas == iseas)
            tdll = np.array(tdloc[indloc])
            nev_allseas[iseas,irad] = nev_allseas[iseas,irad] + tdll.shape[0]     
            yy, _ = np.histogram(tdll,bins=binhist)
            hist_allseas[iseas,irad,:] = yy / dbhist

    nev_seas = np.zeros((nseas))            
    tdloc = np.concatenate((td_all[0,0,iwet],td_all[1,0,iwet],td_all[2,0,iwet],td_all[3,1,iwet],td_all[0,-1,iwet],td_all[1,-1,iwet],td_all[2,-1,iwet],td_all[3,-1,iwet]))
    ttloc = np.concatenate((tt_all[0,0,iwet],tt_all[1,0,iwet],tt_all[2,0,iwet],tt_all[3,1,iwet],tt_all[0,-1,iwet],tt_all[1,-1,iwet],tt_all[2,-1,iwet],tt_all[3,-1,iwet]))

    indseas = GetSeason(ttloc)
    for iseas in range(0,nseas):
        indloc = (indseas == iseas)
        tdll = np.array(tdloc[indloc])
        nev_seas[iseas] = nev_seas[iseas] + tdll.shape[0]     
        yy, _ = np.histogram(tdll,bins=binhist)
        hist_seas[iseas,:] = yy / dbhist
    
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
    for iseas in range(0,nseas):
        for irad in range(0,nrad):
            hist_allseas[iseas,irad,:] = hist_allseas[iseas,irad,:]/(nev_allseas[iseas,0] + nev_allseas[iseas,-1])
        hist_seas[iseas,:] = hist_seas[iseas,:] /  (nev_allseas[iseas,0] + nev_allseas[iseas,-1])
        
    hist_aaa = hist_aaa /  (len(tdloc))
    
    
    
    # Create histograms of occurrence temperatures
    dbhist = 0.5
    binhist_temp = np.arange(-0,35,dbhist)
    nbinhist = binhist_temp.shape[0]-1
    hist_all_temp = np.zeros((ntypes,nrad,nbinhist))
    hist_rad_temp = np.zeros((nrad,nbinhist))
    hist_type_temp = np.zeros((ntypes,nbinhist))
    hist_aaa_temp = np.zeros((nbinhist))
    hist_allseas_temp = np.zeros((nseas,nrad,nbinhist))
    hist_seas_temp = np.zeros((nseas,nbinhist))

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
    
    nev_allseas_temp = np.zeros((nseas,nrad))
    for irad in range(0,nrad):
        temploc = np.concatenate((temp_all[0,irad,iwet],temp_all[1,irad,iwet],temp_all[2,irad,iwet],temp_all[3,1,iwet]))
        ttloc = np.concatenate((tt_all[0,irad,iwet],tt_all[1,irad,iwet],tt_all[2,irad,iwet],tt_all[3,1,iwet]))
        indseas = GetSeason(ttloc)
        for iseas in range(0,nseas):
            indloc = (indseas == iseas)
            templl = np.array(temploc[indloc])
            nev_allseas_temp[iseas,irad] = nev_allseas_temp[iseas,irad] + templl.shape[0]     
            yy, _ = np.histogram(templl,bins=binhist_temp)
            hist_allseas_temp[iseas,irad,:] = yy / dbhist

    nev_seas_temp = np.zeros((nseas))            
    temploc = np.concatenate((temp_all[0,0,iwet],temp_all[1,0,iwet],temp_all[2,0,iwet],temp_all[3,1,iwet],temp_all[0,-1,iwet],temp_all[1,-1,iwet],temp_all[2,-1,iwet],temp_all[3,-1,iwet]))
    ttloc = np.concatenate((tt_all[0,0,iwet],tt_all[1,0,iwet],tt_all[2,0,iwet],tt_all[3,1,iwet],tt_all[0,-1,iwet],tt_all[1,-1,iwet],tt_all[2,-1,iwet],tt_all[3,-1,iwet]))

    indseas = GetSeason(ttloc)
    for iseas in range(0,nseas):
        indloc = (indseas == iseas)
        templl = np.array(temploc[indloc])
        nev_seas_temp[iseas] = nev_seas_temp[iseas] + templl.shape[0]     
        yy, _ = np.histogram(templl,bins=binhist_temp)
        hist_seas_temp[iseas,:] = yy / dbhist
    
    
    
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
    
    for iseas in range(0,nseas):
        for irad in range(0,nrad):
            hist_allseas_temp[iseas,irad,:] = hist_allseas_temp[iseas,irad,:]/(nev_allseas_temp[iseas,0] + nev_allseas_temp[iseas,-1])
        hist_seas_temp[iseas,:] = hist_seas_temp[iseas,:] /  (nev_allseas_temp[iseas,0] + nev_allseas_temp[iseas,-1])
        
    
    
    hist_aaa_temp = hist_aaa_temp /  (len(temploc))
    
    del pr_all, td_all, temp_all, light_all, tt_all
        
        
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7" + fixbinstr + ".pickle",'wb') as f:
        pickle.dump([prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,
                     prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,
                     tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,
                     lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,
                     lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,
                     nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,
                     nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,
                     hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,
                     ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,
                     prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,
                     hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,
                     prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,
                     lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas],f)
            
            
            
