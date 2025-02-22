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
from matplotlib import cm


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


alpha = 0.065
Ra = 287.
g = 9.81
Cp = 1004.

created = False
iststr = sys.argv[1]
#iststr = "0"
if not(created):  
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
    rrid = rrid[indstrr]
    
    # Load CAPE
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/CAPE.pickle",'rb') as f:
        cape, = pickle.load(f)

    cape = cape[indstrr,:] 
    cape = cape[int(iststr),:]
    ntera = cape.shape[0]
    tt_era = np.zeros((ntera))
    tt_era[0] = ((datetime(2005,1,1,0) - datetime(1900,1,1,0)).total_seconds())/60.
    for it in range(1,ntera):
        tt_era[it] = tt_era[it-1] + 60
    # Load time and station infos
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7.pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)
            

    # Create and initialise arrays
    irad = 2
    iwet = 0
    nbins = ttb_temp[0,0,0].shape[0]
    deltat = 3 # hours before and 3 hours after extreme
    ntt = 2*deltat*6+2
    ntypes = 3
    
    pr_td = np.zeros((nbins),dtype='object')* np.nan
    td_td = np.zeros((nbins),dtype='object')* np.nan
    temp_td = np.zeros((nbins),dtype='object')* np.nan
    cape_td = np.zeros((nbins),dtype='object')* np.nan
    lon_td = np.zeros((nbins),dtype='object')* np.nan
    lat_td = np.zeros((nbins),dtype='object')* np.nan
    t_td = np.zeros((nbins),dtype='object')* np.nan


    for ibin in range(0,nbins):
        nevents = 0
        #for itype in range(0,ntypes):
        #    if np.array((istb_td[itype,irad,iwet][ibin] == istb_td[itype,irad,iwet][ibin])).all():
        #        ind = (np.mod(istb_td[itype,irad,iwet][ibin],nst) == int(iststr))
        #        nevents += int(np.sum(ind))
        if np.array((istallb_td[irad,iwet][ibin] == istallb_td[irad,iwet][ibin])).all():
            ind = (np.mod(istallb_td[irad,iwet][ibin],nst) == int(iststr))
            nevents += int(np.sum(ind))

        if (nevents>0):
            pr_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            td_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            temp_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            cape_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            lon_td[ibin] = np.zeros((nevents)) * np.nan
            lat_td[ibin] = np.zeros((nevents)) * np.nan
            t_td[ibin] = np.zeros((nevents)) * np.nan

        else:
            pr_td[ibin] = np.nan
            td_td[ibin] = np.nan
            temp_td[ibin] = np.nan
            cape_td[ibin] = np.nan
            lon_td[ibin] = np.nan
            lat_td[ibin] =  np.nan
            t_td[ibin] = np.nan


    for ist in range(int(iststr),int(iststr)+1):
        print(ist)
        idloc=stid[ist]
    
        # RR
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/rr10min_" + idloc + ".pickle",'rb') as f:
            rrlon,rrlat,rrid,rralt,rrts,rrte,pr,qn,dur,tt_rr = pickle.load(f)
        # T
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/t10min_" + idloc + ".pickle",'rb') as f:
            tlon,tlat,tidloc,talt,tts,tte,press,qn,temp,td,tt_t = pickle.load(f)

        lonloc = rrlon[-1]
        latloc = rrlat[-1]
        # for itype in range(0,ntypes):
        for ibin in range(0,nbins):
            if np.array((istallb_td[irad,iwet][ibin] == istallb_td[irad,iwet][ibin])).all():
                ind = (np.mod(istallb_td[irad,iwet][ibin],nst) == ist)
                nevents = int(np.sum(ind))
                if (nevents>0):
                    for ie in range(0,nevents):
                        ttloc = ttallb_td[irad,iwet][ibin][ind][ie] - 5 # center
                        t_td[ibin][ie] = ttloc
                        lon_td[ibin][ie] = lonloc
                        lat_td[ibin][ie] = latloc
                        # Td, Temp
                        mindt = np.amin(np.abs(tt_t-ttloc))
                        if (mindt == 0):
                            indt = np.argmin(np.abs(tt_t-ttloc))
                            if (indt>int(ntt/2) and indt < len(tt_t) - int(ntt/2)):
                                td_td[ibin][ie,:] = td[(indt-int(ntt/2)):(indt+int(ntt/2))]
                                temp_td[ibin][ie,:] = temp[(indt-int(ntt/2)):(indt+int(ntt/2))]
                        elif (mindt<10):
                            indt = np.argmin(np.abs(tt_t-ttloc))
                            if (indt>int(ntt/2)+1  and indt < len(tt_t) - int(ntt/2) -1):
                                ftd = interpolate.interp1d(tt_t[indt-(int(ntt/2)+1):indt+int(ntt/2)+1],td[indt-(int(ntt/2)+1):indt+int(ntt/2)+1])
                                td_td[ibin][ie,:] = ftd(np.arange(ttloc-10*int(ntt/2),ttloc+10*int(ntt/2),10))
                                ftemp = interpolate.interp1d(tt_t[indt-(int(ntt/2)+1):indt+int(ntt/2)+1],temp[indt-(int(ntt/2)+1):indt+int(ntt/2)+1])
                                temp_td[ibin][ie,:] = ftemp(np.arange(ttloc-10*int(ntt/2),ttloc+10*int(ntt/2),10))
                                        
                                # Pr
                                
                        mindt = np.amin(np.abs(tt_rr-5-ttloc))
                        if (mindt == 0):
                            indt = np.argmin(np.abs(tt_rr-ttloc-5))
                            if (indt>int(ntt/2) and indt < len(tt_rr) - int(ntt/2)):
                                pr_td[ibin][ie,:] = pr[(indt-int(ntt/2)):(indt+int(ntt/2))]
                            elif (mindt<10):
                                indt = np.argmin(np.abs(tt_rr-ttloc-5))
                                if (indt>int(ntt/2)+1  and indt < len(tt_rr) - int(ntt/2) -1):
                                    ftd = interpolate.interp1d(tt_rr[(indt-int(ntt/2)-1):(indt+int(ntt/2)+1)],pr[(indt-int(ntt/2)-1):(indt+int(ntt/2)+1)])
                                    pr_td[ibin][ie,:] = ftd(np.arange(ttloc-10*int(ntt/2),ttloc+10*int(ntt/2),10))
    
                                # CAPE
                                
                        mindt = np.amin(np.abs(tt_era-ttloc))
                        indt = np.argmin(np.abs(tt_era-ttloc))
                        if (indt>int(ntt/2)+1  and indt < len(tt_era) - int(ntt/2) -1):
                            ftd = interpolate.interp1d(tt_era[indt-int(ntt/2):indt+int(ntt/2)],cape[indt-int(ntt/2):indt+int(ntt/2)])
                            cape_td[ibin][ie,:] = ftd(np.arange(ttloc-10*int(ntt/2),ttloc+10*int(ntt/2),10))
    


    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/temporalextremes/temporalextremesv2_" + iststr + ".pickle",'wb') as f:
        pickle.dump([td_td,temp_td,pr_td,cape_td,lon_td,lat_td,t_td],f)
        
#concatenate
if 0:
        
    ntypes = 3
    nwet = 2
    nbins = 10
    deltat = 3 # hours before and 3 hours after extreme
    ntt = 2*deltat*6+2
    
    pr_td = np.zeros((nbins),dtype='object')
    td_td = np.zeros((nbins),dtype='object')
    temp_td = np.zeros((nbins),dtype='object')
    cape_td = np.zeros((nbins),dtype='object')
    lon_td = np.zeros((nbins),dtype='object')
    lat_td = np.zeros((nbins),dtype='object')
    t_td = np.zeros((nbins),dtype='object')

    nst = 519
    

    for ibin in range(0,nbins):
        td_td[ibin] = np.zeros((0,ntt))
        pr_td[ibin] = np.zeros((0,ntt))
        temp_td[ibin] = np.zeros((0,ntt))
        cape_td[ibin] = np.zeros((0,ntt))
        t_td[ibin] = np.zeros((0))
        lon_td[ibin] = np.zeros((0))
        lat_td[ibin] = np.zeros((0))

    
    for ist in range(0,nst):
        #print(ist)
        iststr = str(ist)
        try:
            with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/temporalextremes/temporalextremesv2_" + iststr + ".pickle",'rb') as f:
                tdl,templ,prl,capel,lonl,latl,tl = pickle.load(f)
            for ibin in range(0,nbins):
                if np.any(tdl[ibin] == tdl[ibin]):
                    nev = tdl[ibin].shape[0]
                    td_td[ibin] = np.concatenate((td_td[ibin],tdl[ibin]),axis=0)
                    pr_td[ibin] = np.concatenate((pr_td[ibin],prl[ibin]),axis=0)
                    temp_td[ibin] = np.concatenate((temp_td[ibin],templ[ibin]),axis=0)
                    cape_td[ibin] = np.concatenate((cape_td[ibin],capel[ibin]),axis=0)
                    t_td[ibin] = np.concatenate((t_td[ibin],tl[ibin]),axis=0)
                    lon_td[ibin] = np.concatenate((lon_td[ibin],lonl[ibin]),axis=0)
                    lat_td[ibin] = np.concatenate((lat_td[ibin],latl[ibin]),axis=0)
                    if (ibin == 9 and td_td[ibin].shape[0] == 2):
                        print(ist)
                    
                    
        except:
            #print(ist)
            pass

    
with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/temporalextremesv2.pickle",'wb') as f:
        pickle.dump([td_td,temp_td,pr_td,cape_td,lon_td,lat_td,t_td],f)
        
if 0:      
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/temporalextremesv2.pickle",'rb') as f:
        td_td,temp_td,pr_td,cape_td,lon_td,lat_td,t_td = pickle.load(f)   
    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7.pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)
            

    nbins = td_td.shape[0]
    ntt = td_td[0].shape[1]
    anomtd = np.zeros((nbins),dtype='object')
    tdmax = np.zeros((nbins),dtype='object')
    anomtemp = np.zeros((nbins),dtype='object')
    anomtemp_tdmax = np.zeros((nbins),dtype='object')
    time_tdmax = np.zeros((nbins),dtype='object')
    ttt = np.arange(-3-1./6.,3+1./6.,1./6.)

    for ibin in range(0,nbins):
        anomtemp_tdmax[ibin] = []
        tdmax[ibin] = []
        time_tdmax[ibin] = []


        tdloc = td_td[ibin]
        temploc = temp_td[ibin]
        nev = tdloc.shape[0]
        anomtd[ibin] = tdloc - (np.mean(tdloc,axis=1))[:,np.newaxis]
        anomtemp[ibin] = temploc - (np.mean(temploc,axis=1))[:,np.newaxis]

        for iev in range(0,nev):
            if np.all(np.isfinite(pr_td[ibin][iev,:])):
                inddry = np.where(np.logical_and(pr_td[ibin][iev,:] <= 0.1,np.arange(0,ntt)<int(0.5*ntt)))[0]
                indmaxtd = inddry[np.argmax(tdloc[iev,:][inddry])]
                tdmax[ibin].append(tdloc[iev,indmaxtd])
                anomtemp_tdmax[ibin].append(anomtemp[ibin][iev,indmaxtd])
                time_tdmax[ibin].append(ttt[indmaxtd])
            else:
                anomtemp_tdmax[ibin].append(np.nan)
                tdmax[ibin].append(np.nan)
                time_tdmax[ibin].append(np.nan)

        anomtemp_tdmax[ibin] = np.array(anomtemp_tdmax[ibin]) 
        tdmax[ibin] = np.array(tdmax[ibin]) 
        time_tdmax[ibin] = np.array(time_tdmax[ibin]) 

    ### Diurnal cycle ###
    dtdiu = 1 # hours
    hourdiu = np.arange(0,24,dtdiu)
    ndiu = len(hourdiu)
    pdfdiu = np.zeros((ndiu))
    for ibin in range(0,nbins):
        ttloc = ttallb_td[2,0][ibin]
        hourloc = np.mod(ttloc,24*60)/60
        for idiu in range(0,ndiu):
            indloc = np.logical_and(hourloc>=hourdiu[idiu],hourloc<=hourdiu[idiu]+dtdiu)
            pdfdiu[idiu] = pdfdiu[idiu] + np.sum(indloc)
    pdfdiu = pdfdiu / (dtdiu * np.sum(pdfdiu))
    
    
    
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Liberation Sans']
    plt.rcParams['font.size'] = 7
    
    
    f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,figsize=(8.45,(8.45/10)*6.))
    ## PLOT Time serie T     
    anomtempALL = np.concatenate((anomtemp),axis=0)
    time_tdmaxALL = np.concatenate((time_tdmax),axis=0)
    ax1.plot(ttt,np.nanmean(anomtempALL,axis=0),color='b')
    ax1.fill_between(ttt,np.nanmean(anomtempALL,axis=0)-np.nanstd(anomtempALL,axis=0),np.nanmean(anomtempALL,axis=0)+np.nanstd(anomtempALL,axis=0),color=[0.6,0.6,0.6],linewidth=1,label='_nolegend_')                 
    ax1.plot(ttt,np.nanmean(anomtempALL,axis=0)-np.nanstd(anomtempALL,axis=0),color=[0.4,0.4,0.4],linewidth=1.5,label='_nolegend_')
    ax1.plot(ttt,np.nanmean(anomtempALL,axis=0)+np.nanstd(anomtempALL,axis=0),color=[0.4,0.4,0.4],linewidth=1.5,label='_nolegend_')
    ax1.plot([0,0],[-7,7],'k')
    ax1.axis([-3,3,-6,6])
    ax1.set_ylabel('T anomaly ($\mathrm{^{o}}$C)')
    #ax1.set_xlabel('Time (h)')
    ax1.plot([np.nanmean(time_tdmaxALL)-np.nanstd(time_tdmaxALL), np.nanmean(time_tdmaxALL)+np.nanstd(time_tdmaxALL)],[-2.5,-2.5],'k')
    ax1.plot([np.nanmean(time_tdmaxALL)-np.nanstd(time_tdmaxALL),np.nanmean(time_tdmaxALL)-np.nanstd(time_tdmaxALL)],[-2.45,-2.55],'k')
    ax1.plot([np.nanmean(time_tdmaxALL)+np.nanstd(time_tdmaxALL),np.nanmean(time_tdmaxALL)+np.nanstd(time_tdmaxALL)],[-2.45,-2.55],'k')
    ax1.text(np.nanmean(time_tdmaxALL),-2.,"Td inflow",horizontalalignment='center')
    ax1.tick_params(top=True,right=True,labeltop=False,labelright=False,labelbottom=False, direction='in')
    ax1.text(-2.95,6.2,'a',fontweight='bold',fontsize=7)
    ## PLOT Anom DT distribution
    anomtemp_tdmaxALL = np.concatenate(anomtemp_tdmax)
    histDT,binDT = np.histogram(anomtemp_tdmaxALL,bins=np.arange(-5,12,1),density=True)
    bincDT = 0.5*(binDT[0:-1] + binDT[1:])
    ax2.plot(bincDT,histDT,color='b',label="All Td",linewidth=2)
    ax2.plot([0,0],[0,1],'k')
    ax2.axis([-5,11,0,0.22])
    ax2.set_xlabel('Surface temperature anomaly ($\mathrm{^{o}}$C)')
    ax2.set_ylabel('PDF ($\mathrm{^{o}}$C$^{-1}$)')
    #plt.legend(ncol = 3)
    ax2.tick_params(top=True,right=True,labeltop=False,labelright=False,direction='in')
    ax2.text(-4.8,0.224,'b',fontweight='bold',fontsize=7)
    ## PLOT Time serie Td
    anomtdALL = np.concatenate((anomtd),axis=0)
    time_tdmaxALL = np.concatenate((time_tdmax),axis=0)
    ax3.plot(ttt,np.nanmean(anomtdALL,axis=0),color='b')
    ax3.fill_between(ttt,np.nanmean(anomtdALL,axis=0)-np.nanstd(anomtdALL,axis=0),np.nanmean(anomtdALL,axis=0)+np.nanstd(anomtdALL,axis=0),color=[0.6,0.6,0.6],linewidth=1,label='_nolegend_')                 
    ax3.plot(ttt,np.nanmean(anomtdALL,axis=0)-np.nanstd(anomtdALL,axis=0),color=[0.4,0.4,0.4],linewidth=1.5,label='_nolegend_')
    ax3.plot(ttt,np.nanmean(anomtdALL,axis=0)+np.nanstd(anomtdALL,axis=0),color=[0.4,0.4,0.4],linewidth=1.5,label='_nolegend_')
    ax3.plot([0,0],[-7,7],'k')
    ax3.axis([-3,3,-3,3])
    ax3.set_ylabel('Td anomaly ($\mathrm{^{o}}$C)')
    ax3.set_xlabel('Time (h)')
    ax3.plot([np.nanmean(time_tdmaxALL)-np.nanstd(time_tdmaxALL), np.nanmean(time_tdmaxALL)+np.nanstd(time_tdmaxALL)],[-2.5,-2.5],'k')
    ax3.plot([np.nanmean(time_tdmaxALL)-np.nanstd(time_tdmaxALL),np.nanmean(time_tdmaxALL)-np.nanstd(time_tdmaxALL)],[-2.45,-2.55],'k')
    ax3.plot([np.nanmean(time_tdmaxALL)+np.nanstd(time_tdmaxALL),np.nanmean(time_tdmaxALL)+np.nanstd(time_tdmaxALL)],[-2.45,-2.55],'k')
    ax3.text(np.nanmean(time_tdmaxALL),-2.3,"Td inflow",horizontalalignment='center')
    ax3.tick_params(top=True,right=True,labeltop=False,labelright=False,direction='in')
    ax3.text(-2.95,3.1,'c',fontweight='bold',fontsize=7)
    # Diurnal cycle
    ax4.plot(hourdiu,pdfdiu,color='b',label="All Td",linewidth=2)
    ax4.axis([0,24,0,0.15])
    ax4.set_xlabel('Time UTC (h)')
    ax4.set_ylabel('PDF (h$^{-1}$)')
    ax4.set_yticks([0,0.05,0.1,0.15])
    #plt.legend(ncol = 3)
    ax4.tick_params(top=True,right=True,labeltop=False,labelright=False,direction='in')
    ax4.text(0.2,0.153,'d',fontweight='bold',fontsize=7)
    plt.subplots_adjust(hspace=0.25)
    plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/FigSupTimeSeries_Article.pdf',bbox_inches='tight',dpi=300)

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    ibin = 0
    cmap = cm.coolwarm
    plt.figure(figsize=(6,4))
    plt.plot(ttt,np.nanmean(anomtd[ibin][:,:],axis=0),color=cmap(ibin*255/nbins)[0:3],label="Td = " + str(round(np.nanmean(tdmax[ibin]),2)))
    plt.fill_between(ttt,np.nanmean(anomtd[ibin][:,:],axis=0)- np.nanstd(anomtd[ibin][:,:],axis=0),np.nanmean(anomtd[ibin][:,:],axis=0)+ np.nanstd(anomtd[ibin][:,:],axis=0),color=[0.6,0.6,0.6],linewidth=1,label='_nolegend_')  
    plt.plot(ttt,np.nanmean(anomtd[ibin][:,:],axis=0)- np.nanstd(anomtd[ibin][:,:],axis=0),color=[0.4,0.4,0.4],linewidth=1.5,label='_nolegend_')
    plt.plot(ttt,np.nanmean(anomtd[ibin][:,:],axis=0)+ np.nanstd(anomtd[ibin][:,:],axis=0),color=[0.4,0.4,0.4],linewidth=1.5,label='_nolegend_')
    plt.plot([0,0],[-5,5],'k')
    plt.axis([-3,3,-4,4])
    plt.legend()
    plt.ylabel('Td anomaly ($\mathrm{^{o}C}$)')
    plt.xlabel('Time (h)')
    plt.plot([np.nanmean(time_tdmax[ibin])-np.nanstd(time_tdmax[ibin]), np.nanmean(time_tdmax[ibin])+np.nanstd(time_tdmax[ibin])],[-2.5,-2.5],'k')
    plt.plot([np.nanmean(time_tdmax[ibin])-np.nanstd(time_tdmax[ibin]),np.nanmean(time_tdmax[ibin])-np.nanstd(time_tdmax[ibin])],[-2.45,-2.55],'k')
    plt.plot([np.nanmean(time_tdmax[ibin])+np.nanstd(time_tdmax[ibin]),np.nanmean(time_tdmax[ibin])+np.nanstd(time_tdmax[ibin])],[-2.45,-2.55],'k')
    plt.text(np.nanmean(time_tdmax[ibin]),-2.3,"Td max",horizontalalignment='center')
    ax = plt.gca()
    ax.tick_params(top=True,right=True,labeltop=False,labelright=False,direction='in')

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    ntypes = td_td.shape[0]    
    nwet = td_td.shape[1] 
    nbins = td_td.shape[2] 
    ntt = td_td[0,0,0].shape[1] 



    pr_tdm = np.zeros((ntypes,nwet,nbins,ntt,3)) * np.nan
    td_tdm = np.zeros((ntypes,nwet,nbins,ntt,3))* np.nan
    temp_tdm = np.zeros((ntypes,nwet,nbins,ntt,3))* np.nan
    cape_tdm = np.zeros((ntypes,nwet,nbins,ntt,3))* np.nan
    prG_tdm = np.zeros((ntypes,nwet,nbins,ntt,3))* np.nan
    nsamples_td = np.zeros((ntypes,nwet,nbins))* np.nan


    perc = 50
    
    for itype in range(0,ntypes):
        for iwet in range(0,nwet):
            for ibin in range(0,nbins):
                nsamples_td[itype,iwet,ibin] = len(td_td[itype,iwet,ibin][:,0])
                nsamples_temp[itype,iwet,ibin] = len(td_temp[itype,iwet,ibin][:,0])
                
                if (nsamples_td[itype,iwet,ibin]>0):
                    for itt in range(0,ntt):
                        percup = min(100,100.*(nsamples_td[itype,iwet,ibin]*perc/100. + 1.96*np.sqrt(nsamples_td[itype,iwet,ibin]*perc*(1-perc/100.)/100.))/(nsamples_td[itype,iwet,ibin]))
                        perclow = max(0,100.*(nsamples_td[itype,iwet,ibin]*perc/100. - 1.96*np.sqrt(nsamples_td[itype,iwet,ibin]*perc*(1-perc/100.)/100.))/(nsamples_td[itype,iwet,ibin]))
                        td_tdm[itype,iwet,ibin,itt,0] = np.nanpercentile(td_td[itype,iwet,ibin][:,itt],perclow)
                        td_tdm[itype,iwet,ibin,itt,1] = np.nanpercentile(td_td[itype,iwet,ibin][:,itt],perc)
                        td_tdm[itype,iwet,ibin,itt,2] = np.nanpercentile(td_td[itype,iwet,ibin][:,itt],percup)
                        pr_tdm[itype,iwet,ibin,itt,0] = np.nanpercentile(pr_td[itype,iwet,ibin][:,itt],perclow)
                        pr_tdm[itype,iwet,ibin,itt,1] = np.nanpercentile(pr_td[itype,iwet,ibin][:,itt],perc)
                        pr_tdm[itype,iwet,ibin,itt,2] = np.nanpercentile(pr_td[itype,iwet,ibin][:,itt],percup)
                        prG_tdm[itype,iwet,ibin,itt,0] = np.nanpercentile(prG_td[itype,iwet,ibin][:,itt],perclow)
                        prG_tdm[itype,iwet,ibin,itt,1] = np.nanpercentile(prG_td[itype,iwet,ibin][:,itt],perc)
                        prG_tdm[itype,iwet,ibin,itt,2] = np.nanpercentile(prG_td[itype,iwet,ibin][:,itt],percup)
                        cape_tdm[itype,iwet,ibin,itt,0] = np.nanpercentile(cape_td[itype,iwet,ibin][:,itt],perclow)
                        cape_tdm[itype,iwet,ibin,itt,1] = np.nanpercentile(cape_td[itype,iwet,ibin][:,itt],perc)
                        cape_tdm[itype,iwet,ibin,itt,2] = np.nanpercentile(cape_td[itype,iwet,ibin][:,itt],percup)                
                        temp_tdm[itype,iwet,ibin,itt,0] = np.nanpercentile(temp_td[itype,iwet,ibin][:,itt],perclow)
                        temp_tdm[itype,iwet,ibin,itt,1] = np.nanpercentile(temp_td[itype,iwet,ibin][:,itt],perc)
                        temp_tdm[itype,iwet,ibin,itt,2] = np.nanpercentile(temp_td[itype,iwet,ibin][:,itt],percup)       
                    dur_tdm[itype,iwet,ibin,0] = np.nanpercentile(dur_td[itype,iwet,ibin][:],perclow)
                    dur_tdm[itype,iwet,ibin,1] = np.nanpercentile(dur_td[itype,iwet,ibin][:],perc)
                    dur_tdm[itype,iwet,ibin,2] = np.nanpercentile(dur_td[itype,iwet,ibin][:],percup)       

                if (nsamples_td[itype,iwet,ibin]>0):
                    for itt in range(0,ntt):
                        percup = min(100,100.*(nsamples_temp[itype,iwet,ibin]*perc/100. + 1.96*np.sqrt(nsamples_temp[itype,iwet,ibin]*perc*(1-perc/100.)/100.))/(nsamples_temp[itype,iwet,ibin]))
                        perclow = max(0,100.*(nsamples_temp[itype,iwet,ibin]*perc/100. - 1.96*np.sqrt(nsamples_temp[itype,iwet,ibin]*perc*(1-perc/100.)/100.))/(nsamples_temp[itype,iwet,ibin]))
                        td_tempm[itype,iwet,ibin,itt,0] = np.nanpercentile(td_temp[itype,iwet,ibin][:,itt],perclow)
                        td_tempm[itype,iwet,ibin,itt,1] = np.nanpercentile(td_temp[itype,iwet,ibin][:,itt],perc)
                        td_tempm[itype,iwet,ibin,itt,2] = np.nanpercentile(td_temp[itype,iwet,ibin][:,itt],percup)
                        pr_tempm[itype,iwet,ibin,itt,0] = np.nanpercentile(pr_temp[itype,iwet,ibin][:,itt],perclow)
                        pr_tempm[itype,iwet,ibin,itt,1] = np.nanpercentile(pr_temp[itype,iwet,ibin][:,itt],perc)
                        pr_tempm[itype,iwet,ibin,itt,2] = np.nanpercentile(pr_temp[itype,iwet,ibin][:,itt],percup)
                        prG_tempm[itype,iwet,ibin,itt,0] = np.nanpercentile(prG_temp[itype,iwet,ibin][:,itt],perclow)
                        prG_tempm[itype,iwet,ibin,itt,1] = np.nanpercentile(prG_temp[itype,iwet,ibin][:,itt],perc)
                        prG_tempm[itype,iwet,ibin,itt,2] = np.nanpercentile(prG_temp[itype,iwet,ibin][:,itt],percup)
                        cape_tempm[itype,iwet,ibin,itt,0] = np.nanpercentile(cape_temp[itype,iwet,ibin][:,itt],perclow)
                        cape_tempm[itype,iwet,ibin,itt,1] = np.nanpercentile(cape_temp[itype,iwet,ibin][:,itt],perc)
                        cape_tempm[itype,iwet,ibin,itt,2] = np.nanpercentile(cape_temp[itype,iwet,ibin][:,itt],percup)                
                        temp_tempm[itype,iwet,ibin,itt,0] = np.nanpercentile(temp_temp[itype,iwet,ibin][:,itt],perclow)
                        temp_tempm[itype,iwet,ibin,itt,1] = np.nanpercentile(temp_temp[itype,iwet,ibin][:,itt],perc)
                        temp_tempm[itype,iwet,ibin,itt,2] = np.nanpercentile(temp_temp[itype,iwet,ibin][:,itt],percup)
                    dur_tempm[itype,iwet,ibin,0] = np.nanpercentile(dur_temp[itype,iwet,ibin][:],perclow)
                    dur_tempm[itype,iwet,ibin,1] = np.nanpercentile(dur_temp[itype,iwet,ibin][:],perc)
                    dur_tempm[itype,iwet,ibin,2] = np.nanpercentile(dur_temp[itype,iwet,ibin][:],percup)   

    ### Td ALL
    iwet = 0
    ibin0 = 3
    ibin1 = 8
    tt = np.arange(-3,3,1./6.)
    
    f, ((ax1, ax2, ax3),(ax4, ax5, ax6),(ax7, ax8, ax9))= plt.subplots(3,3,figsize=(12,8))

    itype=0
    ax1.fill_between(tt,pr_tdm[itype,iwet,ibin0,:,0],pr_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax1.plot(tt,pr_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax1.plot(tt,pr_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax1.plot(tt,pr_tdm[itype,iwet,ibin0,:,1],'b')

    ax1.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax1.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax1.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax1.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')
    ax1.set_title("Strat.")
    ax1.set_ylabel("Precipitation (mm)")
    ax1.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
    ax1.set_ylim([-0.2,8])

    ax4.fill_between(tt,temp_tdm[itype,iwet,ibin0,:,0],temp_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax4.plot(tt,temp_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax4.plot(tt,temp_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax4.plot(tt,temp_tdm[itype,iwet,ibin0,:,1],'b')

    ax4.fill_between(tt,temp_tdm[itype,iwet,ibin1,:,0],temp_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax4.plot(tt,temp_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax4.plot(tt,temp_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax4.plot(tt,temp_tdm[itype,iwet,ibin1,:,1],'r')
    ax4.set_ylabel("Temperature ($\mathrm{^{o}C}$)")
    ax4.set_ylim([4,13])
    ax4.set_yticks([4,7,10,13])
    #ax4.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])

    ax7.fill_between(tt,td_tdm[itype,iwet,ibin0,:,0],td_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax7.plot(tt,td_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax7.plot(tt,td_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax7.plot(tt,td_tdm[itype,iwet,ibin0,:,1],'b')

    ax7.fill_between(tt,td_tdm[itype,iwet,ibin1,:,0],td_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax7.plot(tt,td_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax7.plot(tt,td_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax7.plot(tt,td_tdm[itype,iwet,ibin1,:,1],'r')
    ax7.set_ylabel("DP Temperature ($\mathrm{^{o}C}$)")
    ax7.set_xlabel("Time (h)")
    #ax7.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
    
    itype=1
    ax2.fill_between(tt,pr_tdm[itype,iwet,ibin0,:,0],pr_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax2.plot(tt,pr_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax2.plot(tt,pr_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax2.plot(tt,pr_tdm[itype,iwet,ibin0,:,1],'b')

    ax2.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax2.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax2.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax2.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')
    ax2.set_title("IConv.")
    ax2.set_ylim([-0.2,8])
    ax2.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
 
    ax5.fill_between(tt,temp_tdm[itype,iwet,ibin0,:,0],temp_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax5.plot(tt,temp_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax5.plot(tt,temp_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax5.plot(tt,temp_tdm[itype,iwet,ibin0,:,1],'b')

    ax5.fill_between(tt,temp_tdm[itype,iwet,ibin1,:,0],temp_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax5.plot(tt,temp_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax5.plot(tt,temp_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax5.plot(tt,temp_tdm[itype,iwet,ibin1,:,1],'r')
    #ax5.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
    ax5.set_ylim([10,25])
    ax5.set_yticks([10,15,20,25])

    
    ax8.fill_between(tt,td_tdm[itype,iwet,ibin0,:,0],td_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax8.plot(tt,td_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax8.plot(tt,td_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax8.plot(tt,td_tdm[itype,iwet,ibin0,:,1],'b')

    ax8.fill_between(tt,td_tdm[itype,iwet,ibin1,:,0],td_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax8.plot(tt,td_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax8.plot(tt,td_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax8.plot(tt,td_tdm[itype,iwet,ibin1,:,1],'r')
    #ax8.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10.)])
 
    ax8.set_xlabel("Time (h)")
 
    itype=2
    ax3.fill_between(tt,pr_tdm[itype,iwet,ibin0,:,0],pr_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax3.plot(tt,pr_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax3.plot(tt,pr_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax3.plot(tt,pr_tdm[itype,iwet,ibin0,:,1],'b')

    ax3.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax3.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax3.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax3.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')
    ax3.set_title("MCS")
    ax3.set_ylim([-0.2,8])
    ax3.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
       
    ax6.fill_between(tt,temp_tdm[itype,iwet,ibin0,:,0],temp_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax6.plot(tt,temp_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax6.plot(tt,temp_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax6.plot(tt,temp_tdm[itype,iwet,ibin0,:,1],'b')

    ax6.fill_between(tt,temp_tdm[itype,iwet,ibin1,:,0],temp_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax6.plot(tt,temp_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax6.plot(tt,temp_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax6.plot(tt,temp_tdm[itype,iwet,ibin1,:,1],'r')
    #ax6.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
    ax6.set_ylim([10,25])
    ax6.set_yticks([10,15,20,25])

    ax9.fill_between(tt,td_tdm[itype,iwet,ibin0,:,0],td_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
    ax9.plot(tt,td_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
    ax9.plot(tt,td_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
    ax9.plot(tt,td_tdm[itype,iwet,ibin0,:,1],'b')

    ax9.fill_between(tt,td_tdm[itype,iwet,ibin1,:,0],td_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
    ax9.plot(tt,td_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
    ax9.plot(tt,td_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
    ax9.plot(tt,td_tdm[itype,iwet,ibin1,:,1],'r')
    ax9.set_ylim([9,17])
    #ax9.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
    ax9.set_xlabel("Time (h)")
    plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TemporalExt_all.png',bbox_inches='tight',dpi=300)

ibin0=7
ibin1 = 9
iwet = 0
itype = 4
#for ibin in range(0,nbins):
#    #plt.fill_between(tt,pr_tdm[itype,iwet,ibin,:,0],pr_tdm[itype,iwet,ibin,:,2],color=[0.8,0.8,1],linewidth=1)
#    #plt.plot(tt,pr_tdm[itype,iwet,ibin,:,0],'b',linewidth=0.5,label='_nolegend_')
#    #plt.plot(tt,pr_tdm[itype,iwet,ibin,:,2],'b',linewidth=0.5,label='_nolegend_')
#    yloc = np.copy(pr_tdm[itype,iwet,ibin,:,1])
#    yloc[yloc==0] = 0.005
#    plt.plot(tt,yloc,color=[ibin/10,0,(10-ibin)/10])
ibin = 0
yloc = np.copy(pr_tdm[itype,iwet,ibin,:,1])
yloc[yloc==0] = 0.005
ylocinf = np.copy(pr_tdm[itype,iwet,ibin,:,0])
ylocinf[ylocinf==0] = 0.005
ylocsup = np.copy(pr_tdm[itype,iwet,ibin,:,2])
ylocsup[ylocsup==0] = 0.005
plt.plot(tt,yloc,color=[0,0,1],label= "Td = " + str(int(tdb[itype,iwet][ibin]*10)/10.) + " $\mathrm{^{o}C}$",marker='.',linewidth=2) 
plt.fill_between(tt,ylocinf,ylocsup,color=[0.8,0.8,1],linewidth=1)
plt.plot(tt,ylocinf,color = [0.,0.,1],linewidth=0.5,label='_nolegend_')
plt.plot(tt,ylocsup,color = [0.,0.,1],linewidth=0.5,label='_nolegend_')
ibin = 6
yloc = np.copy(pr_tdm[itype,iwet,ibin,:,1])
yloc[yloc==0] = 0.005
ylocinf = np.copy(pr_tdm[itype,iwet,ibin,:,0])
ylocinf[ylocinf==0] = 0.005
ylocsup = np.copy(pr_tdm[itype,iwet,ibin,:,2])
ylocsup[ylocsup==0] = 0.005
plt.plot(tt,yloc,color=[1,0.5,0],label= "Td = " + str(int(tdb[itype,iwet][ibin]*10)/10.) + " $\mathrm{^{o}C}$",marker='.',linewidth=2) 
plt.fill_between(tt,ylocinf,ylocsup,color=[1,1,0.8],linewidth=1)
plt.plot(tt,ylocinf,color = [1,0.5,0.],linewidth=0.5,label='_nolegend_')
plt.plot(tt,ylocsup,color = [1,0.5,0.],linewidth=0.5,label='_nolegend_')
#plt.semilogy(tdb_ext[6,iwet][:,-2],60*prb_td[6,iwet][:,-2,0],color = [0.4,0.05,0.4],linewidth=0.5,label='_nolegend_')
ibin = 9
yloc = np.copy(pr_tdm[itype,iwet,ibin,:,1])
yloc[yloc==0] = 0.005
ylocinf = np.copy(pr_tdm[itype,iwet,ibin,:,0])
ylocinf[ylocinf==0] = 0.005
ylocsup = np.copy(pr_tdm[itype,iwet,ibin,:,2])
ylocsup[ylocsup==0] = 0.005
plt.plot(tt,yloc,color=[1,0,0],label= "Td = " + str(int(tdb[itype,iwet][ibin]*10)/10.) + " $\mathrm{^{o}C}$",marker='.',linewidth=2) 
plt.fill_between(tt,ylocinf,ylocsup,color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,ylocinf,color = [1,0.,0.],linewidth=0.5,label='_nolegend_')
plt.plot(tt,ylocsup,color = [1,0.,0.],linewidth=0.5,label='_nolegend_')
plt.xlim(-1.,3)
plt.xlabel('Time (h)')
plt.ylabel('Precipitation (mm/10 min)')
plt.yscale('log')
plt.legend()
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TemporalExt_PrMCS.png',bbox_inches='tight',dpi=300)


plt.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')

plt.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')



ibin0=3
ibin1 = 6
plt.fill_between(tt,temp_tdm[itype,iwet,ibin0,:,0],temp_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
plt.plot(tt,temp_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin0,:,1],'b')

plt.fill_between(tt,temp_tdm[itype,iwet,ibin1,:,0],temp_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,temp_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin1,:,1],'r')


ibin0=3
ibin1 = 9
plt.fill_between(tt,td_tdm[itype,iwet,ibin0,:,0],td_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
plt.plot(tt,td_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin0,:,1],'b')

plt.fill_between(tt,td_tdm[itype,iwet,ibin1,:,0],td_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,td_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin1,:,1],'r')


# Duration
itype = 0
iwet = 0
plt.fill_between(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,0],dur_tdm[itype,iwet,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,1],'r')

itype = 1
iwet = 0
plt.fill_between(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,0],dur_tdm[itype,iwet,:,2],color=[0.8,0.8,1],linewidth=1)
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,0],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,2],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,1],'b')

itype = 2
iwet = 0
plt.fill_between(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,0],dur_tdm[itype,iwet,:,2],color=[1,0.8,1],linewidth=1)
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,0],'m',linewidth=0.5,label='_nolegend_')
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,2],'m',linewidth=0.5,label='_nolegend_')
plt.plot(tdb[itype,iwet][:],dur_tdm[itype,iwet,:,1],'m')


# Correct Td vs P
tempCC = np.array([-2,26])
iwet = 0
itype = 2

f = plt.figure(figsize=(5,4))
ax=f.add_axes([0.1,0.1,0.9,0.9])

#plt.semilogy(tdb_ext[0,iwet][:,1],60*prb_td[0,iwet][:,-2,1],'r',linewidth=2)
#plt.fill_between(tdb_ext[0,iwet][:,1],60*prb_td[0,iwet][:,-2,0],60*prb_td[0,iwet][:,-2,2],color=[1,0.8,0.8],linewidth=1)
#plt.semilogy(tdb_ext[0,iwet][:,1],60*prb_td[0,iwet][:,-2,2],'r',linewidth=0.5,label='_nolegend_')
#plt.semilogy(tdb_ext[0,iwet][:,1],60*prb_td[0,iwet][:,-2,0],'r',linewidth=0.5,label='_nolegend_')

plt.plot(tdb_ext[0,iwet][:,1],np.sum(pr_tdm[0,iwet,:,:,1],axis=1),'r',marker='.',linewidth=2)
plt.fill_between(tdb_ext[0,iwet][:,1],np.sum(pr_tdm[0,iwet,:,:,0],axis=1),np.sum(pr_tdm[0,iwet,:,:,2],axis=1),color=[1,0.8,0.8],linewidth=1)
plt.semilogy(tdb_ext[0,iwet][:,1],np.sum(pr_tdm[0,iwet,:,:,2],axis=1),'r',linewidth=0.5,label='_nolegend_')
plt.semilogy(tdb_ext[0,iwet][:,1],np.sum(pr_tdm[0,iwet,:,:,0],axis=1),'r',linewidth=0.5,label='_nolegend_')

#plt.semilogy(tdb_ext[1,iwet],60*prb_td[1,iwet][:,-2,1],'b',linewidth=2)
#plt.fill_between(tdb_ext[1,iwet],60*prb_td[1,iwet][:,-2,0],60*prb_td[1,iwet][:,-2,2],color=[0.8,0.8,1],linewidth=1)
#plt.semilogy(tdb_ext[1,iwet],60*prb_td[1,iwet][:,-2,2],'b',linewidth=0.5,label='_nolegend_')
#plt.semilogy(tdb_ext[1,iwet],60*prb_td[1,iwet][:,-2,0],'b',linewidth=0.5,label='_nolegend_')

plt.plot(tdb_ext[1,iwet][:,1],np.sum(pr_tdm[1,iwet,:,:,1],axis=1),'b',marker='.',linewidth=2)
plt.fill_between(tdb_ext[1,iwet][:,1],np.sum(pr_tdm[1,iwet,:,:,0],axis=1),np.sum(pr_tdm[1,iwet,:,:,2],axis=1),color=[0.8,0.8,1],linewidth=1)
plt.semilogy(tdb_ext[1,iwet][:,1],np.sum(pr_tdm[1,iwet,:,:,2],axis=1),'b',linewidth=0.5,label='_nolegend_')
plt.semilogy(tdb_ext[1,iwet][:,1],np.sum(pr_tdm[1,iwet,:,:,0],axis=1),'b',linewidth=0.5,label='_nolegend_')

#plt.semilogy(tdb_ext[4,iwet],60*prb_td[4,iwet][:,-2,1],'m',linewidth=2)  
#plt.fill_between(tdb_ext[4,iwet],60*prb_td[4,iwet][:,-2,0],60*prb_td[4,iwet][:,-2,2],color=[1,0.8,1],linewidth=1)
#plt.semilogy(tdb_ext[4,iwet],60*prb_td[4,iwet][:,-2,2],'m',linewidth=0.5,label='_nolegend_')
#plt.semilogy(tdb_ext[4,iwet],60*prb_td[4,iwet][:,-2,0],'m',linewidth=0.5,label='_nolegend_')
itype=4
plt.plot(tdb_ext[itype,iwet][:,1],np.sum(pr_tdm[itype,iwet,:,:,1],axis=1),'m',marker='.',linewidth=2)
plt.fill_between(tdb_ext[itype,iwet][:,1],np.sum(pr_tdm[itype,iwet,:,:,0],axis=1),np.sum(pr_tdm[itype,iwet,:,:,2],axis=1),color=[1,0.8,1],linewidth=1)
plt.semilogy(tdb_ext[itype,iwet][:,1],np.sum(pr_tdm[itype,iwet,:,:,2],axis=1),'m',linewidth=0.5,label='_nolegend_')
plt.semilogy(tdb_ext[itype,iwet][:,1],np.sum(pr_tdm[itype,iwet,:,:,0],axis=1),'m',linewidth=0.5,label='_nolegend_')

#plt.semilogy(tdallb[iwet],60*prallb_td[iwet][:,-2,1],'k',linewidth=2)  
#plt.fill_between(tdallb[iwet],60*prallb_td[iwet][:,-2,0],60*prallb_td[iwet][:,-2,2],color=[0.8,0.8,0.8],linewidth=1)
#plt.semilogy(tdallb[iwet],60*prallb_td[iwet][:,-2,0],'k',linewidth=0.5,label='_nolegend_')
#plt.semilogy(tdallb[iwet],60*prallb_td[iwet][:,-2,2],'k',linewidth=0.5,label='_nolegend_')


plt.semilogy(tempCC,0.625*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
plt.semilogy(tempCC,1.25*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
plt.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
plt.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
plt.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
plt.yscale('log')
plt.ylim([2,30])
plt.xlim([0,20])
plt.ylabel('Precipitation (mm)')
plt.xlabel('Dew point temperature (C)')
plt.text(17,9,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
plt.text(1,13.5,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_formatter(ScalarFormatter())
ax.set_yticks([2,5,10,20])
#ax.set_yticklabels(yticklab) 
ax.set_yticklabels("",minor=True)    
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax.legend(["Strat.", "IConv.", "MCS"],loc=4)
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TdvsP99_event.png',bbox_inches='tight',dpi=300)




### Temp ALL
iwet = 0
ibin0 = 3
ibin1 = 8
tt = np.arange(-3,3,1./6.)

f, ((ax1, ax2, ax3),(ax4, ax5, ax6),(ax7, ax8, ax9))= plt.subplots(3,3,figsize=(12,8))

itype=0
ax1.fill_between(tt,pr_tempm[itype,iwet,ibin0,:,0],pr_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax1.plot(tt,pr_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax1.plot(tt,pr_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax1.plot(tt,pr_tempm[itype,iwet,ibin0,:,1],'b')

ax1.fill_between(tt,pr_tempm[itype,iwet,ibin1,:,0],pr_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax1.plot(tt,pr_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax1.plot(tt,pr_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax1.plot(tt,pr_tempm[itype,iwet,ibin1,:,1],'r')
ax1.set_title("Strat.")
ax1.set_ylabel("Precipitation (mm)")
ax1.legend(["Temp: " + str(int(tempb[itype,iwet][ibin0]*10)/10), "Temp: " + str(int(tempb[itype,iwet][ibin1]*10)/10)])
ax1.set_ylim([-0.2,8])

ax4.fill_between(tt,temp_tempm[itype,iwet,ibin0,:,0],temp_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax4.plot(tt,temp_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax4.plot(tt,temp_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax4.plot(tt,temp_tempm[itype,iwet,ibin0,:,1],'b')

ax4.fill_between(tt,temp_tempm[itype,iwet,ibin1,:,0],temp_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax4.plot(tt,temp_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax4.plot(tt,temp_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax4.plot(tt,temp_tempm[itype,iwet,ibin1,:,1],'r')
ax4.set_ylabel("Temperature ($\mathrm{^{o}C}$)")
ax4.set_ylim([4,13])
ax4.set_yticks([4,7,10,13])
#ax4.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])

ax7.fill_between(tt,td_tempm[itype,iwet,ibin0,:,0],td_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax7.plot(tt,td_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax7.plot(tt,td_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax7.plot(tt,td_tempm[itype,iwet,ibin0,:,1],'b')

ax7.fill_between(tt,td_tempm[itype,iwet,ibin1,:,0],td_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax7.plot(tt,td_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax7.plot(tt,td_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax7.plot(tt,td_tempm[itype,iwet,ibin1,:,1],'r')
ax7.set_ylabel("DP Temperature ($\mathrm{^{o}C}$)")
ax7.set_xlabel("Time (h)")
#ax7.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])

itype=1
ax2.fill_between(tt,pr_tempm[itype,iwet,ibin0,:,0],pr_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax2.plot(tt,pr_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax2.plot(tt,pr_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax2.plot(tt,pr_tempm[itype,iwet,ibin0,:,1],'b')

ax2.fill_between(tt,pr_tempm[itype,iwet,ibin1,:,0],pr_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax2.plot(tt,pr_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax2.plot(tt,pr_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax2.plot(tt,pr_tempm[itype,iwet,ibin1,:,1],'r')
ax2.set_title("IConv.")
ax2.set_ylim([-0.2,8])
ax2.legend(["Temp: " + str(int(tempb[itype,iwet][ibin0]*10)/10), "Temp: " + str(int(tempb[itype,iwet][ibin1]*10)/10)])
 
ax5.fill_between(tt,temp_tempm[itype,iwet,ibin0,:,0],temp_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax5.plot(tt,temp_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax5.plot(tt,temp_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax5.plot(tt,temp_tempm[itype,iwet,ibin0,:,1],'b')

ax5.fill_between(tt,temp_tempm[itype,iwet,ibin1,:,0],temp_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax5.plot(tt,temp_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax5.plot(tt,temp_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax5.plot(tt,temp_tempm[itype,iwet,ibin1,:,1],'r')
#ax5.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
ax5.set_ylim([10,25])
ax5.set_yticks([10,15,20,25])


ax8.fill_between(tt,td_tempm[itype,iwet,ibin0,:,0],td_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax8.plot(tt,td_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax8.plot(tt,td_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax8.plot(tt,td_tempm[itype,iwet,ibin0,:,1],'b')

ax8.fill_between(tt,td_tempm[itype,iwet,ibin1,:,0],td_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax8.plot(tt,td_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax8.plot(tt,td_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax8.plot(tt,td_tempm[itype,iwet,ibin1,:,1],'r')
#ax8.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10.)])
 
ax8.set_xlabel("Time (h)")
 
itype=2
ax3.fill_between(tt,pr_tempm[itype,iwet,ibin0,:,0],pr_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax3.plot(tt,pr_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax3.plot(tt,pr_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax3.plot(tt,pr_tempm[itype,iwet,ibin0,:,1],'b')

ax3.fill_between(tt,pr_tempm[itype,iwet,ibin1,:,0],pr_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax3.plot(tt,pr_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax3.plot(tt,pr_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax3.plot(tt,pr_tempm[itype,iwet,ibin1,:,1],'r')
ax3.set_title("MCS")
ax3.set_ylim([-0.2,8])
ax3.legend(["Temp: " + str(int(tempb[itype,iwet][ibin0]*10)/10), "Temp: " + str(int(tempb[itype,iwet][ibin1]*10)/10)])
   
ax6.fill_between(tt,temp_tempm[itype,iwet,ibin0,:,0],temp_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax6.plot(tt,temp_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax6.plot(tt,temp_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax6.plot(tt,temp_tempm[itype,iwet,ibin0,:,1],'b')

ax6.fill_between(tt,temp_tempm[itype,iwet,ibin1,:,0],temp_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax6.plot(tt,temp_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax6.plot(tt,temp_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax6.plot(tt,temp_tempm[itype,iwet,ibin1,:,1],'r')
#ax6.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
ax6.set_ylim([10,25])
ax6.set_yticks([10,15,20,25])

ax9.fill_between(tt,td_tempm[itype,iwet,ibin0,:,0],td_tempm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
ax9.plot(tt,td_tempm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
ax9.plot(tt,td_tempm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
ax9.plot(tt,td_tempm[itype,iwet,ibin0,:,1],'b')

ax9.fill_between(tt,td_tempm[itype,iwet,ibin1,:,0],td_tempm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
ax9.plot(tt,td_tempm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
ax9.plot(tt,td_tempm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
ax9.plot(tt,td_tempm[itype,iwet,ibin1,:,1],'r')
ax9.set_ylim([9,17])
#ax9.legend(["Td: " + str(int(tdb[itype,iwet][ibin0]*10)/10), "Td: " + str(int(tdb[itype,iwet][ibin1]*10)/10)])
ax9.set_xlabel("Time (h)")
#plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TemporalExt_alltemp.png',bbox_inches='tight',dpi=300)

ibin0=7
ibin1 = 9
iwet = 0
itype = 2
for ibin in range(0,nbins):
    #plt.fill_between(tt,pr_tdm[itype,iwet,ibin,:,0],pr_tdm[itype,iwet,ibin,:,2],color=[0.8,0.8,1],linewidth=1)
    #plt.plot(tt,pr_tdm[itype,iwet,ibin,:,0],'b',linewidth=0.5,label='_nolegend_')
    #plt.plot(tt,pr_tdm[itype,iwet,ibin,:,2],'b',linewidth=0.5,label='_nolegend_')
    yloc = np.copy(pr_tempm[itype,iwet,ibin,:,1])
    yloc[yloc==0] = 0.005
    plt.plot(tt,yloc,color=[ibin/10,0,(10-ibin)/10])
plt.xlim(-3,3)
plt.xlabel('Time (h)')
plt.ylabel('Precipitation (mm /10 min)')
plt.yscale('log')
plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/TemporalExt_PrMCSTemp.png',bbox_inches='tight',dpi=300)


plt.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')

plt.fill_between(tt,pr_tdm[itype,iwet,ibin1,:,0],pr_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,pr_tdm[itype,iwet,ibin1,:,1],'r')



ibin0=3
ibin1 = 6
plt.fill_between(tt,temp_tdm[itype,iwet,ibin0,:,0],temp_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
plt.plot(tt,temp_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin0,:,1],'b')

plt.fill_between(tt,temp_tdm[itype,iwet,ibin1,:,0],temp_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,temp_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,temp_tdm[itype,iwet,ibin1,:,1],'r')



ibin0=3
ibin1 = 9
plt.fill_between(tt,td_tdm[itype,iwet,ibin0,:,0],td_tdm[itype,iwet,ibin0,:,2],color=[0.8,0.8,1],linewidth=1)
plt.plot(tt,td_tdm[itype,iwet,ibin0,:,0],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin0,:,2],'b',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin0,:,1],'b')

plt.fill_between(tt,td_tdm[itype,iwet,ibin1,:,0],td_tdm[itype,iwet,ibin1,:,2],color=[1,0.8,0.8],linewidth=1)
plt.plot(tt,td_tdm[itype,iwet,ibin1,:,0],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin1,:,2],'r',linewidth=0.5,label='_nolegend_')
plt.plot(tt,td_tdm[itype,iwet,ibin1,:,1],'r')
