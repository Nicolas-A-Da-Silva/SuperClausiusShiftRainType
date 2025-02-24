#!/usr/bin/env python
### This script extracts temperature and dew point temperature around 10-minute precipitation extremes and plots Extended Data Fig. 2.
### Input files: Inforr10Stations.pickle, Infot10Stations.pickle, tvsp_LightRadar_0p1_plotdata.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle
### Output files: TimeSeriesextremes_INDEXSTATION.pickle, TimeSeriesextremes.pickle, ED_Fig2.pdf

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


alpha = 0.065
Ra = 287.
g = 9.81
Cp = 1004.

created = False
iststr = sys.argv[1] # Index station

if not(created):  
    # Get id stations couples of t and pr
    with open("Inforr10Stations.pickle",'rb') as f:
        _,_,rrid,_,_,_ = pickle.load(f)
    with open("Infot10Stations.pickle",'rb') as f:
        _,_,tid,_,_,_ = pickle.load(f)
    stid = []
    for ist in range(0,tid.shape[0]):
        if tid[ist] in rrid:
            stid.append(tid[ist])
    
    nst = len(stid)
    indstrr = np.isin(rrid,stid)
    rrid = rrid[indstrr]
    
    # Load time and station infos
    with open("tvsp_LightRadar_0p1_plotdata.pickle",'rb') as f:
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
    lon_td = np.zeros((nbins),dtype='object')* np.nan
    lat_td = np.zeros((nbins),dtype='object')* np.nan
    t_td = np.zeros((nbins),dtype='object')* np.nan


    for ibin in range(0,nbins):
        nevents = 0
        if np.array((istallb_td[irad,iwet][ibin] == istallb_td[irad,iwet][ibin])).all():
            ind = (np.mod(istallb_td[irad,iwet][ibin],nst) == int(iststr))
            nevents += int(np.sum(ind))

        if (nevents>0):
            pr_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            td_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            temp_td[ibin] = np.zeros((nevents,ntt)) * np.nan
            lon_td[ibin] = np.zeros((nevents)) * np.nan
            lat_td[ibin] = np.zeros((nevents)) * np.nan
            t_td[ibin] = np.zeros((nevents)) * np.nan

        else:
            pr_td[ibin] = np.nan
            td_td[ibin] = np.nan
            temp_td[ibin] = np.nan
            lon_td[ibin] = np.nan
            lat_td[ibin] =  np.nan
            t_td[ibin] = np.nan


    ist = int(iststr)
    idloc=stid[ist]
    
    # RR
    with open("rr10min_" + idloc + ".pickle",'rb') as f:
        rrlon,rrlat,rrid,rralt,rrts,rrte,pr,qn,dur,tt_rr = pickle.load(f)
    # T
    with open("t10min_" + idloc + ".pickle",'rb') as f:
        tlon,tlat,tidloc,talt,tts,tte,press,qn,temp,td,tt_t = pickle.load(f)

    lonloc = rrlon[-1]
    latloc = rrlat[-1]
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

                    # Td and T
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
    
                                


    with open("TimeSeriesextremes_" + iststr + ".pickle",'wb') as f:
        pickle.dump([td_td,temp_td,pr_td,lon_td,lat_td,t_td],f)
        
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
    lon_td = np.zeros((nbins),dtype='object')
    lat_td = np.zeros((nbins),dtype='object')
    t_td = np.zeros((nbins),dtype='object')

    nst = 519 # number of stations
    

    for ibin in range(0,nbins):
        td_td[ibin] = np.zeros((0,ntt))
        pr_td[ibin] = np.zeros((0,ntt))
        temp_td[ibin] = np.zeros((0,ntt))
        t_td[ibin] = np.zeros((0))
        lon_td[ibin] = np.zeros((0))
        lat_td[ibin] = np.zeros((0))

    
    for ist in range(0,nst):
        iststr = str(ist)
        try:
            with open("TimeSeriesextremes_" + iststr + ".pickle",'rb') as f:
                tdl,templ,prl,lonl,latl,tl = pickle.load(f)
            for ibin in range(0,nbins):
                if np.any(tdl[ibin] == tdl[ibin]):
                    nev = tdl[ibin].shape[0]
                    td_td[ibin] = np.concatenate((td_td[ibin],tdl[ibin]),axis=0)
                    pr_td[ibin] = np.concatenate((pr_td[ibin],prl[ibin]),axis=0)
                    temp_td[ibin] = np.concatenate((temp_td[ibin],templ[ibin]),axis=0)
                    t_td[ibin] = np.concatenate((t_td[ibin],tl[ibin]),axis=0)
                    lon_td[ibin] = np.concatenate((lon_td[ibin],lonl[ibin]),axis=0)
                    lat_td[ibin] = np.concatenate((lat_td[ibin],latl[ibin]),axis=0)
                    
        except:
            pass

    
with open("TimeSeriesextremes.pickle",'wb') as f:
        pickle.dump([td_td,temp_td,pr_td,lon_td,lat_td,t_td],f)
        
if 0:      
    with open("TimeSeriesextremes.pickle",'rb') as f:
        td_td,temp_td,pr_td,lon_td,lat_td,t_td = pickle.load(f)   
    
    with open("tvsp_LightRadar_0p1_plotdata.pickle",'rb') as f:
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
    
    


    ################### Extended Data Fig. 2: Statistics for 10-minute extreme convective precipitation events. ####################

    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Liberation Sans']
    plt.rcParams['font.size'] = 7
    
    
    f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,figsize=(8.45,(8.45/10)*6.))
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
    plt.savefig('ED_Fig2.pdf',bbox_inches='tight',dpi=300)
    plt.show()
