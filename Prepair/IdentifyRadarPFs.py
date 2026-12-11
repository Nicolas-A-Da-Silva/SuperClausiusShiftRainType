#!/usr/bin/env python
### This script identifies precipitation features based on 5-min radar precipitation data
### Input files: radar_5min_01deg_YYYYMM.pickle
### Output files: IdentifyRadarPFs_YYYYMM.pickle

import pickle
import numpy as np
import os
import sys
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from cartopy import config
import cartopy.crs as ccrs
import copy
from scipy import optimize
import pylab
import time
import itertools
from collections import Counter


yeamon=sys.argv[1] #"YYYYMM", e.g. "201112"

STATS = True

sys.setrecursionlimit(10000)

################# Functions #################################################

def Filter(pr, Wsize, lat, lon, movingwindow):
    nt = pr.shape[0]
    nx = pr.shape[1]
    ny = pr.shape[2]  
    resIMERG=0.1 # horizontal resolution, degrees
    if (abs(round(Wsize/resIMERG) - Wsize/resIMERG)>0.0001):
        raise ValueError('Wsize is badly chosen!')
    else:
        if movingwindow:
            fpw = int(round(Wsize/resIMERG))
            nnx = nx - fpw + 1
            nny = ny - fpw + 1
            newlat = np.zeros((nny))
            newlon = np.zeros((nnx))
            newpr = np.zeros((nt,nnx,nny))
            prloc = np.zeros((nt,nnx,ny))
            
            for frame in range(0,fpw):
                prll = pr[:,frame:(nx-fpw+frame+1),:]
                prloc = prloc + prll
                newlon = newlon + lon[frame:(nx-fpw+frame+1)] 
            for frame in range(0,fpw):
                newpr = newpr + prloc[:,:,frame:(ny-fpw+frame+1)]
                newlat = newlat + lat[frame:(ny-fpw+frame+1)]
            newpr=newpr/(fpw*fpw)
            newlat = newlat/fpw
            newlon=newlon/fpw
        else:
            fpw = int(round(Wsize/resIMERG))
            nnx = int(nx/fpw)
            nny = int(ny/fpw)
            newlat = np.zeros((nny))
            newlon = np.zeros((nnx))
            newpr = np.zeros((nt,nnx,nny))
            prloc = np.zeros((nt,nnx,ny))
            

            for frame in range(0,fpw):
                prll =  pr[:,frame::fpw,:]
                prloc = prloc + prll
                newlon = newlon + lon[frame::fpw]
            for frame in range(0,fpw):
                newpr = newpr + prloc[:,:,frame::fpw]
                newlat = newlat + lat[frame::fpw]
            newpr = newpr/(fpw*fpw)
            newlat = newlat/fpw
            newlon=newlon/fpw                        
        return newpr, newlat, newlon


def addixiy(ix,iy,pr,Pr,pflist,PFlistpr,contlist,prpf,prpfor,th,ixold,iyold,isdone,movingwindowSpace):
    nx = pr.shape[0]
    ny = pr.shape[1]

    isFilter = (Pr.ndim == 3)
    if isFilter:
        Nx = Pr.shape[1]
        Ny = Pr.shape[2]
        Nt = Pr.shape[0]    
    else:
        Nx = Pr.shape[0]
        Ny = Pr.shape[1]
    
    if (movingwindowSpace):    
        Sx = Nx-nx+1
        Sy = Ny-ny+1
        fac = 1
    else:
        Sx = int(Nx/nx)
        Sy = int(Ny/ny)
        fac = Sx

    if (isdone[ix,iy]==0):
        ppp = pr[ix,iy]
        if (ppp>th):
            pflist.append((ix,iy))
            prpfor.append(ppp)
            if isFilter:
                for Ix in range(fac*ix,fac*ix+Sx):
                    for Iy in range(fac*iy,fac*iy+Sy):
                        for It in range(0,Nt):                       
                            prpf[It].append(Pr[It,Ix,Iy])
                        PFlistpr.append((Ix,Iy))    
            else:
                prpf.append(Pr[ix,iy])
            isdone[ix,iy] = 1
            addixiy(min(ix+1,nx-1),iy,pr,Pr,pflist,PFlistpr,contlist,prpf,prpfor,th,ix,iy,isdone,movingwindowSpace)                     
            addixiy(max(ix-1,0),iy,pr,Pr,pflist,PFlistpr,contlist,prpf,prpfor,th,ix,iy,isdone,movingwindowSpace)
            addixiy(ix,min(iy+1,ny-1),pr,Pr,pflist,PFlistpr,contlist,prpf,prpfor,th,ix,iy,isdone,movingwindowSpace)
            addixiy(ix,max(iy-1,0),pr,Pr,pflist,PFlistpr,contlist,prpf,prpfor,th,ix,iy,isdone,movingwindowSpace)
        if (np.ma.is_masked(ppp)):
            prpfor.append(np.nan)
    if not([ixold,ix,iyold,iy] in contlist):
        if ((pr[ixold,iyold]>th) != (pr[ix,iy]>th)):
            ixmin = min(ixold,ix)
            ixmax = max(ixold,ix)
            iymin = min(iyold,iy)
            iymax = max(iyold,iy)            
            contlist.append([ixmin,ixmax,iymin,iymax])
            
    if (abs(ixold - ix) + abs(iyold-iy) == 0): 
        if (pr[ix,iy]>th):
            if (ixold-1 == -1):
                contloc = [-1,0,iy,iy]
                if not(contloc in contlist):
                    contlist.append(contloc)
            elif (ixold +1 == nx):
                contloc = [nx-1,nx,iy,iy]
                if not(contloc in contlist):
                    contlist.append(contloc)
            if (iyold-1 == -1):
                contloc = [ix,ix,-1,0]
                if not(contloc in contlist):
                    contlist.append(contloc)
            elif (iyold +1 == ny):
                contloc = [ix,ix,ny-1,ny]
                if not(contloc in contlist):
                    contlist.append(contloc)
        
def getcoord(pflist,contlist,Lon,Lat):

    # Contour pts   
    nptC = len(contlist)
    lonptC = np.zeros((nptC))
    latptC = np.zeros((nptC))
    nx = Lon.shape[0]
    ny = Lat.shape[0]
    
    for ipt in range(0,nptC):
        [indxm, indxM, indym, indyM] = contlist[ipt]
 
        if (indxm==-1):
            lonptC[ipt] = Lon[indxM]- 0.05
        elif (indxM==nx):
            lonptC[ipt] = Lon[indxm]+ 0.05
        else:
            lonptC[ipt] = 0.5*(Lon[indxm]+Lon[indxM])
            
        if (indym==-1):
            latptC[ipt] = Lat[indyM]- 0.05
        elif (indyM==ny):
            latptC[ipt] = Lat[indym]+ 0.05
        else:
            latptC[ipt] = 0.5*(Lat[indym]+Lat[indyM])
    
    lonptC = np.pi*lonptC/180.
    latptC = np.pi*latptC/180.

    
    
    # All pts 
    npt = len(pflist)
    lonpt = np.zeros((npt))
    latpt = np.zeros((npt))
    
    for ipt in range(0,npt):
        [indx, indy] = pflist[ipt]
        lonpt[ipt] = Lon[indx]
        latpt[ipt] = Lat[indy]
    
    lonpt = np.pi*lonpt/180.
    latpt = np.pi*latpt/180.
    
    lon0 = np.mean(lonpt)
    lat0 = np.mean(latpt)
     
     
    # Both 
     
    xxC=(lonptC-lon0)*Rt*np.cos(latptC)
    yyC=(latptC-lat0)*Rt 
       
    xx=(lonpt-lon0)*Rt*np.cos(latpt)
    yy=(latpt-lat0)*Rt
    
    A = np.sum(0.1*Rt*np.cos(latpt)*0.1*Rt*np.pi*np.pi/(180.*180.))
    
    
    
    
    return lon0, lat0, lonpt, latpt, lonptC, latptC, xx, yy, xxC, yyC, A
        
def chgrep(xx, yy, x0, y0, th0):
    xxnew = (xx - x0)*np.cos(th0) + (yy - y0)*np.sin(th0)
    yynew = (yy - y0)*np.cos(th0) - (xx - x0)*np.sin(th0)
    return xxnew, yynew

def residuals_ell(p, xx, yy, precision, A):
    # Return the observed - calculated residuals
    a, th0 = p
    xxnew, yynew = chgrep(xx, yy, 0, 0, th0)
    b = A/(np.pi*a)
    if (a>b):
        distmin, _, _ = DistancePointEllipse(a,b,np.absolute(xxnew),np.absolute(yynew),precision)
    else:
        distmin = np.zeros((xxnew.shape[0]))
        indnz =   np.logical_and(xxnew!=0,yynew!=0)
        uu = (1-a/np.sqrt(xxnew[indnz]*xxnew[indnz] + yynew[indnz]*yynew[indnz]))
        distmin[indnz] = np.sqrt(xxnew[indnz]*uu*xxnew[indnz]*uu + yynew[indnz]*uu*yynew[indnz]*uu)
        if (np.sum(indnz)<xxnew.shape[0]):
            distmin[np.logical_not(indnz)] = a
    
    return distmin


# David Eberly function (adapted from C to python) using bisection for tracking the closest distance of a point to an ellipse contour
# https://www.geometrictools.com/Documentation/DistancePointEllipseEllipsoid.pdf
#r0 = 1/(1-e*e)   z0 = (r/a)*np.cos(theta) z1 = (r/(a*np.sqrt(1-e*e)))*np.sin(theta) g = z0*z0 + z1*z1 - 1;


def GetRoot(r0,z0,z1,g,precision,a):

    n0 = r0 *z0 
    s0 = z1 - 1
    m0 = np.maximum(np.absolute(n0),np.absolute(z1)) 
    s1 = (g>0)*(m0*np.sqrt((n0*n0/(m0*m0)) +  (z1*z1/(m0*m0))) -1)
    s = 0.5*(s0+s1)
    epsilon = np.sqrt(((r0*a*z0/(r0+s0))-(r0*a*z0/(r0+s1)))**2  +  ((a*z1/(np.sqrt(r0)*(s0+1))) - (a*z1/(np.sqrt(r0)*(s1+1))))**2)

    ii=0
    while (np.amax(epsilon)>precision and ii<1024):
        s = ( s0 + s1 ) / 2.
        ratio0 = n0 /(s+r0)
        ratio1 = z1 /(s+1)
        g = ratio0*ratio0 + ratio1*ratio1 - 1
        
        s0[g>=0] = s[g>=0]
        s1[g<=0] = s[g<=0]

        epsilon= np.sqrt(((r0*a*z0/(r0+s0))-(r0*a*z0/(r0+s1)))**2  +  ((a*z1/(np.sqrt(r0)*(s0+1))) - (a*z1/(np.sqrt(r0)*(s1+1))))**2)
        ii = ii+1
    return s    
        
def DistancePointEllipse(a,b,xx,yy,precision):   
    distance = np.zeros((xx.shape[0]))
    xx0 = np.zeros((xx.shape[0]))
    yy0 = np.zeros((xx.shape[0]))
    indnz = np.logical_and(xx>1e-15,yy>1e-15)
    if (np.sum(indnz)>0):
        z0 = xx[indnz]/a
        z1 = yy[indnz]/b
        g = z0*z0 + z1*z1 - 1
        indgnz = (g!=0)
        
        if (np.sum(indgnz)>0):
            inda = np.zeros((xx.shape[0]), dtype=bool)
            inda[indnz]= indgnz
            r0 = a*a/(b*b)
            sbar = GetRoot(r0,z0[indgnz],z1[indgnz],g[indgnz],precision,a)
            xx0[inda] = r0 * xx[inda] /(sbar + r0) 
            yy0[inda] = yy[inda] /(sbar + 1)
            distance[inda] = np.sqrt((xx[inda] - xx0[inda])*(xx[inda] - xx0[inda]) + (yy[inda] - yy0[inda])*(yy[inda] - yy0[inda]))
    
    indxz = (xx<=1e-15)
    if (np.sum(indxz)>0):
        distance[indxz] = np.abs(yy[indxz]-b)
        xx0[indxz] = 0
        yy0[indxz] = b
    indyz = (yy<=1e-15)
    if (np.sum(indyz)>0):
        numer0 = a*xx[indyz] 
        denom0 = a*a-b*b
        indnuminf = (numer0 < denom0)
        if (np.sum(indnuminf)>0):
            inda = np.zeros((xx.shape[0]), dtype=bool)
            inda[indyz]= np.logical_and(indyz[indyz], indnuminf)
            xde0 = numer0[indnuminf]/denom0
            xx0[inda] = a*xde0 
            yy0[inda] = b*np.sqrt(1 - xde0*xde0)
            distance[inda] = np.sqrt((xx0[inda]-xx[inda])*(xx0[inda]-yy[inda]) + yy0[inda]*yy0[inda])
        if (np.sum(np.logical_not(indnuminf))>0):
            inda = np.zeros((xx.shape[0]), dtype=bool)
            inda[indyz]= np.logical_and(indyz[indyz], np.logical_not(indnuminf))
            distance[inda] = np.abs(xx[inda] - a)
            xx0[inda] = a
            yy0[inda] = 0
    return distance, xx0, yy0   

def GetAccuracyEll(pp,xx,yy,lonpt,latpt,A):
    a, th0 = pp
    Rt = 6371

    b = A / (np.pi*a)
    xxnew, yynew = chgrep(xx,yy,0,0,th0)
    # Select potential grid points lying in the contour of the ellipse
    #rnew = np.sqrt(xxnew*xxnew + yynew*yynew)
    #thetanew = np.arctan2(yynew,xxnew)
    #rell = np.sqrt((a*np.cos(thetanew))**2 + (b*np.sin(thetanew))**2)
    
    dd, _, _ = DistancePointEllipse(a,b,xx,yy,1)
    
    indpot =   (dd < np.sqrt((0.1*Rt*np.cos(latpt)*np.pi/180)**2 +  (0.1*Rt*np.pi/180)**2))
    #indpot = (np.abs(rnew-rell)< np.sqrt((0.1*Rt*np.cos(latpt)*np.pi/180)**2 +  (0.1*Rt*np.pi/180)**2))
    
    # resolve intersection of ellipse with the edges of these points

    areain, areaout =  getInterEllPt(pp,xx[indpot],yy[indpot],lonpt[indpot],latpt[indpot],A)
    indnotpot = np.logical_not(indpot)
    if (np.sum(indnotpot)>0):
        xxnew = xxnew[indnotpot]
        yynew = yynew[indnotpot]

        isin = (xxnew*xxnew/(a*a) + yynew*yynew/(b*b) - 1 <=0)
        areapix = 0.1*Rt*np.cos(latpt[indnotpot])*0.1*Rt*np.pi*np.pi/(180*180)
        areain = areain + np.sum(isin*areapix)
        areaout = areaout + np.sum(areapix - isin*areapix)
    
    areapix = 0.1*Rt*np.cos(latpt)*0.1*Rt*np.pi*np.pi/(180*180)
    areaell = np.pi * a * b
    ratioarea = (areaout + (areaell-areain))/(areaell+np.sum(areapix))
    #print(areain,areaout,areaell,np.sum(areapix),np.sum(np.logical_not(indpot)))
    return ratioarea
  
           
def getyell(pp,x,A):
    a, th0 = pp 
    b = A/(a*np.pi)
    
    if (abs(x)<=a):
        return [b*np.sqrt(1-(x/a)**2),-b*np.sqrt(1-(x/a)**2)]
    else: 
        return []
    
    
def getInterEllPt(pp,xx,yy,lonpt,latpt,A):
    
    a, th0 = pp
    b = A/(np.pi*a)
    Rt = 6371
    npt = xx.shape[0]
    dypix = 0.1*Rt*np.pi/180.
    dxpix = 0.1*Rt*np.cos(latpt)*np.pi/180.
    dxpixtop = 0.1*Rt*np.cos(latpt+(np.pi*0.05)/180.)*np.pi/180
    dxpixbot= 0.1*Rt*np.cos(latpt-(np.pi*0.05)/180.)*np.pi/180
    roots = np.zeros(npt,dtype=object)
    
    areain = 0
    areaout = 0 
    
    for ipt in range(0,npt):
        xxtlnew, yytlnew = chgrep(xx[ipt]-0.5*dxpixtop[ipt],yy[ipt]+0.5*dypix,0,0,th0)
        xxtrnew, yytrnew = chgrep(xx[ipt]+0.5*dxpixtop[ipt],yy[ipt]+0.5*dypix,0,0,th0)
        xxblnew, yyblnew = chgrep(xx[ipt]-0.5*dxpixbot[ipt],yy[ipt]-0.5*dypix,0,0,th0)
        xxbrnew, yybrnew = chgrep(xx[ipt]+0.5*dxpixbot[ipt],yy[ipt]-0.5*dypix,0,0,th0)

        xxx = np.array([xxtlnew, xxtrnew, xxblnew, xxbrnew])
        yyy = np.array([yytlnew, yytrnew, yyblnew, yybrnew])

        roots1 = solveLineEll(pp, xxx[0], yyy[0], xxx[1], yyy[1],A)
        roots2 = solveLineEll(pp, xxx[0], yyy[0], xxx[2], yyy[2],A)
        roots3 = solveLineEll(pp, xxx[1], yyy[1], xxx[3], yyy[3],A)
        roots4 = solveLineEll(pp, xxx[2], yyy[2], xxx[3], yyy[3],A)
        roots = roots1 + roots2 + roots3 + roots4
        roots = np.asarray(roots)
        if (roots.shape[0] ==0):
            if (np.min(xxx) <=0 and np.max(xxx)>=0 and np.max(yyy)>=0 and np.min(yyy) <=0 and  2*a <= (np.max(xxx) - np.min(xxx))):
                areain = areain + np.pi*a*b
                areaout = areaout + (dxpix[ipt]*dypix-np.pi*a*b)
            elif (np.amax(((xxx/a)**2 + (yyy/b)**2))<=1):
                areain = areain + dxpix[ipt]*dypix
            else:
                areaout = areaout + dxpix[ipt]*dypix
        else:
            xxxall = np.concatenate((xxx,roots[:,0]))
            indsortx = np.argsort(xxxall)
            xxxall = xxxall[indsortx]
            areainloc = addarea(pp,xxxall,xxx,yyy,A)
            areain = areain + areainloc
            areaout = areaout + dypix*dxpix[ipt] - areainloc
    return areain, areaout



def getmmpp(x,xxx, yyy):
    if (x>=np.min(xxx) and x<=np.max(xxx)):
        if (x<=max(xxx[0],xxx[1]) and x>=min(xxx[0],xxx[1])):
            if (x<=max(xxx[0],xxx[2]) and x>=min(xxx[0],xxx[2])):
                mmtop = (yyy[1]-yyy[0])/(xxx[1]-xxx[0])
                pptop = yyy[1]-mmtop*xxx[1]
                mmbot = (yyy[2]-yyy[0])/(xxx[2]-xxx[0])
                ppbot = yyy[2]-mmbot*xxx[2]                
                if (yyy[1] < yyy[2]):
                    mm = mmtop
                    pp = pptop
                    mmtop = mmbot
                    pptop = ppbot
                    mmbot = mm
                    ppbot = pp
            elif (x<=max(xxx[1],xxx[3]) and x>=min(xxx[1],xxx[3])):  
                mmtop = (yyy[1]-yyy[0])/(xxx[1]-xxx[0])
                pptop = yyy[1]-mmtop*xxx[1]
                mmbot = (yyy[3]-yyy[1])/(xxx[3]-xxx[1])
                ppbot = yyy[3]-mmbot*xxx[3]                
                if (yyy[0] < yyy[3]):
                    mm = mmtop
                    pp = pptop
                    mmtop = mmbot
                    pptop = ppbot
                    mmbot = mm
                    ppbot = pp
            else:  
                mmtop = (yyy[1]-yyy[0])/(xxx[1]-xxx[0])
                pptop = yyy[1]-mmtop*xxx[1]
                mmbot = (yyy[3]-yyy[2])/(xxx[3]-xxx[2])
                ppbot = yyy[3]-mmbot*xxx[3]                
                if (yyy[0] + yyy[1] < yyy[2] + yyy[3]):
                    mm = mmtop
                    pp = pptop
                    mmtop = mmbot
                    pptop = ppbot
                    mmbot = mm
                    ppbot = pp                
                
        elif (x<=max(xxx[0],xxx[2]) and x>=min(xxx[0],xxx[2])):
            if (x<=max(xxx[1],xxx[3]) and x>=min(xxx[1],xxx[3])):  
                mmtop = (yyy[2]-yyy[0])/(xxx[2]-xxx[0])
                pptop = yyy[0]-mmtop*xxx[0]
                mmbot = (yyy[3]-yyy[1])/(xxx[3]-xxx[1])
                ppbot = yyy[1]-mmbot*xxx[1]                
                if (yyy[2] + yyy[0] < yyy[1] + yyy[3]):
                    mm = mmtop
                    pp = pptop
                    mmtop = mmbot
                    pptop = ppbot
                    mmbot = mm
                    ppbot = pp
            else:
                mmtop = (yyy[2]-yyy[0])/(xxx[2]-xxx[0])
                pptop = yyy[0]-mmtop*xxx[0]
                mmbot = (yyy[3]-yyy[2])/(xxx[3]-xxx[2])
                ppbot = yyy[2]-mmbot*xxx[2]                
                if yyy[0] < yyy[3]:
                    mm = mmtop
                    pp = pptop
                    mmtop = mmbot
                    pptop = ppbot
                    mmbot = mm
                    ppbot = pp
        
        elif (x<=max(xxx[1],xxx[3]) and x>=min(xxx[1],xxx[3])):  
            mmtop = (yyy[1]-yyy[3])/(xxx[1]-xxx[3])
            pptop = yyy[1]-mmtop*xxx[1]
            mmbot = (yyy[3]-yyy[2])/(xxx[3]-xxx[2])
            ppbot = yyy[2]-mmbot*xxx[2]                
            if (yyy[1] < yyy[2]):
                mm = mmtop
                pp = pptop
                mmtop = mmbot
                pptop = ppbot
                mmbot = mm
                ppbot = pp
               
        return mmbot,ppbot, mmtop, pptop
    else:
        print("error")

        
def addarea(pp,xxxall,xxx,yyy,A):
    a, th0 = pp
    b = A/(np.pi*a)
    if (xxxall.shape[0]<2 or xxxall[0]>=a) :
        return 0
    elif (xxxall[1]>a):
        xxxall[1] = a
        return addarea(pp,xxxall,xxx,yyy,A)
    elif (xxxall[0]<-a):
        xxxallnew = np.concatenate((np.array([-a]),xxxall[xxxall>=-a]))
        return addarea(pp,xxxallnew,xxx,yyy,A)
    else:
        if (xxxall[0]==xxxall[1]):
            xxxallnew = xxxall[1:]
            return addarea(pp,xxxallnew,xxx,yyy,A)
        else:
            xmd = 0.5*(xxxall[0] + xxxall[1])
            [yelltop,yellbot] = getyell(pp,xmd,A)
            mmbot, ppbot, mmtop, pptop = getmmpp(xmd,xxx, yyy)
            
            if (yellbot>= mmtop*xmd+pptop or yelltop<= mmbot*xmd+ppbot):
                xxxallnew = xxxall[1:]
                return addarea(pp,xxxallnew,xxx,yyy,A)
            elif(yellbot>= mmbot*xmd+ppbot):
                if (yelltop<= mmtop*xmd+pptop):
                    xxxallnew = xxxall[1:]
                    theta2 = np.arccos(xxxall[1]/a)
                    theta1 = np.arccos(xxxall[0]/a)
                    arealoc = a*b*(0.5*(np.sin(2*theta2)-np.sin(2*theta1))-(theta2-theta1))
                    return  arealoc + addarea(pp,xxxallnew,xxx,yyy,A)
                else:
                    xxxallnew = xxxall[1:]
                    theta2 = np.arccos(xxxall[1]/a)
                    theta1 = np.arccos(xxxall[0]/a)
                    arealoc = a*b*(0.25*(np.sin(2*theta2)-np.sin(2*theta1))-0.5*(theta2-theta1)) + (pptop*(xxxall[1]-xxxall[0])+0.5*(mmtop*(xxxall[1]-xxxall[0]))*(xxxall[1]+xxxall[0]))
                    return arealoc +   addarea(pp,xxxallnew,xxx,yyy,A)
                
            elif(yelltop<= mmtop*xmd+pptop):
                xxxallnew = xxxall[1:]
                theta2 = np.arccos(xxxall[1]/a)
                theta1 = np.arccos(xxxall[0]/a)
                arealoc = a*b*(0.25*(np.sin(2*theta2)-np.sin(2*theta1))-0.5*(theta2-theta1)) - (ppbot*(xxxall[1]-xxxall[0]) +0.5*mmbot*(xxxall[1]-xxxall[0])*(xxxall[1]+xxxall[0]))
                return  arealoc +   addarea(pp,xxxallnew,xxx,yyy,A)
            else:
                xxxallnew = xxxall[1:]
                arealoc = (pptop*(xxxall[1]-xxxall[0]) +0.5*mmtop*(xxxall[1]-xxxall[0])*(xxxall[1]+xxxall[0])) - (ppbot*(xxxall[1]-xxxall[0]) +0.5*mmbot*(xxxall[1]-xxxall[0])*(xxxall[1]+xxxall[0]))
                return  arealoc +   addarea(pp,xxxallnew,xxx,yyy,A)

       
        
def solveLineEll(pp, xx1, yy1, xx2, yy2, A):
        roots = []
        a, th0 = pp
        b = A/(np.pi*a)
        if (xx1 != xx2):
            mm = (yy2 - yy1)/(xx2 - xx1)
            ppp = yy1 - mm*xx1
            #dta = 4 * mm*mm*ppp*ppp*a*a*a*a-4*(b*b+mm*mm*a*a)*(ppp*ppp*a*a-a*a*b*b)
            dta = 4 * a * a *b * b * (a*a*mm*mm + b*b - ppp*ppp)
            if (dta>0):
                x1= ((-2*mm*ppp*a*a)+np.sqrt(dta))/(2*(b*b+mm*mm*a*a))
                x2 = ((-2*mm*ppp*a*a)-np.sqrt(dta))/(2*(b*b+mm*mm*a*a))
                if (x1<max(xx1,xx2) and x1>min(xx1,xx2)):
                    roots.append([x1,mm*x1+ppp])
                if (x2<max(xx1,xx2) and x2>min(xx1,xx2)):
                    roots.append([x2,mm*x2+ppp]) 
            elif (dta==0):
                x1 = (-2*mm*ppp*a*a)/(2*(b*b+mm*mm*a*a))
                if (x1<max(xx1,xx1) and x1>min(xx1,xx2)):
                    roots.append([x1,mm*x1+ppp])
        else:
            mm = np.nan
            ppp = np.nan
            dta = 1-(xx1*xx1/(a*a))
            if (dta>=0):
                y1 = b*np.sqrt(dta)
                y2 = -b*np.sqrt(dta)
                if (y1<max(yy1,yy2) and y1>min(yy1,yy2)):
                    roots.append([xx1,y1])
                if (y2<max(yy1,yy2) and y2>min(yy1,yy2)):
                    roots.append([xx1,y2])
        
        return roots
    
def FirstGuess(xx,yy,lonpt,latpt, A):    
    npt = xx.shape[0]
    dold = 0
    theta = np.pi/2.
    pt1max=0
    pt2max=0
    for pt in range(0,npt):
        for pt2 in range(pt,npt):
            dx = xx[pt]-xx[pt2]
            dy = yy[pt]-yy[pt2]
            dloc = dx**2 + dy**2
            if (dloc>=dold):
                pt1max = pt
                pt2max = pt2
                dold = dloc
    d = dold            
    dx = xx[pt1max]-xx[pt2max]
    dy = yy[pt1max]-yy[pt2max]
    
    if (dx==0):       
        theta = 0.5*np.pi
    else:   
        theta = np.arctan2(dy,dx)%(np.pi)
    distance = np.sqrt(d)
    dortho = A/(0.5*distance*np.pi)
    if dortho>(0.5*distance):
        theta = (theta + 0.5*np.pi)%(np.pi)
    return max(0.5*distance, dortho), theta

def removedouble(pflistpr,prpf):
    Nt = len(prpf)
    nprpf = np.zeros((Nt),dtype=object)
    npflistpr = []    
    indpt = [pflistpr.index(x) for x in set(pflistpr)]
    npt = len(indpt)
    for It in range(Nt):
        nprpf[It]=[]
    for ipt in range(npt):
        for It in range(Nt):
            nprpf[It].append(prpf[It][indpt[ipt]])
        npflistpr.append(pflistpr[indpt[ipt]])
    pflistpr = npflistpr
    prpf = nprpf
    
    return prpf, pflistpr


##################################### END Functions #########################################

precision = 0.001
jacc = '3-point' 
losss = 'soft_l1' #'arctan'#'cauchy' #'huber'#'soft_l1' #'linear'
Rt = 6371 # km

# Load data
fn = "radar_5min_01deg_" + yeamon + ".pickle"

with open(fn, 'rb') as f:
    lonrad,latrad,Pr = pickle.load(f)

Wsize = 0.3
movingwindowSpace=True
if (Wsize>0.1):    
    pr, Lat, Lon = Filter(Pr,Wsize,latrad,lonrad,movingwindowSpace)   
else:
    Lat = latrad
    Lon = lonrad

Nt = Pr.shape[0]
Nx = Pr.shape[1]
Ny = Pr.shape[2]

nt = pr.shape[0]
nx = pr.shape[1]
ny = pr.shape[2]

# track precipitation Features PF
thPF = 4 # mm/h 
ntpT = 1
 
distlim = 1000 # km                                  
                                     
if STATS:
    PFlist= np.zeros((nt),dtype=object)
    PFlistpr= np.zeros((nt),dtype=object)
    AccAreaEll = np.zeros((nt),dtype=object)
    PrPF = np.zeros((nt),dtype=object)
    PrPFF = np.zeros((nt),dtype=object)
    CenterPF = np.zeros((nt),dtype=object)
    CenterEll = np.zeros((nt),dtype=object)
    MajorAxeEll = np.zeros((nt),dtype=object)
    MinorAxeEll = np.zeros((nt),dtype=object)
    OrientEll = np.zeros((nt),dtype=object)
    PFnum = np.zeros((nt),dtype=object)
    Splnum = np.zeros((nt),dtype=object)
    ParSplnum = np.zeros((nt),dtype=object)
    Mergenum = np.zeros((nt),dtype=object)
    PFlistold = []
    nptPFold = []
    countpf = 0
    PFnumptold = []
    for it in range(0,nt):
        print(it)
     
        prloc = pr[it,:,:]      
        prOloc = Pr[it:(it+ntpT),:,:]
        nPF=0
        isdone = np.zeros((nx,ny))
        AccAreaEll[it] = []
        CenterPF[it] = []
        CenterEll[it] = []
        Mergenum[it] = []
        Splnum[it] = []
        ParSplnum[it] = []
        PrPF[it] = []
        PrPFF[it] = []
        PFlist[it] = []
        PFlistpr[it] = []
        MajorAxeEll[it] = []
        MinorAxeEll[it] = []
        OrientEll[it] = []
        PFnum[it] = []

        PFnumpt = []
        npixels = []
        indpfnum = []
        indpfnumpt = []
        
        PFnumoldoverlap = []
        if (it>0):
            PFlistold = list(itertools.chain.from_iterable(PFlist[it-1]))
            PFnumold = np.array(PFnum[it-1])     
        for ix in range(0,nx):
            for iy in range(0,ny):
                
                if (prloc[ix,iy]>thPF and isdone[ix,iy]==0):
                    PFlistll = []
                    Contlistll = []
                    
                    PrPFll = np.zeros((ntpT),dtype=object)
                    for itt in range(0,ntpT):
                        PrPFll[itt] = []
                    PrPFll = PrPFll.tolist()
                    PrPForll = []
                    PFlistprloc = []
                    ixold = max(ix-1,0)
                    iyold = iy
                    addixiy(ix,iy,prloc,prOloc,PFlistll,PFlistprloc,Contlistll,PrPFll,PrPForll,thPF,ixold,iyold,isdone,movingwindowSpace)
                    if not(np.any(np.isnan(PrPForll))):
                        PFlist[it].append(PFlistll)
                                   
                        # remove doubles
                        PrPFll, PFlistprloc = removedouble(PFlistprloc,PrPFll)
                        
                        PrPFF[it].append(PrPForll)
                        PrPF[it].append(PrPFll)   
                        PFlistpr[it].append(PFlistprloc)
    
                        # ellipse fit
                        fac = 1
                        lon0, lat0, lonpt, latpt, lonptC, latptC, xx, yy, xxC, yyC, AA = getcoord(PFlistll,Contlistll,Lon,Lat)
                        CenterPF[it].append([lon0,lat0]) 
                        CenterEll[it].append([0,0])        
                        p0 = FirstGuess(xxC,yyC,lonptC,latptC,AA)
                        amin = np.sqrt(AA/np.pi)
                        plsq = optimize.least_squares(residuals_ell,  p0, jac=jacc, bounds=([amin,-2*np.pi], [0.7*2*p0[0],2*np.pi]), method='trf', loss=losss,args=(xxC, yyC, precision,AA))
                        pp=plsq.x
                        accu0 = min(1-GetAccuracyEll(p0,xx,yy,lonpt,latpt,AA),1)
                        acculoc = min(1-GetAccuracyEll(pp,xx,yy,lonpt,latpt,AA),1)
                        if (accu0>acculoc):
                            pp = p0
                            acculoc = accu0
                            fac = -1
                        
                        AccAreaEll[it].append(acculoc)
                        MajorAxeEll[it].append(fac * pp[0])
                        MinorAxeEll[it].append(AA/(np.pi*pp[0]))
                        OrientEll[it].append(pp[1]%(np.pi))   
                 
                        isdone[ix,iy]=1       
                        
    
                        iptpf = 0
                        PFnumoldloc=[]
                        for iptpf in range(0,len(PFlistll)):
                            if (PFlistll[iptpf] in PFlistold):
                                indpt = PFlistold.index(PFlistll[iptpf])
                                PFnumoldloc.append(PFnumptold[indpt])
                        if (len(PFnumoldloc)>0):
                            countobj = Counter(PFnumoldloc).most_common()
                            (maxovnum,npix) = countobj[0] 
                            PFnum[it].append(maxovnum)
                            PFnumpt.append([maxovnum]*len(PFlistll))
                            npixels.append(npix)
                            PFnumoldoverlap.append(PFnumoldloc)
                        else:
                            countpf += 1
                            PFnum[it].append(countpf)
                            PFnumpt.append([countpf]*len(PFlistll))
                            npixels.append(0)
                            PFnumoldoverlap.append([])
                            
                            indpfnum.append(len(PFnum[it])-1)
                            
                            
                            
                        Mergenum[it].append([])
                        Splnum[it].append([])
                        ParSplnum[it].append(np.nan)
        
        # Connect more using speed of connected PFs
        
        chg = 1
        iterr = 0
        nPFnew = len(indpfnum)
        nPFtracked = 1
        while (iterr<10 and nPFnew>0 and it>0 and nPFtracked>0 and chg>0):
            iterr+=1
            chg = 0
            nPFnew = len(indpfnum)
            indpfnumnew = []
        
            if (nPFnew>0 and it>0):
                nPF = len(PFnum[it])
                indtracked = np.setdiff1d(np.arange(0,nPF,1),np.asarray(indpfnum))
                nPFtracked = indtracked.shape[0]
                if (nPFtracked>0):
                    for iPFnew in range(nPFnew):
                        PFnumoldloc=[]
                        (lonloc,latloc) = CenterPF[it][indpfnum[iPFnew]]
                        dlon = 0
                        dlat = 0
                        nclose = 0
                        listpt = PFlist[it][indpfnum[iPFnew]]
                        npt = len(listpt)
                    
                        for iPFtracked in range(nPFtracked):
                            (lontr,lattr) = CenterPF[it][indtracked[iPFtracked]]
                            dist = np.sqrt((Rt*(lontr-lonloc)*np.cos(latloc))**2 + (Rt*(lattr-latloc))**2)
                            if (dist < distlim):
                                (lontrpr,lattrpr) = CenterPF[it-1][PFnum[it-1].index(PFnum[it][indtracked[iPFtracked]])]
                                dlon += lontr - lontrpr
                                dlat += lattr - lattrpr
                                nclose += 1
                        if (nclose>0):
                            idlon = int(np.round((dlon/nclose)/(np.pi*0.1/180.)))
                            idlat = int(np.round((dlat/nclose)/(np.pi*0.1/180.)))
  
                            for ipt in range(0,npt):
                                newpt = (listpt[ipt][0]-idlon,listpt[ipt][1]-idlat)
                                if (newpt in PFlistold):
                                    indpt = PFlistold.index(newpt)
                                    PFnumoldloc.append(PFnumptold[indpt])
                        
                        if (len(PFnumoldloc)>0):
                            countobj = Counter(PFnumoldloc).most_common()
                            (maxovnum,npix) = countobj[0] 
                            PFnum[it][indpfnum[iPFnew]] = maxovnum
                            PFnumpt[indpfnum[iPFnew]]= [maxovnum]*npt
                            npixels[indpfnum[iPFnew]] = npix
                            PFnumoldoverlap[indpfnum[iPFnew]] = PFnumoldloc
                            chg += 1
                        else:
                            indpfnumnew.append(indpfnum[iPFnew])
            indpfnum = indpfnumnew  
             
        # Treat spliting
        if (len(PFnum[it]) != len(set(PFnum[it]))):
              countpfnum = np.array(Counter(PFnum[it]).most_common())
              indrep = countpfnum[:,1] > 1
              numrep = countpfnum[indrep,0]
              
              nnrep = numrep.shape[0]
              
              PFlistll = PFlist[it]

              PFnumarr = np.asarray(PFnum[it])
              npixelsarr = np.asarray(npixels)
              for iPF in range(0,nnrep):
                  indloc = (PFnumarr == numrep[iPF]).nonzero()[0]
                  npixloc = npixelsarr[indloc]
                  pfnumloc = PFnumarr[indloc]
                  indsort = np.argsort(npixloc)
                  indsortor = indloc[indsort]
                  nsame = indloc.shape[0]
                  for ii in range(0,nsame-1):
                      countpf += 1
                      PFnum[it][indsortor[ii]] = countpf
                      PFnumpt[indsortor[ii]] =  [countpf]*len(PFlistll[indsortor[ii]])
                      Splnum[it][indsortor[nsame-1]].append(PFnum[it][indsortor[ii]])
                      ParSplnum[it][indsortor[ii]] = PFnum[it][indsortor[nsame-1]] 
        
        
        # Treat merging
        nPF = len(PFnum[it])
        merged = list(set(itertools.chain.from_iterable(PFnumoldoverlap)) - set(PFnum[it]))
        nmerges = len(merged)
        if (nmerges>0):
            for imerge in range(0,nmerges):
                numoverlap = 0
                indPF = 0
                for iPF in range(0,nPF):
                    noverlaploc = sum(np.asarray(PFnumoldoverlap[iPF]) == merged[imerge])
                    argmax = np.argmax(np.array([noverlaploc,numoverlap]))
                    if (argmax == 0):
                        numoverlap = noverlaploc
                        indPF = iPF
                ii = PFnum[it-1].index(merged[imerge]) 
                PFnum[it-1][ii] = - merged[imerge]
                Mergenum[it][indPF].append(merged[imerge])
                      
        PFnumptold = list(itertools.chain.from_iterable(PFnumpt))
    precstr = str(int(precision*1000))
    with open("IdentifyRadarPFs_" + yeamon + ".pickle", 'wb') as f:
        pickle.dump([PFlist, AccAreaEll, CenterPF, CenterEll, PrPF, PrPFF, PFlistpr, MajorAxeEll, MinorAxeEll, OrientEll, PFnum, Splnum, Mergenum, ParSplnum, Lon, Lat, Wsize, thPF, precision, jacc, losss], f)                                     
                                     
