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
from mpl_toolkits.axisartist.parasite_axes import HostAxes
import random
from scipy.stats import norm
from collections import deque
from scipy.stats import truncexpon
from scipy.stats import truncnorm
from scipy.stats import beta
from scipy.special import beta as beta_function
from scipy.stats import triang
from scipy.stats import truncnorm
from matplotlib.colors import LogNorm
from matplotlib.colors import ListedColormap, BoundaryNorm

def generate_random_numbers(num_samples, x0, y, x1):
    # Validate inputs
    if y < 0 or y > x0:
        raise ValueError("Mean value y must be between 0 and x0.")
    
    # Define the parameters for the truncated normal distribution
    lower_bound = 0
    upper_bound = x0
    
    # Calculate the mean and standard deviation for the truncated normal
    # We need a scale such that the mean equals y
    # Adjust the standard deviation based on how spread out you want your values to be
    std_dev = (upper_bound - lower_bound) / 6  # Roughly 99% of values within the range

    # Calculate the a and b parameters for the truncated normal
    a = (lower_bound - y) / std_dev
    b = (upper_bound - y) / std_dev

    # Generate lower values from a truncated normal distribution
    lower_samples = truncnorm.rvs(a, b, loc=y, scale=std_dev, size=num_samples - 1)

    # Generate one higher value that exceeds x1
    higher_sample = np.random.uniform(low=x1 + 1, high=x0)

    # Combine the lower samples with the higher sample
    samples = np.concatenate((lower_samples, [higher_sample]))

    # Ensure all values are within the range [0, x0]
    samples = np.clip(samples, 0, x0)

    return samples


def bounded_triangular_random(x0, mean_y):
    mode = 3 * mean_y - x0  # Solve for mode to achieve desired mean
    c = mode / x0  # Mode as a fraction of the range for the triangular distribution
    return triang.rvs(c, loc=0, scale=x0)




def find_beta_params(x0, V, y, x1, beta_fixed=2, tolerance=1e-5, max_iterations=100):
    """
    Find alpha for the Beta distribution given a fixed beta and constraints.
    
    Parameters:
    - x0: The upper bound of the interval (0, x0)
    - V: The specific value at x1
    - y: The desired mean of the Beta distribution
    - x1: The point at which the value is fixed
    - beta_fixed: The fixed beta parameter (default is 2)
    - tolerance: The tolerance for convergence
    - max_iterations: The maximum number of iterations for finding alpha
    
    Returns:
    - alpha: The calculated alpha parameter
    """
    # Calculate alpha based on desired mean y
    alpha = (y * beta_fixed) / (1 - y)

    # Ensure the function meets the specific value at x1
    for iteration in range(max_iterations):
        # Compute the Beta function value with current alpha
        B_alpha_beta = beta_function(alpha, beta_fixed)
        
        # Calculate the PDF at x1
        pdf_value = (x1**(alpha - 1)) * ((1 - x1)**(beta_fixed - 1)) / B_alpha_beta
        
        # Calculate the difference from the desired value V
        error = pdf_value - V
        
        # Check for convergence
        if abs(error) < tolerance:
            break
        
        # Update alpha using gradient descent
        alpha -= error * 0.1  # Learning rate

    return alpha, beta_fixed


def bounded_beta_random(x0, mean_y, alpha=2):
    # Calculate beta to achieve desired mean
    beta_param = alpha * (x0 - mean_y) / mean_y
    return beta.rvs(alpha, beta_param) * x0

def bounded_gaussian_random(x0, mean_y, std_dev):
    # Calculate the bounds in terms of the truncated normal distribution
    lower_bound = (0 - mean_y) / std_dev
    upper_bound = (x0 - mean_y) / std_dev
    # Generate a random sample from the truncated normal distribution
    return truncnorm(a=lower_bound, b=upper_bound, loc=mean_y, scale=std_dev).rvs()


def bounded_exponential_random(x0, rate_parameter=1.0):
    scale = 1 / rate_parameter
    upper_bound = x0 / scale
    return truncexpon(b=upper_bound, scale=scale).rvs()

def CCTwoCC(Td):
    bet = 17.625
    gam = 243.05
    return np.exp(bet*Td/(gam+Td)), np.exp(2*bet*Td/(gam+Td)), np.exp(0.1*bet*Td/(gam+Td))

def gaussfun(x,mu=0,sigma=1):
    return np.exp(-(x-mu)**2/(2*sigma**2))

def random_binary(p):
    u = random.uniform(0,1)
    if (u < p):
        return True
    else:
        return False

def get_neighbors(i, j, rows, cols, flatindgridloc):
    # List to store the neighboring indices
    neighbors = []
    
    # Loop through the neighboring cells around (i, j)
    for di in [-4, 0, 4]:
        for dj in [-4, 0, 4]:
            # Skip the central point (i, j)
            if di == 0 and dj == 0:
                continue
            
            # Compute neighbor coordinates
            ni, nj = i + di, j + dj
            
            # Check if the neighbor is within grid bounds
            if (0 <= ni < rows and 0 <= nj < cols and (ni*cols+nj in flatindgridloc)):
                neighbors.append((ni, nj))
    
    return neighbors

def min_distance_grid(grid_size, x_coords, y_coords, Rst):
    # Combine x_coords and y_coords into a list of (x, y) tuples
    points = list(zip(x_coords, y_coords))
    
    # Initialize distance grid with infinities
    distances = np.full((grid_size, grid_size), np.inf)
    
    # Initialize the queue with all points as sources, with a distance of 0
    queue = deque()
    for x, y in points:
        distances[x, y] = 0
        queue.append((x, y, 0))  # (row, col, distance)
    
    # Define the 4 possible directions (N, E, S, W)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    # BFS to propagate minimum distances
    while queue:
        x, y, dist = queue.popleft()
        
        # Only continue if the current distance is within the threshold
        if dist <= Rst:
            # Explore neighbors
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                # Check if the neighbor is within bounds and can be updated with a shorter distance
                if 0 <= nx < grid_size and 0 <= ny < grid_size and distances[nx, ny] > dist + 1:
                    distances[nx, ny] = dist + 1
                    queue.append((nx, ny, dist + 1))
    distances[distances > Rst] = Rst + 1  # or any other fixed value you prefer
    
    return distances

itd = int(sys.argv[1])

# 1D grid
Rcv = 5 # km
Rst = 300 # km
sig = 15 # km,  84, 10

dT = 1
Td = np.arange(0,22,dT)
Ntd = len(Td)
fac = 2*np.pi*sig**2*(1-np.exp(-Rcv**2/(2*sig**2)))
Lightdensity = np.zeros((Ntd))
#Lightdensity[7:] = ((1*np.exp(0.41*Td[7:]-0.41*13.5))/100)#/sig**2 #fac, 5 # reading from article fig
#Lightdensity[0:7] = Lightdensity[7] 
Lightdensity = ((1*np.exp(0.41*Td-0.41*13.5))/100)#/sig**2 #fac, 5 # reading from article fig

pclust = 0.99 # probability that a lightning strike is next to a first one
nrep = 10 # Monte Carlo for the position of the lightning strikes
isclustering = 2


nt = 100
cvfraU = np.zeros((Ntd))
cvfraC = np.zeros((Ntd))
cvfraS = np.zeros((Ntd))

Nun = np.zeros((Ntd))
Ncv = np.zeros((Ntd))
Nst = np.zeros((Ntd))


    
#for inlight in range(0,nnlight): # loop on the number of lightning strike
#for irep in range(0,nrep):
# random position of the lightning strikes

nlight = np.arange(10,Ntd*20+1,20)
nlight = 100*np.ones((Ntd))#5 + 2*(Td/3)**3 15000
Nx = (np.round(np.sqrt(16*nlight/Lightdensity))).astype(int)
Ny = Nx
#Nx = 2000
#Ny = 2000
dx = 1
dy = 1
xxx = np.arange(0,Nx[itd],dx) # km
yyy = np.arange(0,Ny[itd],dy)

XXX, YYY = np.meshgrid(xxx,yyy)
XXX = np.transpose(XXX)
YYY = np.transpose(YYY)

xxxlight = np.arange(0,Nx[itd],4)
yyylight = np.arange(0,Ny[itd],4)
flatgridind = np.array([[xxxlightl*len(yyy) + yyylightl for xxxlightl in xxxlight] for yyylightl in yyylight]).flatten().astype(int)



if isclustering == 0:        
    ixlight = 4*np.array(random.choices(range(0, int(Nx[itd]/4)), k=int(nlight[itd])))
    iylight = 4*np.array(random.choices(range(0,int(Ny[itd]/4)),k=int(nlight[itd])))
    xxxlight = xxx[ixlight]
    yyylight = yyy[iylight]

# introduce clustering in the form of a probability
if isclustering == 2:
    xxxx = int(Nx[itd]/2) + 4*np.arange(-int(0.5*np.sqrt(nlight[itd])),int(0.5*np.sqrt(nlight[itd])))
    yyyy = int(Ny[itd]/2) + 4*np.arange((-int(0.5*np.sqrt(nlight[itd]))),int(0.5*np.sqrt(nlight[itd])))
    XXXX, YYYY = np.meshgrid(xxxx,yyyy)
    ixlight = list(XXXX.flatten().astype(int))
    iylight = list(YYYY.flatten().astype(int))

    
if isclustering == 1:
    flatgridindloc = list(flatgridind)
    ix0light = 4*random.randint(0,int(Nx[itd]/4)-1)
    iy0light = 4 * random.randint(0,int(Ny[itd]/4)-1) # first lightning strike
    
    ixlight = [ix0light]
    iylight = [iy0light]
    ilight = 1
    flatgridindloc.remove(ix0light*len(yyy)+iy0light)
    
    while (ilight < int(nlight[itd])):
        print(ilight,nlight[itd])
        islightclust = random_binary(pclust)
        if islightclust:
            pts = get_neighbors(ixlight[-1], iylight[-1], len(xxx), len(yyy),flatgridindloc)
            nneigh =len(pts)
            if (nneigh >0):
                irand = random.randint(0,nneigh-1)
                ixlight.append(pts[irand][0])
                iylight.append(pts[irand][1])
                ilight += 1
                flatgridindloc.remove(pts[irand][0]*len(yyy)+pts[irand][1])
            else:
                irand = int(flatgridindloc[random.randint(0,len(flatgridindloc)-1)])
                ixlightloc = int(irand/len(yyy))
                iylightloc = irand - ixlightloc*len(yyy)
                ixlight.append(ixlightloc)
                iylight.append(iylightloc)
                ilight += 1
                flatgridindloc.remove(irand)
        else:
            irand = int(flatgridindloc[random.randint(0,len(flatgridindloc)-1)])
            ixlightloc = int(irand/len(yyy))
            iylightloc = irand - ixlightloc*len(yyy)
            ixlight.append(ixlightloc)
            iylight.append(iylightloc)
            ilight += 1
            flatgridindloc.remove(irand)


# Gaussians for the probability of convection within a distance x,y of a lightning strike
pdfconv = np.zeros((len(xxx),len(yyy)))
xxxloc = np.arange(-30*sig,30*sig,dx)
yyyloc = np.arange(-30*sig,30*sig,dy)
XXXloc, YYYloc = np.meshgrid(xxxloc,yyyloc)
XXXloc = np.transpose(XXXloc)
YYYloc = np.transpose(YYYloc)
rrrloc = np.sqrt(XXXloc**2+YYYloc**2)
gaussloc = gaussfun(rrrloc,mu=0,sigma=sig)
dist = (Rst + 1) * np.ones((len(xxx),len(yyy))) 
 
for iilight in range(0,int(len(ixlight))):
    ixs = min(max((ixlight[iilight] + int(-30*sig/dx)),0),len(xxx)-1)
    ixe = min(max(ixlight[iilight] + int(30*sig*dx),0),len(xxx)-1)
    iys = min(max(iylight[iilight] + int(-30*sig/dy),0),len(yyy)-1)
    iye = min(max(iylight[iilight] + int(30*sig/dy),0),len(yyy)-1)
 
    ixsg = max(int(30*sig/dx)-ixlight[iilight],0)
    ixeg = len(xxxloc) - max(ixlight[iilight]+int(30*sig/dx) + 1 - len(xxx),0)
 
    iysg = max(int(30*sig/dy)-iylight[iilight],0)
    iyeg = len(yyyloc) - max(iylight[iilight] + int(30*sig/dy) + 1 - len(yyy),0)
    pdfconv[ixs:ixe,iys:iye] = np.maximum(pdfconv[ixs:ixe,iys:iye],gaussloc[ixsg:ixeg,iysg:iyeg])
    
    ixs = min(max((ixlight[iilight] + int(-(Rst+1)/dx)),0),len(xxx)-1)
    ixe = min(max(ixlight[iilight] + int((Rst+1)/dx),0),len(xxx)-1)
    iys = min(max(iylight[iilight] + int(-(Rst+1)/dy),0),len(yyy)-1)
    iye = min(max(iylight[iilight] + int((Rst+1)/dy),0),len(yyy)-1)
    rloc = np.sqrt((XXX[ixs:ixe,iys:iye]-xxx[ixlight[iilight]])**2 + (YYY[ixs:ixe,iys:iye] - yyy[iylight[iilight]])**2)
    dist[ixs:ixe,iys:iye] = np.minimum(dist[ixs:ixe,iys:iye],rloc)
# minimum distance
#dist2 = min_distance_grid(len(xxx), xxx[ixlight], yyy[iylight], Rst)
 
# Expected value of the frequency of convective points in the unclassified region
# sum of the probabilities divided by the number of points
 
#dist = np.array([[np.amin(np.sqrt((xxx[ix] - xxxlight)**2+(yyy[iy]-yyylight)**2)) for ix in range(0,len(xxx))] for iy in range(0,len(yyy))])
# Conv
# Unclassified
indun = np.logical_and(dist>=Rcv,dist<Rst)
indst = dist>Rst
indcv = dist<Rcv
cvfraU[itd] = np.sum(pdfconv[indun])/np.sum(indun)
cvfraC[itd] = np.sum(pdfconv[indcv])/np.sum(indcv)
cvfraS[itd] = np.sum(pdfconv[indst])/np.sum(indst)
 
Ncv[itd] = np.sum(indcv)
Nst[itd] = np.sum(indst)
Nun[itd] = np.sum(indun)


if 0:
    # Define the square region in the center (e.g., 50x50 km square around the center)
    square_half_size = 4 * np.sqrt(nlight[itd])/2  # Half side of the square (25 km on each side)
    is_square = (np.abs(XXX - Nx[itd]/2) <= square_half_size) & (np.abs(YYY - Ny[itd]/2) <= square_half_size)

    # Create a matrix for the values based on distance criteria
    Z = np.full_like(dist, 3)  # Default to 3 (for red region)
    Z[dist <= Rst] = 2         # Magenta region (distance within 300 km)
    Z[is_square] = 1               # Blue square region in the center

    # Define contour levels and colors
    levels = [0, 1, 2, 3]  # Levels correspond to Z values
    colors = [
    (0, 0, 1),     # Blue: RGB(0, 0, 1)
    (0.75, 0, 0.75),   # Custom Magenta: RGB(1, 0, 0.5)
    (1, 0, 0)      # Red: RGB(1, 0, 0)
    ]
    
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([0, 1, 2, 3], cmap.N)  # Ensure discrete regions
    props = dict(boxstyle='round',facecolor='goldenrod',alpha=1)
    # Plot with contourf
    f, (ax1, ax2) = plt.subplots(1,2,figsize=(14.,7.))
    contour = ax1.contourf(XXX, YYY, Z, levels=levels, cmap=cmap, norm=norm)
    ax1.contour(XXX,YYY,Z,levels=levels,colors='k')
    ax1.scatter(XXX[570:1030:50,570:1030:50],YYY[570:1030:50,570:1030:50],s= 50, marker = '+',c="Red",linewidths=0.5)
    ax1.plot([470,580],[Ny[itd]/2,Ny[itd]/2],'k',linewidth=2)
    #plt.plot([Nx[itd]/2 - square_half_size - np.cos(np.pi/4)*Rst,Nx[itd]/2 - square_half_size], [Ny[itd]/2 - square_half_size - np.cos(np.pi/4)*Rst,Ny[itd]/2 - square_half_size],'k',linewidth = 0.5)
    ax1.text(400,1150,'Unclassified',fontweight='bold',fontsize=12)
    ax1.text(1250,100,'Stratiform',fontweight='bold',fontsize=12)
    
    start_x, start_y = Nx[itd]/2 - square_half_size - np.cos(np.pi/4)*Rst, Ny[itd]/2 - square_half_size - np.cos(np.pi/4)*Rst # Starting point of the arrow (outside)
    end_x, end_y = Nx[itd]/2 - square_half_size, Nx[itd]/2 - square_half_size         # Ending point of the arrow (inside blue square)
    ax1.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
             arrowprops=dict(arrowstyle='<->', lw=0.5, color='black'))
    ax1.text(450,350,'$\mathrm{R_{st} = 300\,km}$',fontsize=12,fontweight='bold')

    start_x, start_y = Nx[itd]/2 + square_half_size - 40, Ny[itd]/2 + square_half_size + 20 # Starting point of the arrow (outside)
    end_x, end_y = Nx[itd]/2 + square_half_size+20, Ny[itd]/2 + square_half_size + 20        # Ending point of the arrow (inside blue square)
    ax1.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
             arrowprops=dict(arrowstyle='<->', lw=0.5, color='black'))
    ax1.text(920,1080,'$\mathrm{R_{cv} = 5\,km}$',fontsize=12,fontweight='bold')


    #plt.arrow(1070, 910, -150, -60, head_width=10, head_length=20, fc='red', ec='red')  # Adjust coordinates as needed
    #plt.text(1050,930,'Lightning\n strike',fontsize=12,color='red')
    #plt.text(1050,930,'Convective',fontweight='bold',fontsize=12)
    ax1.text(630,930,'Convective',fontweight='bold',fontsize=12)
    ax1.text(100,1500,"$\mathbf{T_{d} = 18\,^{o}C}$",bbox=props,fontsize=12,horizontalalignment="left",verticalalignment='top',fontweight='bold')


    # Create legend handles using RGB values
    #handles = [plt.Line2D([0], [0], color=color_map[key], lw=4, label=labels[key]) for key in color_map]
    
    # Display the legend
    #plt.legend(handles=handles, loc='upper right')
    
    # Label and display
    ax1.set_xlabel('X (km)',fontsize = 12)
    ax1.set_ylabel('Y (km)',fontsize=12)
    ax1.tick_params(axis='x', labelsize=12)  # Increase x-axis tick label font size
    ax1.tick_params(axis='y', labelsize=12)  # Increase y-axis tick label font size
    ax1.text(-0.8,1592,'a',color='k',fontweight='bold',fontsize=18)

    
    
    ax2.plot(XXX[:,800],pdfconv[:,800],'b',linewidth = 2)
    ax2.plot(XXX[0:545,800],pdfconv[0:545,800],color=[0.75,0,0.75],linewidth = 2)
    ax2.plot([ixlight[0],ixlight[0]],[-1,1],'k--')
    ax2.scatter(ixlight[0:15],np.ones((15)),s=100,marker='+',color='r')
    ax2.annotate('', xy=(ixlight[0]+0.5, 0.943), xytext=(ixlight[0]- 5.5, 0.943),
             arrowprops=dict(arrowstyle='<->', lw=1, color='black'))
    ax2.text(521,0.913,'$\mathrm{R_{cv} = 5\,km}$',fontsize=12)

    ax2.annotate('', xy=(ixlight[0]+0.5, np.exp(-0.5)), xytext=(ixlight[0]- sig, np.exp(-0.5)),
             arrowprops=dict(arrowstyle='<->', lw=1, color='black'))
    ax2.text(513,np.exp(-0.5)-0.025,'$\mathrm{\sigma = 15\,km}$',fontsize=12)
    ax2.text(485,0.05,'Unclassified',color=[0.75,0,0.75],fontsize = 12)
    ax2.text(555,0.95,'Convective',color=[0.,0,1],fontsize = 12)
    ax2.set_xlabel('X (km)',fontsize = 12)
    ax2.spines['bottom'].set_linewidth(2)
    ax2.spines['top'].set_linewidth(2)
    ax2.set_ylabel('Probability of convective precipitation',fontsize = 12)
    ax2.tick_params(axis='x', labelsize=12)  # Increase x-axis tick label font size
    ax2.tick_params(axis='y', labelsize=12)  # Increase y-axis tick label font size
    ax2.set_xlim(470,580)
    ax2.set_ylim(-0.02,1.02)
    ax2.text(470,1.025,'b',color='k',fontweight='bold',fontsize=18)
    plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/StatModelMethod_article.png',bbox_inches='tight',dpi=300)
    plt.show()
        
    
    #f = plt.figure()
    #ax = f.add_subplot(111)
    #plt.contourf(xxx,yyy,pdfconv,levels=np.arange(0,1.05,0.05),cmap='coolwarm_r'),plt.colorbar()
    #plt.scatter(XXX[570:1030:50,570:1030:50],YYY[570:1030:50,570:1030:50],s= 2, marker = '+',c="Red")
    #plt.contour(dist,levels=[4,300])
    #plt.plot([Nx/2 - square_half_size - np.cos(np.pi/4)*Rst,Nx/2 - square_half_size], [Ny/2 - square_half_size - np.cos(np.pi/4)*Rst,Ny/2 - square_half_size],'k')
#plt.contour(indun,colors='k')
#plt.axis([2000,3000,2000,3000])
#print(np.mean(pdfconv[indun]))
#plt.plot(xxx,pdfconv)
#plt.plot(xxx[indun],pdfconv[indun],'m')
#plt.plot(xxxlight,pdfconv[4*ilight],'r.')
#plt.plot(xxx[indst],pdfconv[indst],'r.')
#plt.plot(xxx[indcv],pdfconv[indcv],'b.')
#plt.yscale('log')
 #cvfraU[inlight] *= 1/nrep



#plt.plot(nlight,cvfraU)
#plt.axis([0,200,0,1])

with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/SimpleModelv6_" + str(itd) + ".pickle",'wb') as f:
    pickle.dump([Td,cvfraU,cvfraC,cvfraS,Ncv,Nun,Nst,Rcv,Rst,Nx,Ny,dx,dy],f)
    



if 0:
    for itd in range(0,22):
        with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/SimpleModelv6_" + str(itd) + ".pickle",'rb') as f:
            Td,cvfraUl,cvfraCl,cvfraSl,Ncvl,Nunl,Nstl,Rcv,Rst,Nx,Ny,dx,dy = pickle.load(f)
    
        #print(inlight-1,Ncvl[itd],Ncvl[itd]/(inlight-1))
        if (itd == 0):
            cvfraC = cvfraCl
            cvfraU = cvfraUl
            cvfraS = cvfraSl
            Ncv = Ncvl
            Nun = Nunl
            Nst = Nstl
        else:
            cvfraC = cvfraC + cvfraCl
            cvfraU = cvfraU + cvfraUl
            cvfraS = cvfraS + cvfraSl
            Ncv = Ncv + Ncvl
            Nst = Nst +Nstl
            Nun = Nun + Nunl
            
            
    # Convective and Stratiform Rates
    Ntd = len(Td)
    CCTd, TwoCCTd, _HalfCCTd = CCTwoCC(Td)
    Pr0Conv = 30 # mm/h
    PrConv = Pr0Conv * CCTd
    Pr0Strat =  Pr0Conv / 7.5
    PrStrat = Pr0Strat * CCTd
    
    # Parameters for the precipitation distributions (exponentials)
    # CDF: (1 - exp(-lambda (Pr-0.1)))
    # PDF: lamda exp(-lamda (Pr-0.1))
    # Pr99 = 0.1 + (-1/lamda)*ln(0.01) 
    # lamda = -ln(0.01)/(Pr99 - 0.1) 
    lamda_conv = -np.log(0.01)/(PrConv-0.1)
    lamda_strat = -np.log(0.01)/(PrStrat-0.1)
    #
    
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7.pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)
          
    # interpolate histall
    hhh = (0.5*(hist_aaa[1:] + hist_aaa[0:-1]))[9:52:2]
    
    Ntot = 100000000*hhh#hist_allnp.array([0.02,0.04,0.05,0.06,0.07,0.075,0.066,0.062,0.058,0.054,0.05,0.05,0.05,0.05,0.05,0.045,0.038,0.03,0.022,0.014,0.007,0.003])

    PrA99 = np.zeros((Ntd))*np.nan
    PrC99 = np.zeros((Ntd))*np.nan
    PrU99 = np.zeros((Ntd))*np.nan
    PrS99 = np.zeros((Ntd))*np.nan
    
    Ncvl = (Ncv/(Ncv+Nst+Nun))*Ntot
    Nstl = (Nst/(Ncv+Nun+Nst))*Ntot
    Nunl = (Nun*Ntot/(Ncv+Nun+Nst))
    
    Nun = Nunl
    Ncv = Ncvl
    Nst = Nstl
    
    
    PdfC = Ncv / np.sum(Ncv*dT)
    PdfU = Nun / np.sum(Nun*dT)
    PdfS = Nst / np.sum(Nst*dT)
    PdfA = Ntot / np.sum(Ntot*dT)
    # Assign Convective, Stratiform, and unclassified points. And calculate scalings
    for itd in range(0, Ntd):
        Ntotl = Ntot[itd]
    
        # Convective will be the Nconv first points
        if np.isfinite(cvfraC[itd]):
            NconvC = int(cvfraC[itd]*Ncv[itd])
        if np.isfinite(cvfraU[itd]):
            NconvU = int(cvfraU[itd]*Nun[itd])
        if np.isfinite(cvfraS[itd]):
            NconvS = int(cvfraS[itd]*Nst[itd])
        # Attribute precipitation intensities assuming exponential distributions
        if np.isfinite(cvfraC[itd]):
            nconvloc = 0
            prconvloc = []
            while (nconvloc < NconvC): 
                uuu = np.random.exponential(scale = 1/lamda_conv[itd])
                prconvloc.append(uuu+0.1)
                nconvloc += 1
                    
            nstratloc = 0
            prstratloc = []
            while (nstratloc < Ncv[itd] - NconvC): 
                uuu = np.random.exponential(scale = 1/lamda_strat[itd])
                prstratloc.append(uuu+0.1)
                nstratloc += 1
                    
            PrIntC = np.array(prconvloc + prstratloc)
        else:
            PrIntC = np.array([])
        if np.isfinite(cvfraU[itd]):
        
            nconvloc = 0
            prconvloc = []
            while (nconvloc < NconvU): 
                uuu = np.random.exponential(scale = 1/lamda_conv[itd])
                prconvloc.append(uuu+0.1)
                nconvloc += 1
                        
            nstratloc = 0
            prstratloc = []
            while (nstratloc < Nun[itd] - NconvU): 
                uuu = np.random.exponential(scale = 1/lamda_strat[itd])
                prstratloc.append(uuu+0.1)
                nstratloc += 1
                        
            PrIntU = np.array(prconvloc + prstratloc)
        else:
            PrIntU = np.array([])
        if np.isfinite(cvfraS[itd]):
            nconvloc = 0
            prconvloc = []
            while (nconvloc < NconvS): 
                uuu = np.random.exponential(scale = 1/lamda_conv[itd])
                prconvloc.append(uuu+0.1)
                nconvloc += 1
                        
            nstratloc = 0
            prstratloc = []
            while (nstratloc < Nst[itd] - NconvS): 
                uuu = np.random.exponential(scale = 1/lamda_strat[itd])
                prstratloc.append(uuu+0.1)
                nstratloc += 1
                        
            PrIntS = np.array(prconvloc + prstratloc)
        else:
            PrIntS = np.array([])
        
        PrIntA = np.concatenate((PrIntC,PrIntS,PrIntU))
        
        if len(PrIntC)>500:
            PrC99[itd] = np.nanpercentile(PrIntC,99)
        if len(PrIntU)>500:
            PrU99[itd] = np.nanpercentile(PrIntU,99)
        if len(PrIntS)>500:
            PrS99[itd] = np.nanpercentile(PrIntS,99)
        if len(PrIntA)>500:
            PrA99[itd] = np.nanpercentile(PrIntA,99)

        
        
    #PrIntA = [np.concatenate((PrIntC[itd,:].flatten(),PrIntU[itd,:].flatten(),PrIntS[itd,:].flatten())) for itd in range(0,Ntd)]
    #PrA99 = [np.nanpercentile(np.array(PrIntA[itd]),99) for itd in range(0,Ntd)]

    #PrIntC = [PrIntC[itd,:].flatten() for itd in range(0,Ntd)]
    #PrC99 = [np.nanpercentile(np.array(PrIntC[itd]),99) for itd in range(0,Ntd)]
    
    #PrIntU = [PrIntU[itd,:].flatten() for itd in range(0,Ntd)]
    #PrU99 = [np.nanpercentile(np.array(PrIntU[itd]),99) for itd in range(0,Ntd)]
    
    #PrIntS = [PrIntS[itd,:].flatten() for itd in range(0,Ntd)]
    #PrS99 = [np.nanpercentile(np.array(PrIntS[itd]),99) for itd in range(0,Ntd)]
    

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Liberation Sans']
    plt.rcParams['font.size'] = 7
    
    xlims = [(0,10),(0,18),(10,25),(2,17)]
    ylims = [(5,30),(8,150),(20,200),(5,100)]
    
    ytickpos = [10,100]
    yticklab = ["10","100"]
    f, (ax1, ax2) = plt.subplots(2,1,gridspec_kw={'height_ratios':[2.7,1]},figsize=(6.,7.))
    
    ## all precips
    ax1.semilogy(Td,PrA99,color=[0,0,0.],linewidth=2,marker='.')  
    ## convective precips
    ax1.semilogy(Td,PrC99,color=[0,0,1.],linewidth=2,marker='.')  
    ## strat precips
    ax1.semilogy(Td,PrS99,color=[1,0,0],linewidth=2,marker='.')  
    ## unclassified precips
    ax1.semilogy(Td,PrU99,color=[1,0,1],linewidth=2,marker='.')
    
    ## Histograms
    ax2.plot(Td,PdfA,color=[0,0,0.],linewidth=2)
    ax2.plot(Td,PdfC,color=[0,0,1.],linewidth=2)
    ax2.plot(Td,PdfS,color=[1,0,0.],linewidth=2)
    ax2.plot(Td,PdfU,color=[1,0,1],linewidth=2)
    
    
    ## CC curves
    ax1.semilogy(Td,0.625*TwoCCTd,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(Td,1.25*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(Td,2.5*TwoCCTd,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(Td,2.5*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(Td,5*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(Td,10*TwoCCTd,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(Td,10*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(Td,20*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(Td,40*TwoCCTd,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(Td,40*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(Td,80*CCTd,color=[0.4,0.4,0.4],linestyle='--')
    #ax1.semilogy(tempCC,2.5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    #ax1.semilogy(tempCC,2.5*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    #ax1.semilogy(tempCC,5*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    #ax1.semilogy(tempCC,10*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    #ax1.semilogy(tempCC,10*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    #ax1.semilogy(tempCC,20*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    #ax1.semilogy(tempCC,40*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    #ax1.semilogy(tempCC,40*np.exp(2*0.068*tempCC),color=[0.2,0.2,0.2],linestyle='--')
    #ax1.semilogy(tempCC,80*np.exp(0.068*tempCC),color=[0.4,0.4,0.4],linestyle='--')
    
    ax1.text(19,20,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=12)
    ax1.text(1,14,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=12)
    
    ## Axes format
    ax2.set_xlabel("Surface dew point temperature ($\mathrm{^{o}}$C)")
    ax1.set_ylabel("Precipitation rate (mm h$^{-1}$)")
    ax2.set_ylabel("PDF ($\mathrm{^{o}}$C$^{-1}$)")
    ax1.set_xticklabels([])
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.set_xlim(-1,22)
    ax2.set_xlim(-1,22)
    ax1.set_ylim(3,120)
    ax2.set_ylim(0,0.2)
    ax1.legend(["All", "Convective", "Stratiform","Unclassified"],loc=2)
    plt.subplots_adjust(hspace=0.1)
    #plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/Scaling_all.png',bbox_inches='tight',dpi=300)
    plt.show()
    
    #plt.figure()    
    #plt.semilogy(100*Ncv/Ntot)
    
    
    #Lightdensity = 100*((0.1*np.exp(0.41*Td-0.41*13.5))/100)/sig**2 #fac, 5 # reading from article fig
    #for Req in range(10,60,1):
    #    #Req = sig
    #    Aa = 100#Lightdensity*Nx*Ny
    #    Aa = nlight
    #    
    #    nunc = np.pi*Req*(Req+(2/np.sqrt(np.pi))*np.sqrt(Aa))
    #    nun = np.pi*Rst*(Rst+(2/np.sqrt(np.pi))*np.sqrt(Aa))
    #    plt.plot(nunc/nun)
    #    plt.plot(cvfraU)
    #    plt.axis([0,22,0.,0.15])
    
    
    ############################################## SCALINGS ALL AND STATISTICAL MODEL #############################################################
    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7.pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,istallb_td,istallb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)
          
    
    distrad = np.array([4,5,6,7,8,10,12,15,20,30,50,100,150,200,300]) # in km 
    bet = 17.625
    gam = 243.05
    iconv = 2
    
    prall = prbaaa_td[0]
    prallseas = prbaaaseas_td[:,0]
    prall_temp = prbaaa_temp[0]
    tdall = tdbaaa[0]
    tdallseas = tdbaaaseas[:,0]
    tempall = tempbaaa[0]
    histall = hist_aaa
    histallseas = hist_seas
    histall_temp = hist_aaa_temp
    prconv = prallb_td[iconv,0] # 5km
    prconvseas = prseasb_td[:,iconv,0] 
    prconv_rad = prallb_td[1:,0] # 5km
    prconv_temp = prallb_temp[iconv,0] # 5km
    prconv_rad_temp = prallb_temp[1:,0] # 5km
    tdconv = tdallb[iconv,0]
    tdconvseas = tdseasb[:,iconv,0]
    tdconv_rad = tdallb[1:,0]
    tempconv = tempallb[iconv,0]
    tempconv_rad = tempallb[1:,0]
    prmcs_rad = prb_td[2,:,0]
    prmcs_all = prbtype_td[2,0]
    prmcs_rad_temp = prb_temp[2,:,0]
    prmcs_all_temp = prbtype_temp[2,0]
    prradmcs_rad = prradmb_td[2,:,0]
    prradmcs_all = prradmbtype_td[2,0]
    tdmcs_rad = tdb[2,:,0]
    tdmcs_all = tdbtype[2,0]
    tempmcs_rad = tempb[2,:,0]
    tempmcs_all = tempbtype[2,0]
    histmcs = hist_type[2,:]
    histconv = hist_rad[iconv,:]
    histconvseas = hist_allseas[:,iconv,:]
    nevconv_rad = nev_all[:,1:]
    nevconv = nev_all[0,iconv] + nev_all[1,iconv] +  nev_all[2,iconv] + nev_all[3,iconv]
    nevconvseas = nev_allseas[:,iconv]
    nevall = nev_all[0,0] +  nev_all[0,-1] + nev_all[1,0] +  nev_all[1,-1]+ nev_all[2,0] +  nev_all[2,-1] + nev_all[3,0] +  nev_all[3,-1]
    nevallseas = nev_allseas[0,0] +  nev_allseas[0,-1] + nev_allseas[1,0] +  nev_allseas[1,-1]+ nev_allseas[2,0] +  nev_allseas[2,-1] + nev_allseas[3,0] +  nev_allseas[3,-1]
    nevmcs = nev_all[2,0] + nev_all[2,-1]
    
    histconv_temp = hist_rad_temp[2,:]
    nevconv_rad_temp = nev_all_temp[:,1:]
    nevconv_temp = nev_all_temp[1,1] +  nev_all_temp[2,1] + nev_all_temp[3,1]
    nevall_temp = nev_all_temp[0,0] +  nev_all_temp[0,-1] + nev_all_temp[1,0] +  nev_all_temp[1,-1]+ nev_all_temp[2,0] +  nev_all_temp[2,-1] + nev_all_temp[3,0] +  nev_all_temp[3,-1]
    nevmcs_temp = nev_all_temp[2,0] + nev_all_temp[2,-1]
    

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_0p1_strat180min.pickle",'rb') as f:
        prb_temp,prb_td,prradb_temp,prradb_td,prradmb_temp,prradmb_td,lightb_temp,lightb_td,tdb,tdb_ext,tempb,prallb_temp,prallb_td,prradallb_temp,prradallb_td,prradmallb_temp,prradmallb_td,lightallb_temp,lightallb_td,tdallb,tempallb,prbtype_td,prbtype_temp,prradbtype_temp,prradbtype_td,prradmbtype_temp,prradmbtype_td,lightbtype_temp,lightbtype_td,tdbtype,tempbtype,prbaaa_td,prbaaa_temp,prradmbaaa_temp,prradmbaaa_td,prradbaaa_temp,prradbaaa_td,lightbaaa_temp,lightbaaa_td,tdbaaa,tempbaaa,nbins,nsamples,nsampleseff,nsamplestype,nsamplesefftype,nsamplesall,nsampleseffall,nsamplesaaa,nsampleseffaaa,nsamplesind,nsamplesindtype,nsamplesindall,nsamplesindaaa,binhist,hist_type,hist_all,hist_rad,hist_aaa,binhist_temp,hist_type_temp,hist_all_temp,hist_rad_temp,hist_aaa_temp,prallbpdf_td,ballpdf_td,prbpdf_td,bpdf_td,binpdf,ttb_td,ttb_temp,ttallb_td,ttallb_temp,istb_td,istb_temp,nev_all,nev_all_temp,prseasb_temp,prseasb_td,prradseasb_temp,prradseasb_td,prradmseasb_temp,prradmseasb_td,lightseasb_temp,lightseasb_td,tdseasb,tdseasb_ext,tempseasb,nsamplesseas,nsampleseffseas,nsamplesindseas,hist_seas,hist_seas_temp,hist_allseas,hist_allseas_temp,nev_allseas,nev_allseas_temp,nev_seas,nev_seas_temp,prbaaaseas_temp,prbaaaseas_td,prradbaaaseas_temp,prradbaaaseas_td,prradmbaaaseas_temp,prradmbaaaseas_td,lightbaaaseas_temp,lightbaaaseas_td,tdbaaaseas,tdbaaaseas_ext,tempbaaaseas,nsamplesaaaseas,nsampleseffaaaseas,nsamplesindaaaseas = pickle.load(f)
    
    prstrat_rad = prallb_td[1:,0]
    prstrat_rad_temp = prallb_temp[1:,0]
    tdstrat_rad = tdallb[1:,0]
    tempstrat_rad = tempallb[1:,0]
    nevstrat_rad = nev_all[:,1:]
    nevstrat_rad_temp = nev_all_temp[:,1:]
    nevstrat = nev_all[0,-1] + nev_all[1,-1] + nev_all[2,-1] + nev_all[3,-1]
    
    prstrat = prallb_td[-1,0]
    prstratseas = prseasb_td[:,-1,0]
    tdstrat = tdallb[-1,0]
    tdstratseas = tdseasb[:,-1,0]
    histstrat = hist_rad[-1,:]
    histstratseas = hist_allseas[:,-1,:]
    nevstrat = nev_all[0,-1] +  nev_all[1,-1] + nev_all[2,-1] + nev_all[3,-1]
    nevstratseas = nev_allseas[:,-1]
    
    prstrat_temp = prallb_temp[-1,0]
    tempstrat = tempallb[-1,0]
    histstrat_temp = hist_rad_temp[-1,:]
    nevstrat_temp = nev_all_temp[:,1:]
    nevstrat_temp = nev_all_temp[0,-1] +  nev_all_temp[1,-1] + nev_all_temp[2,-1] + nev_all_temp[3,-1]

    with open("/dataspace/mcs-extreme-precipitation-and-future-climate/work/GermanyStations/data/tvsp_lightRadar_plotdatav7_StratAndConv.pickle",'rb') as f:
        tdb_convstrat, prb_convstrat, hist_convstrat, tdmixb, prmixb, hist_mix, binhist = pickle.load(f)




    xlims = [(0,10),(0,18),(10,25),(2,17)]
    ylims = [(5,30),(8,150),(20,200),(5,100)]
    TdCC = np.arange(-2,25,1)
    prCC, prTwoCC,_ = CCTwoCC(TdCC)
    bincNorm = 0.5 * (binhist[0:-1] + binhist[1:])

    ytickpos = [10,100]
    yticklab = ["10","100"]
    perc = np.array([50,75,90,95,99,99.5,99.9])
    iperc = 4
    f, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2,2,gridspec_kw={'height_ratios':[2.7,1]},figsize=(7.9,(7.9/10)*6.))

    ## all precips
    ax1.semilogy(Td,PrA99,color=[0,0,0.],linewidth=2,marker='.')  
    ## convective precips
    ax1.semilogy(Td,PrC99,color=[0,0,1.],linewidth=2,marker='.')  
    ## strat precips
    ax1.semilogy(Td,PrS99,color=[1,0,0],linewidth=2,marker='.')  
    ## unclassified precips
    ax1.semilogy(Td,PrU99,color=[0.75,0,0.75],linewidth=2,marker='.')
    
    
    ## Histograms
    ax3.set_axis_off()
    host3 = f.add_subplot(2,2,3,axes_class=HostAxes)
    par3 = host3.get_aux_axes(viewlim_mode=None,sharex=host3)
    host3.axis["right"].set_visible(False)
    par3.axis["right"].set_visible(True)
    par3.axis["right"].major_ticklabels.set_visible(False)
    par3.axis["right"].major_ticklabels.set_visible(False)
    par3.axis["right"].label.set_visible(True)
    host3.plot(Td,PdfA,color=[0,0,0.],linewidth=2)
    host3.plot(Td,PdfC,color=[0,0,1.],linewidth=2)
    host3.plot(Td,PdfS,color=[1,0,0.],linewidth=2)
    host3.plot(Td,PdfU,color=[0.75,0,0.75],linewidth=2)
    
    ## Conv fraction

    par3.plot(Td,Ncv/Ntot,color=[0.4,0.4,0.4],linewidth=0.7)
    par3.fill_between(Td,0,Ncv/Ntot,color=[0.9,0.9,0.9],label='_nolegend_')
    par3.set_yscale("log")
    par3.set_ylim([0.001,1])
    par3.set(yticks=[0.001,0.01,0.1,1])
    par3.axis["right"].minor_ticks.set_visible(False)


    ## CC curves
    ax1.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax1.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax1.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

    ax1.text(19.5,20.8,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
    ax1.text(1,13.5,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')
    ax1.text(-0.8,135,'a',color='k',fontweight='bold',fontsize=7)
    host3.text(-0.8,0.225,'c',color='k',fontweight='bold',fontsize=7)

    ## Axes format
    host3.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
    ax1.set_ylabel("Precipitation rate, $P_{99}$ (mm h$^{-1}$)")
    host3.set_ylabel("PDF ($\mathrm{^{o}}$C$^{-1}$)")
    ax1.set_xticklabels([])
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.yaxis.set_minor_formatter(ScalarFormatter())
    ax1.set_yticks(ytickpos)
    ax1.set_yticklabels(yticklab) 
    ax1.set_yticklabels("",minor=True)    
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax1.set_xlim(-1,24)
    host3.set_xlim(-1,24)
    ax1.set_ylim(3,130)
    ax1.legend(["Total", "Convective", "Stratiform","Unclassified"],loc="lower right")
    ax1.set_title("Statistical model")
    ax1.tick_params(direction='in',which='both') 
    host3.tick_params(direction='in',which='both') 
    ax1.yaxis.set_ticks_position("both")
    ax1.xaxis.set_ticks_position("both")
    host3.yaxis.set_ticks_position("both")
    host3.xaxis.set_ticks_position("both")
    host3.set_ylim(0.,0.22)
    host3.set_yticks([0,0.1,0.2])

    ytickpos = [10,100]
    yticklab = ["10","100"]

    ## all precips
    ax2.semilogy(tdall,60*prall[:,iperc,1],color=[0,0,0.],linewidth=2,marker='.')  
    ax2.fill_between(tdall[:],60*prall[:,iperc,0],60*prall[:,iperc,2],color=[0.4,0.4,0.4],linewidth=1,label='_nolegend_')
    ax2.semilogy(tdall[:],60*prall[:,iperc,0],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
    ax2.semilogy(tdall[:],60*prall[:,iperc,2],color=[0,0,0.],linewidth=0.5,label='_nolegend_')
    ## convective precips
    ax2.semilogy(tdconv,60*prconv[:,iperc,1],color=[0,0,1.],linewidth=2,marker='.')  
    ax2.fill_between(tdconv[:],60*prconv[:,iperc,0],60*prconv[:,iperc,2],color=[0.8,0.8,1],linewidth=1,label='_nolegend_')
    ax2.semilogy(tdconv[:],60*prconv[:,iperc,0],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
    ax2.semilogy(tdconv[:],60*prconv[:,iperc,2],color=[0,0,1.],linewidth=0.5,label='_nolegend_')
    ## strat precips
    ax2.semilogy(tdstrat,60*prstrat[:,iperc,1],color=[1,0,0],linewidth=2,marker='.')  
    ax2.fill_between(tdstrat[:],60*prstrat[:,iperc,0],60*prstrat[:,iperc,2],color=[1,0.8,0.8],linewidth=1,label='_nolegend_')
    ax2.semilogy(tdstrat[:],60*prstrat[:,iperc,0],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
    ax2.semilogy(tdstrat[:],60*prstrat[:,iperc,2],color=[1,0,0.],linewidth=0.5,label='_nolegend_')
    ## Unclassified precips
    ax2.semilogy(tdmixb,60*prmixb[:,iperc,1],color=[0.75,0,0.75],linewidth=2,marker='.')  
    ax2.fill_between(tdmixb[:],60*prmixb[:,iperc,0],60*prmixb[:,iperc,2],color=[1,0.8,1],linewidth=1,label='_nolegend_')
    ax2.semilogy(tdmixb[:],60*prmixb[:,iperc,0],color=[0.75,0,0.75],linewidth=0.5,label='_nolegend_')
    ax2.semilogy(tdmixb[:],60*prmixb[:,iperc,2],color=[0.75,0,0.75],linewidth=0.5,label='_nolegend_')


    ## Histograms
    ax4.set_axis_off()
    host4 = f.add_subplot(2,2,4,axes_class=HostAxes)
    par4 = host4.get_aux_axes(viewlim_mode=None,sharex=host3)
    par4.axis["right"].toggle(all=True)    
    host4.axis["right"].set_visible(False)
    par4.axis["right"].set_visible(True)
    par4.axis["right"].major_ticklabels.set_visible(True)
    par4.axis["right"].label.set_visible(True)
    par4.axis["right"].minor_ticks.set_visible(False)
    host4.plot(bincNorm,histall,color=[0,0,0.],linewidth=2)
    host4.plot(bincNorm,histconv,color=[0,0,1.],linewidth=2)
    host4.plot(bincNorm,histstrat,color=[1,0,0.],linewidth=2)
    host4.plot(bincNorm, hist_mix,color=[0.75,0,0.75],linewidth=2)


    # Conv fraction
    par4.plot(bincNorm[27:55],((histconv/histall)*(nevconv/nevall))[27:55],color=[0.4,0.4,0.4],linewidth=0.7)
    par4.fill_between(bincNorm[27:55],0,((histconv/histall)*(nevconv/nevall))[27:55],color=[0.9,0.9,0.9],label='_nolegend_')
    par4.set_yscale("log")
    par4.set_ylim([0.001,1])
    par4.set(yticks=[0.001,0.01,0.1,1],yticklabels=["0.1","1","10","100"])
    par4.set_ylabel("Convective fraction ($\%$)")
    par4.axis["right"].minor_ticks.set_visible(False)


    ## CC curves
    ax2.semilogy(TdCC,0.625*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax2.semilogy(TdCC,1.25*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax2.semilogy(TdCC,2.5*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax2.semilogy(TdCC,2.5*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax2.semilogy(TdCC,5*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax2.semilogy(TdCC,10*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax2.semilogy(TdCC,10*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax2.semilogy(TdCC,20*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax2.semilogy(TdCC,40*prTwoCC,color=[0.2,0.2,0.2],linestyle='--')
    ax2.semilogy(TdCC,40*prCC,color=[0.4,0.4,0.4],linestyle='--')
    ax2.semilogy(TdCC,80*prCC,color=[0.4,0.4,0.4],linestyle='--')

    ax2.text(19.5,20.8,'CC',rotation=19,color=[0.4,0.4,0.4],fontsize=7,fontweight='bold')
    ax2.text(1,13.5,'2xCC',rotation=38,color=[0.2,0.2,0.2],fontsize=7,fontweight='bold')
    ax2.text(-1,135,'b',color='k',fontweight='bold',fontsize=7)
    host4.text(-1,0.225,'d',color='k',fontweight='bold',fontsize=7)

    ## Axes format
    host4.set_xlabel("Surface dew point temperature, $T_{d}$ ($\mathrm{^{o}}$C)")
    #ax2.set_ylabel("Intensity ($\mathrm{mm.h^{-1}}$)")
    #ax4.set_ylabel("PDF ($\mathrm{K^{-1}}$)")
    ax2.set_xticklabels([])
    ax2.yaxis.set_major_formatter(ScalarFormatter())
    ax2.yaxis.set_minor_formatter(ScalarFormatter())
    ax2.set_yticks(ytickpos)
    #formatter = ScalarFormatter()
    #formatter.set_scientific(False)
    ax2.set_xlim(-1,24)
    host4.set_xlim(-1,24)
    ax2.set_ylim(3,130)
    host4.set_ylim(0,0.22)
    host4.set_yticks([0,0.1,0.2])
    host4.set_yticklabels([])
    ax2.set_yticklabels([])
    ax2.set_yticklabels([],minor=True) 
    ax2.tick_params(direction='in',which='both')
    host4.tick_params(direction='in',which='both')
    ax2.set_title("Observations")
    ax2.yaxis.set_ticks_position("both")
    ax2.xaxis.set_ticks_position("both")
    host4.yaxis.set_ticks_position("both")
    host4.xaxis.set_ticks_position("both")
    plt.subplots_adjust(hspace=0.12,wspace=0.05)
    plt.savefig('/home/nicolas.dasilva/labspaces/mcs-extreme-precipitation-and-future-climate/code/temperature-precipitation-extremes/FIGURES/ScalingStatandAll_article.pdf',bbox_inches='tight',dpi=300)

    
