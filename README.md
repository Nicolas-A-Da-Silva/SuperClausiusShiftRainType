# Super-Clausius-Clapeyron scaling of extreme precipitation explained by shift from stratiform to convective rain type

This repository contains codes for the article "Super-Clausius-Clapeyron scaling of extreme precipitation explained by shift from stratiform to convective rain type".
It is organized into three main folders, each serving a specific purpose in the data analysis workflow:

1. **`Prepair/`**: Contains scripts for cleaning, preprocessing, and organizing the raw data.  
2. **`DeriveStatistics/`**: Includes code to calculate and derive various statistical measures from the prepared data.  
3. **`Plot/`**: Holds scripts for visualizing data and generating publication-quality figures.  

Some of the code is designed to run in parallel and accepts arguments to facilitate this process. Additionally, certain scripts are divided into multiple intermediate steps that generate intermediate files.

All files and their main purposes are listed below, along with their corresponding input and output files:

# 1) Prepair:  

1.1 RegridRadar.py  
This script regrids the RADOLAN precipitation data from its original grid into a 0.1° grid for use in the tracking algorithm.  
Input files: radolan_YYYYMM.nc   
Output files: radar_5min_01deg_YYYYMM_TIMEINDEX.pickle, radar_5min_01deg_YYYYMM.pickle  

1.2 IdentifyRadaPFs.py  
This script identifies precipitation features based on 5-min radar precipitation data  
Input files: radar_5min_01deg_YYYYMM.pickle  
Output files: IdentifyRadarPFs_YYYYMM.pickle  

1.3 ReshapeTrackedPFs.py  
This script converts the monthly arrays (list of precipitation features at each time step) into object arrays (a list of time steps for each precipitation features) for the precipitation features detected in IdentifyPFs.py.  
Input files: IdentifyRadarPFs_YYYYMM.pickle  
Output files: TrackedPFv2_YYYYMM.pickle  

1.4 DefinePFclasses.py  
This script defines the type of Precipitation Features (PFs) type (Stratiform, isolated Convective, and MCS) using EUCLID lightning strikes.  
Input files: TrackedPFv2_YYYYMM.pickle, EUCLID_YYYYMM.pickle, radar_5min_01deg_YYYYMM.pickle  
Output files: TrackedPFv2_YYYYMM.pickle  

1.5 Reshapetype3D.py  
This script creates maps of precipitation type from radar precipitation at 0.1 degrees and from the object files of precipitation features (PFs).  
Input files: TrackedPFv2_YYYYMM.pickle, radar_5min_01deg_YYYYMM.pickle  
Output files: prtype_5min_01deg_YYYYMM.pickle  

1.6 makeInfoStations.py  
This files reads the meta data (longitude, latitude, altitude, ...) of each DWD weather station and store the information in a pickle file (for the precipitation and temperature separately).  
Input files: geo10.txt (for precipitation and for temperature data)  
Output files: Inforr10Stations.pickle, Infot10Stations.pickle  

1.7 makeInfoStations.py  
This files reads the meta data (longitude, latitude, altitude, ...) of each DWD hourly weather station and store the information in a pickle file (for the precipitation and temperature separately).  
Input files: RR_Stundenwerte_Beschreibung_Stationen.txt, TD_Stundenwerte_Beschreibung_Stationen.txt  
Output files: InforrHourlyStations.pickle, InfotdHourlyStations.pickle  

1.8 reshapeGermanyStations.py  
This script reads the raw DWD 10-min precipitation (resp temperature) data from one in-situ weather station and store the data into a single pickle file.  
Input files: Inforr10Stations.pickle, InfoInstru_rr10min.txt, produkt_zehn_min_rr_YYYYMMDD_YYYYMMDD_IDSTATION.txt, Infot10Stations.pickle, produkt_zehn_min_tu_YYYYMMDD_YYYYMMDD_IDSTATION.txt  
Output files: rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle  

1.9 reshapeHourlyGermanyStations.py  
This script reads the raw DWD hourly precipitation (resp temperature) data from one in-situ weather station and store the data into a single pickle file.  
Input files: InforrHourlyStations.pickle, produkt_rr_stunde_YYYYMMDD_YYYYMMDD_IDSTATION.txt, InfotdHourlyStations.pickle, produkt_td_stunde_YYYYMMDD_YYYYMMDD_IDSTATION.txt  
Output files: rrhourly_IDSTATION.pickle, thourly_IDSTATION.pickle  

1.10 ConcatenateRadolan.sh  
This script concatenates the RADOLAN 5-min files into monthly files  
Input files: hdfd_miub_drnet00_l3_rr_v00_YYYYMMDDHHmmss.nc  
Output files: radolan_YYYYMM.nc  

1.11 makeRadarforStation.py  
This script converts 5-min radar precipitation and precipitation type data into radar 10-min precipitation and precipitation type at the location of the DWD weather stations (one file per station)  
Input files: radolan_YYYYMM.nc, Inforr10Stations.pickle, prtype_5min_01deg_YYYYMM.pickle, rr10min_ID.pickle  
Output files: Radar_YYYYMM_INDEXSTATION.pickle, PrRad_IDSTATION.pickle  

1.12 makeRadarforStationHourly.py  
This script converts 5-min radar precipitation and precipitation type data into radar hourly precipitation and precipitation type at the location of the DWD weather stations (one file per station)   
Input files: radolan_YYYYMM.nc, InforrHourlyStations.pickle, prtype_5min_01deg_YYYYMM.pickle, rrhourly_ID.pickle  
Output files: RadarHourly_YYYYMM_INDEXSTATION.pickle, PrRadHourly_IDSTATION.pickle  

1.13 RegridLightning.py  
This scripts regrids EUCLID lightning strikes from their native grid to a 0.1° grid and stores the values in monthly files.  
Input files: EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat  
Output files: EUCLID_YYYYMM.pickle  

1.14 makeLightforStation.py  
This script gathers lightning data within a radius R of the stations, for 10 min and 6-hour centered time windows.  
Input files: EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat, Inforr10Stations.pickle  
Output files: Light_YYYYMM.pickle, Light_StaINDEXSTATION.pickle, Light_StaINDEXSTATION_strat.pickle  

1.15 makeLightforStation_hourly.py  
This script is the equivalent of makeLightforStation.py but for the hourly station data set. It gathers lightning data within a radius R of the hourly stations, for 1-hour and 6-hour centered time windows.  
Input files: EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat, InforrHourlyStations.pickle  
Output files: LightHourly_YYYYMM.pickle, LightHourly_StaINDEXSTATION.pickle, LightHourly_StaINDEXSTATION_strat.pickle  

1.16 makeLightforStation_temporal.py  
This script is the equivalent of makeLightforStation.py but for precipitation events. It gathers lightning data within a time T from the precipitation events, and according to Berg et al. (2013) and Molnar et al. (2015) studies.  
Input files: Light_StaINDEXSTATION.pickle, Inforr10Stations.pickle, rr10min_IDSTATION.pickle  
Output files: Light_StaINDEXSTATION_temporal.pickle, Light_StaINDEXSTATION_temporal_strat.pickle  

# 2) DeriveStatistics:

2.1 maketvsp_LightRadar.py  
This script derives the main statistics for the T vs P relationship, gathering all the data for individual stations.  
Input files: Inforr10Stations.pickle, Infot10Stations.pickle, PrRad_IDSTATION.pickle, Light_StaINDEXSTATION.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle  
Output files: tvsp_LightRadar_PRTHRESHOLD_INDEXSTATION.pickle, tvsp_LightRadar_PRTHRESHOLD.pickle, tvsp_LightRadar_PRTHRESHOLD_plotdata_FIXBINOPTION.pickle  

2.2 maketvsp_LightRadar_hourly.py  
This script derives the main statistics for the T vs P  hourly relationship, gathering all the data for individual stations.  
Input files: InforrHourlyStations.pickle, InfotdHourlyStations.pickle, PrRadHourly_IDSTATION.pickle, LightHourly_StaINDEXSTATION.pickle, rrhourly_IDSTATION.pickle, thourly_IDSTATION.pickle  
Output files: tvsp_LightRadar_PRTHRESHOLD_hourly_INDEXSTATION.pickle, tvsp_LightRadar_PRTHRESHOLD_hourly.pickle, tvsp_LightRadar_PRTHRESHOLD_plotdata_hourly.pickle  

2.3 maketvsp_LightRadar_strat.py  
This script derives the main statistics for the T vs P relationship for stratiform precipitation, gathering all the data for individual stations.  
Input files: Inforr10Stations.pickle, Infot10Stations.pickle, PrRad_IDSTATION.pickle, Light_StaINDEXSTATION.pickle or Light_StaINDEXSTATION_strat.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle  
Output files: tvsp_LightRadar_PRTHRESHOLD_INDEXSTATION_stratSTRATOPTIONmin.pickle, tvsp_LightRadar_PRTHRESHOLD_stratSTRATOPTIONmin.pickle, tvsp_LightRadar_PRTHRESHOLD_plotdata_stratSTRATOPTIONmin_FIXBINOPTION.pickle  

2.4 maketvsp_LightRadar_strat_hourly.py  
This script derives the main statistics for the T vs P relationship for stratiform hourly precipitation, gathering all the data for individual stations.  
Input files: InforrHourlyStations.pickle, InfotdHourlyStations.pickle, PrRadHourly_IDSTATION.pickle, LightHourly_StaINDEXSTATION.pickle or LightHourly_StaINDEXSTATION_strat.pickle, rrhourly_IDSTATION.pickle, thourly_IDSTATION.pickle  
Output files: tvsp_LightRadar_PRTHRESHOLD_hourly_INDEXSTATION_stratSTRATOPTIONmin.pickle, tvsp_LightRadar_PRTHRESHOLD_hourly_stratSTRATOPTIONmin.pickle, tvsp_LightRadar_PRTHRESHOLD_plotdata_hourly_stratSTRATOPTIONmin_FIXBINOPTION.pickle  

2.5 maketvsp_LightRadar_temporal.py  
This script derives the main statistics for the T vs P relationship, ranged according to different time window for lightning strike occurrence at fixed radius, gathering all the data for individual stations. This script notably computes the T vs P relationship according to Berg et al. (2013) and Molnar et al. (2015) studies.  
Input files: Inforr10Stations.pickle, Infot10Stations.pickle, PrRad_IDSTATION.pickle, Light_StaINDEXSTATION_temporal.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle  
Output files: tvsp_LightRadar_INDEXSTATION_temporal.pickle, tvsp_LightRadar_temporal.pickle, tvsp_LightRadar_plotdata_temporal_FIXBINOPTION.pickle  

2.6 maketvsp_LightRadar_unclassified.py  
This script computes the scaling of precipitation extremes with dew point temperature for all the unclassified points and for all the classified points.  
Input files: tvsp_LightRadar_0p1.pickle, tvsp_LightRadar_0p1_strat180min.pickle  
Output files: tvsp_LightRadar_plotdata_Unclassified.pickle  

# 3) Plot:  

3.1 MakeScalingFigs.py  
This script plots figures 2, 3, ED3, ED4, ED5, ED9, ED10 of the article.  
Input files: tvsp_LightRadar_PRTHRESHOLD_plotdata_FIXBINOPTION.pickle, tvsp_LightRadar_PRTHRESHOLD_plotdata_stratSTRATOPTIONmin_FIXBINOPTION.pickle, tvsp_LightRadar_plotdata_temporal_FIXBINOPTION.pickle  
Output files: Fig2.pdf, Fig3.pdf, ED_Fig3.pdf, ED_Fig4.pdf, ED_Fig5.pdf, ED_Fig9.pdf, ED_Fig10.pdf  

3.2 MakeScalingFigs_hourly.py  
This script plots the mean scaling rates of hourly precipitation extremes versus dew point temperatures for different lightning radius (Extended Data Fig. 8).  
Input files: tvsp_LightRadar_0p1_plotdata_hourly.pickle, tvsp_LightRadar_0p1_plotdata_hourly_strat180min.pickle  
Output files: ED_Fig8.pdf  

3.3 MakeIDF.py  
This script defines precipitation events and collect relevant data for each event in order to build the Intensity-Duration-Frequency (IDF) statistics. It then plots Fig. 4.  
Input files: Inforr10Stations.pickle, rr10min_IDSTATION.pickle, Light_StaIDSTATION.pickle, t10min_IDSTATION.pickle  
Output files: IDFdata_PRTHRESHOLD_INDEXSTATION.pickle, Fig4.pdf  

3.4 StatisticalModel.py  
This scripts computes the statistical model for the scaling of precipitation extremes with dew-point temperatures and plots Extended Data Figs. 6 and 7.  
Input files: tvsp_LightRadar_0p1_plotdata.pickle, tvsp_LightRadar_0p1_plotdata_strat180min.pickle, tvsp_LightRadar_plotdata_Unclassified.pickle  
Output files: StatisticalModel_INDEXTDBIN.pickle, ED_Fig6.pdf, ED_Fig7.pdf  

3.5 MakeTimeSeriesExtremes.py  
This script extracts temperature and dew point temperature around 10-minute precipitation extremes and plots Extended Data Fig. 2.  
Input files: Inforr10Stations.pickle, Infot10Stations.pickle, tvsp_LightRadar_0p1_plotdata.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle  
Output files: TimeSeriesextremes_INDEXSTATION.pickle, TimeSeriesextremes.pickle, ED_Fig2.pdf  

3.6 MakeMethodFig.py  
This script gathers all data and plots Fig. 1.  
Input files: radolan_YYYYMM.nc, gebco_2021_Europe.nc, EUCLID_FL_CG_YYYYMMDD_HHmmss_YYYYMMDD_HHmmss.dat, Inforr10Stations.pickle, Infot10Stations.pickle, rr10min_IDSTATION.pickle, t10min_IDSTATION.pickle  
Output files: Fig1.pdf  
