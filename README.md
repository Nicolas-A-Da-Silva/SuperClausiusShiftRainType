# Super-Clausius-Clapeyron scaling of extreme precipitation explained by shift from stratiform to convective rain type
This project contains codes for the article "Super-Clausius-Clapeyron scaling of extreme precipitation explained by shift from stratiform to convective rain type".

It contains:

# 1) Reformating data files:

1.1 makeInfoStations.py
This files reads the meta data (longitude, latitude, altitude, ...) of each DWD weather station and store the information in a pickle file (for the precipitation and temperature separately).

1.2 reshapeGermanyStations.py 
This script reads the raw DWD 10-min precipitation (resp temperature) data from one in-situ weather station and store the data into a single pickle file. 

# 2) Deriving statistics:

2.1 maketvsp_lightRadarv7.py
This file derive the main statistics
