#!/bin/bash
### This script concatenates the RADOLAN 5-min files into monthly files
### Input files: hdfd_miub_drnet00_l3_rr_v00_YYYYMMHHmmssmsms.nc
### Output files: radolan_YYYYMM.nc

year=$(pwd)
year="${year: -4}"

imon="$1"

if [ $imon -lt 10 ]
then
    monstr="0"$imon
else
    monstr=$imon
fi

filenames="hdfd_miub_drnet00_l3_rr_v00_"$year$monstr
ifile=0

for f in ./$filenames*
do
    echo $f
    if [ $ifile -eq 0 ]
    then
       ncpdq -U $f radolan_$year$monstr".nc"
       ifile=$(expr $ifile + 1)
    else
        ncpdq -U $f $f"b"
        ncrcat radolan_$year$monstr".nc" $f"b" $f"conc"
        rm radolan_$year$monstr".nc" $f"b"
        mv $f"conc" radolan_$year$monstr".nc"
        ifile=$(expr $ifile + 1)
    fi
done


file="radolan_$year$monstr"".nc"
ncatted -a valid_min,,d,, -a valid_max,,d,, $file "$file"b
mv "$file"b $file
