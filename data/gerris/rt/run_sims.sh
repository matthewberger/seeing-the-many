#!/bin/sh

for sim_dir in sim*
do
	cd ${sim_dir}
	if test ! -f "out-0.000000.npy"; then
		echo "new sim ${sim_dir}"
		gerris2D simulation.gfs
		cd ..
		python parse_vtk.py ${sim_dir}
		rm ${sim_dir}/*.vtk
	else
		echo "sim exists ${sim_dir}"
		cd ..
	fi
done
