#!/bin/sh

for sim_dir in sim*
do
	cd ${sim_dir}
	tail -n +2 shape.dat | shapes - > shape.gts
	gerris2D -m runner.gfs
	cd ..
	python parse_vtk.py ${sim_dir}
	rm ${sim_dir}/*.vtk
done
