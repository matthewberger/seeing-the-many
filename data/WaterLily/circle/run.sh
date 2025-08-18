#!/bin/bash

for i in {000..999}
do
	if test -d sim_000${i}
	then
		echo "path sim_000${i} exists"
	else
		echo "path sim_000${i} does not exist, run"
		julia circle.jl ${i}
	fi
done
